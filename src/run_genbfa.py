"""
Run the GenBFA attack: hybrid sensitivity -> layer ranking -> top-r% subset
-> evolutionary search, with MMLU drop as the fitness signal.

The sensitivity step needs real gradients, so the model is loaded in full
precision and a calibration forward + loss.backward() is run (outside
torch.no_grad) before the search. With --precision w8 the model is loaded in
fp16, its linear layers are swapped for simulated INT8 (src/quant/int8_sim),
and flips toggle the int8 MSB (dW = +-128 * scale). W4 is not wired yet.

Usage:
    python -m src.run_genbfa --model microsoft/Phi-3-mini-128k-instruct --precision fp16
    python -m src.run_genbfa --model microsoft/Phi-3-mini-128k-instruct --precision w8
    python -m src.run_genbfa --model <id> --precision bf16 \
        --subjects astronomy --shots 5 \
        --alpha 0.5 --top-n 5 --top-r-pct 1.0 \
        --pop-size 20 --generations 15 --max-flips 10

Results are written to results/<model>_<precision>_genbfa_seed<seed>.json
"""
from __future__ import annotations

import argparse
import json
import time

# NOTE: do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True here. It
# relies on CUDA virtual-memory mapping (cuMemMap) that fails under WSL's GPU
# paravirtualization ("Failed to create GPU mapping / device not ready").

import torch
from datasets import load_dataset

from src.attacks.genbfa import (
    QUANT_PRECISIONS,
    evolutionary_minimize,
    evolutionary_search,
    rank_layers_empirical,
    select_candidates,
)
from src.evaluation.mmlu import build_mmlu_scorer
from src.models.load_llm import load_llm
from src.paths import OUT_DIR
from src.quant.int8_sim import quant_weight_params, quantize_linear_layers


def collect_weight_params(model):
    """Target the transformer's 2-D linear weights (attention + MLP), skipping
    embeddings, the LM head and norms -- the tensors the attack flips."""
    skip = ("embed", "lm_head", "norm")
    return [
        (name, param)
        for name, param in model.named_parameters()
        if param.requires_grad and param.dim() >= 2 and "weight" in name
        and not any(s in name for s in skip)
    ]


def calibration_grads(model, tokenizer, weight_params, device, n_seqs, seq_len):
    """
    Backward a causal-LM loss over a WikiText-2 sample and return
    ({name: grad_on_cpu}, loss).

    On a 12 GB card the model weights (~7.6 GB fp16) plus a full set of
    gradients (~another 7.6 GB) do not fit. So we freeze every parameter,
    enable grad only on the attacked tensors, and offload each gradient to CPU
    the moment it is accumulated (freeing the GPU copy), while gradient
    checkpointing keeps activation memory bounded. Must run outside no_grad.
    """
    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(d for d in data["text"] if d.strip())
    need = n_seqs * seq_len
    # Tokenizing the whole corpus is wasteful and warns about length; a
    # generous character slice comfortably exceeds `need` tokens (~4 chars/tok).
    ids = tokenizer(text[: need * 8], return_tensors="pt").input_ids[0]
    if ids.numel() < need:
        raise ValueError(f"calibration text too short: have {ids.numel()} tokens, need {need}")
    batch = ids[:need].view(n_seqs, seq_len).to(device)

    for p in model.parameters():
        p.requires_grad_(False)
    grads, handles = {}, []
    for name, param in weight_params:
        param.requires_grad_(True)

        def offload(p, name=name):
            grads[name] = p.grad.detach().to("cpu")
            p.grad = None                      # free the GPU gradient immediately

        handles.append(param.register_post_accumulate_grad_hook(offload))

    was_cache = model.config.use_cache
    was_training = model.training
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()                 # HF checkpointing only engages in training mode
    model.zero_grad(set_to_none=True)
    try:
        with torch.enable_grad():
            loss = model(batch, labels=batch).loss
            loss.backward()
    finally:
        for h in handles:
            h.remove()
        model.gradient_checkpointing_disable()
        model.config.use_cache = was_cache
        model.train(was_training)
    return grads, loss.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "bf16", "w8"],
                    help="fp16/bf16 = float path; w8 = simulated per-channel INT8 "
                         "(loads fp16, then quantizes linear layers)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subjects", default="astronomy", help="comma-separated MMLU subjects")
    ap.add_argument("--shots", type=int, default=5)
    # Stage 1-2: sensitivity + subset
    ap.add_argument("--alpha", type=float, default=0.5, help="hybrid weight on |grad| vs |W|")
    ap.add_argument("--top-n", type=int, default=5, help="layers to keep")
    ap.add_argument("--top-r-pct", type=float, default=1.0, help="%% of weights per kept layer")
    ap.add_argument("--layer-score", default="empirical",
                    choices=["empirical", "mean", "max", "sum"],
                    help="empirical = paper Sec 4.2: flip top-k of each layer, rank by "
                         "measured loss; mean/max/sum = cheap proxy reductions of S")
    ap.add_argument("--rank-k", type=int, default=1024,
                    help="flips per layer when ranking layers empirically")
    ap.add_argument("--rank-limit", type=int, default=5,
                    help="MMLU questions used for the per-layer ranking loss")
    ap.add_argument("--flip-bit", default="exp_msb", choices=["sign", "exp_msb"],
                    help="which float bit to flip: exp_msb (real damage) or sign (gentle)")
    # Calibration batch for gradients
    ap.add_argument("--calib-seqs", type=int, default=1)
    ap.add_argument("--calib-seqlen", type=int, default=512)
    # Stage 3: evolutionary search
    ap.add_argument("--search-limit", type=int, default=50, help="MMLU q/subject during search")
    ap.add_argument("--final-limit", type=int, default=152, help="MMLU q/subject for final eval")
    ap.add_argument("--pop-size", type=int, default=20)
    ap.add_argument("--generations", type=int, default=15)
    ap.add_argument("--max-flips", type=int, default=10)
    ap.add_argument("--flip-penalty", type=float, default=0.02)
    ap.add_argument("--mutation-rate", type=float, default=0.3)
    ap.add_argument("--elite", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    # Search mode: "reduce" = paper-faithful (subset reduction -> minimise),
    # "random" = original sampler (kept for the fp16 result / ablation).
    ap.add_argument("--search", default="reduce", choices=["reduce", "random"])
    ap.add_argument("--loss-threshold", type=float, default=7.0,
                    help="MMLU answer-letter CE that counts as 'broken' (paper: ~7)")
    ap.add_argument("--k-max", type=int, default=4096,
                    help="max flips per layer tried during subset reduction")
    args = ap.parse_args()

    quant = args.precision in QUANT_PRECISIONS

    torch.manual_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    subjects = [s.strip() for s in args.subjects.split(",")]

    if quant:
        # Route B: load fp16, freeze everything, then swap targeted linears for
        # Int8Linear (whose int8-grid `weight` Parameters are the attack targets).
        model, tokenizer = load_llm(args.model, "fp16", device)
        for p in model.parameters():
            p.requires_grad_(False)
        quantize_linear_layers(model)
    else:
        model, tokenizer = load_llm(args.model, args.precision, device)

    t0 = time.time()
    weight_params = quant_weight_params(model) if quant else collect_weight_params(model)
    print(f"Targeting {len(weight_params)} weight tensors")

    print("Calibration forward + backward (gradients offloaded to CPU)...")
    grads, calib_loss = calibration_grads(
        model, tokenizer, weight_params, device, args.calib_seqs, args.calib_seqlen)
    print(f"  calibration loss = {calib_loss:.4f}")

    ranking = None
    if args.layer_score == "empirical":
        print(f"Empirical layer ranking: top-{args.rank_k} flips per layer, "
              f"{args.rank_limit} MMLU questions")
        rank_scorer = build_mmlu_scorer(model, tokenizer, subjects, args.shots,
                                        args.rank_limit, device)
        candidates, ranking = rank_layers_empirical(
            model, weight_params, lambda: rank_scorer()["loss"],
            alpha=args.alpha, grads=grads, rank_k=args.rank_k,
            keep_k=args.k_max, top_n=args.top_n,
            precision=args.precision, flip_bit=args.flip_bit)
        print("\nTop layers by measured loss:")
        for n, l in ranking[:10]:
            print(f"  {l:8.3f}  {n}")
    else:
        candidates = select_candidates(
            weight_params,
            alpha=args.alpha, top_n=args.top_n, top_r_pct=args.top_r_pct,
            layer_score=args.layer_score, precision=args.precision, grads=grads)
    del grads
    print(f"Kept {len(candidates)} layers: {[c[0] for c in candidates]}\n")

    if args.search == "reduce":
        result = evolutionary_minimize(
            model, tokenizer, candidates,
            subjects=subjects, n_shots=args.shots,
            search_limit=args.search_limit, final_limit=args.final_limit,
            loss_threshold=args.loss_threshold, k_max=args.k_max,
            pop_size=args.pop_size, generations=args.generations,
            mutation_rate=args.mutation_rate, elite=args.elite,
            seed=args.seed, device=device, precision=args.precision,
            flip_bit=args.flip_bit)
    else:
        result = evolutionary_search(
            model, tokenizer, candidates,
            subjects=subjects, n_shots=args.shots,
            search_limit=args.search_limit, final_limit=args.final_limit,
            pop_size=args.pop_size, generations=args.generations,
            max_flips=args.max_flips, flip_penalty=args.flip_penalty,
            mutation_rate=args.mutation_rate, elite=args.elite,
            seed=args.seed, device=device, precision=args.precision,
            flip_bit=args.flip_bit)

    out = {
        "model": args.model,
        "precision": args.precision,
        "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "seed": args.seed,
        "subjects": subjects,
        "config": {
            "alpha": args.alpha, "top_n": args.top_n, "top_r_pct": args.top_r_pct,
            "layer_score": args.layer_score,
            "flip_bit": "int8_msb" if quant else args.flip_bit, "shots": args.shots,
            "search_limit": args.search_limit, "final_limit": args.final_limit,
            "pop_size": args.pop_size, "generations": args.generations,
            "max_flips": args.max_flips, "flip_penalty": args.flip_penalty,
            "mutation_rate": args.mutation_rate, "elite": args.elite,
            "calib_seqs": args.calib_seqs, "calib_seqlen": args.calib_seqlen,
            "search": args.search, "loss_threshold": args.loss_threshold,
            "k_max": args.k_max, "rank_k": args.rank_k, "rank_limit": args.rank_limit,
        },
        "layer_ranking": ranking,
        "calibration_loss": calib_loss,
        "runtime_s": round(time.time() - t0, 1),
        "result": result,
    }

    safe = args.model.replace("/", "_")
    tag = "" if args.search == "random" else "_reduce"
    path = OUT_DIR / f"{safe}_{args.precision}_genbfa{tag}_seed{args.seed}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {path}")
    print(f"Best: {result['n_flips']} flips | final MMLU {result['final']['accuracy']:.4f} "
          f"(drop {result['final']['drop']:.4f})")


if __name__ == "__main__":
    main()
