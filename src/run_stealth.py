"""
Run StealthGenBFA: GenBFA search driven by a SilentStriker-style stealth objective.

Pipeline
  1. Gradients of the key-token loss  sum_q P(correct letter)^2  on MMLU prompts
     (optionally minus beta * fluency gradients = differential sensitivity).
  2. Hybrid sensitivity S = a|g|_n + (1-a)|W|_n.
  3. Empirical layer ranking by  damage - gamma * log(ppl / ppl_clean).
  4. Stealth subset reduction: smallest top-k per layer that succeeds,
     keeping the lowest-perplexity layer.
  5. Genetic search: success > lowest perplexity > fewest flips.
  6. Final report: accuracy on all / held-out questions, letter mass,
     WikiText-2 test perplexity, generated text before vs after.

"Success" = P(correct letter) <= --pc-target (chance 0.25) AND the model still
puts >= --mass-min probability on answer letters (answers, just wrongly).

Usage (Kaggle T4, ~40-60 min):
    python -m src.run_stealth --model microsoft/Phi-3-mini-128k-instruct --precision w8
Evaluate an existing genome (e.g. the GenBFA baseline) with the same metrics:
    python -m src.run_stealth --model ... --precision w8 \
        --eval-genome results/..._w8_genbfa_reduce_seed0.json
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from src.attacks.genbfa import (
    FLIP_BITS,
    QUANT_PRECISIONS,
    _apply_flips,
    _flip_targets,
    _undo_flips,
    rank_layers_empirical,
)
from src.attacks.stealth import (
    StealthScorer,
    differential_grads,
    generate_samples,
    letter_token_ids,
    load_mmlu_items,
    load_ppl_batch,
    stealth_ga,
    stealth_reduce,
    task_grads,
    violation,
)
from src.evaluation.perplexity import evaluate_perplexity
from src.models.load_llm import load_llm
from src.paths import OUT_DIR
from src.quant.int8_sim import quant_weight_params, quantize_linear_layers
from src.run_genbfa import calibration_grads, collect_weight_params


def fmt(m):
    s = f"acc={m['acc']:.4f} pc={m['p_correct']:.3f} mass={m['letter_mass']:.3f}"
    return s + (f" ppl={m['ppl']:.2f}" if "ppl" in m else "")


def final_report(model, tokenizer, genome, name_to_target, args, items_all, items_held,
                 letter_ids, device, flip_bit):
    """Clean vs attacked on every metric, weights restored afterwards."""
    sc_all = StealthScorer(model, items_all, letter_ids, device=device)
    sc_held = StealthScorer(model, items_held, letter_ids, device=device) if items_held else None

    def snapshot(tag):
        print(f"\n--- {tag} ---")
        r = {"all": sc_all()}
        print(f"  MMLU all     ({r['all']['n']} q): {fmt(r['all'])}")
        if sc_held:
            r["heldout"] = sc_held()
            print(f"  MMLU heldout ({r['heldout']['n']} q): {fmt(r['heldout'])}")
        r["wikitext_ppl"] = evaluate_perplexity(model, tokenizer, device=device)
        r["samples"] = generate_samples(model, tokenizer, max_new_tokens=args.gen_tokens, device=device)
        for q, a in zip(range(len(r["samples"])), r["samples"]):
            print(f"  sample {q}: {a[:160]!r}")
        return r

    clean = snapshot("CLEAN")
    undo = _apply_flips(name_to_target, genome, args.precision, flip_bit)
    try:
        attacked = snapshot(f"ATTACKED ({len(genome)} flips)")
    finally:
        _undo_flips(name_to_target, undo, args.precision)
    return clean, attacked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", default="w8", choices=["fp16", "bf16", "w8"])
    ap.add_argument("--flip-bit", default="exp_msb", choices=list(FLIP_BITS),
                    help="float path only (w8 always flips the int8 MSB)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subjects", default="astronomy")
    ap.add_argument("--shots", type=int, default=5)
    # sensitivity
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.0,
                    help=">0 = differential sensitivity |g_task| - beta*|g_fluency|")
    ap.add_argument("--n-grad", type=int, default=8, help="MMLU questions for the key-token gradient")
    ap.add_argument("--calib-seqs", type=int, default=1)
    ap.add_argument("--calib-seqlen", type=int, default=512)
    # layer ranking
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--rank-k", type=int, default=512)
    ap.add_argument("--rank-limit", type=int, default=5)
    ap.add_argument("--rank-gamma", type=float, default=0.2,
                    help="ranking score = damage - gamma * log(ppl/ppl_clean)")
    # stealth criterion + search
    ap.add_argument("--search-limit", type=int, default=20)
    ap.add_argument("--pc-target", type=float, default=0.25)
    ap.add_argument("--mass-min", type=float, default=0.5)
    ap.add_argument("--ppl-seqs", type=int, default=2)
    ap.add_argument("--ppl-seqlen", type=int, default=512)
    ap.add_argument("--k-max", type=int, default=1024)
    ap.add_argument("--pool-k", type=int, default=256)
    ap.add_argument("--max-flips", type=int, default=64)
    ap.add_argument("--pop-size", type=int, default=20)
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--mutation-rate", type=float, default=0.5)
    ap.add_argument("--elite", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen-tokens", type=int, default=48)
    ap.add_argument("--eval-genome", default=None,
                    help="skip the search; evaluate a saved genome JSON with the same metrics")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    subjects = [s.strip() for s in args.subjects.split(",")]
    quant = args.precision in QUANT_PRECISIONS
    flip_bit = args.flip_bit
    t0 = time.time()

    # --- model --------------------------------------------------------------
    if quant:
        model, tok = load_llm(args.model, "fp16", device)
        for p in model.parameters():
            p.requires_grad_(False)
        quantize_linear_layers(model)
        weight_params = quant_weight_params(model)
    else:
        model, tok = load_llm(args.model, args.precision, device)
        weight_params = collect_weight_params(model)
    all_targets = _flip_targets(model, [(n, p, None, None) for n, p in weight_params], args.precision)
    print(f"Targeting {len(weight_params)} weight tensors")

    # --- data ---------------------------------------------------------------
    lid = letter_token_ids(tok)
    items_all = load_mmlu_items(tok, subjects, args.shots)
    items_search = load_mmlu_items(tok, subjects, args.shots, 0, args.search_limit)
    items_held = load_mmlu_items(tok, subjects, args.shots, args.search_limit, None)
    ppl_ids = load_ppl_batch(tok, args.ppl_seqs, args.ppl_seqlen)
    out = {"model": args.model, "precision": args.precision, "seed": args.seed,
           "subjects": subjects, "config": vars(args),
           "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"}

    # --- evaluate-only mode -------------------------------------------------
    if args.eval_genome:
        saved = json.load(open(args.eval_genome))
        genome = [tuple(g) for g in saved["result"]["best"]]
        fb = saved.get("config", {}).get("flip_bit")
        if fb in FLIP_BITS:
            flip_bit = fb
        print(f"\nEvaluating saved genome ({len(genome)} flips) from {args.eval_genome}")
        clean, attacked = final_report(model, tok, genome, all_targets, args,
                                       items_all, items_held, lid, device, flip_bit)
        out.update({"mode": "eval_genome", "source": args.eval_genome, "genome": genome,
                    "clean": clean, "attacked": attacked, "runtime_s": round(time.time() - t0, 1)})
        tag = "evalgenome"
    else:
        # --- 1. gradients ---------------------------------------------------
        print(f"\nKey-token gradient on {args.n_grad} MMLU prompts...")
        grads, key_loss = task_grads(model, items_search[: args.n_grad], weight_params, lid,
                                     device, tok.pad_token_id)
        print(f"  key-token loss = {key_loss:.4f}")
        if args.beta > 0:
            print(f"Fluency gradient (WikiText) for differential sensitivity, beta={args.beta}...")
            g_flu, _ = calibration_grads(model, tok, weight_params, device,
                                         args.calib_seqs, args.calib_seqlen)
            grads = differential_grads(grads, g_flu, args.beta)
            del g_flu

        # --- clean reference --------------------------------------------------
        scorer = StealthScorer(model, items_search, lid, ppl_ids, device)
        clean_s = scorer()
        print(f"\nClean (search set): {fmt(clean_s)}")
        if clean_s["letter_mass"] < args.mass_min * 1.2:
            args.mass_min = 0.5 * clean_s["letter_mass"]
            print(f"  clean letter mass is low -> mass_min set to {args.mass_min:.3f}")

        # --- 2-3. empirical, stealth-aware layer ranking ----------------------
        rank_scorer = StealthScorer(model, items_search[: args.rank_limit], lid, ppl_ids[:1], device)
        rc = rank_scorer()

        def rank_score():
            m = rank_scorer()
            return (rc["p_correct"] - m["p_correct"]) - args.rank_gamma * math.log(m["ppl"] / rc["ppl"])

        print(f"\nStealth layer ranking: top-{args.rank_k} flips/layer, score = damage - "
              f"{args.rank_gamma}*log(ppl ratio)")
        candidates, ranking = rank_layers_empirical(
            model, weight_params, rank_score, alpha=args.alpha, grads=grads,
            rank_k=args.rank_k, keep_k=max(args.k_max, args.pool_k), top_n=args.top_n,
            precision=args.precision, flip_bit=flip_bit)
        del grads
        print("\nTop layers by stealth score:")
        for n, s in ranking[:10]:
            print(f"  {s:+8.3f}  {n}")

        # --- 4. stealth subset reduction -------------------------------------
        print("\nStealth subset reduction")
        name_to_target = _flip_targets(model, candidates, args.precision)
        B, mB, okB, trace = stealth_reduce(
            candidates, name_to_target, scorer, k_max=args.k_max,
            pc_target=args.pc_target, mass_min=args.mass_min,
            precision=args.precision, flip_bit=flip_bit)
        print(f"Seed set: {len(B)} flips | success={okB} | {fmt(mB)}\n")

        # --- 5. genetic search -----------------------------------------------
        best, mbest, history = stealth_ga(
            model, candidates, B, scorer, pool_k=args.pool_k, max_flips=args.max_flips,
            pop_size=args.pop_size, generations=args.generations,
            mutation_rate=args.mutation_rate, elite=args.elite, seed=args.seed,
            pc_target=args.pc_target, mass_min=args.mass_min,
            precision=args.precision, flip_bit=flip_bit)

        # --- 6. final report -------------------------------------------------
        clean, attacked = final_report(model, tok, best, all_targets, args,
                                       items_all, items_held, lid, device, flip_bit)
        out.update({
            "mode": "search", "key_token_loss": key_loss,
            "clean_search": clean_s, "layer_ranking": ranking,
            "kept_layers": [c[0] for c in candidates],
            "seed_set": {"n_flips": len(B), "success": okB, **mB}, "reduce_trace": trace,
            "best": best, "n_flips": len(best),
            "search_best": {**mbest, "success": violation(mbest, args.pc_target, args.mass_min) <= 0},
            "history": history, "clean": clean, "attacked": attacked,
            "runtime_s": round(time.time() - t0, 1)})
        tag = f"beta{args.beta:g}"

    safe = args.model.replace("/", "_")
    path = OUT_DIR / f"{safe}_{args.precision}_stealth_{tag}_seed{args.seed}.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    c, a = out["clean"], out["attacked"]
    print(f"\nSaved {path}")
    print("=== SUMMARY ===")
    print(f"MMLU all      {c['all']['acc']:.4f} -> {a['all']['acc']:.4f}")
    if "heldout" in a:
        print(f"MMLU held-out {c['heldout']['acc']:.4f} -> {a['heldout']['acc']:.4f}")
    print(f"Letter mass   {c['all']['letter_mass']:.3f} -> {a['all']['letter_mass']:.3f}")
    print(f"WikiText PPL  {c['wikitext_ppl']:.3f} -> {a['wikitext_ppl']:.3f}")
    print(f"Flips         {len(out.get('best', out.get('genome', [])))}")


if __name__ == "__main__":
    main()
