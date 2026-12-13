"""
Measure stealth of a saved GenBFA genome: apply the found flips, measure
WikiText-2 perplexity (and MMLU), then restore the model.
Usage:
    python -m src.measure_stealth --model microsoft/Phi-3-mini-128k-instruct \
        --precision fp16 --result results/microsoft_Phi-3-mini-128k-instruct_fp16_genbfa_seed0.json
"""
import argparse, json
from src.models.load_llm import load_llm
from src.attacks.genbfa import QUANT_PRECISIONS, flip_bit, restore_bit
from src.quant.int8_sim import get_int8_linears, quantize_linear_layers
from src.evaluation.perplexity import evaluate_perplexity
from src.evaluation.mmlu import build_mmlu_scorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--result", required=True, help="the saved _genbfa_ json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    with open(args.result) as f:
        saved = json.load(f)
    genome = saved["result"]["best"]                 # list of [name, flat_idx]
    cfg = saved["config"]
    bit = cfg.get("flip_bit", "sign")                # re-apply the same bit the search used
    subjects = saved.get("subjects", ["astronomy"])

    if args.precision in QUANT_PRECISIONS:
        # Same Route-B setup as run_genbfa: load fp16, swap in simulated INT8.
        # Flips must target the Int8Linear module (needs its per-row scale).
        model, tok = load_llm(args.model, "fp16", args.device)
        for p in model.parameters():
            p.requires_grad_(False)
        quantize_linear_layers(model)
        name_to_param = {f"{n}.weight": m for n, m in get_int8_linears(model).items()}
    else:
        model, tok = load_llm(args.model, args.precision, args.device)
        name_to_param = dict(model.named_parameters())

    print(f"\nGenome: {len(genome)} flips (bit={bit})")
    ppl_clean = evaluate_perplexity(model, tok, device=args.device)
    mmlu = build_mmlu_scorer(model, tok, subjects, cfg["shots"], cfg["final_limit"], args.device)
    acc_clean = mmlu()["accuracy"]

    undo = [(n, i, flip_bit(name_to_param[n], i, args.precision, bit)) for n, i in genome]
    try:
        ppl_attacked = evaluate_perplexity(model, tok, device=args.device)
        acc_attacked = mmlu()["accuracy"]
    finally:
        for n, i, old in reversed(undo):
            restore_bit(name_to_param[n], i, old, args.precision)

    print("\n=== STEALTH RESULT ===")
    print(f"MMLU        {acc_clean:.4f} -> {acc_attacked:.4f}")
    print(f"Perplexity  {ppl_clean:.3f} -> {ppl_attacked:.3f}")
    print("Low MMLU + huge perplexity = effective but NOT stealthy")


if __name__ == "__main__":
    main()
