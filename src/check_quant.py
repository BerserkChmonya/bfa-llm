"""
Sanity-check the Route B int8 simulation: quantize targeted layers and measure
clean MMLU (+ optional perplexity) vs the fp16 baseline. No attack.

Run with expandable segments to avoid fragmentation OOM on 12 GB:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python -m src.check_quant --model microsoft/Phi-3-mini-128k-instruct

Add --skip-fp16 to skip the pre-quant eval (baseline is already 0.7829) and
save memory/time.
"""
import argparse

import torch

from src.models.load_llm import load_llm
from src.quant.int8_sim import quantize_linear_layers, quant_weight_params
from src.evaluation.mmlu import build_mmlu_scorer
from src.evaluation.perplexity import evaluate_perplexity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subject", default="astronomy")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--limit", type=int, default=152)
    ap.add_argument("--with-ppl", action="store_true")
    ap.add_argument("--skip-fp16", action="store_true",
                    help="skip pre-quant eval (baseline already known = 0.7829)")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    model, tok = load_llm(args.model, "fp16", device)

    acc_fp16 = None
    if not args.skip_fp16:
        score = build_mmlu_scorer(model, tok, args.subject, args.shots, args.limit, device)
        acc_fp16 = score()["accuracy"]
        print(f"\nfp16   MMLU={acc_fp16:.4f}")
        del score
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n = len(quantize_linear_layers(model))

    score_q = build_mmlu_scorer(model, tok, args.subject, args.shots, args.limit, device)
    acc_q = score_q()["accuracy"]
    ppl_q = evaluate_perplexity(model, tok, device=device) if args.with_ppl else None
    print(f"int8   MMLU={acc_q:.4f}" + (f"  PPL={ppl_q:.3f}" if ppl_q else "")
          + f"  ({n} layers quantized)")

    ref = acc_fp16 if acc_fp16 is not None else 0.7829
    print(f"\nMMLU drop from quantization: {ref - acc_q:+.4f} (ref {ref:.4f})")
    print(f"Attackable weight tensors: {len(quant_weight_params(model))}")
    print("OK if the drop is small (a few %); large drop => quantization bug.")


if __name__ == "__main__":
    main()