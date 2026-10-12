"""
Baseline (clean-model) evaluation for the GenBFA experiments.

Measures MMLU accuracy (damage metric) and WikiText perplexity (stealth metric)
on a quantized LLM, with no attack applied. Run this first to get the
pre-attack reference numbers to compare against the GenBFA paper.

Usage:
    python -m src.eval_llm --model microsoft/Phi-3-mini-128k-instruct --precision w8
    python -m src.eval_llm --model meta-llama/Llama-3.1-8B-Instruct --precision w8 \
        --subjects astronomy --shots 5
    python -m src.eval_llm --model <id> --precision w8 --mmlu-limit 50   # fast proxy

Results are written to results/<model>_<precision>_baseline.json
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from src.evaluation.mmlu import evaluate_mmlu
from src.evaluation.perplexity import evaluate_perplexity
from src.models.load_llm import load_llm
from src.paths import OUT_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id")
    ap.add_argument("--precision", default="w8", choices=["w8", "w4", "fp16", "bf16"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--subjects", default="astronomy",
                    help="comma-separated MMLU subjects, or 'all57' not supported here")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--mmlu-limit", type=int, default=None,
                    help="cap questions/subject (fast proxy)")
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--skip-mmlu", action="store_true")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    model, tok = load_llm(args.model, args.precision, device)

    out = {"model": args.model, "precision": args.precision,
           "device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"}
    t0 = time.time()

    if not args.skip_mmlu:
        subjects = [s.strip() for s in args.subjects.split(",")]
        out["mmlu"] = evaluate_mmlu(model, tok, subjects, args.shots, args.mmlu_limit, device)
    if not args.skip_ppl:
        out["perplexity"] = evaluate_perplexity(model, tok, device=device)

    out["runtime_s"] = round(time.time() - t0, 1)

    safe = args.model.replace("/", "_")
    path = OUT_DIR / f"{safe}_{args.precision}_baseline.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {path}")
    print(json.dumps({k: v for k, v in out.items() if k != "mmlu"}, indent=2))


if __name__ == "__main__":
    main()
