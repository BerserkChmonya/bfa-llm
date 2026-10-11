"""
Clean-accuracy check for a fine-tuned checkpoint.

Use it to validate the migration: the accuracy on Kaggle must match the
local number (GPT-2 SST-2 ~91.06%, BERT SST-2 ~93.23%, Qwen TREC ~97.60%).

Usage:
    python -m src.eval_clean --config qwen-trec
"""
import argparse
import json

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.configs import get_config
from src.data import load_task, prepare_tokenizer
from src.evaluation.metrics import evaluate
from src.paths import OUT_DIR, resolve_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    cfg = get_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = resolve_checkpoint(cfg["name"])
    print(f"Device: {device} | checkpoint: {ckpt}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, dtype=torch.float32)
    prepare_tokenizer(tokenizer, model)
    model.to(device)

    ds = load_task(cfg["task"], tokenizer, cfg["max_length"])
    loader = DataLoader(ds[cfg["eval_split"]], batch_size=args.batch_size)

    acc = evaluate(model, loader, device)
    print(f"Clean accuracy ({cfg['name']}): {acc:.4f}")

    out = OUT_DIR / f"{cfg['name']}_clean_eval.json"
    out.write_text(json.dumps({"config": cfg["name"], "accuracy": acc,
                               "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"},
                              indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
