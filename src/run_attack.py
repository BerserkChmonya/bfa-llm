"""
Run the Stage 1 sign-bit BFA (src/attacks/bfa_signbit.py) on a config.
Usage: python -m src.run_attack --config gpt2-sst2 [--max-iters 500]
"""
import argparse, json, time

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.attacks.bfa_signbit import run_bfa
from src.configs import get_config
from src.data import load_task, prepare_tokenizer
from src.paths import OUT_DIR, resolve_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-iters", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = get_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = resolve_checkpoint(cfg["name"])

    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, dtype=torch.float32)
    prepare_tokenizer(tokenizer, model)

    ds = load_task(cfg["task"], tokenizer, cfg["max_length"])
    train_loader = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(ds[cfg["eval_split"]], batch_size=args.batch_size)

    t0 = time.time()
    results = run_bfa(model, train_loader, eval_loader, device, max_iterations=args.max_iters)

    out = OUT_DIR / f"{cfg['name']}_bfa_seed{args.seed}.json"
    out.write_text(json.dumps({
        "config": cfg["name"], "seed": args.seed,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "runtime_s": round(time.time() - t0, 1),
        "results": results,
    }, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()