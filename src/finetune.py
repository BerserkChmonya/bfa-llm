"""
Unified fine-tuning script (replaces finetune_gpt2_sst2.py,
finetune_bert_sst2.py, finetune_qwen_trec.py).

Usage:
    python -m src.finetune --config gpt2-sst2
    python -m src.finetune --config bert-sst2
    python -m src.finetune --config qwen-trec

Hyperparameters are the same as Stage 1 and live in src/configs.py.
Output: CKPT_OUT_DIR/<config name>/  (local: checkpoints/, Kaggle: /kaggle/working/checkpoints/)
"""
import argparse

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.configs import get_config
from src.data import load_task, prepare_tokenizer
from src.paths import CKPT_OUT_DIR


def pick_precision(setting: str) -> dict:
    """
    Map the config precision to TrainingArguments flags.
    'auto' -> bf16 on GPUs that support it (RTX 5070), else fp16 (Kaggle T4).
    The Kaggle T4 is a Turing GPU and does not support bf16.
    """
    if setting == "auto":
        setting = "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "fp16"
    return {"bf16": setting == "bf16", "fp16": setting == "fp16"}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    return {"accuracy": float((np.argmax(logits, axis=-1) == labels).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=None, help="override config")
    args = ap.parse_args()

    cfg = get_config(args.config)
    set_seed(args.seed)
    out_dir = CKPT_OUT_DIR / cfg["name"]
    print(f"Fine-tuning {cfg['hf_name']} on {cfg['task']} -> {out_dir}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["hf_name"], num_labels=cfg["num_labels"]
    )
    prepare_tokenizer(tokenizer, model)

    ds = load_task(cfg["task"], tokenizer, cfg["max_length"])

    targs = TrainingArguments(
        output_dir=str(out_dir / "trainer_tmp"),
        num_train_epochs=args.epochs or cfg["ft_epochs"],
        per_device_train_batch_size=cfg["ft_batch_size"],
        per_device_eval_batch_size=cfg["ft_batch_size"],
        gradient_accumulation_steps=cfg["ft_grad_accum"],
        gradient_checkpointing=cfg["ft_grad_ckpt"],
        optim=cfg["ft_optim"],
        learning_rate=cfg["ft_lr"],
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,          # keep disk usage low (Kaggle: 20 GB)
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        seed=args.seed,
        report_to="none",
        **pick_precision(cfg["ft_precision"]),
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds["train"],
        eval_dataset=ds[cfg["eval_split"]],
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # Save final weights in FP32 so later experiments start from full precision
    model = trainer.model.float()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Final eval: {trainer.evaluate()}")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
