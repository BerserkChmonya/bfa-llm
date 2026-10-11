"""
Central path configuration.

The same code runs locally (WSL, RTX 5070) and on Kaggle / Colab.
Every script imports paths from here -- never hardcode /mnt/d/... again.

Override any path with an environment variable if needed:
    BFA_CKPT_DIR   where fine-tuned models are read from
    BFA_OUT_DIR    where attack results are written
    BFA_DATA_DIR   where raw datasets (e.g. TREC) are cached
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repo root

ON_KAGGLE = Path("/kaggle").exists()
ON_COLAB = "COLAB_RELEASE_TAG" in os.environ

if ON_KAGGLE:
    _work = Path("/kaggle/working")
    # Fine-tuned models uploaded as a (read-only) Kaggle Dataset
    CKPT_DIR = Path(os.getenv("BFA_CKPT_DIR", "/kaggle/input/bfa-finetuned-models"))
    # New fine-tunes on Kaggle must go to a writable location
    CKPT_OUT_DIR = Path(os.getenv("BFA_CKPT_OUT_DIR", _work / "checkpoints"))
    OUT_DIR = Path(os.getenv("BFA_OUT_DIR", _work / "results"))
    DATA_DIR = Path(os.getenv("BFA_DATA_DIR", _work / "data"))
else:
    CKPT_DIR = Path(os.getenv("BFA_CKPT_DIR", ROOT / "checkpoints"))
    CKPT_OUT_DIR = CKPT_DIR
    OUT_DIR = Path(os.getenv("BFA_OUT_DIR", ROOT / "results"))
    DATA_DIR = Path(os.getenv("BFA_DATA_DIR", ROOT / "data"))

for _d in (OUT_DIR, DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def resolve_checkpoint(name: str) -> Path:
    """
    Find the folder of a fine-tuned model (one containing config.json).

    Looks in CKPT_DIR/<name>, then CKPT_OUT_DIR/<name>, then (on Kaggle)
    anywhere under /kaggle/input -- Kaggle sometimes nests dataset folders.
    """
    candidates = [CKPT_DIR / name, CKPT_OUT_DIR / name]
    for c in candidates:
        if (c / "config.json").exists():
            return c

    if ON_KAGGLE:
        for cfg in Path("/kaggle/input").rglob("config.json"):
            if cfg.parent.name == name:
                return cfg.parent

    raise FileNotFoundError(
        f"Checkpoint '{name}' not found. Looked in: "
        + ", ".join(str(c) for c in candidates)
        + ". Set BFA_CKPT_DIR or run src.finetune first."
    )
