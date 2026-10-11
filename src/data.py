"""
Dataset loading and tokenization for all tasks.

Shared by fine-tuning and attack scripts so both always see exactly the
same preprocessing.
"""
import urllib.request

from datasets import Dataset, DatasetDict, load_dataset

from src.paths import DATA_DIR

TREC_URLS = {
    "train": "https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label",
    "test": "https://cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label",
}
TREC_COARSE = {"ABBR": 0, "ENTY": 1, "DESC": 2, "HUM": 3, "LOC": 4, "NUM": 5}


# ── Raw loaders ──────────────────────────────────────────────────────────────
def _load_sst2() -> DatasetDict:
    ds = load_dataset("nyu-mll/glue", "sst2")
    ds = ds.rename_column("sentence", "text")
    return ds.rename_column("label", "labels")


def _parse_trec_file(path) -> Dataset:
    texts, labels = [], []
    with open(path, encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            coarse = line.split(":")[0]
            if coarse in TREC_COARSE:
                texts.append(" ".join(line.split()[1:]))
                labels.append(TREC_COARSE[coarse])
    return Dataset.from_dict({"text": texts, "labels": labels})


def _load_trec() -> DatasetDict:
    """Original cogcomp files (same as Stage 1); HF mirror as fallback."""
    trec_dir = DATA_DIR / "trec"
    trec_dir.mkdir(parents=True, exist_ok=True)
    try:
        for split, url in TREC_URLS.items():
            dst = trec_dir / f"{split}.label"
            if not dst.exists():
                print(f"Downloading TREC {split} ...")
                urllib.request.urlretrieve(url, dst)
        return DatasetDict({
            s: _parse_trec_file(trec_dir / f"{s}.label") for s in TREC_URLS
        })
    except Exception as e:  # cogcomp server is sometimes down
        print(f"cogcomp download failed ({e}); falling back to HF 'CogComp/trec'")
        ds = load_dataset("CogComp/trec")
        # coarse_label order on HF matches TREC_COARSE (ABBR=0 ... NUM=5)
        ds = ds.rename_column("coarse_label", "labels")
        return ds.select_columns(["text", "labels"])


RAW_LOADERS = {"sst2": _load_sst2, "trec": _load_trec}


# ── Public API ───────────────────────────────────────────────────────────────
def load_task(task: str, tokenizer, max_length: int = 128) -> DatasetDict:
    """
    Load a task and return a tokenized DatasetDict in torch format
    with columns: input_ids, attention_mask, labels.
    """
    ds = RAW_LOADERS[task]()

    def tok(batch):
        return tokenizer(batch["text"], truncation=True,
                         padding="max_length", max_length=max_length)

    ds = ds.map(tok, batched=True)
    ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    for split in ds:
        print(f"  {task}/{split}: {len(ds[split])} samples")
    return ds


def prepare_tokenizer(tokenizer, model=None):
    """GPT-2 / Qwen have no pad token by default -> reuse EOS (as in Stage 1)."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    return tokenizer
