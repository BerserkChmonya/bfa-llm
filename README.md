# BFA on LLMs — experiment repo

Master's thesis: *Analyzing and Improving Bit-Flip Attack Methods on Large Language Models* (STU FIIT).

## Layout

```
src/
  paths.py            local vs Kaggle paths (never hardcode /mnt/d/...)
  configs.py          model + task configs (add new models here)
  data.py             SST-2 / TREC loading + tokenization
  finetune.py         unified fine-tuning (gpt2-sst2, bert-sst2, qwen-trec)
  eval_clean.py       clean-accuracy check of a checkpoint
  evaluation/metrics.py
  attacks/            attack code
notebooks/
  kaggle_setup.ipynb  Kaggle environment + validation runs
```

## Local setup (RTX 5070)

```bash
python3 -m venv venv5070 && source venv5070/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Fine-tuned models go in `checkpoints/<config name>/` (e.g. `checkpoints/qwen-trec/`).

## Commands

```bash
python -m src.finetune   --config qwen-trec
python -m src.eval_clean --config qwen-trec
```

## Kaggle

Upload `checkpoints/` as private dataset `bfa-finetuned-models`, then run
`notebooks/kaggle_setup.ipynb` (GPU T4, Internet on, secrets `GITHUB_TOKEN`, `HF_TOKEN`).
