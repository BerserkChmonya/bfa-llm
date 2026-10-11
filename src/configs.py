"""
Experiment configurations: one entry per (model, task) pair.

Add new models (LLaMA, Gemma, DeepSeek...) by adding an entry here.
"""

# Task-level settings.
#   random_guess : chance accuracy (for reporting)
#   stop_acc     : attack stops once accuracy <= this value
#   eval_split   : split used for clean / post-attack accuracy
TASKS = {
    "sst2": dict(num_labels=2, random_guess=0.50, stop_acc=0.52, eval_split="validation"),
    # NOTE: Stage 1 used a hardcoded stop at 0.52 for ALL tasks. For TREC
    # (6 classes, chance = 16.7%) that stopped the Qwen attack at 49.6%
    # after 4 flips, which explains the gap to the paper's 28%.
    "trec": dict(num_labels=6, random_guess=1 / 6, stop_acc=0.20, eval_split="test"),
}

# Model + task configurations.
#   hf_name    : base model on the HF Hub (used for fine-tuning)
#   head_keys  : substrings identifying the classification head -> excluded
#                from the attack (GPT-2/Qwen: "score", BERT: "classifier")
#   ft_*       : fine-tuning hyperparameters (same as Stage 1)
CONFIGS = {
    "gpt2-sst2": dict(
        hf_name="gpt2", task="sst2", max_length=128,
        head_keys=("score",),
        ft_batch_size=16, ft_grad_accum=1, ft_epochs=3, ft_lr=2e-5,
        ft_grad_ckpt=False, ft_optim="adamw_torch", ft_precision="fp16",
    ),
    "bert-sst2": dict(
        hf_name="bert-base-uncased", task="sst2", max_length=128,
        # Stage 1 only excluded "score", so BERT's head (classifier.weight)
        # WAS attackable there. Excluding it here matches the paper setting.
        head_keys=("classifier",),
        ft_batch_size=32, ft_grad_accum=1, ft_epochs=3, ft_lr=2e-5,
        ft_grad_ckpt=False, ft_optim="adamw_torch", ft_precision="fp16",
    ),
    "qwen-trec": dict(
        hf_name="Qwen/Qwen2-1.5B", task="trec", max_length=128,
        head_keys=("score",),
        ft_batch_size=2, ft_grad_accum=4, ft_epochs=3, ft_lr=2e-5,
        ft_grad_ckpt=True, ft_optim="adamw_8bit",
        ft_precision="auto",   # bf16 if supported (5070), else fp16 (Kaggle T4)
    ),
}


def get_config(name: str) -> dict:
    """Return the merged model + task config for an experiment name."""
    if name not in CONFIGS:
        raise KeyError(f"Unknown config '{name}'. Available: {list(CONFIGS)}")
    cfg = dict(CONFIGS[name])
    cfg.update(TASKS[cfg["task"]])
    cfg["name"] = name
    return cfg
