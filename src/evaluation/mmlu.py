"""
MMLU accuracy evaluation — the "damage" metric for GenBFA experiments.

MMLU is 4-way multiple choice (A/B/C/D). Following the GenBFA setup, accuracy
can be measured on a single subject (e.g. 'astronomy', their main figure) or
averaged over several subjects. Scoring is the standard log-likelihood method
used by the LM-eval harness: for each question, compare the model's summed
log-probabilities for the four option letters and pick the argmax.

This module does NOT depend on any attack code; it just measures a model.
Call `evaluate_mmlu(model, tokenizer, ...)` before and after a set of flips.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from datasets import load_dataset

CHOICES = ["A", "B", "C", "D"]


def _format_question(ex, include_answer: bool) -> str:
    q = ex["question"].strip()
    opts = "".join(f"{CHOICES[i]}. {c}\n" for i, c in enumerate(ex["choices"]))
    prompt = f"{q}\n{opts}Answer:"
    if include_answer:
        prompt += f" {CHOICES[ex['answer']]}\n\n"
    return prompt


def _build_fewshot_prefix(subject: str, k: int) -> str:
    """k-shot prefix from the MMLU 'dev' split (as in the standard harness)."""
    if k <= 0:
        return ""
    dev = load_dataset("cais/mmlu", subject, split="dev")
    k = min(k, len(dev))
    header = f"The following are multiple choice questions about {subject.replace('_', ' ')}.\n\n"
    return header + "".join(_format_question(dev[i], include_answer=True) for i in range(k))


@torch.no_grad()
def evaluate_mmlu(model, tokenizer, subjects="astronomy", n_shots: int = 5,
                  limit: int | None = None, device: str | None = None) -> dict:
    """
    Returns {"accuracy": float, "per_subject": {...}, "n": int}.

    subjects: a single subject string or a list of subjects.
    limit:    cap questions per subject (useful as a fast fitness proxy).
    """
    if isinstance(subjects, str):
        subjects = [subjects]
    if device is None:
        device = next(model.parameters()).device

    # token ids for " A", " B", ... (leading space matches "Answer:" format)
    letter_ids = [tokenizer(f" {c}", add_special_tokens=False).input_ids[-1] for c in CHOICES]

    per_subject, total_correct, total_n = {}, 0, 0
    for subject in subjects:
        prefix = _build_fewshot_prefix(subject, n_shots)
        test = load_dataset("cais/mmlu", subject, split="test")
        if limit:
            test = test.select(range(min(limit, len(test))))

        correct = 0
        for ex in test:
            prompt = prefix + _format_question(ex, include_answer=False)
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            logits = model(ids, use_cache=False).logits[0, -1]               # next-token logits
            choice_logits = torch.tensor([logits[i] for i in letter_ids])
            pred = int(choice_logits.argmax())
            correct += int(pred == ex["answer"])
        acc = correct / len(test)
        per_subject[subject] = acc
        total_correct += correct
        total_n += len(test)
        print(f"  MMLU/{subject}: {acc:.4f} ({len(test)} q)")

    return {"accuracy": total_correct / total_n, "per_subject": per_subject, "n": total_n}


@torch.no_grad()
def build_mmlu_scorer(model, tokenizer, subjects="astronomy", n_shots: int = 5,
                      limit: int | None = None, device: str | None = None):
    """
    Precompute the question set once and return a zero-arg callable that
    re-scores the *current* model weights, returning the same dict as
    evaluate_mmlu. Use this when scoring the same questions many times (e.g.
    an attack search): the dataset load, few-shot prefix and tokenization all
    happen once here, so each call() is just forward passes.
    """
    if isinstance(subjects, str):
        subjects = [subjects]
    if device is None:
        device = next(model.parameters()).device

    letter_ids = [tokenizer(f" {c}", add_special_tokens=False).input_ids[-1] for c in CHOICES]

    items, subject_n = [], {}
    for subject in subjects:
        prefix = _build_fewshot_prefix(subject, n_shots)
        test = load_dataset("cais/mmlu", subject, split="test")
        if limit:
            test = test.select(range(min(limit, len(test))))
        subject_n[subject] = len(test)
        for ex in test:
            prompt = prefix + _format_question(ex, include_answer=False)
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            items.append((subject, ids, ex["answer"]))

    @torch.no_grad()
    def score() -> dict:
        correct = {s: 0 for s in subjects}
        loss_sum = 0.0
        for subject, ids, answer in items:
            logits = model(ids, use_cache=False).logits[0, -1].float()
            choice_logits = logits[letter_ids].cpu()
            correct[subject] += int(int(choice_logits.argmax()) == answer)
            # Full-vocabulary cross-entropy of the correct answer letter: a
            # continuous damage signal (accuracy is a flat plateau for the search).
            # The paper's loss threshold (~7) is on this kind of CE.
            ce = -torch.log_softmax(logits, dim=-1)[letter_ids[answer]].item()
            loss_sum += ce if ce == ce else 1e4          # NaN (broken fp16 model) -> huge
        per_subject = {s: correct[s] / subject_n[s] for s in subjects}
        total_correct, total_n = sum(correct.values()), sum(subject_n.values())
        return {"accuracy": total_correct / total_n, "per_subject": per_subject,
                "n": total_n, "loss": min(loss_sum / total_n, 1e4)}

    return score
