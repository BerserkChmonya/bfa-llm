"""
Perplexity on WikiText-2 — the "stealth" metric.

A standard (non-stealthy) bit-flip attack wrecks general language modelling,
so perplexity explodes. A stealthy attack (SilentStriker-style) should damage
the target task while keeping perplexity close to the clean model, so the
output still looks fluent. Tracking perplexity lets you quantify stealth and,
later, use it as a second objective in the multi-objective search.

Standard sliding-window negative-log-likelihood over concatenated WikiText-2.
"""
from __future__ import annotations

import torch
from datasets import load_dataset


@torch.no_grad()
def evaluate_perplexity(model, tokenizer, max_length: int = 2048,
                        stride: int = 1024, limit_tokens: int | None = 50_000,
                        device: str | None = None) -> float:
    """
    Sliding-window perplexity on WikiText-2 test.

    limit_tokens caps how much text is scored (speed vs. precision). ~50k
    tokens gives a stable number in well under a minute on a T4.
    """
    if device is None:
        device = next(model.parameters()).device

    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(d for d in data["text"] if d.strip())
    ids = tokenizer(text, return_tensors="pt").input_ids
    if limit_tokens:
        ids = ids[:, :limit_tokens]
    seq_len = ids.size(1)

    nll_sum, n_tokens, prev_end = 0.0, 0, 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end                      # tokens newly scored
        chunk = ids[:, begin:end].to(device)
        target = chunk.clone()
        target[:, :-trg_len] = -100                   # only score the new part

        out = model(chunk, labels=target)
        # out.loss is mean NLL over scored tokens in this window
        valid = trg_len - 1 if trg_len > 1 else 1
        nll_sum += out.loss.float().item() * valid
        n_tokens += valid
        prev_end = end
        if end == seq_len:
            break

    ppl = torch.exp(torch.tensor(nll_sum / n_tokens)).item()
    print(f"  WikiText-2 perplexity: {ppl:.3f} (scored {n_tokens} tokens)")
    return ppl
