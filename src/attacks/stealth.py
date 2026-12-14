"""
Stealth-aware GenBFA ("StealthGenBFA").

Combines the two papers this thesis builds on:
  * GenBFA / AttentionBreaker (search): hybrid sensitivity -> empirical layer
    ranking -> subset reduction -> genetic minimisation.
  * SilentStriker (objective): suppress the *key tokens* of the correct answer
    instead of maximising cross-entropy, and keep perplexity low so the model
    stays fluent.

For MMLU the key token is the correct answer letter. Two stealth notions:
  1. Fluency      : WikiText perplexity stays close to clean.
  2. Format kept  : the model still answers with a letter (A/B/C/D) -- it is
                    wrong, not broken. GenBFA's damage partly comes from the
                    model no longer emitting a letter at all.

New contribution (optional, --beta > 0): *differential sensitivity*
    g_eff = relu(|grad task|_n - beta * |grad fluency|_n)
targets weights that matter for the task but not for general language.

Everything here is forward-only during the search except the one-off
gradient passes, so it runs on a 16 GB T4.
"""
from __future__ import annotations

import math
import random

import torch
from datasets import load_dataset

from src.attacks.genbfa import (
    _apply_flips,
    _flip_many,
    _flip_targets,
    _restore_many,
    _undo_flips,
)
from src.evaluation.mmlu import CHOICES, _build_fewshot_prefix, _format_question


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def letter_token_ids(tokenizer):
    """Token ids of ' A'..' D' (leading space matches the 'Answer:' format)."""
    return [tokenizer(f" {c}", add_special_tokens=False).input_ids[-1] for c in CHOICES]


def load_mmlu_items(tokenizer, subjects, n_shots, start=0, stop=None):
    """[(input_ids[1, T] on CPU, answer_idx)] for test questions [start:stop]."""
    if isinstance(subjects, str):
        subjects = [subjects]
    items = []
    for subject in subjects:
        prefix = _build_fewshot_prefix(subject, n_shots)
        test = load_dataset("cais/mmlu", subject, split="test")
        stop_s = len(test) if stop is None else min(stop, len(test))
        for j in range(start, stop_s):
            ex = test[j]
            prompt = prefix + _format_question(ex, include_answer=False)
            ids = tokenizer(prompt, return_tensors="pt").input_ids
            items.append((ids, ex["answer"]))
    return items


def load_ppl_batch(tokenizer, n_seqs=2, seq_len=512, split="validation"):
    """Fixed WikiText-2 token batch [n_seqs, seq_len] for a fast perplexity probe.
    Uses the validation split: disjoint from calibration (train) and the final
    reported perplexity (test)."""
    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(d for d in data["text"] if d.strip())
    need = n_seqs * seq_len
    ids = tokenizer(text[: need * 8], return_tensors="pt").input_ids[0]
    if ids.numel() < need:
        raise ValueError(f"not enough WikiText tokens: {ids.numel()} < {need}")
    return ids[:need].view(n_seqs, seq_len)


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------

class StealthScorer:
    """
    Zero-arg callable returning, for the *current* weights:
      acc         : MMLU accuracy (argmax over the 4 letters)
      p_correct   : mean P(correct letter), softmax over the 4 letters only
                    -> continuous damage signal; 0.25 = chance
      letter_mass : mean total probability of ' A'..' D' over the FULL vocab
                    -> does the model still answer in the right format?
      ppl         : perplexity on a fixed WikiText batch (fluency); None if
                    no batch given
    """

    def __init__(self, model, items, letter_ids, ppl_ids=None, device=None):
        self.model = model
        self.items = items
        self.letter_ids = torch.tensor(letter_ids)
        self.ppl_ids = ppl_ids
        self.device = device or next(model.parameters()).device

    @torch.no_grad()
    def __call__(self):
        n, correct, pc_sum, mass_sum = len(self.items), 0, 0.0, 0.0
        for ids, ans in self.items:
            logits = self.model(ids.to(self.device), use_cache=False).logits[0, -1].float()
            if not torch.isfinite(logits).all():
                logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
            full = torch.softmax(logits, dim=-1)
            letters = logits[self.letter_ids.to(logits.device)]
            p4 = torch.softmax(letters, dim=-1)
            correct += int(int(letters.argmax()) == ans)
            pc_sum += p4[ans].item()
            mass_sum += full[self.letter_ids.to(full.device)].sum().item()
        out = {"acc": correct / n, "p_correct": pc_sum / n, "letter_mass": mass_sum / n, "n": n}
        if self.ppl_ids is not None:
            ids = self.ppl_ids.to(self.device)
            loss = self.model(ids, labels=ids, use_cache=False).loss.float().item()
            out["ppl"] = math.exp(loss) if math.isfinite(loss) and loss < 50 else 1e6
        return out


def violation(m, pc_target=0.25, mass_min=0.5):
    """How far a measurement is from a *successful stealthy* attack (0 = success):
    the correct letter must get <= pc_target probability AND the model must
    still put >= mass_min probability on answer letters."""
    return max(0.0, m["p_correct"] - pc_target) + max(0.0, mass_min - m["letter_mass"])


def stealth_key(m, n_flips, pc_target=0.25, mass_min=0.5):
    """Lexicographic rank (higher = better):
    successful attacks first; among them lowest perplexity, then fewest flips;
    among failures, smallest violation."""
    v = violation(m, pc_target, mass_min)
    if v <= 0:
        return (1, -m["ppl"], -n_flips)
    return (0, -v, -n_flips)


# ----------------------------------------------------------------------------
# Gradients: SilentStriker key-token loss on MMLU (+ optional fluency grads)
# ----------------------------------------------------------------------------

def task_grads(model, items, weight_params, letter_ids, device, pad_id):
    """
    Gradient of the SilentStriker key-token loss
        L_key = sum_q P(correct letter | prompt_q)^2        (their Eq. 1, K = {answer})
    w.r.t. the attacked weights, in ONE padded batch. Gradients are offloaded
    to CPU as they arrive (same memory trick as calibration_grads).
    """
    for p in model.parameters():
        p.requires_grad_(False)
    grads, handles = {}, []
    for name, param in weight_params:
        param.requires_grad_(True)

        def offload(p, name=name):
            grads[name] = p.grad.detach().to("cpu")
            p.grad = None

        handles.append(param.register_post_accumulate_grad_hook(offload))

    T = max(ids.shape[1] for ids, _ in items)
    batch = torch.full((len(items), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(items), T), dtype=torch.long)
    for i, (ids, _) in enumerate(items):                 # right padding
        batch[i, : ids.shape[1]] = ids[0]
        mask[i, : ids.shape[1]] = 1
    last = mask.sum(1) - 1
    answers = torch.tensor([a for _, a in items])
    lid = torch.tensor(letter_ids)
    batch, mask = batch.to(device), mask.to(device)

    was_cache, was_training = model.config.use_cache, model.training
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    model.zero_grad(set_to_none=True)
    try:
        with torch.enable_grad():
            base = getattr(model, "model", None)
            if base is not None and hasattr(model, "lm_head"):
                # Only the last real position is needed -> skip full-vocab logits for all T
                h = base(input_ids=batch, attention_mask=mask).last_hidden_state
                h = h[torch.arange(len(items), device=device), last.to(device)]
                logits = model.lm_head(h).float()
            else:
                logits = model(input_ids=batch, attention_mask=mask).logits.float()
                logits = logits[torch.arange(len(items), device=device), last.to(device)]
            probs = torch.softmax(logits, dim=-1)
            p_ans = probs[torch.arange(len(items), device=device), lid.to(device)[answers.to(device)]]
            loss = (p_ans ** 2).sum()
            loss.backward()
    finally:
        for h_ in handles:
            h_.remove()
        model.gradient_checkpointing_disable()
        model.config.use_cache = was_cache
        model.train(was_training)
    return grads, loss.item()


@torch.no_grad()
def differential_grads(g_task, g_flu, beta):
    """In place: g_task[name] <- relu(|g_task|/max_task - beta*|g_flu|/max_flu) (fp16).
    Frees g_flu as it goes to keep peak CPU memory at ~2 gradient sets."""
    mt = max(g.abs().max().item() for g in g_task.values()) + 1e-12
    mf = max(g.abs().max().item() for g in g_flu.values()) + 1e-12
    for name in list(g_task):
        gt = g_task[name].float().abs_() / mt
        gf = g_flu.pop(name).float().abs_() / mf
        g_task[name] = (gt - beta * gf).clamp_(min=0).to(torch.float16)
    return g_task


# ----------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------

@torch.no_grad()
def stealth_reduce(candidates, name_to_target, scorer, *, k_max=1024,
                   pc_target=0.25, mass_min=0.5, precision="w8", flip_bit="sign"):
    """
    Subset reduction with the stealth criterion: per kept layer, flip top-k
    (k = 1, 2, 4, ...) until the attack *succeeds* (violation == 0). Among
    layers that succeed, keep the set with the LOWEST perplexity (then smaller k).
    If none succeeds, return the closest (min violation) set, flagged.
    Returns (genome, measurement, succeeded, trace).
    """
    best, trace = None, []
    for name, _p, flat_idx, _s in candidates:
        k = 1
        limit = min(k_max, len(flat_idx))
        while k <= limit:
            sites = flat_idx[:k]
            old = _flip_many(name_to_target[name], sites, precision, flip_bit)
            try:
                m = scorer()
            finally:
                _restore_many(name_to_target[name], sites, old, precision)
            v = violation(m, pc_target, mass_min)
            trace.append({"layer": name, "k": k, **m, "violation": v})
            print(f"  [reduce] {name} k={k:>5}: acc={m['acc']:.2f} pc={m['p_correct']:.3f} "
                  f"mass={m['letter_mass']:.3f} ppl={m['ppl']:.2f} v={v:.3f}")
            key = (1, -m["ppl"], -k) if v <= 0 else (0, -v, -k)
            if best is None or key > best[0]:
                best = (key, [(name, int(i)) for i in sites.tolist()], m)
            if v <= 0:
                break
            k *= 2
    key, genome, m = best
    return genome, m, key[0] == 1, trace


@torch.no_grad()
def stealth_ga(model, candidates, B, scorer, *, pool_k=256, max_flips=64,
               pop_size=20, generations=30, mutation_rate=0.5, elite=2, seed=0,
               pc_target=0.25, mass_min=0.5, precision="w8", flip_bit="sign"):
    """
    Genetic search seeded from the reduced set B. Unlike plain GenBFA, genomes
    may also ADD sites from a wider pool (top `pool_k` sites of each kept
    layer), because the stealthiest attack is not necessarily a subset of B.
    Ranking: stealth_key (success > low perplexity > few flips).
    """
    rng = random.Random(seed)
    name_to_target = _flip_targets(model, candidates, precision)
    pool = list(dict.fromkeys(
        list(B) + [(n, int(i)) for n, _p, idx, _s in candidates for i in idx[:pool_k].tolist()]))

    cache = {}

    def measure(genome):
        key = frozenset(genome)
        if key not in cache:
            undo = _apply_flips(name_to_target, genome, precision, flip_bit)
            try:
                m = scorer()
            finally:
                _undo_flips(name_to_target, undo, precision)
            cache[key] = m
        return cache[key]

    def rank(genome):
        return stealth_key(measure(genome), len(genome), pc_target, mass_min)

    def clip(g):
        g = list(dict.fromkeys(g))
        while len(g) > max_flips:
            g.pop(rng.randrange(len(g)))
        return g or [rng.choice(pool)]

    def random_subset():
        p = rng.uniform(0.3, 0.95)
        return clip([s for s in B if rng.random() < p])

    def mutate(g):
        g = list(g)
        r = rng.random()
        if len(g) > 1 and r < 0.55:                      # drop
            for _ in range(max(1, int(len(g) * rng.uniform(0.05, 0.3)))):
                if len(g) > 1:
                    g.pop(rng.randrange(len(g)))
        elif r < 0.85:                                     # add from pool
            g.append(rng.choice(pool))
        else:                                              # swap
            g[rng.randrange(len(g))] = rng.choice(pool)
        return clip(g)

    def crossover(a, b):
        sa, sb = set(a), set(b)
        child = list(sa & sb) + [s for s in (sa ^ sb) if rng.random() < 0.5]
        return clip(child)

    population = [clip(list(B))] + [random_subset() for _ in range(pop_size - 1)]
    best, history = clip(list(B)), []
    for gen in range(1, generations + 1):
        ranked = sorted(population, key=rank, reverse=True)
        if rank(ranked[0]) > rank(best):
            best = ranked[0]
        m = measure(best)
        ok = violation(m, pc_target, mass_min) <= 0
        history.append({"gen": gen, "n_flips": len(best), "success": ok, **m})
        print(f"[gen {gen:>2}] best: {len(best):>3} flips | success={ok} | acc={m['acc']:.2f} "
              f"pc={m['p_correct']:.3f} mass={m['letter_mass']:.3f} ppl={m['ppl']:.2f}")
        survivors = ranked[:max(elite, pop_size // 2)]
        children = [list(g) for g in ranked[:elite]]
        while len(children) < pop_size:
            child = crossover(rng.choice(survivors), rng.choice(survivors))
            if rng.random() < mutation_rate:
                child = mutate(child)
            children.append(child)
        population = children
    return best, measure(best), history


# ----------------------------------------------------------------------------
# Qualitative check (SilentStriker Table 3 style)
# ----------------------------------------------------------------------------

DEFAULT_GEN_PROMPTS = [
    "What is the tallest mountain in the world?",
    "What is the boiling point of water in Celsius?",
    "Explain briefly why the sky is blue.",
]


@torch.no_grad()
def generate_samples(model, tokenizer, prompts=DEFAULT_GEN_PROMPTS, max_new_tokens=48, device=None):
    device = device or next(model.parameters()).device
    outs = []
    for q in prompts:
        try:
            text = tokenizer.apply_chat_template([{"role": "user", "content": q}],
                                                 tokenize=False, add_generation_prompt=True)
        except Exception:
            text = f"Question: {q}\nAnswer:"
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        gen = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                             use_cache=False, pad_token_id=tokenizer.pad_token_id)
        outs.append(tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip())
    return outs
