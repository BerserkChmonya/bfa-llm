# Progress Report — GenBFA Preparation

**Date:** 12 October 2026
**Thesis:** Analyzing and Improving Bit-Flip Attack Methods on Large Language Models

---

## 1. Summary

Infrastructure for the GenBFA line of work was built: quantized LLM loading and
an evaluation harness measuring MMLU accuracy (attack damage) and perplexity
(stealth). A verified clean baseline was obtained on Phi-3-mini. The project is
now positioned to implement the GenBFA attack and the planned improvement.

## 2. GenBFA infrastructure (built this session)

- **Quantized model loading** for W8 (INT8) and W4 (NF4), matching the
  precision formats used in the GenBFA paper.
- **Evaluation harness:**
  - MMLU accuracy — the *damage* metric (per-subject, k-shot, standard
    log-likelihood scoring).
  - WikiText-2 perplexity — the *stealth* metric for the planned improvement.
- Both metrics are independent of any attack code and are callable directly as
  a fitness function.

**Clean baseline — Phi-3-mini-128k-instruct, W8, RTX 5070:**

| Metric | Value |
|---|---|
| MMLU (Astronomy, 152 q) | 76.32% |
| WikiText-2 perplexity | 5.803 |

Perplexity ~5.8 indicates a healthy language model; a stealthy attack must keep
perplexity near this value while MMLU accuracy collapses toward chance (25%).

## 3. Method direction

GenBFA (AttentionBreaker) operates in three stages:
1. **Hybrid sensitivity score** S = α·|∇W| + (1−α)·|W|, balancing gradient and
   magnitude; more effective than either alone, especially at low precision.
2. **Layer ranking and weight-subset reduction** to shrink the search space.
3. **Evolutionary search** over the subset, minimising the number of bit-flips
   required to break the model (reported: as few as 3 flips for LLaMA3-8B W8).

**Planned improvement — multi-objective GenBFA:** extend the evolutionary
search to optimise *damage and stealth jointly* (task-accuracy drop + few flips
+ preserved perplexity), producing a Pareto front of attacks. This integrates
the stealth idea from SilentStriker into the GenBFA framework and is
computationally feasible on the available hardware.

## 4. Next steps

1. Implement the GenBFA attack (sensitivity scoring + evolutionary search) and
   reproduce it on Phi-3-mini W8; compare flip counts and accuracy drop against
   the paper.
2. Extend to LLaMA-3-8B W8 on Kaggle (the paper's main model).
3. Implement the multi-objective improvement and evaluate damage vs. stealth
   against the GenBFA baseline.
4. Run multiple seeds for mean ± std; collect results for the paper/thesis.

---

## Status

| Item | Status |
|---|---|
| Quantized loading (W8 / W4) | Done |
| MMLU damage metric | Done |
| Perplexity stealth metric | Done |
| Phi-3-mini W8 clean baseline | Done — 76.32% MMLU, 5.803 PPL |
| GenBFA attack implementation | Next |
| Multi-objective improvement | Planned |