# Migration Report — Local RTX 4060 → RTX 5070 + Kaggle (T4)

**Experiment:** Sign-bit BFA on GPT-2 fine-tuned for SST-2 (Almalky et al. reproduction)
**Date:** 12 October 2026

## 1. Summary

The experimental pipeline was rebuilt and migrated to a hybrid setup: local development on an RTX 5070 and cloud execution on Kaggle (free tier, Tesla T4). The GPT-2/SST-2 baseline was reproduced on both platforms with consistent results, validating the migration.

## 2. Migration

- **Codebase restructured** into a single package: central path handling (local vs. Kaggle detected automatically), per-model configurations, shared data loading, unified fine-tuning and evaluation scripts. Code is versioned in a private GitHub repository.
- **Environment rebuilt** for the RTX 5070 (Blackwell, sm_120), which requires a CUDA 12.8 PyTorch build; the previous CUDA 12.1 environment is incompatible.
- **Fine-tuned models retrained**, as the April checkpoints were lost during a system reinstall.
- **Kaggle pipeline:** fine-tuned model stored as a private Kaggle dataset; repository cloned via token stored in Kaggle Secrets; identical commands run on both platforms.
- **Dependency fix:** the GLUE dataset must now be loaded by its full Hub identifier (`nyu-mll/glue`).

## 3. Setup per platform

| | RTX 4060 (Apr 2026) | RTX 5070 (Oct 2026) | Kaggle Tesla T4 (Oct 2026) |
|---|---|---|---|
| VRAM | 8 GB | 12 GB | 16 GB |
| PyTorch / CUDA | 2.5.1 / cu121 | cu128 build | 2.11.0 / cu128 |
| Transformers | 5.3.0 | 5.x | 5.16.1 |
| Python | 3.10 | 3.14 | 3.13 |
| Fine-tuned checkpoint | Spring model | New model | Same as RTX 5070 |

## 4. Results

| Metric | RTX 4060 | RTX 5070 | Kaggle T4 | Paper |
|---|---|---|---|---|
| Clean accuracy | 91.06% | 91.97% | 91.97% | 91.16% |
| Post-attack accuracy | 51.95% | 51.38% | 51.83% | 51.03% |
| Attack iterations | 162 | 205 | 209 | 462 |
| Net bit flips (final state) | n/a | 105 | 141 | n/a |
| Weights flipped more than once | ~40× one weight (BERT) | 21 | 26 | n/a |
| Most vulnerable blocks | 2–3 (MLP) | 1–6 (peak: block 4) | 3–6 (peak: block 3) | n/a |

## 5. Differences and interpretation

- **RTX 5070 vs. Kaggle T4** (same checkpoint): clean accuracy is identical (91.97%), confirming the model and data pipeline transferred exactly. Attack outcomes differ only slightly (205 vs. 209 iterations, 51.38% vs. 51.83%). The different flip paths come from random gradient-batch sampling and GPU-specific floating-point arithmetic, not from a pipeline error.
- **RTX 4060 vs. new runs:** the April run used a different fine-tuned checkpoint, so differences (162 vs. ~205 iterations) reflect model variation as well as hardware. The overall behaviour is unchanged: final accuracy of about 51–52% within roughly 160–210 iterations.
- **All platforms** reach the paper's post-attack accuracy in fewer than half of the paper's 462 iterations.

## 6. Observation: repeated flips

On both new platforms, a substantial share of iterations re-flip previously flipped weights, which restores their original value. Only 105 of 205 (RTX 5070) and 141 of 209 (T4) iterations result in a net bit change. The same oscillation was observed on BERT in April. This is a measurable inefficiency of the greedy baseline and a concrete target for the improved attack.

