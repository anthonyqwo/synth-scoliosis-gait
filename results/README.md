# Experiment Results Snapshot (commit `dc96453`)

- **Snapshot date:** 2026-12-18 (UTC+8)
- **Model / Split:** ScoNet (ResNet9, FP16), official Scoliosis1K 1:1:8 test split (`n = 749` sequences), 20,000 training iterations
- **Privacy notice:** This directory contains **aggregate evaluation metrics only**. Raw datasets, silhouettes, synthetic samples, checkpoints, logs, host-specific paths, and sample-level predictions are excluded.

## Summary by Experiment (Mean +/- SD)

| Experiment | Condition | Seeds | Accuracy | Macro Precision | Macro Recall | Macro F1 | Neutral Recall | Sensitivity | Specificity |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1** | Real 1:1:8 baseline | 0, 1, 2 | 78.33% +/- 2.52% | 82.55% +/- 0.90% | 71.28% +/- 2.37% | 69.88% +/- 2.89% | 32.54% +/- 4.83% | 81.78% +/- 3.79% | 99.09% +/- 0.30% |
| **E2** | Real oversampling (repeat, ratio=2) | 0, 1, 2 | 85.58% +/- 3.07% | 85.93% +/- 1.46% | 81.69% +/- 3.45% | 81.49% +/- 3.55% | 59.52% +/- 7.14% | 87.19% +/- 3.46% | 99.90% +/- 0.17% |
| **E3** | Class-weighted loss *(in progress)* | 2 | 87.18% | 86.27% | 82.41% | 82.45% | 58.73% | 90.45% | 99.39% |
| **E4** | Real + synthetic mix (ratio=2) | 0, 1 | 29.91% +/- 0.38% | 42.66% +/- 0.04% | 34.92% +/- 0.23% | 17.61% +/- 0.45% | 0.00% +/- 0.00% | 4.77% +/- 0.68% | 100.00% +/- 0.00% |

## Per-Run Breakdown

| Experiment | Seed | Step | Test N | Accuracy | Macro Precision | Macro Recall | Macro F1 | Recall (Neg / Neu / Pos) | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| E1 | 0 | 20,000 | 749 | 76.37% | 83.40% | 68.90% | 66.94% | 100.00% / 26.98% / 79.71% | 79.71% | 98.79% |
| E1 | 1 | 20,000 | 749 | 77.44% | 81.61% | 71.30% | 69.99% | 99.51% / 34.92% / 79.47% | 79.47% | 99.39% |
| E1 | 2 | 20,000 | 749 | 81.17% | 82.63% | 73.63% | 72.72% | 99.02% / 35.71% / 86.16% | 86.16% | 99.09% |
| E2 | 0 | 20,000 | 749 | 82.51% | 84.44% | 78.23% | 77.89% | 98.53% / 52.38% / 83.77% | 83.77% | 100.00% |
| E2 | 1 | 20,000 | 749 | 85.58% | 85.99% | 81.72% | 81.57% | 98.53% / 59.52% / 87.11% | 87.11% | 99.70% |
| E2 | 2 | 20,000 | 749 | 88.65% | 87.36% | 85.13% | 85.00% | 98.04% / 66.67% / 90.69% | 90.69% | 100.00% |
| E3 | 2 | 20,000 | 749 | 87.18% | 86.27% | 82.41% | 82.45% | 98.04% / 58.73% / 90.45% | 90.45% | 99.39% |
| E4 | 0 | 20,000 | 749 | 29.64% | 42.64% | 34.77% | 17.29% | 100.00% / 0.00% / 4.30% | 4.30% | 100.00% |
| E4 | 1 | 20,000 | 749 | 30.17% | 42.69% | 35.08% | 17.93% | 100.00% / 0.00% / 5.25% | 5.25% | 100.00% |

## Key Observations

1. **E1 (Real 1:1:8 baseline, 3 seeds):** Mean Accuracy **78.33% +/- 2.52%**, Macro F1 **69.88% +/- 2.89%**. The minority `neutral` class has low recall (**32.54% +/- 4.83%**), while `negative` recall is near 100%.
2. **E2 (Real oversampling, 3 seeds):** Repeating minority classes substantially improves all metrics — Accuracy **85.58% +/- 3.07%** (+7.25 pp), Macro F1 **81.49% +/- 3.55%** (+11.61 pp), and Neutral Recall **59.52% +/- 7.14%** (+26.98 pp) over E1.
3. **E3 (Class-weighted loss, seed 2 completed):** Achieves **87.18%** Accuracy, **82.45%** Macro F1, and **58.73%** Neutral Recall (seeds 0 and 1 still running at snapshot time).
4. **E4 (Synthetic mix, seeds 0-1):** Model collapses toward the `negative` class — Accuracy **~29.9%**, Macro F1 **~17.6%**, Neutral Recall **0.00%**, Positive Recall **~4.8%**, Negative Recall **100.00%**. Synthetic domain/label alignment requires investigation before scaling to E5-E8.

## Files

- `runs.csv` — per-run aggregate test metrics.
- `summary.csv` — per-experiment mean and sample standard deviation.
