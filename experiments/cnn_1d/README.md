# Person 2 · 1D CNN

Test whether a temporal 1D CNN can use the ordering of acoustic frames within a lung recording to predict the patient diagnosis (**COPD**, **Healthy**, or **URTI**).

## Architecture & Run Settings

- **Shared manifest & splits:** Reuses [`experiments/cnn_2d/recordings.csv`](../cnn_2d/recordings.csv) (341 training / 137 validation / 373 official test recordings; 361 unseen-patient test recordings excluding patients `156` and `218`).
- **Audio & features:** Identical to the shared protocol (`4,000 Hz` SoXR HQ resampling, hop `128`, `20` CQCC and `20` MFCC coefficients, standardized per coefficient using training-frame mean/std).
- **Windowing & pooling:** `128`-frame windows with `(end - start) / length` duration weights and repeat-padding for short recordings. Duration-weighted average pooling combines window embeddings into one prediction per recording.
- **Input shape:** `(N_windows, 20, 128)` — 20 cepstral coefficients treated as input channels, convolved along time.
- **Network (`RecordingCNN1D`):**
  1. `Conv1d(20, 32, k=5, pad=2)` → `GroupNorm(4, 32)` → `ReLU` → `MaxPool1d(2)`
  2. `Conv1d(32, 64, k=5, pad=2)` → `GroupNorm(8, 64)` → `ReLU` → `MaxPool1d(2)`
  3. `Conv1d(64, 128, k=3, pad=1)` → `GroupNorm(8, 128)` → `ReLU` → `AdaptiveAvgPool1d(1)` → `Flatten` (`128`-d)
  4. `Dropout(0.2)` → `Linear(128, 3)`
- **Training:** CPU PyTorch, seed `42`, batch size `12`, `WeightedRandomSampler` with class-weight exponent `0.5` (square-root patient weighting), `AdamW(lr=1e-3, weight_decay=1e-3)`, max `25` epochs, early stopping patience `6`.
- **Checkpoint selection:** First epoch achieving the highest validation macro-F1.

---

## Results

### 1. Temporal Baseline (CQCC vs. MFCC)

| Run | Selected Epoch | Val Macro-F1 | Official Macro-F1 | Official Recall (COPD / Healthy / URTI) | Unseen Macro-F1 | Unseen Recall (COPD / Healthy / URTI) |
|---|---:|---:|---:|---|---:|---|
| **1D CNN (CQCC)** | 11 | 0.5454 | **0.5222** | 340/349 · 7/17 · 1/7 | **0.5275** | 330/337 · 7/17 · 1/7 |
| **1D CNN (MFCC)** | 12 | 0.4494 | **0.5463** | 336/349 · 8/17 · 2/7 | **0.5459** | 324/337 · 8/17 · 2/7 |

- **MFCC outperforms CQCC** on both test views (`0.5463` vs `0.5222`), driven by higher Healthy (`8/17` vs `7/17`) and URTI (`2/7` vs `1/7`) recall.
- Both 1D CNN runs outperform the initial `v1` 2D CNN baselines (`0.2922` equal-sampling CQCC, `0.5004` square-root CQCC, `0.5186` updated MFCC) on official-test macro-F1.

### 2. Shuffled-Frame Timing Control

Frames within each 128-frame window were randomly permuted (seeded) during training, validation, and testing while keeping each 20-coefficient frame vector intact.

| Run | Mode | Selected Epoch | Val Macro-F1 | Official Macro-F1 | Official Recall (COPD / Healthy / URTI) |
|---|---|---:|---:|---:|---|
| **CQCC** | Ordered | 11 | **0.5454** | 0.5222 | 340/349 · 7/17 · 1/7 |
| **CQCC** | Shuffled | 13 | 0.5048 | 0.5521 | 344/349 · 8/17 · 1/7 |
| **MFCC** | Ordered | 12 | **0.4494** | **0.5463** | 336/349 · 8/17 · 2/7 |
| **MFCC** | Shuffled | 9 | 0.4411 | 0.5226 | 331/349 · 10/17 · 1/7 |

- **Validation macro-F1** dropped for both representations when frame order was destroyed (`0.5454 → 0.5048` CQCC; `0.4494 → 0.4411` MFCC).
- On the **official test set**, MFCC dropped (`0.5463 → 0.5226`, losing a URTI detection `2/7 → 1/7`), supporting that temporal ordering aids MFCC URTI discrimination, whereas CQCC remained competitive even when shuffled (`0.5521`), indicating CQCC relies more on frame-level spectral distribution than short-window ordering.

---

## Reproduce the Runs

Run from `experiments/cnn_1d/`:

```powershell
python features.py
python train.py cqcc
python evaluate.py cqcc
python train.py mfcc
python evaluate.py mfcc

# Shuffled-frame timing control
python train.py cqcc --shuffle
python evaluate.py cqcc --shuffle
python train.py mfcc --shuffle
python evaluate.py mfcc --shuffle
```

Handoff files exported to:
- [`results/cqcc_predictions.csv`](results/cqcc_predictions.csv) & [`results/cqcc_metrics.json`](results/cqcc_metrics.json)
- [`results/mfcc_predictions.csv`](results/mfcc_predictions.csv) & [`results/mfcc_metrics.json`](results/mfcc_metrics.json)
- [`results/shuffle_control/`](results/shuffle_control/)

## Figures

Run `python experiments/cnn_1d/plot_results.py` to regenerate (`.svg` and `.png` under `results/figures/`):

![1D CNN macro-F1 comparison](results/figures/macro_f1.svg)

![1D CNN recall by diagnosis](results/figures/diagnosis_recall.svg)

![1D CNN training and validation curves](results/figures/validation_curves.svg)

![1D CNN timing control](results/figures/timing_control.svg)

![1D CNN confusion matrices](results/figures/confusion_matrices.svg)
