# Final model comparison

All three core model families (**Random Forest**, **1D CNN**, **2D CNN**) plus the follow-up **Pretrained 2D Spectrogram MIL** experiment have been evaluated on the exact same shared manifest (`experiments/cnn_2d/recordings.csv`: 851 recordings across **COPD**, **Healthy**, and **URTI**). The [project README](../README.md) defines the disease labels, official split, and validation protocol.

## Key findings across all experiments

1. **Why accuracy is misleading.** COPD accounts for 349 of 373 official test recordings (93.6%). Predicting COPD every time scores 93.6% accuracy and 0.3223 macro-F1 (0% Healthy, 0% URTI recall). All comparisons therefore prioritize **macro-F1** alongside per-class recall.
2. **Temporal information matters.** Recording-level summaries in the Random Forest topped out at **0.4435** (CQCC, patient-weighted 5-fold CV) and **0.3231** (MFCC). Keeping frame sequences in the **1D CNN** jumped to **0.5222** (CQCC) and **0.5463** (MFCC), and upgrading the **2D CNN** (`v2` CoordConv + temporal mean/std pooling + SpecAugment + 5-fold ensembling) reached **0.5934** (CQCC `v2`) and **0.5887** (MFCC 5-fold ensemble).
3. **Class-balance sampling fixes minority collapse.** Switching from equal-class sampling (`exponent=1.0`) to square-root patient weighting (`exponent=0.5`) lifted 2D CNN CQCC from **0.2922 → 0.5004** and MFCC from **0.4111 → 0.5186**, and patient-weighted 5-fold CV lifted Random Forest CQCC from **0.3231 → 0.4435**.
4. **Device-diagnosis confounding drives cross-dataset failure.** In ICBHI, `AKGC417L`, `Litt3200`, and `LittC2SE` are 100% COPD, while 100% of Healthy and URTI recordings come from `Meditron`. Adding 44 KAUH patients without normalization caused the 2D CNN to collapse on BRACETS (predicting 100% Healthy). Adding **per-recording CMN** fixed the collapse (**60.2%** Thessaloniki balanced accuracy on BRACETS), confirming the failure was stethoscope channel shift.
5. **Audio-pretrained transfer learning + fusion set the overall record.** Switching from ImageNet (`MobileNetV3-Small v2`: **0.5505**) to AudioSet-pretrained **AST** jumped 5-fold OOF macro-F1 to **0.8002** and official test macro-F1 to **0.5951** (**95.7%** accuracy, `346/349` COPD with 0 Healthy false alarms). Combining AST (`0.5`), 2D MFCC 5-fold (`0.4`), and 2D CQCC 5-fold (`0.1`) via strictly OOF-weighted fusion reached **0.8148 OOF** and **0.5986 official test** (**0.5985 unseen**).

---

## Unified comparison results

The official view covers **373 recordings from 45 patients** (`349 COPD`, `17 Healthy`, `7 URTI`), and the unseen-patient view covers **361 recordings from 43 patients** (excluding overlapping training patients `156` and `218`).

| Model | Features and training | Official macro-F1 | Official recall (COPD, Healthy, URTI) | Unseen macro-F1 | Unseen recall (COPD, Healthy, URTI) |
|---|---|---:|---|---:|---|
| Baseline | Always predict COPD | 0.3223 | 349/349, 0/17, 0/7 | 0.3219 | 337/337, 0/17, 0/7 |
| Random Forest | CQCC, baseline (unweighted) | 0.3231 | 349/349, 0/17, 0/7 | 0.3228 | 337/337, 0/17, 0/7 |
| Random Forest | CQCC, patient-weighted 5-fold CV | **0.4435** | 349/349, 1/17, 1/7 | **0.4432** | 337/337, 1/17, 1/7 |
| Random Forest | MFCC, baseline (unweighted) | 0.3223 | 349/349, 0/17, 0/7 | 0.3219 | 337/337, 0/17, 0/7 |
| Random Forest | MFCC, patient-weighted 5-fold CV | 0.3231 | 349/349, 0/17, 0/7 | 0.3228 | 337/337, 0/17, 0/7 |
| 1D CNN | CQCC, square-root sampling | 0.5222 | 340/349, 7/17, 1/7 | 0.5275 | 330/337, 7/17, 1/7 |
| 1D CNN | MFCC, square-root sampling | **0.5463** | 336/349, 8/17, 2/7 | **0.5459** | 324/337, 8/17, 2/7 |
| 2D CNN | CQCC, equal sampling (`v1`) | 0.2922 | 288/349, 0/17, 0/7 | 0.2919 | 278/337, 0/17, 0/7 |
| 2D CNN | CQCC, square-root sampling (`v1`) | 0.5004 | 287/349, 8/17, 2/7 | 0.5007 | 277/337, 8/17, 2/7 |
| 2D CNN | CQCC, `v2` (CoordConv + stats pool + SpecAugment) | **0.5934** | 347/349, 10/17, 1/7 | **0.5933** | 335/337, 10/17, 1/7 |
| 2D CNN | CQCC, 5-fold `v2` ensemble (raw) | 0.5202 | 342/349, 9/17, 0/7 | 0.5200 | 330/337, 9/17, 0/7 |
| 2D CNN | MFCC, equal sampling (`v1`) | 0.4111 | 274/349, 7/17, 1/7 | 0.4142 | 265/337, 7/17, 1/7 |
| 2D CNN | MFCC, square-root sampling (`v1`) | 0.5186 | 324/349, 7/17, 2/7 | 0.5194 | 313/337, 7/17, 2/7 |
| 2D CNN | MFCC, `v2` (CoordConv + stats pool + SpecAugment) | 0.5310 | 337/349, 8/17, 1/7 | 0.5306 | 325/337, 8/17, 1/7 |
| 2D CNN | MFCC, 5-fold `v2` ensemble (raw) | **0.5887** | 334/349, 7/17, 4/7 | **0.5883** | 322/337, 7/17, 4/7 |
| Pretrained 2D MIL | Log-Mel + $\Delta$ + $\Delta^2$, MobileNetV3-Small `v1` | 0.5353 *(OOF 0.7262)* | 315/349, 10/17, 2/7 | 0.5358 | 304/337, 10/17, 2/7 |
| Pretrained 2D MIL | Log-Mel + $\Delta$ + $\Delta^2$, MobileNetV3-Small `v2` (Freq+Mixup) | 0.5505 *(OOF 0.6445)* | 322/349, 9/17, 2/7 | 0.5500 | 310/337, 9/17, 2/7 |
| AudioSet AST | 16 kHz AudioSet-pretrained AST, 5-fold MLP + Mixup | **0.5951** *(OOF 0.8002)* | 346/349, 9/17, 2/7 | **0.5951** | 334/337, 9/17, 2/7 |
| Multi-Rep Fusion | OOF-weighted (`0.5 AST + 0.4 MFCC + 0.1 CQCC`) | **0.5986** *(OOF 0.8148)* | 346/349, 9/17, 2/7 | **0.5985** | 334/337, 9/17, 2/7 |

---

## Comparison figures

Run `python comparison/plot_comparison.py` from the repository root to regenerate all comparison charts (both `.png` and `.svg` are saved in `comparison/figures/`).

### Cross-model macro-F1
![Cross-model macro-F1 comparison](figures/all_models_macro_f1.png)

### Per-class recall & macro-F1 heatmap
![Per-class recall and macro-F1 heatmap across all models](figures/all_models_recall_heatmap.png)

### Dataset class imbalance & stethoscope confounding
![Dataset class imbalance and stethoscope device confounding](figures/dataset_overview.png)

---

## Per-experiment results & figures

- **Person 1 · Random Forest** — [README](../experiments/random_forest/README.md) · [Metrics (CQCC)](../experiments/random_forest/results/cqcc_metrics.json) · [Metrics (MFCC)](../experiments/random_forest/results/mfcc_metrics.json)
  - Figures: [macro_f1.png](../experiments/random_forest/results/figures/macro_f1.png) · [diagnosis_recall.png](../experiments/random_forest/results/figures/diagnosis_recall.png) · [confusion_matrices.png](../experiments/random_forest/results/figures/confusion_matrices.png)
- **Person 2 · 1D CNN** — [README](../experiments/cnn_1d/README.md) · [Metrics (CQCC)](../experiments/cnn_1d/results/cqcc_metrics.json) · [Metrics (MFCC)](../experiments/cnn_1d/results/mfcc_metrics.json)
  - Figures: [macro_f1.png](../experiments/cnn_1d/results/figures/macro_f1.png) · [diagnosis_recall.png](../experiments/cnn_1d/results/figures/diagnosis_recall.png) · [validation_curves.png](../experiments/cnn_1d/results/figures/validation_curves.png) · [timing_control.png](../experiments/cnn_1d/results/figures/timing_control.png) · [confusion_matrices.png](../experiments/cnn_1d/results/figures/confusion_matrices.png)
- **Person 3 · 2D CNN** — [README](../experiments/cnn_2d/README.md) · [CQCC v2](../experiments/cnn_2d/results/v2/cqcc_metrics.json) · [MFCC 5-fold](../experiments/cnn_2d/results/ensemble/mfcc_metrics.json)
  - Figures: [stage_progression.png](../experiments/cnn_2d/results/figures/stage_progression.png) · [confusion_matrices.png](../experiments/cnn_2d/results/figures/confusion_matrices.png) · [bracets_recall.png](../experiments/cnn_2d/results/figures/bracets_recall.png) · [macro_f1.png](../experiments/cnn_2d/results/figures/macro_f1.png) · [validation.png](../experiments/cnn_2d/results/figures/validation.png)
- **Follow-up · Pretrained 2D MIL (`MobileNetV3-Small`)** — [README](../experiments/pretrained_2d/README.md) · [Metrics](../experiments/pretrained_2d/results/logmel_delta_metrics.json)
  - Figures: [macro_f1.png](../experiments/pretrained_2d/results/figures/macro_f1.png) · [recall_and_cm.png](../experiments/pretrained_2d/results/figures/recall_and_cm.png) · [cv_folds.png](../experiments/pretrained_2d/results/figures/cv_folds.png)

---

## Prediction handoff format

Each model exports one row per eligible official test recording (`373` rows, including patients `156` and `218`) with exact diagnosis labels `COPD`, `Healthy`, and `URTI`:

```csv
recording_name,patient_id,true_diagnosis,predicted_diagnosis
```
