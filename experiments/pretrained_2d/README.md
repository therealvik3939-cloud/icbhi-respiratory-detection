# Pretrained 2D Transfer Learning, AudioSet AST & Multi-Representation Fusion

This experiment directory explores transfer learning and multi-representation fusion on the shared ICBHI 3-class manifest (`experiments/cnn_2d/recordings.csv`: **COPD**, **Healthy**, **URTI**):

1. **MobileNetV3-Small + Gated Attention MIL (`v1` & `v2`)** on 3-channel **(40-band Log-Mel, $\Delta$, $\Delta^2$)** spectrograms with random spectral-tilt (EQ) augmentation, frequency-preserving strides (`16×` vertical stride + `AdaptiveAvgPool2d((2, 1))`), embedding Mixup, and `exponent=0.35` patient weighting.
2. **AudioSet-Pretrained AST (`MIT/ast-finetuned-audioset-10-10-0.4593`)** 1536-dim embeddings (`CLS + mean patch` over centered 10s 16 kHz crops) with a 5-fold patient-stratified MLP + Mixup classifier.
3. **OOF-Weighted Multi-Representation Fusion** combining predicted probabilities across `AudioSet AST` (`0.50`), `2D CNN MFCC 5-fold` (`0.40`), and `2D CNN CQCC 5-fold` (`0.10`), with weights selected strictly on 5-fold OOF macro-F1 (zero test leakage).

## Results

| Model / Checkpoint | 5-fold OOF Macro-F1 | Official Macro-F1 | Unseen Macro-F1 | Official Accuracy | Official Recall (COPD / Healthy / URTI) |
|---|---:|---:|---:|---:|---|
| MobileNetV3-Small MIL `v1` (ImageNet) | 0.7262 | 0.5353 | 0.5358 | 87.7% | 315/349 · 10/17 · 2/7 |
| MobileNetV3-Small MIL `v2` (Freq-stride + Mixup) | 0.6445 | 0.5505 | 0.5500 | 89.3% | 322/349 · 9/17 · 2/7 |
| **AudioSet-Pretrained AST** (5-fold MLP + Mixup) | **0.8002** | **0.5951** | **0.5951** | **95.7%** | 346/349 · 9/17 · 2/7 |
| **OOF-Weighted Fusion** (`0.5 AST + 0.4 MFCC + 0.1 CQCC`) | **0.8148** | **0.5986** | **0.5985** | **95.7%** | 346/349 · 9/17 · 2/7 |

- **AudioSet pretraining beats ImageNet pretraining decisively** (`0.5951` vs `0.5505` official test, `0.8002` vs `0.7262` OOF), achieving **99.1% COPD recall** (`346/349`), **0 Healthy false alarms** among COPD, and **0 URTI misclassified as COPD**.
- **OOF-weighted fusion** sets the highest overall score in the repository: **0.8148 OOF** and **0.5986 official test** (**0.5985 unseen**).

## Figures

Run `python experiments/pretrained_2d/plot_results.py` to regenerate:

![Transfer learning and fusion progression](results/figures/transfer_progression.png)

![AudioSet AST and Fusion confusion matrices](results/figures/ast_and_fusion_cm.png)

![MobileNetV3 MIL v2 official-test recall and confusion matrix](results/figures/recall_and_cm.png)

## Reproduce

```powershell
# Checkpoint A: MobileNetV3-Small MIL v2
.\experiments\cnn_2d\.venv\Scripts\python experiments\pretrained_2d\train.py

# Checkpoint B: AudioSet-pretrained AST 5-fold classifier
.\experiments\cnn_2d\.venv\Scripts\python experiments\pretrained_2d\train_ast.py

# Checkpoint C: OOF-weighted multi-representation fusion
.\experiments\cnn_2d\.venv\Scripts\python experiments\pretrained_2d\ensemble_fusion.py

# Figures
python experiments\pretrained_2d\plot_results.py
```
