# Person 1 · Random Forest

Determine how well a Random Forest can predict the patient diagnosis from a recording summarized into a single feature vector.

## Experiment milestones

**Earlier work.** A Random Forest achieved 0.7664 test macro-F1 in the project's earlier seven-class experiment combining three datasets. The cohort, target labels, and split differ from the current ICBHI experiment. Its score belongs to that earlier study. [Earlier benchmark](../../reports/disease_benchmark_results.csv)

The two recording-level runs use the same feature extraction and patient split
as the CNNs.

| Features | Class weighting | Validation macro-F1 | Validation recall (COPD, Healthy, URTI) |
|---|---|---:|---|
| CQCC | None | 0.4579 | 129/131, 1/3, 0/3 |
| CQCC | Balanced | 0.3271 | 131/131, 0/3, 0/3 |
| MFCC | None | 0.3259 | 131/131, 0/3, 0/3 |
| MFCC | Balanced | 0.3259 | 131/131, 0/3, 0/3 |

Both unweighted runs were selected. Weighting removed the CQCC baseline's one
correct Healthy prediction and left all MFCC validation predictions unchanged.
Three validation recordings per minority class limit what this comparison can
show about class weighting.

## Test results

| Features | Variant | Official macro-F1 | Official recall (COPD, Healthy, URTI) | Unseen macro-F1 | Unseen recall (COPD, Healthy, URTI) |
|---|---|---:|---|---:|---|
| [CQCC baseline](results/baseline/cqcc_predictions.csv) | Unweighted | 0.3231 | 349/349, 0/17, 0/7 | 0.3228 | 337/337, 0/17, 0/7 |
| [CQCC](results/cqcc_predictions.csv) | Patient-weighted 5-fold CV (`patient_equal_leaf2`) | **0.4435** | 349/349, 1/17, 1/7 | **0.4432** | 337/337, 1/17, 1/7 |
| [MFCC baseline](results/baseline/mfcc_predictions.csv) | Unweighted | 0.3223 | 349/349, 0/17, 0/7 | 0.3219 | 337/337, 0/17, 0/7 |
| [MFCC](results/mfcc_predictions.csv) | Patient-weighted 5-fold CV (`patient_equal_leaf2`) | 0.3231 | 349/349, 0/17, 0/7 | 0.3228 | 337/337, 0/17, 0/7 |

Switching from unweighted recording-level trees to patient-weighted 5-fold CV (`1 / (patient_recordings * class_patients)` with `min_samples_leaf=2, max_depth=10`) raised CQCC official macro-F1 from **0.3231 → 0.4435** (identifying 1/17 Healthy and 1/7 URTI with 0 COPD false alarms). MFCC recording-level mean+std summaries still struggle on the minority classes (0.3928 OOF, 0.3231 official test), illustrating why retaining temporal sequences in the 1D and 2D CNNs matters.

### Figures

Run `python experiments/random_forest/plot_results.py` to regenerate:

![Random Forest macro-F1 comparison](results/figures/macro_f1.svg)

![Random Forest recall by diagnosis](results/figures/diagnosis_recall.svg)

![Random Forest confusion matrices](results/figures/confusion_matrices.svg)

## Implementation and handoff

1. Start with the recording list, validation patients, and frame-level features agreed in the [shared protocol](../../README.md#shared-experiment-protocol).
2. For each recording, calculate the mean and standard deviation of each CQCC coefficient over valid frames. Repeat independently for MFCC. Each representation gives one fixed-length row per recording.
3. Train and validate one Random Forest per representation using the same tuning procedure. Use only acoustic summaries as predictors. Patient IDs and filenames identify examples and splits.
4. Keep the code and run settings here. Document the pooling rule, forest settings, seed, and command or notebook needed to reproduce both runs.

Deliver `results/cqcc_predictions.csv` and `results/mfcc_predictions.csv` following the [comparison handoff](../../comparison/README.md#prediction-handoff).

## Reproduce both runs

From the repository root, install the experiment dependencies in a Python 3.12 environment and run:

```sh
python -m pip install -r experiments/random_forest/requirements.txt
python -m experiments.random_forest.train
```

The default audio directory is `ICBHI_final_database/` in the repository. Use
`--audio-dir /path/to/ICBHI_final_database` if you downloaded the WAVs separately.
The script uses the shared [recording manifest](../cnn_2d/recordings.csv) and
[CNN feature extractor](../cnn_1d/features.py). It resamples mono audio to 4 kHz,
uses a 128-sample hop, and extracts 20 coefficients per feature type. The mean
and population standard deviation of each coefficient across the full recording
give 40 inputs per forest. Patient IDs, filenames, and diagnosis labels are
excluded from the inputs.

Both feature types use 300 trees and seed 42, reusing cached `.npz` feature
matrices when available (or extracting from WAVs as fallback). Model settings
(unweighted, balanced, and patient-weighted `exponent` ∈ {0.5, 1.0} with
`min_samples_leaf` / `max_depth` regularization) are selected by **5-fold
patient-stratified CV** over all 478 official training recordings (61 patients).
The highest OOF macro-F1 configuration (`patient_equal_leaf2`) is refit on all
478 official training recordings before scoring. The script writes predictions
and metrics for both test views under `results/`, with the original unweighted
baseline preserved in `results/baseline/`.
