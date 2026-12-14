# 2D CNN for respiratory disease classification

This experiment predicts **COPD**, **Healthy**, or **URTI** from a single lung recording. Two runs use the same network, training data, and checkpoint selection rule. One uses constant-Q cepstral coefficients (CQCC), the other mel-frequency cepstral coefficients (MFCC). Each input is a numeric coefficient-by-time matrix.

## How the model changed

1. **Initial experiment — equal class sampling.** We trained the same 2D CNN on CQCC and MFCC features. Each diagnosis received one-third of the sampling probability, divided evenly among patients with that diagnosis. We chose checkpoints by validation macro-F1. CQCC peaked at epoch 5 (0.4924) and MFCC at epoch 7 (0.5128). On the official test set, MFCC reached 0.4111 macro-F1. It predicted URTI for 70 recordings, with only one correct. The [original MFCC checkpoint, history, predictions, and metrics](results/mfcc_equal/) preserve this run for a comparison with CQCC under identical sampling.
2. **Training-side experiment — reduce repeated sampling of minority patients.** The fitting cohort contained 31 COPD, 10 Healthy, and 8 URTI patients. For MFCC we changed each diagnosis's sampling probability to be proportional to the square root of its patient count. The expected shares became approximately 48% COPD, 27% Healthy, and 25% URTI. Within each diagnosis, every patient still contributed equal expected weight regardless of recording count. We compared the two samplers for seven epochs per fit, using three identical patient-stratified folds (seed 42) within the 341 training recordings from 49 patients. Pooled out-of-fold macro-F1 rose from 0.3733 to 0.6131. Healthy recall fell from 8/15 to 6/15 while URTI recall rose from 8/13 to 9/13.
3. **Updated MFCC model — retrain and evaluate.** We adopted square-root sampling and retrained on the original 341 training recordings using the same features, architecture, optimizer, and validation rule as the initial run. Epoch 12 had the highest validation macro-F1 (0.5814). That checkpoint scored **0.5186 on the official test set** and **0.5194 on the unseen-patient subset**. The 0.6131 above comes from the training-side folds. The official test set had already been evaluated during the initial experiment, so this is a comparison on the same benchmark.

## Follow-up MFCC experiments

We used the square-root sampler and MFCC encoder from the updated model as the control. Before scoring the candidates on the official test set, we compared each change on the same three patient-stratified folds of the fitting cohort (341 recordings, 49 patients). Each fit used seed 42, seven epochs, training-fold normalization, and the same recording sampler and optimizer. The adoption rule required a gain in pooled macro-F1, wins on at least two folds, and no loss of pooled URTI precision or recall. These are exploratory comparisons from one seed.

| Training-fold result | Fold 1 F1 | Fold 2 F1 | Fold 3 F1 | Pooled macro-F1 | URTI precision | URTI recall |
|---|---:|---:|---:|---:|---:|---:|
| Current duration-weighted mean | 0.7825 | 0.5319 | 0.4927 | 0.6131 | 9/24 | 9/13 |
| Learned attention | 0.7589 | 0.5516 | 0.4927 | 0.6182 | 9/23 | 9/13 |
| Mean + breath supervision | 0.7892 | 0.5155 | 0.4076 | 0.5944 | 9/26 | 9/13 |

1. **Attention pooling.** We gave each window a learned score using a 16-unit tanh layer. Within each recording, a softmax combines that score with the log duration weight. Zero-initializing the final attention layer starts the model at the original duration-weighted mean. Attention won one fold, tied one, and lost one. The pooled gain amounted to one fewer URTI false alarm with the same nine correct detections. We carried the mean-pooling control into stage 2.
2. **Breath-sound supervision.** We added a training-only head to the shared encoder. For each sampled recording, we randomly drew one annotated breath and used its two flags (crackle, wheeze). Only MFCC frames centered inside the breath interval entered this task. Training minimized recording diagnosis cross-entropy plus 0.25 times binary cross-entropy on the sound flags. Diagnosis inference still needs only a WAV. This candidate won one fold and scored lower overall. We retained the existing MFCC checkpoint as the team model.
3. **Patient and stethoscope audit.** After fixing that decision, we evaluated separate full-training fits of both candidates, selecting checkpoints on the original 12 validation patients with the existing early-stopping rule. The table shows recording-level macro-F1. The official and unseen views reuse the team's benchmark.

| Model | Selected epoch | Validation | Official test | Unseen patients | Meditron only, official test | Correct on official test (COPD / Healthy / URTI) |
|---|---:|---:|---:|---:|---:|---|
| Current mean | 12 | 0.5814 | **0.5186** | 0.5194 | 0.4673 | 324/349 · 7/17 · 2/7 |
| Attention | 16 | 0.6324 | 0.5009 | 0.5005 | 0.3850 | 338/349 · 6/17 · 1/7 |
| Mean + breath supervision | 13 | 0.5983 | 0.4903 | 0.4898 | 0.4579 | 321/349 · 10/17 · 1/7 |

![Macro-F1 for the three models on training folds, official test recordings and the Meditron subset.](results/figures/mfcc_trials.svg)

All Healthy and URTI recordings used Meditron. Its official test subset contained 33 recordings from 20 patients, including nine COPD recordings. Each other test device had only COPD examples, so a three-class device-specific comparison is possible only on Meditron. The association between device and diagnosis limits what we can infer about the cause of errors.

Patient weighting also changes the picture. Giving each of the 45 official test patients equal total weight produced macro-F1 of 0.5065 for mean pooling, 0.4876 for attention, and **0.5288 for breath supervision**. Breath supervision detected Healthy recordings from 8 of 14 Healthy patients (the control detected 7), but detected URTI in only 1 of 4 patients (the control detected 2). The [device audit](results/mfcc_trials/device_audit.csv) includes class counts, recall and precision for training folds, validation, official test and unseen test. The [patient audit](results/mfcc_trials/patient_audit.csv) gives prediction counts per person. The [trial outputs](results/mfcc_trials/) include fold predictions and separate candidate checkpoints.

## Adding KAUH training patients and testing on BRACETS

We tried to improve Healthy recall by adding 44 KAUH patients to the 2D MFCC model's fitting partition. The team model correctly identified 7 of 17 Healthy recordings on the official ICBHI test. With KAUH added, it identified 2 of 17. We kept the ICBHI-only model for the three-person comparison.

| Fitting cohort | Patients (COPD / Healthy / URTI) | Validation macro-F1 (epoch) | Official macro-F1 | Unseen macro-F1 | Official correct (COPD / Healthy / URTI) |
|---|---|---:|---:|---:|---|
| ICBHI, 341 recordings | 31 / 10 / 8 | 0.5814 (12) | **0.5186** | **0.5194** | 324/349 · 7/17 · 2/7 |
| ICBHI + KAUH, 385 recordings | 40 / 45 / 8 | 0.4882 (2) | 0.3572 | 0.3599 | 279/349 · 2/17 · 2/7 |

We used the same MFCC encoder, seed, square-root patient sampling rule and validation patients for both fits. The expanded run estimated normalization from its 385 training recordings and sampled 385 times per epoch. KAUH contributed one extended-filter WAV for each patient labeled normal or COPD alone. The other filter exports of each recording would repeat the same underlying audio. All eight URTI fitting patients came from ICBHI. [KAUH v3, Mohammad Fraiwan](https://doi.org/10.17632/jwyy9np4gv.3)

We then scored both saved checkpoints on 560 extended-filter BRACETS recordings from 40 people. Both models could still predict URTI. External balanced accuracy averages COPD and Healthy recall because these are the two diagnoses represented in this cohort. A URTI prediction counts as a miss. [BRACETS v1, Pessoa et al.](https://doi.org/10.17632/f43c7snks5.1)

| Fitting cohort | BRACETS COPD correct | BRACETS Healthy correct | Balanced accuracy | Balanced accuracy, equal weight per patient within diagnosis |
|---|---:|---:|---:|---:|
| ICBHI | 314/384 | 1/176 | 41.2% | 41.3% |
| ICBHI + KAUH | 0/384 | 176/176 | 50.0% | 50.0% |

![BRACETS recall by true diagnosis. The expanded model predicted Healthy on every recording.](results/figures/bracets_recall.svg)

The expanded model reached 50% by calling every external recording Healthy. The original model also struggled, identifying only one Healthy recording across eight Healthy participants. All eight came from Thessaloniki, which supplied six COPD participants as well. Aveiro supplied another 26 COPD participants. Site and diagnosis are associated, and these results from one training seed cannot establish the cause of the errors. [Site breakdown](results/mfcc_kauh/bracets_metrics.json) · [Paired external predictions](results/mfcc_kauh/bracets_predictions.csv)

The combined manifest records the split, source, source-specific patient ID, audio path, original external archive member, and two SHA-256 fingerprints for each recording. All 1,455 files had distinct hashes both as supplied and after mono conversion, resampling and peak normalization. Subject IDs are local to each database, so the audit cannot establish cross-database patient identity. [Combined manifest](../../data/metadata/icbhi_kauh_bracets.csv) · [Expanded checkpoint and ICBHI results](results/mfcc_kauh/)

### Reproduce the external-data experiment

Prepare the ICBHI feature cache using the commands below under “Reproduce the runs.” From this experiment directory, download the original archives into the ignored `data/external` directory at the repository root. The BRACETS archive is 4.83 GB. Both publishers distribute their datasets under CC BY 4.0. [KAUH source files](https://data.mendeley.com/datasets/jwyy9np4gv/3) · [BRACETS source files](https://data.mendeley.com/datasets/f43c7snks5/1)

```powershell
$externalDir = "../../data/external"
New-Item -ItemType Directory -Force $externalDir | Out-Null
$publicFiles = "https://data.mendeley.com/public-files/datasets"
curl.exe -fL --retry 3 "$publicFiles/jwyy9np4gv/files/99d7bd63-eb5d-4000-9c2a-a8dd31168cbc/file_downloaded" -o "$externalDir/KAUH.zip"
curl.exe -fL --retry 3 "$publicFiles/jwyy9np4gv/files/bd290409-a700-4c03-ac0f-528c81d8e5c4/file_downloaded" -o "$externalDir/KAUH.xlsx"
curl.exe -fL --retry 3 "$publicFiles/f43c7snks5/files/52fe6b8b-35e6-4b0a-856f-848b262b524c/file_downloaded" -o "$externalDir/BRACETS.zip"
.\.venv\Scripts\python external_data.py
.\.venv\Scripts\python train.py mfcc_kauh
.\.venv\Scripts\python evaluate.py mfcc_kauh
.\.venv\Scripts\python external_evaluate.py
```

The preparation script extracts the selected WAVs and caches both MFCC and CQCC matrices. The external comparison reads the saved ICBHI-only checkpoint and the separately trained KAUH checkpoint. To verify the rebuilt cohort against the committed manifest, run `git diff --exit-code -- ../../data/metadata/icbhi_kauh_bracets.csv`.

## Initial `v1` baseline results

> **Note:** This section records the initial `v1` baseline runs (equal-sampling CQCC vs. original/updated MFCC). See [Staged 2D CNN improvements](#staged-2d-cnn-improvements-v2-cmn-5-fold-ensemble-and-log-mel-ablation) below for the fair square-root CQCC (`0.5004`), upgraded `v2` CQCC (`0.5934`), and 5-fold `v2` MFCC ensemble (`0.5887`).

![Macro-F1 on official and unseen-patient recordings for CQCC, MFCC, and an always-COPD baseline.](results/figures/macro_f1.svg)

![Official test recall by diagnosis. Updated MFCC identified seven Healthy and two URTI recordings. CQCC identified zero in both groups.](results/figures/diagnosis_recall.svg)

The [validation curve](results/figures/validation.svg) shows how macro-F1 changed during training. The outlined points mark the selected checkpoints. To regenerate the graphs from the saved results, run `python plot_results.py` from this directory with Matplotlib installed.

| Test recordings | Features | Macro-F1 | COPD recall | Healthy recall | URTI recall |
|---|---|---:|---:|---:|---:|
| Official, 373 recordings from 45 patients | CQCC | 0.2922 | 288/349 | 0/17 | 0/7 |
| Official, 373 recordings from 45 patients | MFCC, original | 0.4111 | 274/349 | 7/17 | 1/7 |
| Official, 373 recordings from 45 patients | MFCC, updated | **0.5186** | 324/349 | 7/17 | 2/7 |
| Unseen, 361 recordings from 43 patients | CQCC | 0.2919 | 278/337 | 0/17 | 0/7 |
| Unseen, 361 recordings from 43 patients | MFCC, original | 0.4142 | 265/337 | 7/17 | 1/7 |
| Unseen, 361 recordings from 43 patients | MFCC, updated | **0.5194** | 313/337 | 7/17 | 2/7 |

Official-test accuracy rose from 75.6% to 89.3% for MFCC. Always predicting COPD gives 93.6% accuracy and only 0.3223 macro-F1. The updated model predicted URTI 33 times, with two correct. Validation contained only two patients in each minority class, and the seven URTI test recordings came from four patients.

The team comparison can import the [CQCC predictions](results/cqcc_predictions.csv) and [MFCC predictions](results/mfcc_predictions.csv). The [CQCC metrics](results/cqcc_metrics.json) and [MFCC metrics](results/mfcc_metrics.json) include the confusion matrices and patient counts. The [results directory](results/) also contains the trained checkpoints and per-epoch histories.

## Reproduce the runs

Run these PowerShell commands from `experiments/cnn_2d` using Python 3.12. The default audio directory is `ICBHI_final_database/` at the repository root. A Git LFS clone downloads the WAVs. If your audio is elsewhere, pass `--audio-dir <directory>` to both cohort and feature extraction commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python cohort.py
.\.venv\Scripts\python features.py
.\.venv\Scripts\python train.py cqcc
.\.venv\Scripts\python train.py mfcc
.\.venv\Scripts\python evaluate.py cqcc
.\.venv\Scripts\python evaluate.py mfcc
```

To classify a single WAV with a saved checkpoint, run `.\.venv\Scripts\python evaluate.py mfcc --audio "path\to\recording.wav"`. Substitute `cqcc` to use the other model. This path reads the WAV directly and uses the normalization statistics stored with the selected checkpoint.

Use `mfcc_equal` in place of `mfcc` in the training and evaluation commands to reproduce the original equal-class run under `results/mfcc_equal/`. The default `mfcc` argument selects the updated model and writes the standard team handoff files under `results/`.

### Reproduce the follow-up experiments

With the feature cache ready and the experiment virtual environment active, run the following commands in order. The two candidate fits and their prediction exports use separate directories. Add `--audio path/to/recording.wav` to either candidate evaluation command for single-recording inference.

```sh
python mfcc_trials.py mean
python mfcc_trials.py attention
python mfcc_trials.py attention --final-fit
python mfcc_trials.py breath
python mfcc_trials.py breath --final-fit
python evaluate.py mfcc --trial attention
python evaluate.py mfcc --trial breath
python audit_trials.py
```

## Handoff to the other model owners

[recordings.csv](recordings.csv) contains the official recording ID, local WAV filename, patient ID, diagnosis, official split, and experimental partition. Both feature runs use this manifest. The validation patients were sampled separately within each diagnosis from official training patients using seed 42 and a 20% target. Team members can reuse this exact partition and the matrices from [features.py](features.py) to align the three model comparisons.

| Partition | COPD recordings (patients) | Healthy recordings (patients) | URTI recordings (patients) |
|---|---:|---:|---:|
| Training | 313 (31) | 15 (10) | 13 (8) |
| Validation | 131 (8) | 3 (2) | 3 (2) |
| Official test | 349 (27) | 17 (14) | 7 (4) |

## Features and model

- **Audio.** Average the channels, resample to 4,000 Hz with SoXR HQ, subtract the recording mean, and peak-normalize. Use the whole recording with a hop of 128 samples (32 ms). Both transforms retain coefficients 0 through 19.
- **CQCC.** Compute a constant-Q transform from 62.5 Hz with 24 bins per octave and 120 bins. Take the natural logarithm of power with a floor of `1e-10`, interpolate each frame onto 257 equally spaced frequency points, and apply an orthonormal type-II DCT.
- **MFCC.** Use a centered 256-sample Hann-window STFT and 40 Slaney mel bands over the same frequency range. Apply the same log-power floor and DCT. Each cached file holds both frame-level matrices in float32.
- **Recording input.** Standardize each coefficient using its mean and standard deviation over training frames. Split into 128-frame windows. The last window ends at the final frame and may overlap the previous window. Weight it by the fraction of newly covered frames. For recordings shorter than one window, repeat the final frame to fill it.
- **Architecture.** Each window has shape `1 × 20 × 128`. Three 3 × 3 convolutions use 12, 24, and 32 channels with GroupNorm and ReLU. The first two blocks use 2 × 2 max pooling. Adaptive average pooling to 2 × 2 produces 128 values per window. A duration-weighted average combines the window embeddings, followed by dropout (0.2) and a three-class linear head. The loss receives one prediction per recording.
- **Training.** Use CPU PyTorch, seed 42, and batches of 12 recordings. Sample 341 recordings with replacement per epoch. A recording's weight is proportional to `1 / (patient_recordings × class_patients^exponent)`, counting only the fitting partition. The exponent is 1 for CQCC and original MFCC, and 0.5 for updated MFCC. Optimize cross-entropy using AdamW (learning rate and weight decay both 0.001). Keep the first checkpoint with the highest validation macro-F1. Stop after six epochs without improvement or 25 epochs total. Evaluate the selected checkpoint directly.

The [shared comparison](../../comparison/README.md) uses one prediction per recording. The unseen-patient view removes the 12 test recordings from patients 156 and 218 who also appear in training.

## Staged 2D CNN improvements (v2, CMN, 5-fold ensemble, and log-mel ablation)

Each stage was evaluated and committed as its own checkpoint while preserving earlier baselines (`results/cqcc_equal/`, `results/mfcc_equal/`):

| Stage | Run / Variant | Official macro-F1 | Unseen macro-F1 | Official correct (COPD / Healthy / URTI) | Key takeaway |
|---|---|---:|---:|---|---|
| Stage 1 | `cqcc` (`v1`, square-root sampling) | 0.5004 | 0.5007 | 287/349 · 8/17 · 2/7 | Fair sampling lifted CQCC from 0.2922 (+0.2082). |
| Stage 2 | `cqcc_v2` (CoordConv + stats pool + SpecAugment) | **0.5934** | **0.5933** | 347/349 · 10/17 · 1/7 | 96.0% accuracy; beats 1D CNN CQCC (0.5222). |
| Stage 2 | `mfcc_v2` (CoordConv + stats pool + SpecAugment) | 0.5310 | 0.5306 | 337/349 · 8/17 · 1/7 | +0.0124 over `v1` MFCC (0.5186). |
| Stage 3 | `cqcc_cmn` / `mfcc_cmn` (per-recording CMN) | 0.4429 / 0.4553 | 0.4421 / 0.4549 | 339/349 · 7/17 · 0/7 (MFCC) | Lower in-domain ICBHI F1, but fixes cross-device collapse (see below). |
| Stage 3 | `mfcc_kauh_cmn` (ICBHI + KAUH with CMN) | 0.4254 | 0.4255 | — | Up from 0.3572 on ICBHI; **60.2%** Thessaloniki balanced acc on BRACETS (no longer predicts 100% Healthy). |
| Stage 4 | `cqcc` 5-fold `v2` ensemble (raw / calibrated) | 0.5202 / 0.5202 | 0.5200 / 0.5200 | 342/349 · 9/17 · 0/7 | OOF macro-F1 0.6874. |
| Stage 4 | `mfcc` 5-fold `v2` ensemble (raw) | **0.5887** | **0.5883** | 334/349 · 7/17 · 4/7 | OOF macro-F1 0.7122; doubles URTI recall to 4/7 and beats 1D CNN MFCC (0.5463). |
| Stage 5 | `logmel_v1` / `logmel_v2` (40-band pre-DCT) | 0.3434 / 0.4988 | 0.3457 / 0.5034 | 322/349 · 11/17 · 1/7 (`v2`) | Highest single-model Healthy recall (11/17), while DCT cepstra regularize better on 49 patients. |

### Reproduce the staged improvements

```powershell
# Stage 1 (fair square-root CQCC baseline)
.\.venv\Scripts\python train.py cqcc
.\.venv\Scripts\python evaluate.py cqcc

# Stage 2 (v2 architecture + augmentation + cosine LR)
.\.venv\Scripts\python train.py cqcc_v2
.\.venv\Scripts\python evaluate.py cqcc_v2
.\.venv\Scripts\python train.py mfcc_v2
.\.venv\Scripts\python evaluate.py mfcc_v2

# Stage 3 (per-recording CMN on ICBHI and KAUH -> BRACETS)
.\.venv\Scripts\python train.py cqcc_cmn
.\.venv\Scripts\python evaluate.py cqcc_cmn
.\.venv\Scripts\python train.py mfcc_cmn
.\.venv\Scripts\python evaluate.py mfcc_cmn
.\.venv\Scripts\python train.py mfcc_kauh_cmn
.\.venv\Scripts\python evaluate.py mfcc_kauh_cmn
.\.venv\Scripts\python external_evaluate.py --cmn

# Stage 4 (5-fold patient-stratified CV ensemble over all 61 training patients)
.\.venv\Scripts\python train_ensemble.py cqcc
.\.venv\Scripts\python train_ensemble.py mfcc

# Stage 5 (pre-DCT 40-band log-mel spectrogram ablation)
.\.venv\Scripts\python logmel_ablation.py
```
