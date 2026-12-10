# Respiratory disease classification from ICBHI recordings

**Objective.** Given one lung-sound recording, predict the diagnosis recorded for its patient. The initial comparison covers **COPD**, **Healthy**, and **URTI** (upper respiratory tract infection). Breath-cycle annotations can help segment the audio. The training target for each recording comes from the patient diagnosis file.

The project compares three models with two audio representations each: constant-Q cepstral coefficients (**CQCC**) and mel-frequency cepstral coefficients (**MFCC**). The six runs answer two questions. Which model performs best with the same features? How does changing the features affect each model?

## Team directories

| Owner | Workspace | Responsibility |
|---|---|---|
| Person 1 | [Random Forest](experiments/random_forest/README.md) | Train one forest on summarized CQCCs and one on summarized MFCCs. |
| Person 2 | [1D CNN](experiments/cnn_1d/README.md) | Train a temporal CNN on CQCC sequences, then on MFCC sequences. |
| Person 3 | [2D CNN](experiments/cnn_2d/README.md) | Train a 2D CNN on CQCC matrices, then on MFCC matrices. |
| Follow-up | [Pretrained 2D MIL & AST](experiments/pretrained_2d/README.md) | Transfer learning (`MobileNetV3-Small`, AudioSet `AST`) and OOF-weighted multi-representation fusion. |
| All three | [Final comparison](comparison/README.md) | Check that all runs cover the same test recordings, score them, and interpret the results together. |

Keep model-specific code, notebooks, run settings, and predictions in the owner's directory. Use the shared data in place.

## How the project developed

We began by labeling individual breaths as normal, crackle, wheeze, or both. A patient with COPD can have a normal-sounding breath, so the team changed the target to the patient's recorded diagnosis and the unit of prediction to a whole recording.

The three core models ask what information the recording needs to retain. The **Random Forest** summarizes each coefficient over time (reaching **0.4435** official macro-F1 on patient-weighted CQCC), the **1D CNN** keeps the frame sequence (**0.5222** CQCC, **0.5463** MFCC), and the **2D CNN** learns time-coefficient patterns (**0.5934** CQCC `v2`, **0.5887** MFCC 5-fold ensemble). A follow-up **transfer-learning & fusion** study using AudioSet-pretrained **AST** reached **0.5951** standalone (**0.8002** 5-fold OOF) and **0.5986** official macro-F1 (**0.8148** OOF) via strictly OOF-weighted fusion. [Final model comparison & charts](comparison/README.md)

## Shared experiment protocol

1. **Build one recording list together.** Join the [official split](data/metadata/ICBHI_challenge_train_test.txt) to the [patient diagnoses](data/metadata/ICBHI_Challenge_diagnosis.txt) using the patient ID at the start of the filename. Keep the three labels above. Use the official recording name as the common ID. The local file `226_1b1_Pl_sc_LittC2SE` corresponds to the official training entry `226_1b1_Pl_sc_Meditron`.
2. **Agree on the inputs before training.** Use the same audio preprocessing and the same CQCC and MFCC extraction settings across model directories for a given representation. Record the sample rate, window or hop settings, coefficient counts, and any segmentation choices. Each model starts from the same frame-level features. The forest summarizes them and the CNNs retain their sequence.
3. **Select models using training data.** Agree on one validation partition within the official training set, grouped by patient, and use it for all six runs. Fit any learned preprocessing on the training portion of each fit. Use validation results to choose settings and reserve the official test recordings for final scoring.
4. **Predict once per recording.** If the model uses windows or breath cycles, combine their outputs within that recording before scoring. Export one prediction per test recording for each feature type using the [shared handoff format](comparison/README.md#prediction-handoff-format).
5. **Report both test views.** Score the official test set, then score the same predictions with patient IDs `156` and `218` excluded. Both IDs also appear in official training. The second view measures performance on unseen patients. Report macro-F1 and recall for each diagnosis, with recording and patient counts.

## Project data

The 2D CNN owner also tested a larger fitting cohort with 44 KAUH patients and evaluated both MFCC checkpoints on 40 BRACETS participants. The ICBHI-only checkpoint scored higher on the official test and remains the team comparison entry. The 2D CNN README includes dataset downloads, a recall graph, and the commands to reproduce the experiment. [External-data experiment](experiments/cnn_2d/README.md#adding-kauh-training-patients-and-testing-on-bracets)

- [ICBHI_final_database](ICBHI_final_database/) contains 920 WAV recordings (2.18 GB) and their 920 breath-cycle annotation files. The WAVs use Git LFS.
- [Metadata](data/metadata/) contains the official labels, split, demographics, and filename corrections.
- [Processed tables](data/processed/) contain the existing patient, recording, and cycle summaries and segmentation metadata.
- [Scripts](scripts/), [notebooks](notebooks/), and [figures](reports/figures/) contain the existing exploration and preprocessing work.
- [Rubric analysis & explainability](reports/rubric_analysis/README.md) contains feature correlation heatmaps, PCA dimensionality reduction, PCA/t-SNE class separability (Silhouette & Fisher ratio), SHAP TreeExplainer (Random Forest), and 2D CNN Grad-CAM plots.

### Run the interactive Streamlit demo

From the repository root (using the experiment virtual environment):

```powershell
.\experiments\cnn_2d\.venv\Scripts\streamlit run app.py
```

The app loads all saved checkpoints (`Random Forest`, `1D CNN`, `2D CNN v2`, `2D CNN 5-Fold`, `Pretrained MobileNetV3 MIL`), supports uploading any `.wav` or picking built-in ICBHI test samples, renders live 2D CNN Grad-CAM overlays, and displays the consolidated Train/Val/Test results and rubric analysis plots.

### Clone with the audio

Install [Git LFS](https://git-lfs.com/), then run:

```sh
git lfs install
git clone https://github.com/Simplicity005/icbhi-respiratory-detection.git
```

Cloning downloads the recordings automatically. For an existing checkout, run `git pull` followed by `git lfs pull` in the repository.

The organizers make the ICBHI 2017 Respiratory Sound Database available for research. When publishing work using the recordings, cite Rocha et al. (2019), *An open access database for the evaluation of respiratory sound classification algorithms*. [Official database](https://bhichallenge.med.auth.gr/) · [Dataset paper](https://doi.org/10.1088/1361-6579/ab03ea)
