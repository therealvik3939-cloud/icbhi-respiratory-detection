"""Train and score recording-level CQCC and MFCC Random Forests."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.cnn_1d.features import extract
from experiments.cnn_2d.cohort import LABELS, RAW_AUDIO, SEED, read_manifest

FEATURES = ("cqcc", "mfcc")
RESULTS = Path(__file__).resolve().parent / "results"
CACHE_DIRS = (REPO / "experiments" / "cnn_2d" / "cache", REPO / "experiments" / "cnn_1d" / "cache")
FOREST_SETTINGS = {"n_estimators": 300, "random_state": SEED, "n_jobs": 1}


def load_or_extract(row, audio_dir):
    for cache_dir in CACHE_DIRS:
        cached = cache_dir / f"{row['recording_name']}.npz"
        if cached.is_file():
            with np.load(cached) as data:
                return {f: data[f] for f in FEATURES}
    return extract(audio_dir / row["audio_file"])


def summarize_recordings(rows, audio_dir):
    summaries = {feature: [] for feature in FEATURES}
    for index, row in enumerate(rows, start=1):
        matrices = load_or_extract(row, audio_dir)
        for feature, frames in matrices.items():
            means = frames.mean(axis=1, dtype=np.float64)
            deviations = frames.std(axis=1, dtype=np.float64)
            summaries[feature].append(np.concatenate((means, deviations)))
        if index % 200 == 0 or index == len(rows):
            print(f"Summarized {index}/{len(rows)} recordings", flush=True)
    return {feature: np.stack(vectors) for feature, vectors in summaries.items()}


def patient_sample_weights(rows, exponent):
    """Match the CNNs' patient-balanced weighting: 1 / (patient_recs * class_patients^exponent)."""
    if exponent is None:
        return None
    recs_per_patient = Counter(r["patient_id"] for r in rows)
    patients_per_label = Counter(label for label, _ in {(r["diagnosis"], r["patient_id"]) for r in rows})
    weights = np.array([
        1.0 / (patients_per_label[r["diagnosis"]] ** exponent * recs_per_patient[r["patient_id"]])
        for r in rows
    ], dtype=np.float64)
    return weights * (len(rows) / weights.sum())


def score(rows, predictions):
    actual = [row["diagnosis"] for row in rows]
    matrix = confusion_matrix(actual, predictions, labels=LABELS)
    classes = {}
    for index, label in enumerate(LABELS):
        label_rows = [row for row in rows if row["diagnosis"] == label]
        correct = int(matrix[index, index])
        classes[label] = {
            "correct": correct,
            "recordings": len(label_rows),
            "patients": len({row["patient_id"] for row in label_rows}),
            "recall": correct / len(label_rows) if label_rows else 0.0,
        }
    return {
        "recordings": len(rows),
        "patients": len({row["patient_id"] for row in rows}),
        "macro_f1": float(f1_score(actual, predictions, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(np.mean(np.asarray(actual) == np.asarray(predictions))),
        "classes": classes,
        "confusion_matrix_labels": list(LABELS),
        "confusion_matrix_true_by_predicted": matrix.tolist(),
    }


def fit(vectors, rows, indices, *, class_weight=None, exponent=None, min_samples_leaf=1, max_depth=None):
    sub_rows = [rows[i] for i in indices]
    y = [r["diagnosis"] for r in sub_rows]
    sw = patient_sample_weights(sub_rows, exponent)
    model = RandomForestClassifier(
        **FOREST_SETTINGS,
        class_weight=class_weight,
        min_samples_leaf=min_samples_leaf,
        max_depth=max_depth,
    )
    return model.fit(vectors[indices], y, sample_weight=sw)


def select_by_patient_cv(vectors, rows, official_train):
    """Select patient-weighted Random Forest settings using 5-fold patient-stratified CV."""
    train_rows = [rows[i] for i in official_train]
    patients = sorted({(r["patient_id"], r["diagnosis"]) for r in train_rows})
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = []
    for tr_p, va_p in skf.split(patients, [d for _, d in patients]):
        tr_ids = {patients[i][0] for i in tr_p}
        va_ids = {patients[i][0] for i in va_p}
        tr_idx = [i for i in official_train if rows[i]["patient_id"] in tr_ids]
        va_idx = [i for i in official_train if rows[i]["patient_id"] in va_ids]
        folds.append((tr_idx, va_idx))

    candidates = [
        {"name": "unweighted", "class_weight": None, "exponent": None, "min_samples_leaf": 1, "max_depth": None},
        {"name": "balanced_cw", "class_weight": "balanced", "exponent": None, "min_samples_leaf": 1, "max_depth": None},
        {"name": "patient_sqrt_leaf1", "class_weight": None, "exponent": 0.5, "min_samples_leaf": 1, "max_depth": None},
        {"name": "patient_sqrt_leaf2", "class_weight": None, "exponent": 0.5, "min_samples_leaf": 2, "max_depth": 10},
        {"name": "patient_equal_leaf2", "class_weight": None, "exponent": 1.0, "min_samples_leaf": 2, "max_depth": 10},
        {"name": "patient_equal_leaf4", "class_weight": None, "exponent": 1.0, "min_samples_leaf": 4, "max_depth": 8},
        {"name": "patient_sqrt_bal_leaf2", "class_weight": "balanced_subsample", "exponent": 0.5, "min_samples_leaf": 2, "max_depth": 10},
    ]

    trials = []
    for cfg in candidates:
        oof_rows, oof_preds = [], []
        for tr_idx, va_idx in folds:
            model = fit(
                vectors, rows, tr_idx,
                class_weight=cfg["class_weight"],
                exponent=cfg["exponent"],
                min_samples_leaf=cfg["min_samples_leaf"],
                max_depth=cfg["max_depth"],
            )
            oof_rows.extend(rows[i] for i in va_idx)
            oof_preds.extend(model.predict(vectors[va_idx]).tolist())
        trials.append({**cfg, **score(oof_rows, oof_preds)})
    return trials


def run(feature, vectors, rows, output):
    official_train = [index for index, row in enumerate(rows) if row["official_split"] == "train"]
    test = [index for index, row in enumerate(rows) if row["official_split"] == "test"]
    test_rows = [rows[index] for index in test]

    trials = select_by_patient_cv(vectors, rows, official_train)
    chosen = max(trials, key=lambda trial: trial["macro_f1"])
    final_model = fit(
        vectors, rows, official_train,
        class_weight=chosen["class_weight"],
        exponent=chosen["exponent"],
        min_samples_leaf=chosen["min_samples_leaf"],
        max_depth=chosen["max_depth"],
    )
    joblib.dump(final_model, output / f"{feature}_model.joblib")
    predictions = final_model.predict(vectors[test])

    prediction_path = output / f"{feature}_predictions.csv"
    with prediction_path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("recording_name", "patient_id", "true_diagnosis", "predicted_diagnosis"))
        for row, prediction in zip(test_rows, predictions, strict=True):
            writer.writerow((row["recording_name"], row["patient_id"], row["diagnosis"], prediction))

    training_patients = {rows[index]["patient_id"] for index in official_train}
    unseen = [index for index, row in enumerate(test_rows) if row["patient_id"] not in training_patients]
    report = {
        "forest_settings": FOREST_SETTINGS,
        "selected_config": {
            k: chosen[k] for k in ("name", "class_weight", "exponent", "min_samples_leaf", "max_depth")
        },
        "cv_trials": trials,
        "official_test": score(test_rows, predictions),
        "unseen_patients": score([test_rows[index] for index in unseen], predictions[unseen]),
    }
    (output / f"{feature}_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{feature.upper()}: config={chosen['name']}, "
        f"5-fold OOF macro-F1={chosen['macro_f1']:.4f}, "
        f"official macro-F1={report['official_test']['macro_f1']:.4f}, "
        f"unseen macro-F1={report['unseen_patients']['macro_f1']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=RAW_AUDIO)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    rows = read_manifest()
    summaries = summarize_recordings(rows, args.audio_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for feature, vectors in summaries.items():
        run(feature, vectors, rows, args.output_dir)


if __name__ == "__main__":
    main()
