"""Generate all 23CSE301 rubric analyses and plots:
1. Feature Correlation Analysis (MFCC vs CQCC vs Log-Mel)
2. Dimensionality Analysis & PCA Reduction (explained variance + PCA-RF comparison)
3. Class Separability Analysis (PCA/t-SNE + Silhouette & Fisher Ratio across raw, 2D CNN, and AST embeddings)
4. Explainability: SHAP (TreeExplainer on Random Forest) & Grad-CAM (2D CNN v2)
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "cnn_2d"))

from cohort import LABELS, SEED, read_manifest
from features import CACHE
from model import RecordingCNN, windows
from train import RESULTS as CNN2D_RESULTS

OUT = REPO / "reports" / "rubric_analysis"
COLORS = {"COPD": "#086a84", "Healthy": "#2a9d8f", "URTI": "#d97706"}


def style():
    plt.rcParams.update({
        "font.size": 10.5, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.titlepad": 10, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "svg.fonttype": "none",
    })


def load_summary_features(manifest):
    cqcc_mean, cqcc_full, mfcc_mean, mfcc_full, logmel_mean = [], [], [], [], []
    logmel_dir = CACHE / "logmel"
    for r in manifest:
        with np.load(CACHE / f"{r['recording_name']}.npz") as d:
            c, m = d["cqcc"], d["mfcc"]
        cqcc_mean.append(c.mean(axis=1))
        cqcc_full.append(np.concatenate((c.mean(axis=1), c.std(axis=1))))
        mfcc_mean.append(m.mean(axis=1))
        mfcc_full.append(np.concatenate((m.mean(axis=1), m.std(axis=1))))
        lm = np.load(logmel_dir / f"{r['recording_name']}.npy")
        logmel_mean.append(lm.mean(axis=1))
    return (
        np.stack(cqcc_mean), np.stack(cqcc_full),
        np.stack(mfcc_mean), np.stack(mfcc_full),
        np.stack(logmel_mean),
    )


def fisher_ratio(X, y):
    """Multi-class Fisher Discriminant Ratio: tr(S_B) / tr(S_W)."""
    X = StandardScaler().fit_transform(X)
    overall_mean = X.mean(axis=0)
    sb, sw = 0.0, 0.0
    for cls in np.unique(y):
        xc = X[y == cls]
        mu = xc.mean(axis=0)
        sb += len(xc) * float(np.sum((mu - overall_mean) ** 2))
        sw += float(np.sum((xc - mu) ** 2))
    return sb / max(sw, 1e-8)


def plot_correlations(cqcc_m, mfcc_m, logmel_m):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), layout="constrained")
    stats = {}
    for ax, name, mat in [
        (axes[0], "MFCC (20 coeffs, post-DCT)", mfcc_m),
        (axes[1], "CQCC (20 coeffs, post-DCT)", cqcc_m),
        (axes[2], "Log-Mel (40 bands, pre-DCT)", logmel_m),
    ]:
        corr = np.corrcoef(mat, rowvar=False)
        off_diag = np.abs(corr[~np.eye(corr.shape[0], dtype=bool)])
        mean_abs_r = float(off_diag.mean())
        stats[name] = {"mean_abs_offdiag_corr": mean_abs_r}
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(f"{name}\nmean |r| = {mean_abs_r:.3f}", loc="left")
        ax.set_xlabel("Index")
        ax.set_ylabel("Index")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="Pearson r")
    fig.suptitle("Feature correlation analysis: DCT decorrelation vs raw mel bands", fontweight="bold", x=0.01, ha="left")
    fig.savefig(OUT / "correlation_matrices.png", dpi=160)
    fig.savefig(OUT / "correlation_matrices.svg", metadata={"Date": None})
    plt.close(fig)
    return stats


def plot_pca_and_reduction(cqcc_full, mfcc_full, logmel_m, manifest):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), layout="constrained")
    pca_info = {}
    for name, X, color in [
        ("MFCC (40-dim)", mfcc_full, "#086a84"),
        ("CQCC (40-dim)", cqcc_full, "#88461d"),
        ("Log-Mel (40-dim)", logmel_m, "#2a9d8f"),
    ]:
        xs = StandardScaler().fit_transform(X)
        pca = PCA().fit(xs)
        cum = np.cumsum(pca.explained_variance_ratio_)
        k90 = int(np.searchsorted(cum, 0.90) + 1)
        k95 = int(np.searchsorted(cum, 0.95) + 1)
        pca_info[name] = {"k_90pct": k90, "k_95pct": k95}
        ax1.plot(np.arange(1, len(cum) + 1), cum * 100, marker="o", markersize=3, color=color,
                 label=f"{name} (90%@{k90}, 95%@{k95})")
    ax1.axhline(90, color="#66717b", linestyle="--", linewidth=1)
    ax1.axhline(95, color="#66717b", linestyle=":", linewidth=1)
    ax1.set_xlabel("Number of Principal Components")
    ax1.set_ylabel("Cumulative Explained Variance (%)")
    ax1.set_title("PCA Dimensionality Analysis", loc="left")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(axis="y", color="#dce2e5", linewidth=0.7)

    # PCA-reduced vs Full-feature 5-fold patient-stratified CV RF
    train_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "train"]
    train_rows = [manifest[i] for i in train_idx]
    patients = sorted({(r["patient_id"], r["diagnosis"]) for r in train_rows})
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = []
    for tr_p, va_p in skf.split(patients, [d for _, d in patients]):
        tr_ids = {patients[i][0] for i in tr_p}
        va_ids = {patients[i][0] for i in va_p}
        folds.append(([i for i in train_idx if manifest[i]["patient_id"] in tr_ids],
                      [i for i in train_idx if manifest[i]["patient_id"] in va_ids]))

    from experiments.random_forest.train import patient_sample_weights
    ks = [5, 10, 15, 20, 30, 40]
    pca_rf = {}
    for feat, X, color in [("CQCC", cqcc_full, "#88461d"), ("MFCC", mfcc_full, "#086a84")]:
        scores = []
        for k in ks:
            y_true, y_pred = [], []
            for tr_i, va_i in folds:
                sc = StandardScaler().fit(X[tr_i])
                xtr, xva = sc.transform(X[tr_i]), sc.transform(X[va_i])
                if k < X.shape[1]:
                    p = PCA(n_components=k, random_state=SEED).fit(xtr)
                    xtr, xva = p.transform(xtr), p.transform(xva)
                sw = patient_sample_weights([manifest[i] for i in tr_i], 1.0)
                clf = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, max_depth=10,
                                             random_state=SEED, n_jobs=1)
                clf.fit(xtr, [manifest[i]["diagnosis"] for i in tr_i], sample_weight=sw)
                y_true.extend(manifest[i]["diagnosis"] for i in va_i)
                y_pred.extend(clf.predict(xva).tolist())
            scores.append(float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)))
        pca_rf[feat] = dict(zip(ks, scores))
        ax2.plot(ks, scores, marker="o", color=color, label=f"RF {feat} (patient-weighted)")
    ax2.set_xlabel("PCA Components Retained (40 = Full)")
    ax2.set_ylabel("5-Fold Patient-Grouped OOF Macro-F1")
    ax2.set_title("Effect of PCA Reduction on Random Forest", loc="left")
    ax2.set_xticks(ks)
    ax2.legend()
    ax2.grid(axis="y", color="#dce2e5", linewidth=0.7)

    fig.savefig(OUT / "pca_dimensionality.png", dpi=160)
    fig.savefig(OUT / "pca_dimensionality.svg", metadata={"Date": None})
    plt.close(fig)
    return {"pca_variance": pca_info, "pca_rf_oof": pca_rf}


def extract_cnn2d_embeddings(manifest):
    ck = torch.load(CNN2D_RESULTS / "v2" / "cqcc_model.pt", map_location="cpu", weights_only=True)
    model = RecordingCNN(len(LABELS), arch=ck["arch"])
    model.load_state_dict(ck["model"])
    model.eval()
    mean, std = ck["mean"], ck["std"]
    embs = []
    with torch.inference_mode():
        for r in manifest:
            with np.load(CACHE / f"{r['recording_name']}.npz") as d:
                mat = d["cqcc"]
            patches, weights = windows(mat, mean, std, pad_mode=ck["pad_mode"])
            owner = torch.zeros(len(weights), dtype=torch.long)
            embs.append(model.pooled_embedding(patches, weights, owner, 1).squeeze(0).numpy())
    return np.stack(embs)


def plot_separability(mfcc_full, manifest):
    y = np.array([LABELS.index(r["diagnosis"]) for r in manifest])
    cnn_emb = extract_cnn2d_embeddings(manifest)
    ast_cache = REPO / "experiments" / "pretrained_2d" / "cache" / "ast_16k_10s.npz"
    ast_data = np.load(ast_cache)
    ast_emb = np.stack([ast_data[r["recording_name"]] for r in manifest])

    # Use official test set for unbiased learned-embedding separability!
    test_mask = np.array([r["official_split"] == "test" for r in manifest])
    y_test = y[test_mask]

    reps = [
        ("Raw MFCC (PCA 2D)", StandardScaler().fit_transform(mfcc_full[test_mask]), "pca"),
        ("Raw MFCC (t-SNE 2D)", StandardScaler().fit_transform(mfcc_full[test_mask]), "tsne"),
        ("2D CNN CQCC v2 Embeddings (t-SNE)", StandardScaler().fit_transform(cnn_emb[test_mask]), "tsne"),
        ("AudioSet AST Embeddings (t-SNE)", StandardScaler().fit_transform(ast_emb[test_mask]), "tsne"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.6), layout="constrained")
    sep_metrics = {}
    for ax, (title, X, method) in zip(axes.flat, reps):
        sil = float(silhouette_score(X, y_test))
        fr = float(fisher_ratio(X, y_test))
        sep_metrics[title] = {"silhouette": sil, "fisher_ratio": fr}
        if method == "pca":
            proj = PCA(n_components=2, random_state=SEED).fit_transform(X)
        else:
            proj = TSNE(n_components=2, perplexity=25, random_state=SEED, init="pca", learning_rate="auto").fit_transform(X)
        for cls_idx, lbl in enumerate(LABELS):
            mask = y_test == cls_idx
            alpha = 0.45 if lbl == "COPD" else 0.92
            size = 24 if lbl == "COPD" else 55
            ax.scatter(proj[mask, 0], proj[mask, 1], c=COLORS[lbl], label=f"{lbl} (n={mask.sum()})",
                       alpha=alpha, s=size, edgecolors="white", linewidths=0.4)
        ax.set_title(f"{title}\nSilhouette={sil:.3f} · Fisher={fr:.3f}", loc="left")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        ax.legend(loc="best", fontsize=8.5)
    fig.suptitle("Class separability analysis on official test recordings (n=373)", fontweight="bold", x=0.01, ha="left")
    fig.savefig(OUT / "class_separability.png", dpi=160)
    fig.savefig(OUT / "class_separability.svg", metadata={"Date": None})
    plt.close(fig)
    return sep_metrics


def plot_shap_rf(cqcc_full, mfcc_full, manifest):
    test_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "test"]
    feat_names = [f"c{i}_mean" for i in range(20)] + [f"c{i}_std" for i in range(20)]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), layout="constrained")
    shap_top = {}

    for ax, feat, X in [
        (axes[0], "cqcc", cqcc_full),
        (axes[1], "mfcc", mfcc_full),
    ]:
        model = joblib.load(REPO / "experiments" / "random_forest" / "results" / f"{feat}_model.joblib")
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X[test_idx])
        # Handle both (N, F, C) and list of C x (N, F)
        if isinstance(sv, list):
            mean_abs = np.stack([np.abs(s).mean(axis=0) for s in sv], axis=1)  # (F, C)
        else:
            mean_abs = np.abs(sv).mean(axis=0)  # (F, C)
        total = mean_abs.sum(axis=1)
        top_idx = np.argsort(total)[-12:]
        shap_top[feat] = [(feat_names[i], float(total[i])) for i in top_idx[::-1]]

        y_pos = np.arange(len(top_idx))
        left = np.zeros(len(top_idx))
        for cls_i, lbl in enumerate(model.classes_):
            vals = mean_abs[top_idx, cls_i]
            ax.barh(y_pos, vals, left=left, color=COLORS[lbl], label=lbl)
            left += vals
        ax.set_yticks(y_pos, [feat_names[i] for i in top_idx])
        ax.set_xlabel("Mean |SHAP value| (impact on predicted probability)")
        ax.set_title(f"SHAP Feature Importance · RF {feat.upper()} (Top 12)", loc="left")
        ax.legend(loc="lower right")
        ax.grid(axis="x", color="#dce2e5", linewidth=0.7)
    fig.suptitle("SHAP TreeExplainer on Official Test Recordings (Random Forest)", fontweight="bold", x=0.01, ha="left")
    fig.savefig(OUT / "shap_random_forest.png", dpi=160)
    fig.savefig(OUT / "shap_random_forest.svg", metadata={"Date": None})
    plt.close(fig)
    return shap_top


def compute_gradcam_v2(model, patches, weights, target_class):
    """Compute Grad-CAM on the last Conv2d layer of CoordConvStatsEncoder."""
    activations, gradients = [], []
    last_conv = model.encoder.conv[8]  # Conv2d(24, 32, 3, padding=1)

    h1 = last_conv.register_forward_hook(lambda _m, _i, o: activations.append(o))
    h2 = last_conv.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0]))
    try:
        model.zero_grad()
        owner = torch.zeros(len(weights), dtype=torch.long)
        logits = model(patches, weights, owner, 1)
        logits[0, target_class].backward()
        act = activations[0].detach()   # (N, 32, 10, 32)
        grad = gradients[0].detach()    # (N, 32, 10, 32)
        w = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * act).sum(dim=1, keepdim=True))  # (N, 1, 10, 32)
        cam = torch.nn.functional.interpolate(cam, size=patches.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1).numpy()
        # Pick the window with highest mean activation
        best_w = int(np.argmax(cam.mean(axis=(1, 2))))
        heat = cam[best_w]
        heat = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1e-8)
        return patches[best_w, 0].detach().numpy(), heat, torch.softmax(logits.detach(), dim=1)[0].numpy()
    finally:
        h1.remove()
        h2.remove()


def plot_gradcam_cnn2d(manifest):
    ck = torch.load(CNN2D_RESULTS / "v2" / "cqcc_model.pt", map_location="cpu", weights_only=True)
    model = RecordingCNN(len(LABELS), arch=ck["arch"])
    model.load_state_dict(ck["model"])
    model.eval()
    mean, std = ck["mean"], ck["std"]

    # Pick 1 correctly classified official-test recording per class
    chosen = {}
    for r in manifest:
        if r["official_split"] != "test" or r["diagnosis"] in chosen:
            continue
        with np.load(CACHE / f"{r['recording_name']}.npz") as d:
            mat = d["cqcc"]
        patches, weights = windows(mat, mean, std, pad_mode=ck["pad_mode"])
        with torch.inference_mode():
            logits = model(patches, weights, torch.zeros(len(weights), dtype=torch.long), 1)
        pred = LABELS[logits.argmax(1).item()]
        if pred == r["diagnosis"]:
            chosen[r["diagnosis"]] = (r, patches, weights)
        if len(chosen) == 3:
            break

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), layout="constrained")
    examples_meta = {}
    for ax, lbl in zip(axes, LABELS):
        r, patches, weights = chosen[lbl]
        spec, heat, probs = compute_gradcam_v2(model, patches, weights, LABELS.index(lbl))
        examples_meta[lbl] = {"recording": r["recording_name"], "probs": {k: float(p) for k, p in zip(LABELS, probs)}}
        ax.imshow(spec, aspect="auto", origin="lower", cmap="Greys", alpha=0.85)
        im = ax.imshow(heat, aspect="auto", origin="lower", cmap="inferno", alpha=0.55, vmin=0, vmax=1)
        ax.set_title(f"True & Pred: {lbl} ({probs[LABELS.index(lbl)]*100:.1f}%)\n{r['recording_name']}", loc="left", fontsize=10)
        ax.set_xlabel("Time frames (4.1 s window)")
        ax.set_ylabel("CQCC index (c0–c19)")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="Grad-CAM importance")
    fig.suptitle("2D CNN (CQCC v2) Grad-CAM explainability across diagnoses", fontweight="bold", x=0.01, ha="left")
    fig.savefig(OUT / "gradcam_cnn2d.png", dpi=160)
    fig.savefig(OUT / "gradcam_cnn2d.svg", metadata={"Date": None})
    plt.close(fig)
    return examples_meta


def main():
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest()
    print("Loading summary features...", flush=True)
    cqcc_m, cqcc_full, mfcc_m, mfcc_full, logmel_m = load_summary_features(manifest)

    print("1/4 Feature correlation analysis...", flush=True)
    corr_stats = plot_correlations(cqcc_m, mfcc_m, logmel_m)

    print("2/4 PCA dimensionality & reduction analysis...", flush=True)
    pca_stats = plot_pca_and_reduction(cqcc_full, mfcc_full, logmel_m, manifest)

    print("3/4 Class separability (PCA/t-SNE + Silhouette & Fisher Ratio)...", flush=True)
    sep_stats = plot_separability(mfcc_full, manifest)

    print("4/4 Explainability (SHAP on Random Forest + Grad-CAM on 2D CNN v2)...", flush=True)
    shap_stats = plot_shap_rf(cqcc_full, mfcc_full, manifest)
    gradcam_stats = plot_gradcam_cnn2d(manifest)

    report = {
        "correlation": corr_stats,
        "dimensionality": pca_stats,
        "separability": sep_stats,
        "shap_top_features": shap_stats,
        "gradcam_examples": gradcam_stats,
    }
    (OUT / "rubric_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Saved all rubric analysis outputs to", OUT, flush=True)


if __name__ == "__main__":
    main()
