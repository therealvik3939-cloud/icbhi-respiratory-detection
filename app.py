r"""Streamlit demo for ICBHI respiratory disease classification.

Launch from the repository root:
    .\run_app.bat
"""

import json
import sys
import tempfile
from pathlib import Path

import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "cnn_2d"))

from cohort import LABELS, RAW_AUDIO, read_manifest
from features import BINS_PER_OCTAVE, CQT_BINS, FMIN, HOP, RATE, extract, normalized_audio
from model import RecordingCNN, windows
from experiments.cnn_1d.model import RecordingCNN1D, windows as windows_1d
from experiments.pretrained_2d.model import PretrainedMIL2D, to_3ch_spectrogram, windows_3ch
from experiments.pretrained_2d.train_ast import ASTHead, MODEL_ID as AST_MODEL_ID, load_centered_10s

FMAX = float(librosa.cqt_frequencies(CQT_BINS, fmin=FMIN, bins_per_octave=BINS_PER_OCTAVE)[-1])
COLORS = {"COPD": "#1f5a73", "Healthy": "#2a7f62", "URTI": "#b45309"}

st.set_page_config(
    page_title="ICBHI Respiratory Disease Classification",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1180px; }
        h1 { font-size: 1.75rem; font-weight: 600; letter-spacing: -0.01em; margin-bottom: 0.25rem; }
        h2, h3 { font-weight: 600; letter-spacing: -0.01em; }
        [data-testid="stMetricValue"] { font-size: 1.45rem; font-weight: 600; }
        [data-testid="stMetricLabel"] { font-size: 0.85rem; color: #55606e; }
        .stTabs [data-baseweb="tab-list"] { gap: 1.5rem; border-bottom: 1px solid #e2e8f0; }
        .stTabs [data-baseweb="tab"] { padding: 0.5rem 0.25rem; font-weight: 500; }
        #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models():
    models = {}

    rf_path = REPO / "experiments/random_forest/results/cqcc_model.joblib"
    if rf_path.is_file():
        models["rf_cqcc"] = joblib.load(rf_path)

    c1_path = REPO / "experiments/cnn_1d/results/mfcc_model.pt"
    if c1_path.is_file():
        ck = torch.load(c1_path, map_location="cpu", weights_only=True)
        m = RecordingCNN1D(len(ck["mean"]), len(LABELS))
        m.load_state_dict(ck["model"])
        m.eval()
        models["cnn1d_mfcc"] = (m, ck)

    c2_v2_path = REPO / "experiments/cnn_2d/results/v2/cqcc_model.pt"
    if c2_v2_path.is_file():
        ck = torch.load(c2_v2_path, map_location="cpu", weights_only=True)
        m = RecordingCNN(len(LABELS), arch=ck.get("arch", "v2"))
        m.load_state_dict(ck["model"])
        m.eval()
        models["cnn2d_cqcc_v2"] = (m, ck)

    c2_ens_path = REPO / "experiments/cnn_2d/results/ensemble/mfcc_ensemble.pt"
    if c2_ens_path.is_file():
        bundle = torch.load(c2_ens_path, map_location="cpu", weights_only=True)
        fold_models = []
        for fck in bundle["folds"]:
            m = RecordingCNN(len(LABELS), arch=bundle["arch"])
            m.load_state_dict(fck["model"])
            m.eval()
            fold_models.append((m, fck["mean"], fck["std"]))
        models["cnn2d_mfcc_5fold"] = (fold_models, bundle)

    c2_cqcc_ens_path = REPO / "experiments/cnn_2d/results/ensemble/cqcc_ensemble.pt"
    if c2_cqcc_ens_path.is_file():
        bundle = torch.load(c2_cqcc_ens_path, map_location="cpu", weights_only=True)
        fold_models = []
        for fck in bundle["folds"]:
            m = RecordingCNN(len(LABELS), arch=bundle["arch"])
            m.load_state_dict(fck["model"])
            m.eval()
            fold_models.append((m, fck["mean"], fck["std"]))
        models["cnn2d_cqcc_5fold"] = (fold_models, bundle)

    ast_path = REPO / "experiments/pretrained_2d/results/ast/ast_mil_ensemble.pt"
    if ast_path.is_file():
        bundle = torch.load(ast_path, map_location="cpu", weights_only=True)
        fold_models = []
        in_dim = bundle["folds"][0]["mean"].shape[1]
        for fck in bundle["folds"]:
            m = ASTHead(in_dim, len(LABELS))
            m.load_state_dict(fck["model"])
            m.eval()
            fold_models.append((m, fck["mean"], fck["std"]))
        models["ast_audioset"] = (fold_models, bundle)

    pre_path = REPO / "experiments/pretrained_2d/results/mobilenetv3_mil_ensemble.pt"
    if pre_path.is_file():
        bundle = torch.load(pre_path, map_location="cpu", weights_only=True)
        fold_models = []
        for fck in bundle["folds"]:
            m = PretrainedMIL2D(
                len(LABELS),
                pretrained=False,
                freeze_stages=4,
                preserve_freq=bundle.get("preserve_freq", True),
            )
            m.load_state_dict(fck["model"])
            m.eval()
            fold_models.append((m, fck["mean"], fck["std"]))
        models["pretrained_mil_v2"] = (fold_models, bundle)

    return models


@st.cache_data
def get_demo_samples():
    manifest = read_manifest()
    samples = {}
    rubric_file = REPO / "reports/rubric_analysis/rubric_metrics.json"
    preferred = {}
    if rubric_file.is_file():
        data = json.loads(rubric_file.read_text())
        for lbl, info in data.get("gradcam_examples", {}).items():
            preferred[lbl] = info["recording"]
    for r in manifest:
        if r["official_split"] != "test":
            continue
        lbl = r["diagnosis"]
        if lbl in preferred and r["recording_name"] == preferred[lbl]:
            samples[lbl] = r
    for r in manifest:
        if r["official_split"] == "test" and r["diagnosis"] not in samples:
            samples[r["diagnosis"]] = r
    return samples


def compute_logmel(wav_path):
    mono = normalized_audio(wav_path)
    mel = librosa.feature.melspectrogram(
        y=mono, sr=RATE, n_fft=256, hop_length=HOP, n_mels=40, fmin=FMIN, fmax=FMAX,
    )
    return mono, np.log(np.maximum(mel, 1e-10)).astype("float32")


@st.cache_resource
def load_ast_backbone():
    from transformers import ASTModel, AutoFeatureExtractor
    fe = AutoFeatureExtractor.from_pretrained(AST_MODEL_ID)
    ast = ASTModel.from_pretrained(AST_MODEL_ID)
    ast.eval()
    return fe, ast


@st.cache_data
def load_ast_cache():
    cache_path = REPO / "experiments/pretrained_2d/cache/ast_16k_10s.npz"
    if not cache_path.is_file():
        return {}
    with np.load(cache_path) as data:
        return {k: data[k] for k in data.files}


def get_ast_embedding(wav_path, rec_name=None):
    if rec_name:
        rec_stem = Path(rec_name).stem
        cache = load_ast_cache()
        if rec_stem in cache:
            return cache[rec_stem]
    fe, ast = load_ast_backbone()
    wav_16k = load_centered_10s(wav_path)
    inputs = fe([wav_16k], sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        out = ast(**inputs)
        cls_vec = out.pooler_output
        mean_vec = out.last_hidden_state[:, 2:].mean(dim=1)
        return torch.cat((cls_vec, mean_vec), dim=1).squeeze(0).numpy().astype("float32")


def predict_all(wav_path, models, rec_name=None):
    feats = extract(wav_path)
    mono, logmel = compute_logmel(wav_path)
    spec3 = to_3ch_spectrogram(logmel)
    results = {}

    if "rf_cqcc" in models:
        c = feats["cqcc"]
        vec = np.concatenate((c.mean(axis=1, dtype=np.float64), c.std(axis=1, dtype=np.float64)))[None, :]
        rf = models["rf_cqcc"]
        probs_raw = rf.predict_proba(vec)[0]
        class_map = {cls: float(p) for cls, p in zip(rf.classes_, probs_raw)}
        results["Random Forest (CQCC)"] = np.array([class_map[lbl] for lbl in LABELS])

    if "cnn1d_mfcc" in models:
        m, ck = models["cnn1d_mfcc"]
        patches, weights = windows_1d(feats["mfcc"], ck["mean"], ck["std"])
        with torch.inference_mode():
            logits = m(patches, weights, torch.zeros(len(weights), dtype=torch.long), 1)
        results["1D CNN (MFCC)"] = torch.softmax(logits, dim=1)[0].numpy()

    if "cnn2d_cqcc_v2" in models:
        m, ck = models["cnn2d_cqcc_v2"]
        patches, weights = windows(feats["cqcc"], ck["mean"], ck["std"], pad_mode=ck.get("pad_mode", "zero"))
        with torch.inference_mode():
            logits = m(patches, weights, torch.zeros(len(weights), dtype=torch.long), 1)
        results["2D CNN v2 (CQCC)"] = torch.softmax(logits, dim=1)[0].numpy()

    if "cnn2d_mfcc_5fold" in models:
        fold_models, bundle = models["cnn2d_mfcc_5fold"]
        avg_logits = torch.zeros((1, len(LABELS)))
        for m, mean, std in fold_models:
            patches, weights = windows(feats["mfcc"], mean, std, pad_mode=bundle.get("pad_mode", "zero"))
            with torch.inference_mode():
                avg_logits += m(patches, weights, torch.zeros(len(weights), dtype=torch.long), 1) / len(fold_models)
        results["2D CNN 5-Fold (MFCC)"] = torch.softmax(avg_logits, dim=1)[0].numpy()

    if "cnn2d_cqcc_5fold" in models:
        fold_models, bundle = models["cnn2d_cqcc_5fold"]
        avg_logits = torch.zeros((1, len(LABELS)))
        for m, mean, std in fold_models:
            patches, weights = windows(feats["cqcc"], mean, std, pad_mode=bundle.get("pad_mode", "zero"))
            with torch.inference_mode():
                avg_logits += m(patches, weights, torch.zeros(len(weights), dtype=torch.long), 1) / len(fold_models)
        results["2D CNN 5-Fold (CQCC)"] = torch.softmax(avg_logits, dim=1)[0].numpy()

    if "pretrained_mil_v2" in models:
        fold_models, _ = models["pretrained_mil_v2"]
        avg_logits = torch.zeros((1, len(LABELS)))
        for m, mean, std in fold_models:
            patches, weights = windows_3ch(spec3, mean, std)
            with torch.inference_mode():
                avg_logits += m(patches, weights, torch.zeros(len(weights), dtype=torch.long), 1) / len(fold_models)
        results["Pretrained MobileNetV3 MIL"] = torch.softmax(avg_logits, dim=1)[0].numpy()

    if "ast_audioset" in models:
        emb = get_ast_embedding(wav_path, rec_name=rec_name)
        fold_models, _ = models["ast_audioset"]
        avg_logits = torch.zeros((1, len(LABELS)))
        for m, mean, std in fold_models:
            xt = torch.from_numpy(((emb[None, :] - mean.numpy()) / std.numpy()).astype("float32"))
            with torch.inference_mode():
                avg_logits += m(xt) / len(fold_models)
        results["AudioSet AST (5-Fold)"] = torch.softmax(avg_logits, dim=1)[0].numpy()

    if all(k in results for k in ("AudioSet AST (5-Fold)", "2D CNN 5-Fold (MFCC)", "2D CNN 5-Fold (CQCC)")):
        results["OOF-Weighted Fusion"] = (
            0.5 * results["AudioSet AST (5-Fold)"]
            + 0.4 * results["2D CNN 5-Fold (MFCC)"]
            + 0.1 * results["2D CNN 5-Fold (CQCC)"]
        )

    return mono, logmel, feats, results


def live_gradcam(cqcc_mat, model, ck):
    patches, weights = windows(cqcc_mat, ck["mean"], ck["std"], pad_mode=ck.get("pad_mode", "zero"))
    activations, gradients = [], []
    last_conv = model.encoder.conv[8]
    h1 = last_conv.register_forward_hook(lambda _m, _i, o: activations.append(o))
    h2 = last_conv.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0]))
    try:
        model.zero_grad()
        logits = model(patches, weights, torch.zeros(len(weights), dtype=torch.long), 1)
        pred_idx = int(logits.argmax(1).item())
        logits[0, pred_idx].backward()
        act, grad = activations[0].detach(), gradients[0].detach()
        w = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * act).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=patches.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1).numpy()
        best_w = int(np.argmax(cam.mean(axis=(1, 2))))
        heat = cam[best_w]
        heat = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1e-8)
        probs = torch.softmax(logits.detach(), dim=1)[0].numpy()
        return patches[best_w, 0].detach().numpy(), heat, pred_idx, probs
    finally:
        h1.remove()
        h2.remove()


def plot_probability_bars(preds):
    names = list(preds.keys())
    probs = np.array([preds[n] for n in names])
    fig, ax = plt.subplots(figsize=(8.6, 3.1), layout="constrained")
    y = np.arange(len(names))
    left = np.zeros(len(names))
    for i, lbl in enumerate(LABELS):
        vals = probs[:, i] * 100
        ax.barh(y, vals, left=left, height=0.55, color=COLORS[lbl], label=lbl)
        for row_idx, v in enumerate(vals):
            if v >= 12:
                ax.text(left[row_idx] + v / 2, row_idx, f"{v:.0f}%",
                        ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        left += vals
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Predicted Probability (%)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    return fig


def main():
    st.title("ICBHI Respiratory Disease Classification")
    st.caption("Recording-level diagnosis (COPD, Healthy, URTI) from lung auscultation audio  |  23CSE301 Term Project")

    models = load_models()
    samples = get_demo_samples()

    with st.sidebar:
        st.subheader("Audio Input")
        mode = st.radio("Source", ["ICBHI Test Sample", "Upload WAV File"], label_visibility="collapsed")
        wav_path, true_label, rec_name = None, None, None
        if mode == "ICBHI Test Sample":
            choice = st.selectbox("Diagnosis sample", list(LABELS))
            row = samples[choice]
            wav_path = RAW_AUDIO / row["audio_file"]
            true_label = row["diagnosis"]
            rec_name = row["recording_name"]
            st.markdown(
                f"**Recording:** `{rec_name}`  \n"
                f"**Patient ID:** `{row['patient_id']}`  \n"
                f"**Ground Truth:** `{true_label}`"
            )
        else:
            uploaded = st.file_uploader("Select a WAV recording", type=["wav"])
            if uploaded is not None:
                tmp = Path(tempfile.gettempdir()) / f"icbhi_upload_{uploaded.name}"
                tmp.write_bytes(uploaded.getvalue())
                wav_path = tmp
                rec_name = uploaded.name

        st.divider()
        st.caption(f"Loaded checkpoints: {len(models)} saved models")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Diagnosis Demo",
        "Explainability",
        "Model Comparison",
        "Data & Separability",
    ])

    feats = None

    with tab1:
        if wav_path is None or not wav_path.is_file():
            st.info("Select an ICBHI test sample or upload a WAV file from the sidebar to run inference.")
        else:
            with st.spinner("Running feature extraction and inference..."):
                mono, logmel, feats, preds = predict_all(wav_path, models, rec_name=rec_name)

            if "OOF-Weighted Fusion" in preds:
                final_probs = preds["OOF-Weighted Fusion"]
                final_title = "OOF-Weighted Fusion (0.5 AST + 0.4 MFCC + 0.1 CQCC)"
            else:
                neural_probs = [p for name, p in preds.items() if "Random Forest" not in name]
                final_probs = np.mean(neural_probs, axis=0)
                final_title = "Neural Ensemble"
            cons_label = LABELS[int(np.argmax(final_probs))]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Final Prediction", cons_label, help=final_title)
            c2.metric("Confidence", f"{final_probs.max() * 100:.1f}%")
            c3.metric("Ground Truth", true_label or "Unlabeled")
            c4.metric("Duration", f"{len(mono) / RATE:.1f} s ({RATE} Hz)")

            st.audio(wav_path.read_bytes(), format="audio/wav")

            st.subheader("Model Predictions")
            col_chart, col_table = st.columns([1.45, 1.0])
            with col_chart:
                fig_p = plot_probability_bars(preds)
                st.pyplot(fig_p)
                plt.close(fig_p)
            with col_table:
                pred_rows = [
                    {
                        "Model": name,
                        "Prediction": LABELS[int(np.argmax(p))],
                        "COPD": f"{p[0] * 100:.1f}%",
                        "Healthy": f"{p[1] * 100:.1f}%",
                        "URTI": f"{p[2] * 100:.1f}%",
                    }
                    for name, p in preds.items()
                ]
                st.dataframe(pred_rows, use_container_width=True, hide_index=True)

            st.subheader("Signal & Feature Representations")
            fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.1), layout="constrained")
            t_axis = np.arange(len(mono)) / RATE
            axes[0].plot(t_axis, mono, color="#1f5a73", linewidth=0.5)
            axes[0].set_title("Normalized Waveform", loc="left", fontsize=11)
            axes[0].set_xlabel("Time (s)")
            axes[0].set_ylabel("Amplitude")

            axes[1].imshow(logmel, aspect="auto", origin="lower", cmap="magma")
            axes[1].set_title("Log-Mel Spectrogram (40 bands)", loc="left", fontsize=11)
            axes[1].set_xlabel("Frames (32 ms hop)")
            axes[1].set_ylabel("Mel band")

            axes[2].imshow(feats["cqcc"], aspect="auto", origin="lower", cmap="coolwarm")
            axes[2].set_title("CQCC Matrix (20 coefficients)", loc="left", fontsize=11)
            axes[2].set_xlabel("Frames (32 ms hop)")
            axes[2].set_ylabel("Coefficient")
            st.pyplot(fig)
            plt.close(fig)

    with tab2:
        st.subheader("Live 2D CNN Grad-CAM (CQCC v2)")
        if feats is not None and "cnn2d_cqcc_v2" in models:
            m, ck = models["cnn2d_cqcc_v2"]
            spec, heat, pred_idx, probs = live_gradcam(feats["cqcc"], m, ck)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.5), layout="constrained")
            ax1.imshow(spec, aspect="auto", origin="lower", cmap="coolwarm")
            ax1.set_title("Standardized CQCC Window (4.1 s)", loc="left", fontsize=11)
            ax1.set_xlabel("Time frames")
            ax1.set_ylabel("CQCC index (c0-c19)")

            ax2.imshow(spec, aspect="auto", origin="lower", cmap="Greys", alpha=0.85)
            im = ax2.imshow(heat, aspect="auto", origin="lower", cmap="inferno", alpha=0.55, vmin=0, vmax=1)
            ax2.set_title(f"Grad-CAM Overlay  |  Predicted: {LABELS[pred_idx]} ({probs[pred_idx] * 100:.1f}%)",
                          loc="left", fontsize=11)
            ax2.set_xlabel("Time frames")
            ax2.set_ylabel("CQCC index (c0-c19)")
            fig.colorbar(im, ax=ax2, label="Importance")
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Highlighted regions show the time intervals and cepstral coefficients that drove the 2D CNN prediction.")

        st.divider()
        st.subheader("Global Explainability: SHAP (Random Forest) & Cross-Diagnosis Grad-CAM")
        col_a, col_b = st.columns(2)
        shap_img = REPO / "reports/rubric_analysis/shap_random_forest.png"
        gcam_img = REPO / "reports/rubric_analysis/gradcam_cnn2d.png"
        if shap_img.is_file():
            col_a.image(str(shap_img), caption="SHAP TreeExplainer feature importance (top 12 CQCC & MFCC summaries)", use_container_width=True)
        if gcam_img.is_file():
            col_b.image(str(gcam_img), caption="2D CNN CQCC v2 Grad-CAM across COPD, Healthy, and URTI test cases", use_container_width=True)

    with tab3:
        st.subheader("Consolidated Evaluation Results")
        summary_rows = [
            {"Model": "Always COPD (Baseline)", "Features": "None", "OOF / Val F1": "0.3223", "Official Test F1": 0.3223, "Unseen Test F1": 0.3219, "Recall (COPD / Healthy / URTI)": "349/349, 0/17, 0/7"},
            {"Model": "Random Forest (Patient-Weighted)", "Features": "CQCC (40-dim)", "OOF / Val F1": "0.4228 (OOF)", "Official Test F1": 0.4435, "Unseen Test F1": 0.4432, "Recall (COPD / Healthy / URTI)": "349/349, 1/17, 1/7"},
            {"Model": "Random Forest (Patient-Weighted)", "Features": "MFCC (40-dim)", "OOF / Val F1": "0.3928 (OOF)", "Official Test F1": 0.3231, "Unseen Test F1": 0.3228, "Recall (COPD / Healthy / URTI)": "349/349, 0/17, 0/7"},
            {"Model": "1D CNN", "Features": "CQCC (sequence)", "OOF / Val F1": "0.5454 (Val)", "Official Test F1": 0.5222, "Unseen Test F1": 0.5275, "Recall (COPD / Healthy / URTI)": "340/349, 7/17, 1/7"},
            {"Model": "1D CNN", "Features": "MFCC (sequence)", "OOF / Val F1": "0.4494 (Val)", "Official Test F1": 0.5463, "Unseen Test F1": 0.5459, "Recall (COPD / Healthy / URTI)": "336/349, 8/17, 2/7"},
            {"Model": "2D CNN v2 (CoordConv + Stats + Aug)", "Features": "CQCC (2D)", "OOF / Val F1": "0.4936 (Val)", "Official Test F1": 0.5934, "Unseen Test F1": 0.5933, "Recall (COPD / Healthy / URTI)": "347/349, 10/17, 1/7"},
            {"Model": "2D CNN 5-Fold v2 Ensemble", "Features": "MFCC (2D)", "OOF / Val F1": "0.7122 (OOF)", "Official Test F1": 0.5887, "Unseen Test F1": 0.5883, "Recall (COPD / Healthy / URTI)": "334/349, 7/17, 4/7"},
            {"Model": "Pretrained MobileNetV3 MIL v2", "Features": "Log-Mel + Delta + Delta2", "OOF / Val F1": "0.6445 (OOF)", "Official Test F1": 0.5505, "Unseen Test F1": 0.5500, "Recall (COPD / Healthy / URTI)": "322/349, 9/17, 2/7"},
            {"Model": "AudioSet-Pretrained AST", "Features": "16 kHz AudioSet", "OOF / Val F1": "0.8002 (OOF)", "Official Test F1": 0.5951, "Unseen Test F1": 0.5951, "Recall (COPD / Healthy / URTI)": "346/349, 9/17, 2/7"},
            {"Model": "OOF-Weighted Multi-Rep Fusion", "Features": "0.5 AST + 0.4 MFCC + 0.1 CQCC", "OOF / Val F1": "0.8148 (OOF)", "Official Test F1": 0.5986, "Unseen Test F1": 0.5985, "Recall (COPD / Healthy / URTI)": "346/349, 9/17, 2/7"},
        ]
        st.dataframe(summary_rows, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        for col, path, cap in [
            (c1, REPO / "comparison/figures/all_models_macro_f1.png", "Cross-Model Macro-F1 Comparison"),
            (c2, REPO / "comparison/figures/all_models_recall_heatmap.png", "Per-Class Recall & Macro-F1 Heatmap"),
        ]:
            if path.is_file():
                col.image(str(path), caption=cap, use_container_width=True)

        c3, c4 = st.columns(2)
        for col, path, cap in [
            (c3, REPO / "experiments/cnn_2d/results/figures/stage_progression.png", "2D CNN Improvement Progression"),
            (c4, REPO / "experiments/pretrained_2d/results/figures/transfer_progression.png", "Transfer Learning & Fusion Progression"),
        ]:
            if path.is_file():
                col.image(str(path), caption=cap, use_container_width=True)

    with tab4:
        st.subheader("Dataset Overview, Correlation & Class Separability")
        c1, c2 = st.columns(2)
        for col, path, cap in [
            (c1, REPO / "comparison/figures/dataset_overview.png", "ICBHI Class Imbalance & Stethoscope Confounding"),
            (c2, REPO / "reports/rubric_analysis/pca_dimensionality.png", "PCA Explained Variance & PCA-Reduced Random Forest"),
        ]:
            if path.is_file():
                col.image(str(path), caption=cap, use_container_width=True)

        for path, cap in [
            (REPO / "reports/rubric_analysis/correlation_matrices.png", "Feature Correlation: Post-DCT MFCC/CQCC vs Pre-DCT Log-Mel"),
            (REPO / "reports/rubric_analysis/class_separability.png", "Class Separability: Raw MFCC vs 2D CNN v2 vs AudioSet AST Embeddings"),
        ]:
            if path.is_file():
                st.image(str(path), caption=cap, use_container_width=True)

        metrics_path = REPO / "reports/rubric_analysis/rubric_metrics.json"
        if metrics_path.is_file():
            with st.expander("Quantitative Analysis Metrics (JSON)"):
                st.json(json.loads(metrics_path.read_text()))


if __name__ == "__main__":
    main()
