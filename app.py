r"""Interactive Streamlit Demo for ICBHI Respiratory Disease Classification.

Run from the repository root:
    .\experiments\cnn_2d\.venv\Scripts\streamlit run app.py
"""

import json
import sys
import tempfile
from pathlib import Path

import joblib
import librosa
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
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

FMAX = float(librosa.cqt_frequencies(CQT_BINS, fmin=FMIN, bins_per_octave=BINS_PER_OCTAVE)[-1])
COLORS = {"COPD": "#086a84", "Healthy": "#2a9d8f", "URTI": "#d97706"}

st.set_page_config(
    page_title="ICBHI Respiratory Disease Detection",
    page_icon="🫁",
    layout="wide",
)


@st.cache_resource
def load_models():
    models = {}

    # 1. Random Forest (CQCC)
    rf_path = REPO / "experiments/random_forest/results/cqcc_model.joblib"
    if rf_path.is_file():
        models["rf_cqcc"] = joblib.load(rf_path)

    # 2. 1D CNN (MFCC)
    c1_path = REPO / "experiments/cnn_1d/results/mfcc_model.pt"
    if c1_path.is_file():
        ck = torch.load(c1_path, map_location="cpu", weights_only=True)
        m = RecordingCNN1D(len(ck["mean"]), len(LABELS))
        m.load_state_dict(ck["model"])
        m.eval()
        models["cnn1d_mfcc"] = (m, ck)

    # 3. 2D CNN v2 (CQCC)
    c2_v2_path = REPO / "experiments/cnn_2d/results/v2/cqcc_model.pt"
    if c2_v2_path.is_file():
        ck = torch.load(c2_v2_path, map_location="cpu", weights_only=True)
        m = RecordingCNN(len(LABELS), arch=ck.get("arch", "v2"))
        m.load_state_dict(ck["model"])
        m.eval()
        models["cnn2d_cqcc_v2"] = (m, ck)

    # 4. 2D CNN 5-Fold Ensemble (MFCC)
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

    # 5. Pretrained MobileNetV3-Small MIL v2 (Log-Mel + Delta + Delta2)
    pre_path = REPO / "experiments/pretrained_2d/results/mobilenetv3_mil_ensemble.pt"
    if pre_path.is_file():
        bundle = torch.load(pre_path, map_location="cpu", weights_only=True)
        fold_models = []
        for fck in bundle["folds"]:
            m = PretrainedMIL2D(len(LABELS), pretrained=False, freeze_stages=4,
                                preserve_freq=bundle.get("preserve_freq", True))
            m.load_state_dict(fck["model"])
            m.eval()
            fold_models.append((m, fck["mean"], fck["std"]))
        models["pretrained_mil_v2"] = (fold_models, bundle)

    return models


@st.cache_data
def get_demo_samples():
    """Pick 1 representative official-test recording per diagnosis."""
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


def predict_all(wav_path, models):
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

    if "pretrained_mil_v2" in models:
        fold_models, _ = models["pretrained_mil_v2"]
        avg_logits = torch.zeros((1, len(LABELS)))
        for m, mean, std in fold_models:
            patches, weights = windows_3ch(spec3, mean, std)
            with torch.inference_mode():
                avg_logits += m(patches, weights, torch.zeros(len(weights), dtype=torch.long), 1) / len(fold_models)
        results["Pretrained MobileNetV3 MIL (Log-Mel+Δ+Δ²)"] = torch.softmax(avg_logits, dim=1)[0].numpy()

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


def main():
    st.title("🫁 ICBHI Respiratory Disease Classification")
    st.caption("Patient-level diagnosis (**COPD**, **Healthy**, **URTI**) from lung auscultation recordings · 23CSE301 Term Project")

    models = load_models()
    samples = get_demo_samples()

    tab1, tab2, tab3, tab4 = st.tabs([
        "🎙️ Live Diagnosis Demo",
        "🔍 Explainability (Grad-CAM & SHAP)",
        "📊 Consolidated Results",
        "🧬 Correlation & Class Separability",
    ])

    # Shared audio selection in sidebar
    with st.sidebar:
        st.header("Audio Input")
        mode = st.radio("Source", ["Built-in ICBHI Test Sample", "Upload WAV File"])
        wav_path, true_label, rec_name = None, None, None
        if mode == "Built-in ICBHI Test Sample":
            choice = st.selectbox("Select test diagnosis sample", list(LABELS))
            row = samples[choice]
            wav_path = RAW_AUDIO / row["audio_file"]
            true_label = row["diagnosis"]
            rec_name = row["recording_name"]
            st.info(f"**Recording:** `{rec_name}`\n\n**Patient ID:** `{row['patient_id']}`\n\n**True Diagnosis:** `{true_label}`")
        else:
            uploaded = st.file_uploader("Upload a lung sound (.wav)", type=["wav"])
            if uploaded is not None:
                tmp = Path(tempfile.gettempdir()) / f"icbhi_upload_{uploaded.name}"
                tmp.write_bytes(uploaded.getvalue())
                wav_path = tmp
                rec_name = uploaded.name

        st.divider()
        st.markdown("**Loaded Saved Models**")
        for k in models:
            st.markdown(f"- `{k}`")

    # TAB 1: Live Diagnosis
    with tab1:
        if wav_path is None or not wav_path.is_file():
            st.warning("Upload a `.wav` file or select a built-in ICBHI test sample from the sidebar.")
        else:
            st.audio(wav_path.read_bytes(), format="audio/wav")
            with st.spinner("Extracting CQCC, MFCC, Log-Mel+Δ+Δ² and running saved models..."):
                mono, logmel, feats, preds = predict_all(wav_path, models)

            # Consensus across neural models
            neural_probs = [p for name, p in preds.items() if "Random Forest" not in name]
            consensus = np.mean(neural_probs, axis=0)
            cons_label = LABELS[int(np.argmax(consensus))]

            c1, c2, c3 = st.columns(3)
            c1.metric("Neural Ensemble Consensus", cons_label, f"{consensus.max()*100:.1f}% confidence")
            c2.metric("Audio Duration", f"{len(mono)/RATE:.1f} s", f"Resampled @ {RATE} Hz")
            c3.metric("Ground Truth", true_label or "Unknown (Uploaded)")

            st.subheader("Per-Model Predictions & Class Probabilities")
            cols = st.columns(len(preds))
            for col, (name, probs) in zip(cols, preds.items()):
                pred_lbl = LABELS[int(np.argmax(probs))]
                col.markdown(f"**{name}**")
                col.markdown(f"Prediction: **`{pred_lbl}`** ({probs.max()*100:.1f}%)")
                for lbl, p in zip(LABELS, probs):
                    col.progress(float(p), text=f"{lbl}: {p*100:.1f}%")

            st.subheader("Audio Waveform & Time-Frequency Representations")
            fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.4), layout="constrained")
            t_axis = np.arange(len(mono)) / RATE
            axes[0].plot(t_axis, mono, color="#086a84", linewidth=0.5)
            axes[0].set_title("Normalized Waveform", loc="left")
            axes[0].set_xlabel("Time (s)")
            axes[0].set_ylabel("Amplitude")

            axes[1].imshow(logmel, aspect="auto", origin="lower", cmap="magma")
            axes[1].set_title("40-Band Log-Mel Spectrogram", loc="left")
            axes[1].set_xlabel("Frames (32 ms hop)")
            axes[1].set_ylabel("Mel band")

            axes[2].imshow(feats["cqcc"], aspect="auto", origin="lower", cmap="coolwarm")
            axes[2].set_title("20-Coeff CQCC Matrix", loc="left")
            axes[2].set_xlabel("Frames (32 ms hop)")
            axes[2].set_ylabel("Cepstral index (c0–c19)")
            st.pyplot(fig)
            plt.close(fig)

    # TAB 2: Explainability
    with tab2:
        st.subheader("Live 2D CNN Grad-CAM on Current Recording")
        if wav_path is not None and wav_path.is_file() and "cnn2d_cqcc_v2" in models:
            m, ck = models["cnn2d_cqcc_v2"]
            spec, heat, pred_idx, probs = live_gradcam(feats["cqcc"], m, ck)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.8), layout="constrained")
            ax1.imshow(spec, aspect="auto", origin="lower", cmap="coolwarm")
            ax1.set_title("Standardized CQCC Window (4.1 s)", loc="left")
            ax1.set_xlabel("Time frames")
            ax1.set_ylabel("CQCC index (c0–c19)")

            ax2.imshow(spec, aspect="auto", origin="lower", cmap="Greys", alpha=0.85)
            im = ax2.imshow(heat, aspect="auto", origin="lower", cmap="inferno", alpha=0.55, vmin=0, vmax=1)
            ax2.set_title(f"Grad-CAM for Predicted: {LABELS[pred_idx]} ({probs[pred_idx]*100:.1f}%)", loc="left")
            ax2.set_xlabel("Time frames")
            ax2.set_ylabel("CQCC index (c0–c19)")
            fig.colorbar(im, ax=ax2, label="Importance")
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Bright regions indicate the time segments and cepstral coefficients that contributed most strongly to the 2D CNN's decision.")

        st.divider()
        st.subheader("SHAP TreeExplainer (Random Forest) & Cross-Diagnosis Grad-CAM")
        col_a, col_b = st.columns(2)
        shap_img = REPO / "reports/rubric_analysis/shap_random_forest.png"
        gcam_img = REPO / "reports/rubric_analysis/gradcam_cnn2d.png"
        if shap_img.is_file():
            col_a.image(str(shap_img), caption="SHAP global feature importance (top 12 CQCC & MFCC summary features)", use_container_width=True)
        if gcam_img.is_file():
            col_b.image(str(gcam_img), caption="2D CNN CQCC v2 Grad-CAM across COPD, Healthy, and URTI test examples", use_container_width=True)

    # TAB 3: Consolidated Results
    with tab3:
        st.subheader("Consolidated Model Performance (Train/OOF · Official Test · Unseen Patients)")
        summary_rows = [
            {"Model": "Always COPD (Baseline)", "Features": "—", "OOF / Val F1": "0.3223", "Official Test F1": 0.3223, "Unseen Test F1": 0.3219, "Recall (COPD / Healthy / URTI)": "349/349 · 0/17 · 0/7"},
            {"Model": "Random Forest (Patient-Weighted)", "Features": "CQCC (40-dim)", "OOF / Val F1": "0.4228 (OOF)", "Official Test F1": 0.4435, "Unseen Test F1": 0.4432, "Recall (COPD / Healthy / URTI)": "349/349 · 1/17 · 1/7"},
            {"Model": "Random Forest (Patient-Weighted)", "Features": "MFCC (40-dim)", "OOF / Val F1": "0.3928 (OOF)", "Official Test F1": 0.3231, "Unseen Test F1": 0.3228, "Recall (COPD / Healthy / URTI)": "349/349 · 0/17 · 0/7"},
            {"Model": "1D CNN", "Features": "CQCC (seq)", "OOF / Val F1": "0.5454 (Val)", "Official Test F1": 0.5222, "Unseen Test F1": 0.5275, "Recall (COPD / Healthy / URTI)": "340/349 · 7/17 · 1/7"},
            {"Model": "1D CNN", "Features": "MFCC (seq)", "OOF / Val F1": "0.4494 (Val)", "Official Test F1": 0.5463, "Unseen Test F1": 0.5459, "Recall (COPD / Healthy / URTI)": "336/349 · 8/17 · 2/7"},
            {"Model": "2D CNN v2 (CoordConv+Stats+Aug)", "Features": "CQCC (2D)", "OOF / Val F1": "0.4936 (Val)", "Official Test F1": 0.5934, "Unseen Test F1": 0.5933, "Recall (COPD / Healthy / URTI)": "347/349 · 10/17 · 1/7"},
            {"Model": "2D CNN 5-Fold v2 Ensemble", "Features": "MFCC (2D)", "OOF / Val F1": "0.7122 (OOF)", "Official Test F1": 0.5887, "Unseen Test F1": 0.5883, "Recall (COPD / Healthy / URTI)": "334/349 · 7/17 · 4/7"},
            {"Model": "Pretrained MobileNetV3 MIL v2", "Features": "Log-Mel+Δ+Δ²", "OOF / Val F1": "0.6445 (OOF)", "Official Test F1": 0.5505, "Unseen Test F1": 0.5500, "Recall (COPD / Healthy / URTI)": "322/349 · 9/17 · 2/7"},
            {"Model": "AudioSet-Pretrained AST", "Features": "16 kHz AudioSet", "OOF / Val F1": "0.8002 (OOF)", "Official Test F1": 0.5951, "Unseen Test F1": 0.5951, "Recall (COPD / Healthy / URTI)": "346/349 · 9/17 · 2/7"},
            {"Model": "OOF-Weighted Multi-Rep Fusion", "Features": "0.5 AST + 0.4 MFCC + 0.1 CQCC", "OOF / Val F1": "0.8148 (OOF)", "Official Test F1": 0.5986, "Unseen Test F1": 0.5985, "Recall (COPD / Healthy / URTI)": "346/349 · 9/17 · 2/7"},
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
            (c3, REPO / "experiments/cnn_2d/results/figures/stage_progression.png", "2D CNN Stage Progression"),
            (c4, REPO / "experiments/pretrained_2d/results/figures/transfer_progression.png", "Transfer Learning & Fusion Progression"),
        ]:
            if path.is_file():
                col.image(str(path), caption=cap, use_container_width=True)

    # TAB 4: Correlation, Dimensionality & Separability
    with tab4:
        st.subheader("Dataset Overview, Feature Correlation & Class Separability")
        for path, cap in [
            (REPO / "comparison/figures/dataset_overview.png", "ICBHI 3-Class Imbalance & Stethoscope Confounding"),
            (REPO / "reports/rubric_analysis/correlation_matrices.png", "Feature Correlation: Post-DCT MFCC/CQCC vs Pre-DCT Log-Mel"),
            (REPO / "reports/rubric_analysis/pca_dimensionality.png", "PCA Explained Variance & PCA-Reduced Random Forest"),
            (REPO / "reports/rubric_analysis/class_separability.png", "Class Separability: Raw MFCC vs 2D CNN v2 vs AudioSet AST Embeddings"),
        ]:
            if path.is_file():
                st.image(str(path), caption=cap, use_container_width=True)

        metrics_path = REPO / "reports/rubric_analysis/rubric_metrics.json"
        if metrics_path.is_file():
            with st.expander("View Raw Quantitative Metrics (Correlation, PCA, Silhouette, Fisher Ratio, Top SHAP)"):
                st.json(json.loads(metrics_path.read_text()))


if __name__ == "__main__":
    main()
