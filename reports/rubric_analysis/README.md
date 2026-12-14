# 23CSE301 Rubric Analysis: Correlation, Dimensionality, Class Separability & Explainability

Run `python scripts/rubric_analysis.py` from the repository root to regenerate the figures for the shared 851-recording ICBHI cohort. The [analysis script](../../scripts/rubric_analysis.py) saves quantitative results in [rubric_metrics.json](rubric_metrics.json).

---

## 1. Feature Correlation Analysis (Component 5)

- **Raw 40-band Log-Mel (pre-DCT):** mean off-diagonal `|r| = 0.856` — neighboring frequency bands are heavily redundant.
- **CQCC (20 coeffs, post-DCT):** mean `|r| = 0.269`.
- **MFCC (20 coeffs, post-DCT):** mean `|r| = 0.166` — the Type-II DCT decorrelates spectral bands by **>5×**.

---

## 2. Dimensionality Analysis & PCA Reduction (Component 5)

- **Variance concentration:** Raw 40-band Log-Mel retains **90% variance in just 2 PCs** (95% in 3 PCs), whereas decorrelated 40-dim `mean+std` MFCC/CQCC spread variance across **20–22 PCs** (90%) and **27–29 PCs** (95%).
- **PCA impact on Random Forest (5-fold patient-grouped OOF):** Compressing 40-dim summaries to **10 PCA components** raised OOF macro-F1 from **0.418 → 0.542** (CQCC) and **0.354 → 0.552** (MFCC) by suppressing noisy dimensions on the small 61-patient cohort.

---

## 3. Class Separability Analysis (Component 4)

Evaluated on all **373 official test recordings**:

| Representation | Silhouette Score | Fisher Discriminant Ratio (`tr(S_B) / tr(S_W)`) |
|---|---:|---:|
| Raw MFCC summaries (40-dim) | `-0.110` | `0.014` |
| AudioSet AST embeddings (1536-dim, zero-shot) | `+0.011` | `0.040` (**2.7×** raw) |
| 2D CNN `cqcc_v2` embeddings (320-dim, learned) | **`+0.094`** | **`0.043`** (**3.0×** raw) |

Raw acoustic summaries show negative Silhouette (`-0.110`) due to severe class overlap and stethoscope variance; both AudioSet AST and our trained 2D CNN `v2` push Silhouette positive and nearly triple the Fisher separability ratio.

---

## 4. Explainability: SHAP & 2D CNN Grad-CAM (Component 6)

### SHAP TreeExplainer (Random Forest)

- For **both** CQCC and MFCC Random Forests, the strongest SHAP drivers are **temporal standard deviations of low-to-mid cepstral coefficients** (`c4_std`, `c6_std`, `c3_std`, `c1_std`) rather than overall loudness (`c0_mean`).
- **Clinical interpretation:** Temporal variability across a recording captures adventitious respiratory events (intermittent crackles, expiratory wheezes, and breath-cycle spectral shifts) better than static mean energy.

### 2D CNN Grad-CAM (`cqcc_v2`)

- Highlights the exact time frames and cepstral bands (`c0`–`c19`) driving correctly classified official-test predictions for **COPD** (`104_1b1_Al_sc_Litt3200`, 90.5%), **Healthy** (`126_1b1_Al_sc_Meditron`, 77.7%), and **URTI** (`101_1b1_Pr_sc_Meditron`, 66.2%).
