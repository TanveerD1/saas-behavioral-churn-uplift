# SaaS Behavioral Churn & Uplift Modeling

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/saas-behavioral-churn-uplift/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/saas-behavioral-churn-uplift](https://github.com/TanveerD1/saas-behavioral-churn-uplift)

**Causal Retention Targeting, Cognitive-Friction Survival Analysis, and SHAP Churn Diagnostics for B2B SaaS, EdTech, and Subscription Teams**

---

## Business Problem

Most retention teams target the **highest churn-probability accounts** with discounts, concierge calls, or automated nudges. This wastes **35–60% of retention budget** on two unprofitable segments:

- **Lost Causes:** Accounts already too disengaged to rescue, regardless of outreach.
- **Sure Things / Sleeping Dogs:** Healthy customers who would renew anyway—or power users irritated into churning by unsolicited prompts.

To maximize ROI, product and growth leaders must optimize for **incremental retention lift** (*Persuadables*), not raw churn risk.

---

## Behavioral & Statistical Methodology

1. **Survival Analysis (`lifelines` Kaplan-Meier):** Estimates 180-day retention trajectories segmented by first-session **cognitive friction** (tab switching, time-to-first-value, and early support friction).
2. **Churn Prediction + Explainability (`XGBoost` + `SHAP`):** Trains a regularized gradient-boosted churn model and computes global SHAP attributions to isolate the exact behavioral triggers driving defection.
3. **Two-Model Uplift Modeling (T-Learner):** Trains separate retention models for Treated and Control cohorts to estimate Individual Treatment Effect:
   $$\hat{\tau}(x) = P(\text{Retain} \mid \text{Nudge}, x) - P(\text{Retain} \mid \text{Control}, x)$$
   Classifies every account into four actionable quadrants: **Persuadables**, **Sure Things**, **Lost Causes**, and **Sleeping Dogs**.

---

## Simulated ROI Results

Evaluated on 10,000 synthetic subscription accounts over a 180-day horizon ($18 nudge/incentive cost per targeted account):

- **Survival Separation:** High-friction accounts exhibit sharply lower 180-day retention than low-friction peers, validating first-session overload as an early-warning leading indicator.
- **Predictive Accuracy:** XGBoost delivers strong churn ranking (`ROC-AUC > 0.80`) with weekly active days, tab switches, and time-to-first-value emerging as primary SHAP drivers.
- **Budget Efficiency:** Targeting only **Persuadables** cuts retention campaign spend dramatically relative to blanket outreach while slashing cost per incremental saved account and avoiding Sleeping Dog backfire.

*(Exact numbers are regenerated into `outputs/summary_metrics.json` and `outputs/summary_report.md`.)*

---

## Visual Results

*Static publication-grade previews (1200×700 px) rendered directly below. Interactive Plotly HTML counterparts are available in `outputs/`.*

### Kaplan-Meier Retention Survival Curves
![Kaplan-Meier Retention Survival Curves](outputs/kaplan_meier_survival.png)

### Global SHAP Feature Importance
![XGBoost Churn Classifier Global SHAP Feature Importance](outputs/shap_feature_importance.png)

### Two-Model Uplift Targeting Dashboard
![Two-Model Uplift Targeting Dashboard](outputs/uplift_targeting_dashboard.png)

---

## Architecture Diagram

```mermaid
flowchart LR
    A["Account Telemetry CSV\n(10,000 × 180 Days)"] --> B["Kaplan-Meier Survival\n(Cognitive Friction Cohorts)"]
    A --> C["XGBoost Churn Model\n+ SHAP TreeExplainer"]
    A --> D["Two-Model Uplift (T-Learner)\nTreated vs. Control Models"]
    D --> E["Quadrant Segmentation\nPersuadables | Sure Things | Lost Causes | Sleeping Dogs"]
    B --> F["kaplan_meier_survival.html"]
    C --> G["shap_feature_importance.html"]
    E --> H["uplift_targeting_dashboard.html\n& uplift_segment_summary.csv"]
    E --> I["summary_metrics.json &\nsummary_report.md"]
```

---

## Data Provenance, Assumptions & Limitations

- **Data Provenance:** All reported metrics, survival curves, and ROI projections are generated from a deterministic synthetic SaaS telemetry dataset (`data/generate_synthetic_data.py`, `seed=42`; 10,000 simulated accounts over a 180-day horizon) with planted treatment-effect heterogeneity—**not** proprietary customer or billing data.
- **Key Statistical Assumptions:**
  - **Unconfoundedness & Positivity (T-Learner Uplift):** Estimating causal Individual Treatment Effects requires conditional ignorability (no unobserved confounders affecting both who received a nudge and whether they retained) and overlap/positivity across feature strata. Observational CRM logs rarely satisfy this without randomized holdout assignment.
  - **SUTVA (No Spillover):** Assumes one account's outreach does not alter another account's retention (which can be violated in multi-seat B2B workspaces, referral networks, or team-wide email sequences).
  - **Non-Informative Right Censoring:** Kaplan-Meier survival curves assume accounts censored before Day 180 have the same hazard trajectory as comparable uncensored accounts; cohort migration or seasonal signup waves can bias tail survival estimates.
  - **Unit Economics Calibration:** The modeled $18 nudge cost and downstream retention value are illustrative placeholders; true uplift ROI depends on account LTV, gross margin, discount cannibalization, and outreach channel fatigue.
- **Before Production Deployment:**
  - Train and validate the Two-Model Uplift pipeline on a properly randomized A/B holdout (with ongoing global holdout monitoring), calibrate Qini/AUUC curves against realized revenue, and check for covariate drift across plan tiers.
  - Obtain product, finance, and customer-success sign-off on incentive costs, contact frequency caps, and "Sleeping Dog" suppression rules before automating live nudges.

---

## Quickstart Commands

```powershell
# 1. Install CPU-only dependencies
pip install -r requirements.txt

# 2. Generate deterministic synthetic SaaS telemetry (seed=42)
python data/generate_synthetic_data.py

# 3. Execute survival, SHAP, and uplift modeling pipeline
python src/pipeline.py
```

**Generated Artifacts (`outputs/`):**
- `kaplan_meier_survival.html` — Interactive survival curves with 95% confidence bands.
- `shap_feature_importance.html` — Global SHAP attribution chart.
- `uplift_targeting_dashboard.html` — Uplift quadrant distribution and spend comparison.
- `uplift_segment_summary.csv` — Aggregated metrics per behavioral quadrant.
- `summary_metrics.json` & `summary_report.md` — Executive summary metrics.
