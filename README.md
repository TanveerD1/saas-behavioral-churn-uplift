# SaaS Behavioral Churn & Uplift Modeling

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/saas-behavioral-churn-uplift/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/saas-behavioral-churn-uplift](https://github.com/TanveerD1/saas-behavioral-churn-uplift)

**Causal Retention Targeting, First-Session Friction Survival Analysis, and Explainable Churn Diagnostics for B2B SaaS, EdTech, and Subscription Teams**

### Quick-Jump Table of Contents
- [2. TL;DR Executive Summary (30-Second Read)](#2-tldr-executive-summary-30-second-read)
- [3. The Real-World Business Problem (In Plain English)](#3-the-real-world-business-problem-in-plain-english)
- [4. The Psychology Behind Human Behavior Here](#4-the-psychology-behind-human-behavior-here)
- [5. Data Science Translated (Zero-Jargon Dictionary)](#5-data-science-translated-zero-jargon-dictionary)
- [6. Step-by-Step Pipeline Walkthrough (Input → Output)](#6-step-by-step-pipeline-walkthrough-input--output)
- [7. Visual Results & "How to Read Every Chart" Guide](#7-visual-results--how-to-read-every-chart-guide)
- [8. Benchmark Results & Concrete ROI Impact](#8-benchmark-results--concrete-roi-impact)
- [9. Data Provenance, Honest Limitations & 3-Command Quickstart](#9-data-provenance-honest-limitations--3-command-quickstart)

---

## 2. TL;DR Executive Summary (30-Second Read)

- **What it is:** A causal retention targeting engine that tracks *when* customers cancel, explains *why* they cancel, and tells your team *exactly who* should receive a retention offer, and who should be left alone.
- **Who it is for:** SaaS CEOs, VP Growth / Customer Success leaders, CRM managers, and EdTech/subscription teams running discount, email, or concierge outreach campaigns.
- **What goes in:** One account-level telemetry CSV (`saas_churn_telemetry.csv`, `10,000` accounts tracked up to `180` days, including onboarding friction signals, support tickets, usage, and whether an account received a retention nudge).
- **What comes out:** 180-day survival curves, ranked SHAP churn drivers, a 4-quadrant targeting breakdown (`Persuadables`, `Sure Things`, `Lost Causes`, `Sleeping Dogs`), interactive & static charts, CSV segment table, and ROI summary metrics.
- **Bottom-line business impact:** Cuts retention campaign spend by **41.93%** (**\$54,000 → \$31,356** on the 3,000-account holdout) while preserving **94.4%** of incremental saves (**315.8 vs. 334.6**), slashing **cost per saved account from \$161.41 → \$99.29** (**12.65× estimated ROI multiple**).

---

## 3. The Real-World Business Problem (In Plain English)

Most subscription companies run retention the same way: either **blast every customer** with a \$18 incentive/outreach nudge, or **chase only the highest-risk accounts**. Both burn cash fast:

- **Blanket Outreach (\$54,000):** Pays loyal customers who would have renewed anyway (*Sure Things*), throws money at accounts already committed to leaving (*Lost Causes*), and accidentally annoys happy customers into canceling (*Sleeping Dogs*).
- **High-Risk-Only Outreach (\$21,600):** Focuses on the bottom 40% most likely to cancel, mostly *Lost Causes* whose minds are already made up, recovering only **196.3** accounts.

The profitable question isn't **"Who is most likely to leave?"** It is **"Whose mind will *actually change* if we reach out?"** That single shift, from churn prediction to *causal uplift*, is worth tens of thousands of dollars per campaign.

---

## 4. The Psychology Behind Human Behavior Here

Three behavioral mechanisms drive the numbers in this project:

- **First-Session Cognitive Overload:** When new users bounce between too many tabs, wait too long for their first "aha!" moment, or hit support tickets early, mental effort outpaces perceived reward. Habit never forms, and Day-180 survival plunges from **86.5%** (*Low Friction*) to **25.0%** (*High Friction*).
- **Loss Aversion vs. Perceived Value:** Mid-engagement *Persuadables* are on the fence. A timely, low-friction nudge or onboarding check-in tips their mental balance back toward staying, yielding an average **+18.1 pp** actual retention lift (`mean_true_uplift = 0.1813`).
- **Psychological Reactance ("Don't Remind Me to Cancel"):** Certain settled customers (*Sleeping Dogs*) interpret unsolicited discounts or check-ins as intrusive, or as a prompt to audit their bill and cancel, producing **negative lift (`-4.2 pp` true / `-8.4 pp` predicted)**.

---

## 5. Data Science Translated (Zero-Jargon Dictionary)

> **Everyday Analogy:** Think of retention offers like **targeted physical therapy**. You don't put every healthy runner in a brace (*Sure Things*), and you don't force an expensive pill on someone allergic to it (*Sleeping Dogs*). You test **who improves *specifically because* of the therapy** (*Persuadables*) and focus your budget right there.

| Technical Term | Plain-English Meaning | Why It Matters Financially |
| --- | --- | --- |
| **Kaplan-Meier Survival Curve** | A day-by-day line showing what % of customers are still active at Day 30, 90, and 180, separated by early friction level. | Tells you *when* customers leave so you intervene before the drop-off cliff. |
| **95% Confidence Band** | The faint shaded ribbon around each curve showing statistical wiggle room. | Non-overlapping ribbons prove the friction gap is real, not luck. |
| **XGBoost Classifier** | A decision-tree ensemble that predicts each account's churn risk from usage and friction habits. | Ranks churn risk accurately (`ROC-AUC = 0.8595`, `PR-AUC = 0.8062`). |
| **ROC-AUC & PR-AUC** | `0.50` = coin flip, `1.00` = crystal ball. Measures how cleanly the model separates churners from retainers. | Confirms the underlying behavioral signals are strong enough to act on. |
| **SHAP Feature Importance** | A "blame bar chart" explaining which specific behaviors pushed churn predictions up or down the most. | Gives product teams exact levers (`weekly_active_days`, `onboarding_steps_completed`) to fix. |
| **Two-Model Uplift (T-Learner)** | Two separate prediction models, one for *nudged* users, one for *un-nudged* control users, subtracted to estimate `P(Retain | Nudge) − P(Retain | Control)`. | Isolates *persuasion* from baseline churn risk, maximizing net ROI per dollar spent. |
| **Target Cutoff (`+0.06`)** | Minimum predicted lift required before spending money on an outreach nudge (`+6 percentage points` retention boost). | Keeps every dollar spent focused above your campaign break-even threshold. |
| **Persuadables / Sure Things / Lost Causes / Sleeping Dogs** | Four behavioral segments separating *worth nudging*, *stays anyway*, *leaves anyway*, and *hurt by nudging*. | Prevents wasting **41.9%** of budget and protects happy customers from backfire. |

---

## 6. Step-by-Step Pipeline Walkthrough (Input → Output)

```mermaid
flowchart LR
    A["Account Telemetry CSV\n(10,000 × 180 Days)"] --> B["Step 1: Kaplan-Meier Survival\n(Low / Moderate / High Friction)"]
    A --> C["Step 2: XGBoost Churn Model\n+ Global SHAP Explanations"]
    A --> D["Step 3: Two-Model Uplift\n(Treated vs. Control T-Learner)"]
    D --> E["Step 4: 4-Quadrant Targeting\n& Holdout ROI Comparison (N = 3,000)"]
    B --> F["kaplan_meier_survival (.png/.html)"]
    C --> G["shap_feature_importance (.png/.html)"]
    E --> H["uplift_targeting_dashboard (.png/.html)\n& uplift_segment_summary.csv"]
    E --> I["summary_metrics.json &\nsummary_report.md"]
```

### Exact Input Columns (`data/saas_churn_telemetry.csv`)
- **Account & Plan:** `account_id`, `plan_tier`, `monthly_mrr`
- **Behavioral & Cognitive Friction Signals:** `onboarding_steps_completed`, `time_to_first_value_mins`, `tab_switches_first_session`, `support_tickets`, `weekly_active_days`, `cognitive_friction_cohort`
- **Experiment & Outcome:** `treatment_received`, `churned`, `tenure_days`
- *(Benchmark validation only: `true_uplift_score`, `true_segment`)*

### Numbered Processing Steps
1. **Segment Survival Trajectories:** Splits accounts into `Low Friction` (`3,550`), `Moderate Friction` (`4,105`), and `High Friction` (`2,345`) cohorts and fits 180-day Kaplan-Meier curves with 95% confidence bands.
2. **Train & Explain Churn Risk:** Fits an `XGBClassifier` on a train/holdout split (`7,000` train / `3,000` holdout) and uses SHAP `TreeExplainer` to rank the top 7 behavioral drivers.
3. **Estimate Causal Individual Uplift:** Fits two separate XGBoost retention models, one on nudged accounts, one on control accounts, then subtracts their predictions on the unseen `3,000`-account holdout set (`r = 0.7789` correlation with ground-truth uplift).
4. **Score 4 Quadrants & Compare Budgets:** Assigns every holdout account to a quadrant (`Persuadables` targeted at `≥ +0.06` cutoff) and compares total campaign spend (`$18` per nudge) and expected saves across Blanket, High-Risk Only, and Uplift-Targeted strategies.
5. **Export Executive Artifacts (`outputs/`):**
   - `kaplan_meier_survival.png` & `.html`, Survival curves by friction cohort.
   - `shap_feature_importance.png` & `.html`, Global SHAP feature importance bar chart.
   - `uplift_targeting_dashboard.png` & `.html`, Uplift histogram + budget comparison.
   - `uplift_segment_summary.csv`, Exact per-quadrant metrics.
   - `summary_metrics.json` & `summary_report.md`, Structured executive summary.

---

## 7. Visual Results & "How to Read Every Chart" Guide

Interactive Plotly versions live at [tanveerd1.github.io/saas-behavioral-churn-uplift](https://tanveerd1.github.io/saas-behavioral-churn-uplift/).

### Chart 1: Kaplan-Meier Retention Survival Curves
![Kaplan-Meier Retention Survival Curves](outputs/kaplan_meier_survival.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **X-axis:** `Account Tenure (Days)` from signup (Day 0) to 6 months (Day 180), with vertical dotted guide lines at **Day 30**, **Day 90**, and **Day 180**.
  - **Y-axis:** `Retention Probability (Survival)` (`0%` to `100%`), the percentage of accounts still active on that day.
- **What to Look For:**
  - **Teal solid line (`Low Friction`, n = 3,550):** Stays flat and strong, **`96.1%`** (Day 30), **`91.4%`** (Day 90), **`86.5%`** (Day 180).
  - **Amber dashed line (`Moderate Friction`, n = 4,105):** Gradual slide, **`86.6%`** (Day 30), **`71.5%`** (Day 90), **`61.1%`** (Day 180).
  - **Red dash-dot line (`High Friction`, n = 2,345):** Steep early cliff, loses a third of users in the first month (**`66.3%`** Day 30), drops to **`37.8%`** (Day 90), and finishes at just **`25.0%`** (Day 180).
- **Business Decision Rule:** Do **not** wait until renewal day to save customers. Trigger guided onboarding help inside the **first 30 days** whenever first-session friction spikes, that single window drives the sharpest separation between the red and teal curves.

### Chart 2: XGBoost Churn Classifier, Global SHAP Feature Importance
![XGBoost Churn Classifier Global SHAP Feature Importance](outputs/shap_feature_importance.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **X-axis:** `Mean |SHAP Value| (Impact on Churn Log-Odds)`, how heavily each factor moves the model's churn prediction (longer bar = bigger driver).
  - **Y-axis:** The 7 account features ranked from strongest (top) to weakest (bottom).
- **What to Look For:**
  - **Dark blue top bar:** **`Weekly Active Days` (`0.599`)** is the single strongest retention signal.
  - **Teal onboarding bars:** **`Onboarding Steps Completed` (`0.540`)** and **`Tab Switches First Session` (`0.352`)** rank #2 and #3, proving early UX clarity matters almost as much as ongoing habit.
  - **Slate-gray secondary bars:** `Support Tickets` (`0.278`), `Treatment Received` (`0.272`), `Time To First Value Mins` (`0.171`), and `Monthly MRR` (`0.100`).
- **Business Decision Rule:** Invest engineering time in **top-3 bars first**: build features that lift weekly habit frequency, trim unnecessary onboarding steps, and streamline first-session navigation before adjusting pricing tiers (`Monthly MRR` is 6× weaker as a churn driver).

### Chart 3: Two-Model Uplift Targeting Dashboard (T-Learner)
![Two-Model Uplift Targeting Dashboard](outputs/uplift_targeting_dashboard.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - *Left panel:* **X-axis** = `Predicted Uplift: P(Retain | Nudge) − P(Retain | Control)` (`-0.25` to `+0.60`). **Y-axis** = number of holdout accounts (`N = 3,000`).
  - *Right panel:* **X-axis** = the 3 targeting strategies (`Blanket Nudge`, `High-Risk Only`, `Uplift-Targeted`). **Y-axis** = `Total Campaign Spend (USD)` with expected saved accounts printed above each bar.
- **What to Look For:**
  - *Left panel:* The **dotted black line at `0.00`** marks zero nudge effect. **Red bars left of `0.00`** are **`Sleeping Dogs` (n = 433)**, nudges *hurt* them. **Blue (`Sure Things`, n = 553)** and **gray (`Lost Causes`, n = 272)** cluster between `0.00` and `+0.06`. **Teal bars right of the dashed green `Target Cutoff (+0.06)`** are **`Persuadables` (n = 1,742)**, where retention offers actually pay off.
  - *Right panel:* **Teal bar (`Uplift-Targeted`, `$31,356` / `316` saves)** achieves nearly the *same* saves as the **gray bar (`Blanket Nudge`, `$54,000` / `335` saves)** for **41.9% less money**, and rescues **61% more accounts** than **amber (`High-Risk Only`, `$21,600` / `196` saves)**.
- **Business Decision Rule:** Fund outreach **only for teal accounts scoring ≥ `+0.06` (`Persuadables`)**. Strictly exclude red **`Sleeping Dogs`** from automated campaigns to avoid self-inflicted churn.

---

## 8. Benchmark Results & Concrete ROI Impact

All numbers below come directly from [`outputs/summary_metrics.json`](outputs/summary_metrics.json) and [`outputs/uplift_segment_summary.csv`](outputs/uplift_segment_summary.csv) (deterministic synthetic benchmark, `seed=42`, `\$18` cost per nudge).

### Campaign Strategy Comparison (Holdout `N = 3,000`)

| Targeting Strategy | Accounts Nudged | Total Spend | Expected Saves | Cost per Save | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Blanket Nudge (All)** | 3,000 (100%) | \$54,000.00 | 334.6 | **\$161.41** | Wastes \$22,644 on non-persuadables |
| **High-Risk Only (Top 40%)** | 1,200 (40%) | \$21,600.00 | 196.3 | \$110.04 | Misses persuadable mid-risk users |
| **Uplift-Targeted (Persuadables)** | **1,742 (58.1%)** | **\$31,356.00** | **315.8** | **\$99.29** | **41.93% spend cut · 12.65× est. ROI** |

### Behavioral Quadrant Breakdown (Holdout `N = 3,000`)

| Segment | Accounts | Mean Pred. Uplift | Mean True Uplift | Mean Control Retention | Action |
| --- | ---: | ---: | ---: | ---: | --- |
| **Persuadables** | 1,742 | `+0.1867` | `+0.1813` | `42.8%` | **Target** with retention nudge |
| **Sure Things** | 553 | `+0.0058` | `+0.0308` | `87.6%` | **Suppress**; stays without spend |
| **Lost Causes** | 272 | `+0.0277` | `+0.0731` | `13.5%` | **Suppress**; low-cost win-back later |
| **Sleeping Dogs** | 433 | `-0.0843` | `-0.0419` | `91.7%` | **Exclude strictly**; nudge backfires |

- **Model Quality:** Churn `XGBClassifier` **`ROC-AUC = 0.8595`**, **`PR-AUC = 0.8062`**; T-Learner predicted-vs-true uplift correlation **`r = 0.7789`** across `10,000` accounts (`38.37%` overall churn).

---

## 9. Data Provenance, Honest Limitations & 3-Command Quickstart

- **Data Provenance:** All reported metrics, survival curves, and ROI comparisons are computed from a deterministic synthetic SaaS dataset (`data/generate_synthetic_data.py`, `seed=42`; `10,000` accounts over `180` days with planted treatment heterogeneity), **not** proprietary customer or billing records.
- **Honest Statistical Assumptions & Limitations:**
  - *Unconfoundedness & Positivity:* Causal uplift estimates require no hidden bias separating who received a nudge from who didn't (best achieved with a randomized A/B holdout). Observational CRM logs without randomization can mislead T-Learners.
  - *No Cross-Account Spillover (SUTVA):* Assumes nudging one account does not affect another account's retention (team workspaces or referral networks can violate this).
  - *Non-Informative Right Censoring:* Kaplan-Meier assumes accounts still active or unobserved before Day 180 follow the same dropout risk as comparable accounts.
  - *Illustrative Unit Economics:* The `\$18` nudge cost and `12.65×` ROI multiple use synthetic retention value assumptions; replace with real gross margin and LTV before budgeting.
- **Before Production Deployment:** Retrain on a randomized holdout experiment, validate Qini/AUUC against realized revenue, monitor feature drift across plan tiers, and secure finance/CS sign-off on contact caps and *Sleeping Dog* suppression rules.

### 3-Command Quickstart (CPU-Only Python)
```powershell
pip install -r requirements.txt
python data/generate_synthetic_data.py
python src/pipeline.py
```
