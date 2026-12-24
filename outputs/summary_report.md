# SaaS Behavioral Churn & Uplift Modeling — Execution Summary

- **Accounts Analyzed:** 10,000 (overall churn: 38.37%)
- **XGBoost Churn Classifier:** ROC-AUC = 0.8595, PR-AUC = 0.8062
- **Predicted vs. True Uplift Correlation:** r = 0.7789

## Kaplan-Meier Survival by Cognitive Friction Cohort

| Cohort | Accounts | Day 30 Survival | Day 90 Survival | Day 180 Survival |
|---|---:|---:|---:|---:|
| Low Friction | 3,550 | 96.1% | 91.4% | 86.5% |
| Moderate Friction | 4,105 | 86.6% | 71.5% | 61.1% |
| High Friction | 2,345 | 66.3% | 37.8% | 25.0% |

## Retention Campaign Economics (Holdout Cohort)

- **Blanket Nudge Cost:** $54,000.00 (334.6 saves; $161.41/save)
- **Uplift-Targeted Cost (Persuadables Only):** $31,356.00 (315.8 saves; $99.29/save)
- **Spend Reduction vs. Blanket Campaign:** 41.9%
- **Estimated ROI Multiple:** 12.65x
