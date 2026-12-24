"""End-to-end B2B SaaS churn survival analysis, XGBoost + SHAP explainability,
and Two-Model Uplift Modeling pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
import xgboost as xgb


FEATURE_COLS: list[str] = [
    "onboarding_steps_completed",
    "time_to_first_value_mins",
    "tab_switches_first_session",
    "support_tickets",
    "weekly_active_days",
    "monthly_mrr",
]


def build_km_survival_plot(df: pd.DataFrame, out_path: Path) -> dict[str, dict[str, float]]:
    """Fit Kaplan-Meier survival curves by cognitive-friction cohort."""
    from lifelines import KaplanMeierFitter  # type: ignore

    palette = {
        "Low Friction": "#0D9488",
        "Moderate Friction": "#D97706",
        "High Friction": "#DC2626",
    }
    cohort_order = ["Low Friction", "Moderate Friction", "High Friction"]
    km_stats: dict[str, dict[str, float]] = {}

    fig = go.Figure()
    for cohort in cohort_order:
        sub = df.loc[df["cognitive_friction_cohort"] == cohort]
        kmf = KaplanMeierFitter()
        kmf.fit(durations=sub["tenure_days"], event_observed=sub["churned"], label=cohort)

        sf = kmf.survival_function_
        ci = kmf.confidence_interval_survival_function_
        x = sf.index.to_numpy(dtype=float)
        y = sf.iloc[:, 0].to_numpy(dtype=float)
        y_lo = ci.iloc[:, 0].to_numpy(dtype=float)
        y_hi = ci.iloc[:, 1].to_numpy(dtype=float)

        color = palette[cohort]
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([x, x[::-1]]),
                y=np.concatenate([y_hi, y_lo[::-1]]),
                fill="toself",
                fillcolor=color,
                opacity=0.12,
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=f"{cohort} (n={len(sub):,})",
                line=dict(color=color, width=3),
                hovertemplate=f"{cohort}<br>Day %{{x:.0f}}<br>Survival: %{{y:.1%}}<extra></extra>",
            )
        )

        km_stats[cohort] = {
            "n_accounts": int(len(sub)),
            "survival_day_30": round(float(kmf.predict(30)), 4),
            "survival_day_90": round(float(kmf.predict(90)), 4),
            "survival_day_180": round(float(kmf.predict(180)), 4),
        }

    fig.update_layout(
        title="Kaplan-Meier Retention Survival Curves by First-Session Cognitive Friction Cohort",
        template="plotly_white",
        xaxis=dict(title="Account Tenure (Days)", range=[0, 182]),
        yaxis=dict(title="Retention Probability (Survival)", tickformat=".0%", range=[0.0, 1.02]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=520,
    )
    fig.write_html(out_path, include_plotlyjs="cdn")
    return km_stats


def build_km_survival_plot_png(df: pd.DataFrame, out_path: Path) -> None:
    """Save crisp 1200x700 static PNG Kaplan-Meier retention survival curves."""
    from lifelines import KaplanMeierFitter  # type: ignore

    palette = {
        "Low Friction": ("#0D9488", "-"),
        "Moderate Friction": ("#D97706", "--"),
        "High Friction": ("#DC2626", "-."),
    }
    cohort_order = ["Low Friction", "Moderate Friction", "High Friction"]

    fig, ax = plt.subplots(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    end_labels: list[tuple[float, str, str]] = []
    for cohort in cohort_order:
        sub = df.loc[df["cognitive_friction_cohort"] == cohort]
        kmf = KaplanMeierFitter()
        kmf.fit(durations=sub["tenure_days"], event_observed=sub["churned"], label=cohort)

        sf = kmf.survival_function_
        ci = kmf.confidence_interval_survival_function_
        x = sf.index.to_numpy(dtype=float)
        y = sf.iloc[:, 0].to_numpy(dtype=float)
        y_lo = ci.iloc[:, 0].to_numpy(dtype=float)
        y_hi = ci.iloc[:, 1].to_numpy(dtype=float)

        color, ls = palette[cohort]
        ax.fill_between(x, y_lo, y_hi, color=color, alpha=0.12, linewidth=0, zorder=2)
        ax.plot(x, y, color=color, linestyle=ls, linewidth=2.8, label=f"{cohort} (n={len(sub):,})", zorder=3)
        end_labels.append((float(kmf.predict(180)), f"D180: {float(kmf.predict(180)):.1%}", color))

    for day in [30, 90, 180]:
        ax.axvline(day, color="#CBD5E1", linestyle=":", linewidth=1.1, zorder=1)
        ax.text(day, 1.008, f"Day {day}", ha="center", va="bottom", fontsize=8.5, color="#64748B")

    for y_val, text_lbl, color in end_labels:
        ax.text(182.5, y_val, text_lbl, va="center", ha="left", fontsize=9.2, fontweight="bold", color=color)

    ax.set_xlim(0, 206)
    ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax.set_ylim(0.0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Account Tenure (Days)", fontsize=11, fontweight="bold", color="#0F172A", labelpad=8)
    ax.set_ylabel("Retention Probability (Survival)", fontsize=11, fontweight="bold", color="#0F172A", labelpad=8)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.tick_params(colors="#0F172A", labelsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
        fontsize=9.8,
    )

    fig.text(
        0.075,
        0.935,
        "Kaplan-Meier Retention Survival Curves by Cognitive Friction",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.075,
        0.892,
        f"180-Day SaaS Account Retention with 95% Confidence Bands  |  N = {len(df):,} Accounts  |  Overall Churn: {100.0 * float(df['churned'].mean()):.1f}%",
        fontsize=10.5,
        color="#475569",
    )

    fig.subplots_adjust(left=0.075, right=0.96, top=0.825, bottom=0.115)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


def build_shap_importance_plot(
    model: xgb.XGBClassifier,
    x_eval: pd.DataFrame,
    out_path: Path,
) -> dict[str, float]:
    """Compute SHAP values and save interactive Plotly bar/summary chart."""
    import shap  # type: ignore

    sample = x_eval.sample(n=min(1200, len(x_eval)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list):
        shap_mat = np.asarray(shap_values[1], dtype=float)
    else:
        shap_mat = np.asarray(shap_values, dtype=float)

    mean_abs = np.mean(np.abs(shap_mat), axis=0)
    imp_df = (
        pd.DataFrame({"feature": sample.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=True)
    )

    pretty_names = imp_df["feature"].str.replace("_", " ").str.title()
    fig = go.Figure(
        go.Bar(
            x=imp_df["mean_abs_shap"],
            y=pretty_names,
            orientation="h",
            marker=dict(color="#1E40AF"),
            text=imp_df["mean_abs_shap"].map(lambda v: f"{v:.3f}"),
            textposition="outside",
            hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="XGBoost Churn Classifier — Global SHAP Feature Importance",
        template="plotly_white",
        xaxis=dict(title="Mean |SHAP Value| (Impact on Churn Log-Odds)"),
        yaxis=dict(title=""),
        height=460,
        margin=dict(l=210, r=70, t=70, b=50),
    )
    fig.write_html(out_path, include_plotlyjs="cdn")

    return {
        str(row["feature"]): round(float(row["mean_abs_shap"]), 4)
        for _, row in imp_df.sort_values("mean_abs_shap", ascending=False).iterrows()
    }


def build_shap_importance_plot_png(
    shap_importance: dict[str, float],
    roc_auc: float,
    pr_auc: float,
    out_path: Path,
) -> None:
    """Save crisp 1200x700 static PNG Global SHAP Feature Importance bar chart."""
    items = sorted(shap_importance.items(), key=lambda kv: kv[1])
    labels = [k.replace("_", " ").title().replace("Mrr", "MRR") for k, _ in items]
    values = [v for _, v in items]
    colors = ["#64748B" if i < len(values) - 3 else ("#1E40AF" if i == len(values) - 1 else "#0D9488") for i in range(len(values))]

    fig, ax = plt.subplots(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, height=0.62, color=colors, edgecolor="none", zorder=3)

    v_max = max(values) if values else 1.0
    for bar, val in zip(bars, values):
        ax.text(
            val + v_max * 0.018,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=9.8,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10.2, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, v_max * 1.18)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Churn Log-Odds)", fontsize=11, fontweight="bold", color="#0F172A", labelpad=8)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.tick_params(axis="x", colors="#0F172A", labelsize=9.5)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    fig.text(
        0.055,
        0.935,
        "XGBoost Churn Classifier — Global SHAP Feature Importance",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.055,
        0.892,
        f"Holdout ROC-AUC = {roc_auc:.4f}  |  PR-AUC = {pr_auc:.4f}  |  Sampled TreeExplainer Mean |SHAP| Impact",
        fontsize=10.5,
        color="#475569",
    )

    fig.subplots_adjust(left=0.245, right=0.955, top=0.825, bottom=0.12)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


def build_uplift_dashboard(
    eval_df: pd.DataFrame,
    segment_summary: pd.DataFrame,
    campaign_metrics: dict[str, float],
    out_path: Path,
) -> None:
    """Create interactive Plotly Uplift Segmentation & ROI Comparison figure."""
    color_map = {
        "Persuadables": "#0D9488",
        "Sure Things": "#1E40AF",
        "Lost Causes": "#64748B",
        "Sleeping Dogs": "#DC2626",
    }
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Predicted Uplift Distribution by Behavioral Quadrant",
            "Retention Campaign Spend vs. Incremental Saves",
        ),
        horizontal_spacing=0.14,
    )

    for seg in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        sub = eval_df.loc[eval_df["uplift_segment"] == seg]
        fig.add_trace(
            go.Histogram(
                x=sub["pred_uplift"],
                name=f"{seg} ({len(sub):,})",
                marker_color=color_map[seg],
                opacity=0.72,
                nbinsx=28,
                hovertemplate=f"{seg}<br>Pred Uplift: %{{x:.3f}}<br>Count: %{{y}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    strategies = ["Blanket Nudge\n(All Accounts)", "High-Risk Only\n(Top 40% Churn)", "Uplift-Targeted\n(Persuadables Only)"]
    spend_vals = [
        campaign_metrics["blanket_cost_usd"],
        campaign_metrics["high_risk_cost_usd"],
        campaign_metrics["uplift_cost_usd"],
    ]
    fig.add_trace(
        go.Bar(
            x=strategies,
            y=spend_vals,
            name="Campaign Cost ($)",
            marker_color=["#64748B", "#D97706", "#0D9488"],
            text=[f"${v:,.0f}" for v in spend_vals],
            textposition="outside",
            showlegend=False,
            hovertemplate="%{x}<br>Cost: $%{y:,.0f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=(
            f"Two-Model Uplift Targeting Dashboard — "
            f"{campaign_metrics['spend_reduction_pct']:.1f}% Spend Reduction vs. Blanket Campaign"
        ),
        template="plotly_white",
        barmode="overlay",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.25),
    )
    fig.update_xaxes(title_text="Predicted Uplift: P(Retain|Nudge) − P(Retain|Control)", row=1, col=1)
    fig.update_yaxes(title_text="Accounts", row=1, col=1)
    fig.update_yaxes(title_text="Total Campaign Spend (USD)", row=1, col=2)
    fig.write_html(out_path, include_plotlyjs="cdn")


def build_uplift_dashboard_png(
    eval_df: pd.DataFrame,
    campaign_metrics: dict[str, float],
    uplift_threshold: float,
    out_path: Path,
) -> None:
    """Save crisp 1200x700 static PNG Two-Model Uplift Targeting Dashboard."""
    color_map = {
        "Persuadables": "#0D9488",
        "Sure Things": "#1E40AF",
        "Lost Causes": "#64748B",
        "Sleeping Dogs": "#DC2626",
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12, 7), dpi=100, facecolor="#FFFFFF",
        gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.24},
    )
    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(colors="#0F172A", labelsize=9.2)

    all_u = eval_df["pred_uplift"].to_numpy(dtype=float)
    bins = np.linspace(float(np.min(all_u)) - 0.01, float(np.max(all_u)) + 0.01, 32)
    for seg in ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]:
        sub = eval_df.loc[eval_df["uplift_segment"] == seg, "pred_uplift"]
        ax1.hist(
            sub,
            bins=bins,
            alpha=0.68,
            color=color_map[seg],
            edgecolor="#FFFFFF",
            linewidth=0.4,
            label=f"{seg} (n={len(sub):,})",
            zorder=3,
        )

    ax1.axvline(0.0, color="#0F172A", linestyle=":", linewidth=1.2, zorder=4)
    ax1.axvline(uplift_threshold, color="#0D9488", linestyle="--", linewidth=1.8, zorder=4)
    y1_top = ax1.get_ylim()[1]
    ax1.set_ylim(0, y1_top * 1.18)
    ax1.text(
        uplift_threshold + 0.005,
        y1_top * 1.12,
        f"Target Cutoff\n({uplift_threshold:+.2f})",
        fontsize=8.2,
        fontweight="bold",
        color="#0F766E",
        va="top",
    )

    ax1.set_title("Predicted Uplift by Behavioral Quadrant", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_xlabel("Predicted Uplift: P(Retain | Nudge) − P(Retain | Control)", fontsize=10, fontweight="bold", color="#0F172A", labelpad=8)
    ax1.set_ylabel("Accounts (Holdout Cohort)", fontsize=10, fontweight="bold", color="#0F172A", labelpad=8)
    ax1.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.4)

    strategies = ["Blanket Nudge\n(All Accounts)", "High-Risk Only\n(Top 40% Churn)", "Uplift-Targeted\n(Persuadables)"]
    spend_vals = [
        campaign_metrics["blanket_cost_usd"],
        campaign_metrics["high_risk_cost_usd"],
        campaign_metrics["uplift_cost_usd"],
    ]
    saves_vals = [
        campaign_metrics["blanket_expected_saves"],
        campaign_metrics["high_risk_expected_saves"],
        campaign_metrics["uplift_expected_saves"],
    ]
    bar_colors = ["#64748B", "#D97706", "#0D9488"]
    x_pos = np.arange(len(strategies))
    bars = ax2.bar(x_pos, spend_vals, width=0.58, color=bar_colors, zorder=3)

    s_max = max(spend_vals) if spend_vals else 1.0
    ax2.set_ylim(0, s_max * 1.24)
    for bar, val, saves in zip(bars, spend_vals, saves_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + s_max * 0.02,
            f"${val:,.0f}\n({saves:.0f} saves)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
        )

    ax2.set_title("Retention Spend vs. Expected Saves", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(strategies, fontsize=9.1, fontweight="bold", color="#0F172A")
    ax2.set_ylabel("Total Campaign Spend (USD)", fontsize=10, fontweight="bold", color="#0F172A", labelpad=8)
    ax2.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax2.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)

    fig.text(
        0.065,
        0.935,
        "Two-Model Uplift Targeting Dashboard (T-Learner)",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.065,
        0.892,
        f"{campaign_metrics['spend_reduction_pct']:.1f}% Spend Reduction vs. Blanket Outreach  |  "
        f"Cost/Save: ${campaign_metrics['cost_per_incremental_save_uplift_usd']:,.2f} vs. ${campaign_metrics['cost_per_incremental_save_blanket_usd']:,.2f}  |  "
        f"Est. ROI: {campaign_metrics['estimated_uplift_roi_multiple']:.1f}×",
        fontsize=10.2,
        color="#475569",
        parse_math=False,
    )

    fig.subplots_adjust(left=0.068, right=0.97, top=0.80, bottom=0.13)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


class SaaSChurnUpliftPipeline:
    """Survival, churn prediction, and Two-Model Uplift pipeline."""

    def __init__(self, nudge_cost_usd: float = 18.0, uplift_threshold: float = 0.06) -> None:
        self.nudge_cost_usd = nudge_cost_usd
        self.uplift_threshold = uplift_threshold

    def run(self, data_dir: Path, outputs_dir: Path) -> dict[str, Any]:
        """Run the full churn + uplift pipeline."""
        outputs_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(data_dir / "saas_churn_telemetry.csv")

        # 1. Survival Analysis
        km_stats = build_km_survival_plot(df, outputs_dir / "kaplan_meier_survival.html")
        build_km_survival_plot_png(df, outputs_dir / "kaplan_meier_survival.png")

        # 2. Churn Prediction Classifier (XGBoost + SHAP)
        x_all = df[FEATURE_COLS + ["treatment_received"]].copy()
        y_churn = df["churned"].to_numpy(dtype=int)

        x_train, x_test, y_train, y_test, idx_train, idx_test = train_test_split(
            x_all, y_churn, np.arange(len(df)), test_size=0.30, random_state=42, stratify=y_churn
        )

        churn_model = xgb.XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
            n_jobs=4,
        )
        churn_model.fit(x_train, y_train)
        pred_churn = churn_model.predict_proba(x_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, pred_churn))
        pr_auc = float(average_precision_score(y_test, pred_churn))

        shap_importance = build_shap_importance_plot(
            churn_model, x_test, outputs_dir / "shap_feature_importance.html"
        )
        build_shap_importance_plot_png(
            shap_importance, roc_auc, pr_auc, outputs_dir / "shap_feature_importance.png"
        )

        # 3. Two-Model Uplift Estimator: P(Retain | Treatment) - P(Retain | Control)
        train_df = df.iloc[idx_train].copy()
        eval_df = df.iloc[idx_test].copy().reset_index(drop=True)

        train_t = train_df.loc[train_df["treatment_received"] == 1]
        train_c = train_df.loc[train_df["treatment_received"] == 0]

        m_treat = xgb.XGBClassifier(
            n_estimators=180, max_depth=3, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
            random_state=42, n_jobs=4,
        )
        m_ctrl = xgb.XGBClassifier(
            n_estimators=180, max_depth=3, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
            random_state=42, n_jobs=4,
        )
        # Predict RETENTION (1 - churned)
        m_treat.fit(train_t[FEATURE_COLS], 1 - train_t["churned"].to_numpy(dtype=int))
        m_ctrl.fit(train_c[FEATURE_COLS], 1 - train_c["churned"].to_numpy(dtype=int))

        p_ret_t = m_treat.predict_proba(eval_df[FEATURE_COLS])[:, 1]
        p_ret_c = m_ctrl.predict_proba(eval_df[FEATURE_COLS])[:, 1]
        uplift = p_ret_t - p_ret_c

        eval_df["pred_p_retain_treat"] = np.round(p_ret_t, 4)
        eval_df["pred_p_retain_ctrl"] = np.round(p_ret_c, 4)
        eval_df["pred_uplift"] = np.round(uplift, 4)
        eval_df["pred_churn_prob"] = np.round(pred_churn, 4)

        # Segment into 4 behavioral uplift quadrants
        eval_df["uplift_segment"] = np.where(
            eval_df["pred_uplift"] >= self.uplift_threshold,
            "Persuadables",
            np.where(
                eval_df["pred_uplift"] <= -0.04,
                "Sleeping Dogs",
                np.where(eval_df["pred_p_retain_ctrl"] >= 0.55, "Sure Things", "Lost Causes"),
            ),
        )

        # Estimate campaign economics on the holdout evaluation cohort (scale normalized)
        n_eval = len(eval_df)
        persuadables_mask = eval_df["uplift_segment"] == "Persuadables"
        n_persuadables = int(persuadables_mask.sum())
        n_high_risk = int(round(0.40 * n_eval))

        # Expected incremental retained users using true_uplift_score for unbiased simulation check
        blanket_saves = float(eval_df["true_uplift_score"].sum())
        high_risk_idx = eval_df["pred_churn_prob"].nlargest(n_high_risk).index
        high_risk_saves = float(eval_df.loc[high_risk_idx, "true_uplift_score"].sum())
        uplift_saves = float(eval_df.loc[persuadables_mask, "true_uplift_score"].sum())

        blanket_cost = n_eval * self.nudge_cost_usd
        high_risk_cost = n_high_risk * self.nudge_cost_usd
        uplift_cost = n_persuadables * self.nudge_cost_usd

        avg_mrr = float(eval_df["monthly_mrr"].mean())
        annual_ltv_per_save = avg_mrr * 8.5  # conservative 8.5-month gross margin LTV

        spend_reduction_pct = 100.0 * (1.0 - uplift_cost / blanket_cost) if blanket_cost > 0 else 0.0
        cost_per_save_blanket = blanket_cost / max(blanket_saves, 1.0)
        cost_per_save_uplift = uplift_cost / max(uplift_saves, 1.0)

        campaign_metrics = {
            "holdout_accounts": n_eval,
            "persuadables_targeted": n_persuadables,
            "persuadables_share_pct": round(100.0 * n_persuadables / n_eval, 2),
            "blanket_cost_usd": round(blanket_cost, 2),
            "high_risk_cost_usd": round(high_risk_cost, 2),
            "uplift_cost_usd": round(uplift_cost, 2),
            "spend_reduction_pct": round(spend_reduction_pct, 2),
            "blanket_expected_saves": round(blanket_saves, 1),
            "high_risk_expected_saves": round(high_risk_saves, 1),
            "uplift_expected_saves": round(uplift_saves, 1),
            "cost_per_incremental_save_blanket_usd": round(cost_per_save_blanket, 2),
            "cost_per_incremental_save_uplift_usd": round(cost_per_save_uplift, 2),
            "estimated_uplift_roi_multiple": round((uplift_saves * annual_ltv_per_save) / max(uplift_cost, 1.0), 2),
        }

        segment_summary = (
            eval_df.groupby("uplift_segment")
            .agg(
                accounts=("account_id", "count"),
                mean_pred_uplift=("pred_uplift", "mean"),
                mean_true_uplift=("true_uplift_score", "mean"),
                mean_ctrl_retain=("pred_p_retain_ctrl", "mean"),
            )
            .reset_index()
        )
        segment_summary.to_csv(outputs_dir / "uplift_segment_summary.csv", index=False)

        build_uplift_dashboard(
            eval_df, segment_summary, campaign_metrics, outputs_dir / "uplift_targeting_dashboard.html"
        )
        build_uplift_dashboard_png(
            eval_df, campaign_metrics, self.uplift_threshold, outputs_dir / "uplift_targeting_dashboard.png"
        )

        # Correlation between predicted uplift and latent ground-truth uplift
        uplift_corr = float(np.corrcoef(eval_df["pred_uplift"], eval_df["true_uplift_score"])[0, 1])

        summary: dict[str, Any] = {
            "total_accounts": int(len(df)),
            "overall_churn_rate_pct": round(100.0 * float(df["churned"].mean()), 2),
            "survival_by_friction_cohort": km_stats,
            "churn_classifier": {
                "model": "XGBClassifier",
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "top_shap_features": shap_importance,
            },
            "uplift_model": {
                "method": "Two-Model T-Learner (XGBoost)",
                "pred_vs_true_uplift_corr": round(uplift_corr, 4),
                "segment_counts": {str(k): int(v) for k, v in eval_df["uplift_segment"].value_counts().items()},
                "campaign_economics": campaign_metrics,
            },
        }

        (outputs_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        md_lines = [
            "# SaaS Behavioral Churn & Uplift Modeling — Execution Summary",
            "",
            f"- **Accounts Analyzed:** {summary['total_accounts']:,} (overall churn: {summary['overall_churn_rate_pct']:.2f}%)",
            f"- **XGBoost Churn Classifier:** ROC-AUC = {roc_auc:.4f}, PR-AUC = {pr_auc:.4f}",
            f"- **Predicted vs. True Uplift Correlation:** r = {uplift_corr:.4f}",
            "",
            "## Kaplan-Meier Survival by Cognitive Friction Cohort",
            "",
            "| Cohort | Accounts | Day 30 Survival | Day 90 Survival | Day 180 Survival |",
            "|---|---:|---:|---:|---:|",
        ]
        for cohort, vals in km_stats.items():
            md_lines.append(
                f"| {cohort} | {vals['n_accounts']:,} | {vals['survival_day_30']:.1%} | "
                f"{vals['survival_day_90']:.1%} | {vals['survival_day_180']:.1%} |"
            )
        md_lines += [
            "",
            "## Retention Campaign Economics (Holdout Cohort)",
            "",
            f"- **Blanket Nudge Cost:** ${campaign_metrics['blanket_cost_usd']:,.2f} ({campaign_metrics['blanket_expected_saves']:.1f} saves; ${campaign_metrics['cost_per_incremental_save_blanket_usd']:,.2f}/save)",
            f"- **Uplift-Targeted Cost (Persuadables Only):** ${campaign_metrics['uplift_cost_usd']:,.2f} ({campaign_metrics['uplift_expected_saves']:.1f} saves; ${campaign_metrics['cost_per_incremental_save_uplift_usd']:,.2f}/save)",
            f"- **Spend Reduction vs. Blanket Campaign:** {campaign_metrics['spend_reduction_pct']:.1f}%",
            f"- **Estimated ROI Multiple:** {campaign_metrics['estimated_uplift_roi_multiple']:.2f}x",
        ]
        (outputs_dir / "summary_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pipeline = SaaSChurnUpliftPipeline(nudge_cost_usd=18.0, uplift_threshold=0.06)
    summary = pipeline.run(repo_root / "data", repo_root / "outputs")
    print(json.dumps({
        "roc_auc": summary["churn_classifier"]["roc_auc"],
        "spend_reduction_pct": summary["uplift_model"]["campaign_economics"]["spend_reduction_pct"],
        "uplift_corr": summary["uplift_model"]["pred_vs_true_uplift_corr"],
    }, indent=2))


if __name__ == "__main__":
    main()
