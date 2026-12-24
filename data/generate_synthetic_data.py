"""Deterministic synthetic generator for B2B SaaS / subscription churn and
retention-nudge uplift modeling (10,000 accounts, 180-day horizon).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def generate_saas_dataset(n_users: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate behavioral telemetry, treatment assignment, and survival outcomes."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    # User behavioral features
    onboarding_steps = rng.integers(1, 8, size=n_users)
    time_to_first_value = np.round(
        np.clip(rng.gamma(shape=2.4, scale=14.0, size=n_users) + (7 - onboarding_steps) * 5.0, 3.0, 240.0),
        1,
    )
    # Tab switches in first session: cognitive overload / navigation confusion proxy
    tab_switches = np.clip(
        rng.poisson(lam=10.5 + 1.8 * (7 - onboarding_steps) + 0.08 * time_to_first_value),
        2,
        75,
    )
    support_tickets = np.clip(
        rng.poisson(lam=0.45 + 0.04 * np.maximum(tab_switches - 14, 0) + 0.12 * (7 - onboarding_steps)),
        0,
        14,
    )
    weekly_active_days = np.clip(
        np.rint(
            5.2
            - 0.35 * (7 - onboarding_steps)
            - 0.045 * np.maximum(tab_switches - 15, 0)
            - 0.28 * support_tickets
            + rng.normal(0.0, 1.05, size=n_users)
        ),
        0,
        7,
    ).astype(int)

    plan_tier = rng.choice(["Starter", "Growth", "Enterprise"], size=n_users, p=[0.48, 0.36, 0.16])
    monthly_mrr = np.where(
        plan_tier == "Starter",
        rng.normal(49, 6, size=n_users),
        np.where(plan_tier == "Growth", rng.normal(149, 18, size=n_users), rng.normal(449, 55, size=n_users)),
    )
    monthly_mrr = np.round(np.clip(monthly_mrr, 29.0, 699.0), 2)

    # Randomized retention nudge campaign (50/50 split for clean causal identification)
    treatment_received = rng.binomial(1, 0.50, size=n_users)

    # Latent cognitive friction score (normalized)
    friction_z = (
        0.45 * (tab_switches - np.mean(tab_switches)) / np.std(tab_switches)
        + 0.35 * (time_to_first_value - np.mean(time_to_first_value)) / np.std(time_to_first_value)
        + 0.20 * (support_tickets - np.mean(support_tickets)) / np.std(support_tickets)
    )

    friction_cohort = np.where(
        friction_z < -0.35,
        "Low Friction",
        np.where(friction_z < 0.55, "Moderate Friction", "High Friction"),
    )

    # Baseline retention probability (control)
    base_retain_logit = (
        0.85
        + 0.52 * weekly_active_days
        + 0.26 * (onboarding_steps - 4)
        - 0.065 * tab_switches
        - 0.014 * time_to_first_value
        - 0.32 * support_tickets
    )
    p_retain_ctrl = sigmoid(base_retain_logit)

    # True heterogeneous treatment effect (Uplift = P(Retain|T=1) - P(Retain|T=0)):
    # - Persuadables: moderate engagement & moderate cognitive friction respond strongly to guided onboarding nudge
    # - Sure Things: very high engagement (already retaining ~90%+) -> minimal nudge effect
    # - Lost Causes: severe abandonment (very low activity + high tickets) -> nudge rarely rescues
    # - Sleeping Dogs: low-friction power users who dislike intrusive prompts -> slight negative effect
    persuadable_score = np.exp(-0.5 * ((friction_z - 0.30) / 0.72) ** 2) * np.exp(
        -0.5 * ((weekly_active_days - 2.8) / 1.45) ** 2
    )
    sleeping_dog_penalty = np.where((friction_z < -0.65) & (support_tickets == 0) & (onboarding_steps >= 6), -0.10, 0.0)
    true_tau = np.clip(0.32 * persuadable_score + sleeping_dog_penalty - 0.015, -0.14, 0.31)

    p_retain_treat = np.clip(p_retain_ctrl + true_tau, 0.02, 0.99)
    p_retain_actual = np.where(treatment_received == 1, p_retain_treat, p_retain_ctrl)

    retained = rng.binomial(1, p_retain_actual)
    churned = 1 - retained

    # Tenure days over 180-day observation window (right-censored at 180 for retained users)
    tenure_days = np.full(n_users, 180, dtype=int)
    churn_idx = np.where(churned == 1)[0]
    hazard_scale = np.clip(68.0 - 18.0 * friction_z[churn_idx] + 9.0 * treatment_received[churn_idx], 10.0, 140.0)
    churn_day = np.clip(np.rint(rng.exponential(scale=hazard_scale)), 3, 179).astype(int)
    tenure_days[churn_idx] = churn_day

    # Assign ground-truth quadrant for evaluation logging
    true_segment = np.where(
        true_tau >= 0.08,
        "Persuadables",
        np.where(
            true_tau <= -0.04,
            "Sleeping Dogs",
            np.where(p_retain_ctrl >= 0.55, "Sure Things", "Lost Causes"),
        ),
    )

    return pd.DataFrame({
        "account_id": [f"ACC_{i:06d}" for i in range(1, n_users + 1)],
        "plan_tier": plan_tier,
        "monthly_mrr": monthly_mrr,
        "onboarding_steps_completed": onboarding_steps,
        "time_to_first_value_mins": time_to_first_value,
        "tab_switches_first_session": tab_switches,
        "support_tickets": support_tickets,
        "weekly_active_days": weekly_active_days,
        "cognitive_friction_cohort": friction_cohort,
        "treatment_received": treatment_received,
        "churned": churned,
        "tenure_days": tenure_days,
        "true_uplift_score": np.round(true_tau, 4),
        "true_segment": true_segment,
    })


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    data_dir.mkdir(parents=True, exist_ok=True)

    df = generate_saas_dataset(n_users=10000, seed=42)
    out_path = data_dir / "saas_churn_telemetry.csv"
    df.to_csv(out_path, index=False)

    print(f"Saved {len(df):,} accounts to {out_path}")
    print(f"Overall churn rate: {df['churned'].mean():.3%}")
    print(df["cognitive_friction_cohort"].value_counts().to_string())


if __name__ == "__main__":
    main()
