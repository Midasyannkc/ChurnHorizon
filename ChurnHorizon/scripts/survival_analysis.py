"""
Survival analysis of app churn on the Google Play Store dataset.

Two techniques, used for two different questions:
  1. Kaplan-Meier estimator -- a non-parametric, assumption-light estimate
     of the overall survival curve (and survival curves split by category),
     answering "what fraction of apps are still alive at month X."
  2. Cox Proportional Hazards regression -- a semi-parametric model that
     quantifies HOW MUCH each feature (rating, installs, price, staleness)
     changes the hazard of churn, holding the others constant, answering
     "which factors actually predict churn, and by how much."

Both explicitly handle right-censoring (apps still active at the end of the
48-month observation window) rather than dropping those rows or treating
"censored" as equivalent to "churned," which would bias every estimate
toward apps that happened to die early.
"""

import pandas as pd
import numpy as np
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_data():
    df = pd.read_csv(DATA_DIR / "playstore_apps.csv")
    print(f"Loaded {len(df)} apps, {df['churned'].sum()} churn events, "
          f"{(df['churned'] == 0).sum()} right-censored ({(df['churned'] == 0).mean():.1%})")
    return df


def kaplan_meier_overall(df: pd.DataFrame):
    kmf = KaplanMeierFitter()
    kmf.fit(durations=df["duration_months"], event_observed=df["churned"], label="All Apps")

    print("\n=== Kaplan-Meier: overall survival probability at key milestones ===")
    for month in [6, 12, 24, 36, 48]:
        prob = kmf.survival_function_at_times(month).values[0]
        print(f"  Survival probability at {month} months: {prob:.1%}")

    median = kmf.median_survival_time_
    if median == median:
        print(f"  Median survival time (50% of apps churned by): {median:.1f} months")
    else:
        print("  Median survival time: not reached within observation window")

    return kmf


def kaplan_meier_by_category(df: pd.DataFrame, categories=("Games", "Productivity", "Finance")):
    print(f"\n=== Kaplan-Meier: 24-month survival by category ({', '.join(categories)}) ===")
    fitted = {}
    for cat in categories:
        subset = df[df["category"] == cat]
        kmf = KaplanMeierFitter()
        kmf.fit(durations=subset["duration_months"], event_observed=subset["churned"], label=cat)
        fitted[cat] = kmf
        prob_24mo = kmf.survival_function_at_times(24).values[0]
        print(f"  {cat}: {prob_24mo:.1%} survival at 24 months (n={len(subset)})")

    games = df[df["category"] == "Games"]
    productivity = df[df["category"] == "Productivity"]
    result = logrank_test(
        games["duration_months"], productivity["duration_months"],
        event_observed_A=games["churned"], event_observed_B=productivity["churned"],
    )
    print(f"\n  Log-rank test (Games vs. Productivity): "
          f"p-value = {result.p_value:.4f} "
          f"({'significantly different survival' if result.p_value < 0.05 else 'no significant difference'})")

    return fitted


def cox_proportional_hazards(df: pd.DataFrame):
    model_df = df.copy()
    model_df["log_installs"] = np.log10(model_df["installs"])
    model_df["is_paid"] = (model_df["price"] > 0).astype(int)
    model_df["is_games_or_entertainment"] = model_df["category"].isin(["Games", "Entertainment"]).astype(int)

    cox_cols = ["duration_months", "churned", "rating", "log_installs",
                "is_paid", "days_since_update", "is_games_or_entertainment"]

    cph = CoxPHFitter()
    cph.fit(model_df[cox_cols], duration_col="duration_months", event_col="churned")

    print("\n=== Cox Proportional Hazards: what predicts churn? ===")
    cph.print_summary()

    print("\n=== Hazard ratios (exp(coef)) — interpretation ===")
    for var in ["rating", "log_installs", "is_paid", "days_since_update", "is_games_or_entertainment"]:
        hr = np.exp(cph.params_[var])
        direction = "lower" if hr < 1 else "higher"
        print(f"  {var}: HR = {hr:.3f} -> {direction} churn hazard per unit increase")

    return cph


def run():
    df = load_data()
    kaplan_meier_overall(df)
    kaplan_meier_by_category(df)
    cox_proportional_hazards(df)


if __name__ == "__main__":
    run()
