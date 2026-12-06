
import pandas as pd


def build_features(subscribers, recharges):
    """
    Build the same subscriber features used by the churn model.
    Recharge information is calculated up to 31 March 2026.
    """

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"]
    )

    cutoff_date = pd.Timestamp("2026-03-31")
    six_month_start = pd.Timestamp("2025-10-01")

    recent = recharges[
        (recharges["recharge_date"] >= six_month_start)
        & (recharges["recharge_date"] <= cutoff_date)
    ].copy()

    success = recent[recent["status"] == "success"]
    failed = recent[recent["status"] == "failed"]

    success_counts = success.groupby("subscriber_id").size()
    failed_counts = failed.groupby("subscriber_id").size()

    last_success = success.groupby("subscriber_id")[
        "recharge_date"
    ].max()

    subscribers["n_success_6m"] = (
        subscribers["subscriber_id"]
        .map(success_counts)
        .fillna(0)
    )

    subscribers["n_failed_6m"] = (
        subscribers["subscriber_id"]
        .map(failed_counts)
        .fillna(0)
    )

    subscribers["last_success_date"] = (
        subscribers["subscriber_id"].map(last_success)
    )

    subscribers["recency_days"] = (
        cutoff_date - subscribers["last_success_date"]
    ).dt.days

    return subscribers
