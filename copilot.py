
import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

from llm_client import call_llm
import mock_llm

from src.features import build_features
from policy_assistant import build_collection, retrieve, make_context


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DB_PATH = DATA_DIR / "tataplay.db"

CUTOFF_START = "2025-10-01"
CUTOFF_END = "2026-03-31"

FEATURE_COLUMNS = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def get_sql_facts(connection, subscriber_id):
    query = """
        SELECT
            s.tenure_months,
            COALESCE(
                SUM(
                    CASE
                        WHEN r.status = 'failed'
                        AND date(r.recharge_date)
                            BETWEEN date(?) AND date(?)
                        THEN 1
                        ELSE 0
                    END
                ),
                0
            ) AS n_failed_6m
        FROM subscribers s
        LEFT JOIN recharges r
            ON s.subscriber_id = r.subscriber_id
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
    """

    result = connection.execute(
        query,
        (CUTOFF_START, CUTOFF_END, subscriber_id)
    ).fetchone()

    if result is None:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    return result[0], result[1]


def get_risk_band(probability):
    if probability >= 0.40:
        return "High"
    elif probability >= 0.20:
        return "Medium"
    return "Low"


def build_brief(
    subscriber_id,
    subscribers,
    recharges,
    model,
    probability_table,
    segments,
    connection,
    collection
):
    # 1. Read tenure and failed recharges from SQLite
    tenure_months, failed_recharges = get_sql_facts(
        connection, subscriber_id
    )

    # 2. Build the same features used by Part B
    all_features = build_features(subscribers, recharges)

    feature_row = all_features[
        all_features["subscriber_id"] == subscriber_id
    ].copy()

    if feature_row.empty:
        raise ValueError(f"Feature row missing: {subscriber_id}")

    # Use the SQLite values
    feature_row.loc[:, "tenure_months"] = tenure_months
    feature_row.loc[:, "n_failed_6m"] = failed_recharges

    # Convert missing values to NaN
    feature_row = feature_row.replace({None: np.nan})

    # 3. Re-score the subscriber
    churn_probability = float(
        model.predict_proba(
            feature_row[FEATURE_COLUMNS]
        )[0, 1]
    )

    # 4. Check agreement with the saved probability
    saved_probability = float(
        probability_table.loc[
            probability_table["subscriber_id"] == subscriber_id,
            "churn_probability"
        ].iloc[0]
    )

    assert round(churn_probability, 4) == round(saved_probability, 4), (
        f"Probability mismatch for {subscriber_id}: "
        f"{churn_probability:.4f} vs {saved_probability:.4f}"
    )

    risk_band = get_risk_band(churn_probability)

    # 5. Get the subscriber segment
    segment = segments.loc[
        segments["subscriber_id"] == subscriber_id,
        "segment_name"
    ].iloc[0]

    # 6. Retrieve the top 3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{failed_recharges} failed recharges"
    )

    matches = retrieve(query, collection, k=3)
    context = make_context(matches)

    if not matches:
        raise ValueError("No policy chunks were retrieved.")

    # 7. Prepare the messages for the mock LLM
    system_message = {
        "role": "system",
        "content": (
            "RETENTION BRIEF\n"
            "Create a subscriber retention brief using only the "
            "provided policy context. Return valid JSON only. "
            "Do not invent policy rules or policy filenames."
        )
    }

    user_message = {
        "role": "user",
        "content": (
            f"FACTS:\n"
            f"subscriber_id: {subscriber_id}\n"
            f"risk_band: {risk_band}\n"
            f"tenure_months: {tenure_months}\n"
            f"failed_recharges_6m: {failed_recharges}\n"
            f"segment: {segment}\n\n"
            f"POLICY CONTEXT:\n{context}"
        )
    }

    messages = [system_message, user_message]

    # 8. Validate the LLM response and retry if necessary
    valid_brief = None
    retrieved_sources = {item["source"] for item in matches}

    for attempt in range(3):
        raw_reply = call_llm(messages)

        try:
            data = json.loads(raw_reply)
            brief = RetentionBrief.model_validate(data)

            if brief.subscriber_id != subscriber_id:
                raise ValueError("Subscriber ID does not match.")

            if brief.risk_band != risk_band:
                raise ValueError("Risk band does not match.")

            if brief.policy_source not in retrieved_sources:
                raise ValueError("Policy source was not retrieved.")

            valid_brief = brief
            break

        except (json.JSONDecodeError, ValidationError, ValueError) as error:
            messages.append({
                "role": "assistant",
                "content": raw_reply
            })

            messages.append({
                "role": "user",
                "content": (
                    f"Your previous response failed validation: {error}. "
                    "Return corrected JSON only. Use the same facts "
                    "and only a policy filename in the provided context."
                )
            })

    if valid_brief is None:
        raise ValueError(
            f"Could not create a valid brief for {subscriber_id}"
        )

    # 9. Return facts and the validated brief
    return {
        "subscriber_id": subscriber_id,
        "tenure_months": int(tenure_months),
        "failed_recharges_6m": int(failed_recharges),
        "churn_probability": round(churn_probability, 6),
        "risk_band": risk_band,
        "segment": segment,
        "brief": valid_brief.model_dump()
    }


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load project data
    subscribers = pd.read_csv(DATA_DIR / "clean" / "subscribers.csv")
    recharges = pd.read_csv(DATA_DIR / "clean" / "recharges.csv")

    priority = pd.read_csv(
        OUTPUT_DIR / "retention_priority.csv"
    )

    probability_table = pd.read_csv(
        OUTPUT_DIR / "churn_probabilities.csv"
    )

    segments = pd.read_csv(
        OUTPUT_DIR / "segments.csv"
    )

    model = joblib.load(
        OUTPUT_DIR / "churn_model.joblib"
    )

    # Connect to SQLite
    connection = sqlite3.connect(DB_PATH)

    # Build the policy collection
    print("Building policy collection...")
    client, collection, documents = build_collection()

    mock_llm.reset()

    output_path = OUTPUT_DIR / "retention_briefs.jsonl"

    results = []

    try:
        with open(output_path, "w", encoding="utf-8") as file:
            for number, subscriber_id in enumerate(
                priority["subscriber_id"], start=1
            ):
                print(
                    f"Processing subscriber {number}/"
                    f"{len(priority)}: {subscriber_id}"
                )

                result = build_brief(
                    subscriber_id,
                    subscribers,
                    recharges,
                    model,
                    probability_table,
                    segments,
                    connection,
                    collection
                )

                file.write(json.dumps(result) + "\n")
                results.append(result)

    finally:
        connection.close()

    # Print summary
    print("\nRetention briefs generated successfully!")
    print("Total valid briefs:", len(results))

    print("\nRisk band counts:")
    print(
        pd.Series(
            [item["risk_band"] for item in results]
        ).value_counts().to_string()
    )

    print("\nRecommended actions:")
    print(
        pd.Series(
            [item["brief"]["recommended_action"] for item in results]
        ).value_counts().to_string()
    )

    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()
