
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

# Load subscriber data
subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")

# Load the saved Part B modelling table
modelling_table = pd.read_csv(
    OUTPUT_DIR / "part_b_modelling_table.csv"
)

# Load the trained churn model
churn_model = joblib.load(
    OUTPUT_DIR / "churn_model.joblib"
)

# Prepare the same features used in Part B
churn_features = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days",
    "city", "plan_id", "payment_mode", "auto_renew"
]

churn_data = subscribers[
    [col for col in churn_features
     if col not in ["n_success_6m", "n_failed_6m", "recency_days"]]
].copy()

churn_data["n_success_6m"] = modelling_table["n_success_6m"]
churn_data["n_failed_6m"] = modelling_table["n_failed_6m"]
churn_data["recency_days"] = modelling_table["recency_days"]

# Calculate churn probabilities
probabilities = churn_model.predict_proba(churn_data)[:, 1]

# Save probabilities with subscriber IDs
probability_table = pd.DataFrame({
    "subscriber_id": subscribers["subscriber_id"],
    "churn_probability": probabilities
})

probability_table.to_csv(
    OUTPUT_DIR / "churn_probabilities.csv",
    index=False
)

print("Churn probabilities saved successfully!")
print(probability_table.head(10).to_string(index=False))
