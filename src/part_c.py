
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load subscribers
subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")

# Features for customer segmentation
cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_cluster = subscribers[cluster_features].copy()

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

# Compare K values from 2 to 8
print("\nK-MEANS SEGMENTATION RESULTS")
print("----------------------------")

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    print(
        f"K={k}: Inertia={inertia:.2f}, "
        f"Silhouette={silhouette:.4f}"
    )

# FINAL CUSTOMER SEGMENTATION
print("\nFINAL K-MEANS SEGMENTATION")
print("--------------------------")

kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = kmeans.fit_predict(X_scaled)

# Profile each segment
profile = subscribers.groupby("segment_id").agg(
    size=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).round(3)

print(profile)

# Give business names to segments
segment_names = {}

for segment_id, row in profile.iterrows():
    if row["mean_tenure"] < 12 and row["churn_rate"] > 0.25:
        segment_names[segment_id] = "At-Risk"
    elif row["mean_recharge"] > 800:
        segment_names[segment_id] = "Premium"
    elif row["mean_hours"] > 20:
        segment_names[segment_id] = "Engaged"
    else:
        segment_names[segment_id] = "Regular"

subscribers["segment_name"] = subscribers["segment_id"].map(segment_names)

# Save segments
segments = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments.to_csv(
    OUTPUT_DIR / "segments.csv",
    index=False
)

print("\nSEGMENT NAMES")
print(segment_names)

print("\nSegments saved:", OUTPUT_DIR / "segments.csv")
print("Total subscribers:", len(segments))

# CUSTOMER SPENDING PREDICTION

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\nCUSTOMER SPENDING PREDICTION")
print("----------------------------")

# Prepare features and target
spending_features = [
    "tenure_months",
    "age",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "add_on_count"
]

X_spending = subscribers[spending_features].copy()
y_spending = subscribers["monthly_recharge_inr"]

# Handle missing values
X_spending = X_spending.fillna(X_spending.median())

# Split data
X_train_sp, X_test_sp, y_train_sp, y_test_sp = train_test_split(
    X_spending,
    y_spending,
    test_size=0.20,
    random_state=42
)

# Compare models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=1.0)
}

for name, model in models.items():
    model.fit(X_train_sp, y_train_sp)
    predictions = model.predict(X_test_sp)

    print(f"\n{name}")
    print("MAE:", round(mean_absolute_error(y_test_sp, predictions), 2))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test_sp, predictions)), 2))
    print("R2:", round(r2_score(y_test_sp, predictions), 3))

# REVENUE AT RISK

print("\nREVENUE AT RISK")
print("----------------")

# Use the selected churn model from Part B
import joblib

model_path = OUTPUT_DIR / "churn_model.joblib"
churn_model = joblib.load(model_path)

# Recreate the features used by the Part B model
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

# Add recharge features from the saved Part B modelling table
modelling_table = pd.read_csv(
    OUTPUT_DIR / "part_b_modelling_table.csv"
)

churn_data["n_success_6m"] = modelling_table["n_success_6m"]
churn_data["n_failed_6m"] = modelling_table["n_failed_6m"]
churn_data["recency_days"] = modelling_table["recency_days"]

# Predict churn probabilities
probabilities = churn_model.predict_proba(churn_data)[:, 1]

threshold = float(
    open(OUTPUT_DIR / "churn_threshold.txt").read()
)

subscribers["predicted_churn"] = (
    probabilities >= threshold
).astype(int)

# Calculate revenue at risk
at_risk = subscribers[
    subscribers["predicted_churn"] == 1
]

revenue_at_risk = at_risk["monthly_recharge_inr"].sum()

print("Subscribers at risk:", len(at_risk))
print("Monthly revenue at risk: Rs.", round(revenue_at_risk, 2))
# TOP 15 RETENTION PRIORITY SUBSCRIBERS

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
priority = subscribers[subscribers["predicted_churn"] == 1].copy()

priority["priority_score"] = (
    priority["monthly_recharge_inr"] *
    priority["predicted_churn"]
)

priority = priority.sort_values(
    by="priority_score",
    ascending=False
)

top_15 = priority[
    ["subscriber_id", "segment_name", "monthly_recharge_inr",
     "predicted_churn", "priority_score"]
].head(15)

print(top_15)

top_15.to_csv(
    OUTPUT_DIR / "retention_priority.csv",
    index=False
)

print("\nTop 15 retention priority list saved.")