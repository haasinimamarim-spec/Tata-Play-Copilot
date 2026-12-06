
import pandas as pd
import sqlite3
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# Read raw datasets
subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")
plans = pd.read_csv(RAW_DIR / "plans.csv")

# -------------------------------
# 1. CLEAN SUBSCRIBERS
# -------------------------------

# Remove duplicate rows
subscribers = subscribers.drop_duplicates()

# Standardize city names
city_map = {
    "madras": "Chennai",
    "chennai": "Chennai",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "pune": "Pune"
}

subscribers["city"] = (
    subscribers["city"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(city_map)
)

# Standardize auto-renew values
subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
    .replace({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

# Convert numeric columns
numeric_columns = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "next_cycle_recharge_inr",
    "churned"
]

for column in numeric_columns:
    subscribers[column] = pd.to_numeric(
        subscribers[column], errors="coerce"
    )

# Invalid ages become missing values
subscribers.loc[
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100),
    "age"
] = pd.NA

# -------------------------------
# 2. CLEAN RECHARGES
# -------------------------------

# Remove exact duplicate rows
recharges = recharges.drop_duplicates()

# Remove recharge records for unknown subscribers
recharges = recharges[
    recharges["subscriber_id"].isin(
        subscribers["subscriber_id"]
    )
].copy()

# Standardize status
recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Convert recharge amount to number
recharges["amount_inr"] = (
    recharges["amount_inr"]
    .astype("string")
    .str.replace("INR ", "", regex=False)
    .str.strip()
)

recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# Rebuild missing/invalid amounts using subscriber monthly recharge
monthly_amount = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

missing_amount = recharges["amount_inr"].isna()

recharges.loc[missing_amount, "amount_inr"] = (
    recharges.loc[missing_amount, "subscriber_id"]
    .map(monthly_amount)
)

# Convert recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

# -------------------------------
# 3. SAVE CLEAN CSV FILES
# -------------------------------

subscribers.to_csv(
    CLEAN_DIR / "subscribers.csv", index=False
)

recharges.to_csv(
    CLEAN_DIR / "recharges.csv", index=False
)

plans.to_csv(
    CLEAN_DIR / "plans.csv", index=False
)

# -------------------------------
# 4. SAVE DATA INTO SQLITE
# -------------------------------

database_path = BASE_DIR / "data" / "tataplay.db"

with sqlite3.connect(database_path) as connection:
    subscribers.to_sql(
        "subscribers", connection,
        if_exists="replace", index=False
    )

    recharges.to_sql(
        "recharges", connection,
        if_exists="replace", index=False
    )

    plans.to_sql(
        "plans", connection,
        if_exists="replace", index=False
    )

# -------------------------------
# 5. DISPLAY RESULTS
# -------------------------------

print("PART A DATA CLEANING COMPLETED")
print("--------------------------------")
print("Subscribers:", len(subscribers))
print("Recharges:", len(recharges))
print("Plans:", len(plans))

successful_recharges = recharges[
    recharges["status"] == "success"
]

print(
    "Successful recharge revenue:",
    successful_recharges["amount_inr"].sum()
)

print("Clean CSV files saved in data/clean")
print("SQLite database saved in data/tataplay.db")
