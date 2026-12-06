
import pandas as pd
import numpy as np
from pathlib import Path

from features import build_features
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load cleaned datasets
subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")
recharges = pd.read_csv(DATA_DIR / "recharges.csv")

# Build subscriber features using shared feature builder
subscribers = build_features(subscribers, recharges)

# Target column
y = subscribers["churned"].astype(int)

# Remove columns that cause data leakage
leakage_columns = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

# Feature columns
numeric_features = [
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
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

feature_columns = numeric_features + categorical_features

X = subscribers[feature_columns].copy()

# Split into train, validation and test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25,
    stratify=y_train_val,
    random_state=42
)

print("\nPART B DATA PREPARATION")
print("----------------------")
print("Total subscribers:", len(X))
print("Churned subscribers:", int(y.sum()))
print("Churn percentage:", round(y.mean() * 100, 2), "%")
print("Missing recency values:", X["recency_days"].isna().sum())
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))
print("Training churners:", int(y_train.sum()))
print("Validation churners:", int(y_val.sum()))
print("Test churners:", int(y_test.sum()))

# Save the prepared modelling table
subscribers.to_csv(
    OUTPUT_DIR / "part_b_modelling_table.csv",
    index=False
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both preprocessing pipelines
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform validation and test data
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

# Check missing values after preprocessing
print("\nPREPROCESSING RESULTS")
print("---------------------")
print("Output columns:", X_train_processed.shape[1])
print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Test shape:", X_test_processed.shape)

print(
    "Missing values after transformation:",
    np.isnan(X_train_processed.toarray()
    if hasattr(X_train_processed, "toarray")
    else X_train_processed).sum()
)

# Learned preprocessing statistics
age_median = preprocessor.named_transformers_[
    "num"
].named_steps["imputer"].statistics_[1]

tenure_mean = preprocessor.named_transformers_[
    "num"
].named_steps["scaler"].mean_[0]

print("Learned median age:", age_median)
print("Learned tenure mean:", round(tenure_mean, 2))
print("Full-data tenure mean:", round(X["tenure_months"].mean(), 2))
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Create a separate dataset for leakage experiment
leakage_features = numeric_features + categorical_features + leakage_columns

X_leak = subscribers[leakage_features].copy()

# Split using the same train-validation split
X_leak_train_val, X_leak_test, y_leak_train_val, y_leak_test = train_test_split(
    X_leak, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_leak_train, X_leak_val, y_leak_train, y_leak_val = train_test_split(
    X_leak_train_val, y_leak_train_val,
    test_size=0.25,
    stratify=y_leak_train_val,
    random_state=42
)

# Preprocessing for leakage experiment
leak_preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features + ["next_cycle_recharge_inr"]),

    ("cat", Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features + ["closure_request_logged"])
])

leak_model = Pipeline(steps=[
    ("preprocessor", leak_preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

leak_model.fit(X_leak_train, y_leak_train)

leak_predictions = leak_model.predict(X_leak_val)

print("\nLEAKAGE EXPERIMENT")
print("-----------------")
print("Validation accuracy:", round(
    accuracy_score(y_leak_val, leak_predictions), 3
))
print("Validation F1:", round(
    f1_score(y_leak_val, leak_predictions), 3
))
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Majority class baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_processed, y_train)

baseline_predictions = baseline.predict(X_val_processed)

print("\nBASELINE MODEL")
print("--------------")
print("Accuracy:", round(accuracy_score(y_val, baseline_predictions), 3))
print("F1:", round(f1_score(y_val, baseline_predictions), 3))

# Logistic Regression model
logistic_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

print("\nLOGISTIC REGRESSION")
print("-------------------")
print("Accuracy:", round(accuracy_score(y_val, logistic_predictions), 3))
print("Precision:", round(precision_score(y_val, logistic_predictions), 3))
print("Recall:", round(recall_score(y_val, logistic_predictions), 3))
print("F1:", round(f1_score(y_val, logistic_predictions), 3))
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Decision Tree
tree_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])

tree_model.fit(X_train, y_train)

tree_train_predictions = tree_model.predict(X_train)
tree_val_predictions = tree_model.predict(X_val)

# Random Forest
rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

rf_model.fit(X_train, y_train)

rf_train_predictions = rf_model.predict(X_train)
rf_val_predictions = rf_model.predict(X_val)

print("\nDECISION TREE")
print("-------------")
print("Training accuracy:", round(
    accuracy_score(y_train, tree_train_predictions), 3
))
print("Validation F1:", round(
    f1_score(y_val, tree_val_predictions), 3
))

print("\nRANDOM FOREST")
print("-------------")
print("Training accuracy:", round(
    accuracy_score(y_train, rf_train_predictions), 3
))
print("Validation F1:", round(
    f1_score(y_val, rf_val_predictions), 3
))
print("\nDECISION TREE DEPTH COMPARISON")
print("-----------------------------")

for depth in range(1, 11):

    depth_model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    depth_model.fit(X_train, y_train)

    train_pred = depth_model.predict(X_train)
    val_pred = depth_model.predict(X_val)

    train_accuracy = accuracy_score(y_train, train_pred)
    val_f1 = f1_score(y_val, val_pred)

    print(
        f"Depth {depth}: "
        f"Training Accuracy = {train_accuracy:.3f}, "
        f"Validation F1 = {val_f1:.3f}"
    )
    from sklearn.model_selection import StratifiedKFold, GridSearchCV

# 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Logistic Regression pipeline
lr_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

# Parameters to test
lr_parameters = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

# Grid Search
lr_grid = GridSearchCV(
    lr_pipeline,
    lr_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

lr_grid.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION CROSS-VALIDATION")
print("-----------------------------------")
print("Best C:", lr_grid.best_params_["model__C"])
print("Best CV F1:", round(lr_grid.best_score_, 3))

# Standard deviation of best parameter's CV scores
best_index = lr_grid.best_index_
print("CV F1 standard deviation:", round(
    lr_grid.cv_results_["std_test_score"][best_index], 3
))
# Random Forest pipeline
rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

# Parameters to test
rf_parameters = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

# Grid Search
rf_grid = GridSearchCV(
    rf_pipeline,
    rf_parameters,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

print("\nRANDOM FOREST CROSS-VALIDATION")
print("-----------------------------")
print("Best parameters:", rf_grid.best_params_)
print("Best CV F1:", round(rf_grid.best_score_, 3))

best_index = rf_grid.best_index_

print("CV F1 standard deviation:", round(
    rf_grid.cv_results_["std_test_score"][best_index], 3
))
# Get tuned models
best_lr_model = lr_grid.best_estimator_
best_rf_model = rf_grid.best_estimator_

# Get validation probabilities
lr_probabilities = best_lr_model.predict_proba(X_val)[:, 1]
rf_probabilities = best_rf_model.predict_proba(X_val)[:, 1]

# Calculate business cost
def calculate_cost(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    from sklearn.metrics import confusion_matrix

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    cost = (1200 * fn) + (300 * fp)

    return cost, tn, fp, fn, tp

# Test thresholds
thresholds = np.arange(0.10, 0.91, 0.05)

print("\nLOGISTIC REGRESSION THRESHOLD COSTS")
print("----------------------------------")

lr_costs = []

for threshold in thresholds:
    cost, tn, fp, fn, tp = calculate_cost(
        y_val, lr_probabilities, threshold
    )
    lr_costs.append((cost, threshold))
    print(f"Threshold: {threshold:.2f}, Cost: Rs. {cost}")

best_lr_cost, best_lr_threshold = min(lr_costs)

print("\nBest LR threshold:", round(best_lr_threshold, 2))
print("Best LR validation cost: Rs.", best_lr_cost)

print("\nRANDOM FOREST THRESHOLD COSTS")
print("----------------------------")

rf_costs = []

for threshold in thresholds:
    cost, tn, fp, fn, tp = calculate_cost(
        y_val, rf_probabilities, threshold
    )
    rf_costs.append((cost, threshold))
    print(f"Threshold: {threshold:.2f}, Cost: Rs. {cost}")

best_rf_cost, best_rf_threshold = min(rf_costs)

print("\nBest RF threshold:", round(best_rf_threshold, 2))
print("Best RF validation cost: Rs.", best_rf_cost)
from sklearn.metrics import confusion_matrix

# Test probabilities
lr_test_prob = best_lr_model.predict_proba(X_test)[:, 1]
rf_test_prob = best_rf_model.predict_proba(X_test)[:, 1]

# Predictions using selected thresholds
lr_test_pred = (lr_test_prob >= best_lr_threshold).astype(int)
rf_test_pred = (rf_test_prob >= best_rf_threshold).astype(int)

def evaluate_test_model(name, y_true, predictions):
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    print(f"\n{name}")
    print("-" * 30)
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)
    print("Precision:", round(precision_score(y_true, predictions), 3))
    print("Recall:", round(recall_score(y_true, predictions), 3))
    print("F1:", round(f1_score(y_true, predictions), 3))
    print("Test cost: Rs.", 1200 * fn + 300 * fp)

print("\nFINAL TEST EVALUATION")

evaluate_test_model("LOGISTIC REGRESSION", y_test, lr_test_pred)
evaluate_test_model("RANDOM FOREST", y_test, rf_test_pred)

print("\nNO ACTION COST: Rs.", 123600)
print("OFFER EVERYONE COST: Rs.", 113100)
import joblib

# FEATURE IMPORTANCE
print("\nRANDOM FOREST TOP 5 FEATURES")
print("----------------------------")

rf_feature_names = best_rf_model.named_steps[
    "preprocessor"
].get_feature_names_out()

rf_importances = best_rf_model.named_steps[
    "model"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": rf_feature_names,
    "Importance": rf_importances
}).sort_values(by="Importance", ascending=False)

print(importance_df.head(5).to_string(index=False))


# LOGISTIC REGRESSION COEFFICIENTS
print("\nLOGISTIC REGRESSION COEFFICIENTS")
print("--------------------------------")

lr_feature_names = best_lr_model.named_steps[
    "preprocessor"
].get_feature_names_out()

lr_coefficients = best_lr_model.named_steps[
    "model"
].coef_[0]

coefficient_df = pd.DataFrame({
    "Feature": lr_feature_names,
    "Coefficient": lr_coefficients
})

print("Top positive coefficients:")
print(
    coefficient_df.nlargest(3, "Coefficient").to_string(index=False)
)

print("\nTop negative coefficients:")
print(
    coefficient_df.nsmallest(3, "Coefficient").to_string(index=False)
)


# SAVE SELECTED RANDOM FOREST MODEL
model_path = OUTPUT_DIR / "churn_model.joblib"

joblib.dump(best_rf_model, model_path)

# Reload model
loaded_model = joblib.load(model_path)

# Check predictions are identical
original_predictions = best_rf_model.predict_proba(X_test)
loaded_predictions = loaded_model.predict_proba(X_test)

print("\nMODEL SAVING")
print("------------")
print("Model saved:", model_path)
print(
    "Reload predictions identical:",
    np.allclose(original_predictions, loaded_predictions)
)


# SAVE TEST SCORES
test_scores = pd.DataFrame({
    "subscriber_id": subscribers.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": loaded_model.predict_proba(X_test)[:, 1],
    "churned": y_test.values
})

test_scores.to_csv(
    OUTPUT_DIR / "test_scores.csv",
    index=False
)

# Save selected threshold
with open(OUTPUT_DIR / "churn_threshold.txt", "w") as file:
    file.write(str(best_rf_threshold))

print("Test scores saved:", OUTPUT_DIR / "test_scores.csv")
print("Test score rows:", len(test_scores))
print("Selected threshold:", best_rf_threshold)