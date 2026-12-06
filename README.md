# Tata Play Subscriber Retention & Support Copilot

## Project Overview
This project analyzes Tata Play subscriber data and builds a machine learning model to identify customers who may churn (stop using the service).

## Part A — Data Preparation

### Data Generation
Generated sample datasets for subscribers, recharges, support tickets, plans, and policy documents.

### Data Cleaning
- Cleaned subscriber and recharge datasets.
- Prepared clean CSV files.
- Stored cleaned data in an SQLite database.

### SQL Analysis
Created queries to analyze:
- Revenue by subscription plan.
- Subscribers who never successfully recharged.
- Top subscribers by city.
- Recharge history and running totals.

## Part B — Churn Prediction

### 1. Problem Definition
The target variable is `churned`.
- 0 = Subscriber stays.
- 1 = Subscriber churns.

The model helps the retention team identify subscribers who may leave.

### 2. Dataset Summary
- Total subscribers: 2,400
- Churned subscribers: 514
- Churn percentage: 21.42%
- Missing recency values: 76

### 3. Feature Preparation
Created:
- `n_success_6m`: Successful recharges in the previous six months.
- `n_failed_6m`: Failed recharges in the previous six months.
- `recency_days`: Days since the last successful recharge.

Used 12 numerical and 4 categorical features.

### 4. Train, Validation and Test Split

| Dataset | Rows |
|---|---:|
| Training | 1,440 |
| Validation | 480 |
| Test | 480 |

Used stratified splitting with random state 42.

### 5. Data Preprocessing
- Median imputation for numerical features.
- Standard scaling for numerical features.
- Most frequent imputation for categorical features.
- One-hot encoding for categorical features.

The transformed dataset contained 31 columns and no missing values.

Preprocessing was fitted only on training data.

### 6. Data Leakage Experiment
Tested `closure_request_logged` and `next_cycle_recharge_inr`.

The experiment achieved validation F1 of 0.961. These features contain information unavailable at the intended prediction time, so they were excluded from the actual models.

### 7. Model Comparison

| Model | Validation F1 |
|---|---:|
| Majority baseline | 0.000 |
| Logistic Regression | 0.560 |
| Decision Tree | 0.459 |
| Random Forest | 0.514 |

### 8. Decision Tree Depth Experiment
The best validation F1 was achieved at depth 6, with an F1 score of 0.545.

Increasing tree depth increased training accuracy while validation performance declined, indicating overfitting.

### 9. Cross-Validation
Used five-fold StratifiedKFold cross-validation.

- Logistic Regression best C: 100
- Logistic Regression CV F1: 0.507
- Random Forest best parameters: 100 estimators, max depth 8, max features 5
- Random Forest CV F1: 0.439

Logistic Regression showed more consistent results across folds.

### 10. Threshold Selection
- False negative cost: ₹1,200
- False positive cost: ₹300

Selected using validation data:
- Logistic Regression threshold: 0.20; cost ₹56,400.
- Random Forest threshold: 0.30; cost ₹53,100.

Random Forest had the lower validation cost.

### 11. Final Test Evaluation

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Precision | 0.457 | 0.525 |
| Recall | 0.835 | 0.718 |
| F1 score | 0.591 | 0.607 |
| Test cost | ₹51,000 | ₹54,900 |

Random Forest was selected based on its lower validation cost, not its test performance.

### 12. Feature Importance
Top five Random Forest features:
1. Support calls in the last 90 days.
2. Recency days.
3. Tenure months.
4. Successful recharges in six months
## Part C — Customer Segmentation and Spending Analysis

### 1. Customer Segmentation

Used K-Means clustering to divide 2,400 subscribers into four customer segments using:
- Tenure
- Weekly hours watched
- Monthly recharge amount

The four segments are:
- Regular
- Engaged
- Premium
- At-Risk

The final segmentation results were saved in `outputs/segments.csv`.

### 2. Customer Spending Prediction

Compared three regression models:
- Linear Regression
- Ridge Regression
- Lasso Regression

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 132.08 | 167.28 | 0.588 |
| Ridge Regression | 132.08 | 167.28 | 0.588 |
| Lasso Regression | 132.09 | 167.23 | 0.589 |

Lasso Regression achieved the highest R² score of 0.589.

### 3. Revenue at Risk

Used the trained churn prediction model to identify subscribers predicted to churn.

- Subscribers at risk: 638
- Monthly revenue at risk: ₹309,178

### 4. Retention Priority

Generated a list of the top 15 subscribers for retention campaigns, prioritizing subscribers with higher monthly recharge amounts among those predicted to churn.

Saved in `outputs/retention_priority.csv`.

### Part C Output Files

- `outputs/segments.csv`
- `outputs/retention_priority.csv`

## Part D — Support Copilot

### Task 1: Reliable LLM Client

Created `llm_client.py` to communicate with the supplied offline `mock_llm.py`.

The client supports:
- Authorization and Content-Type headers.
- Chat request payload with model, messages, temperature and max_tokens.
- Automatic retry for HTTP 429 errors, with exponential backoff.
- Clear errors for HTTP 400, 401 and 404.
- Detection of responses stopped because of the token limit.
- Optional live mode using `LLM_MODE=live` and the `LLM_API_KEY` environment variable.

#### Test Results

| Test | Result |
|---|---|
| Basic mock LLM call | Passed |
| 30 calls with rate-limit retries | Passed |
| Token limit (`max_tokens=3`) | Passed |
| No conversation memory | Passed |
| Earlier messages supplied in context | Passed |
| Missing Authorization | HTTP 401 |
| Wrong URL | HTTP 404 |

The 30-call test completed successfully. The client recovered from rate limits using automatic retries.
### Task 5: Retention Brief Generator

Implemented `copilot.py` to generate personalized retention briefs for the top 15 subscribers in `outputs/retention_priority.csv`.

The generator:
- Reads subscriber tenure and failed recharge counts from the SQLite database using SQL.
- Uses the shared feature builder from `src/features.py`.
- Loads the trained churn model and verifies churn probabilities.
- Assigns risk bands: High, Medium and Low.
- Retrieves the top 3 relevant retention policy chunks.
- Generates structured retention briefs using the LLM.
- Validates the response using Pydantic and retries invalid responses.
- Saves validated records to `outputs/retention_briefs.jsonl`.

#### Task 5 Results

- Total subscribers processed: 15
- Valid retention briefs: 15
- High-risk subscribers: 11
- Medium-risk subscribers: 4
- Low-risk subscribers: 0

| Recommended action | Count |
|---|---:|
| Loyalty discount of 15% | 8 |
| No retention offer | 4 |
| Auto-renew setup call and 7-day grace extension | 2 |
| Free add-on pack for 2 months | 1 |

#### Validation Results

| Validation | Result |
|---|---|
| Total records | 15 |
| Subscriber IDs match | Passed |
| Risk bands match | Passed |
| Policy source filenames valid | Passed |
| Recommended actions present | Passed |

Output saved in `outputs/retention_briefs.jsonl`.

### Retention Policy Rules

| Subscriber condition | Recommended action |
|---|---|
| High risk and 3 or more failed recharges | Auto-renew setup call and 7-day grace extension |
| High risk and tenure of 12 months or more | 15% discount on next three recharges |
| High risk and tenure below 12 months | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer; continue monitoring |

### Limitations and Next Steps

**Limitations**
- The project uses synthetic subscriber and recharge data, which may not represent real customer behaviour.
- Churn predictions depend on the quality and availability of historical data.
- The offline mock LLM does not represent the full performance of a production language model.
- Policy recommendations are limited to the available policy documents.
- Model performance may change when applied to new subscriber populations.

**Next Steps**
- Test the model using real, anonymized subscriber data.
- Monitor churn prediction performance over time.
- Improve the model using additional customer behaviour features.
- Integrate the copilot with a live customer support system.
- Evaluate the system using a production LLM and human review.