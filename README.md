# Logistic Regression: Customer Churn Classification

Predicts whether a telecom customer will churn (leave the company) from tenure, monthly charges, contract type and other customer details using the Telco Customer Churn dataset.

## Files

- `demo.ipynb`: the code
- `WA_Fn-UseC_-Telco-Customer-Churn.csv`: the data (7,043 rows, 21 columns)

## Requirements

- Python 3
- VS Code with the Python and Jupyter extensions
- Libraries: `pip install pandas scikit-learn`

## How to run

1. Keep the notebook and CSV in the same folder.
2. Open the notebook in VS Code.
3. Click **Select Kernel** and choose your Python.
4. Click **Run All**.

## Steps

1. Load the data with `pd.read_csv` and check its shape.
2. Clean `TotalCharges`: convert to numbers with `pd.to_numeric(errors="coerce")` and drop the 11 blank rows with `dropna`.
3. Select the features (X): numeric columns `tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`, plus 15 categorical columns such as `Contract`, `InternetService` and `PaymentMethod`. `customerID` is dropped because it is only an identifier.
4. Select the target (y): `Churn`, mapped from No/Yes to 0/1 with `map`.
5. Preprocess the data with `ColumnTransformer`:
   - `StandardScaler` scales the numeric columns.
   - `OneHotEncoder(drop="first", handle_unknown="ignore")` converts the categorical columns to numbers.
6. Split into 80% training and 20% testing data with `train_test_split` (`stratify=y` keeps the churn ratio equal, `random_state=42` makes results repeatable).
7. Train the `LogisticRegression` model (`max_iter=1000`) inside a `Pipeline` so preprocessing and training run together.
8. Predict churn on the test data with `predict`.
9. Evaluate with `accuracy_score`, `confusion_matrix` and `classification_report`.

## Methods used

| Method | Purpose |
|---|---|
| `pd.read_csv` | Load the dataset |
| `pd.to_numeric`, `dropna` | Clean `TotalCharges` |
| `map` | Convert Churn (No/Yes) to 0/1 |
| `StandardScaler` | Scale numeric features |
| `OneHotEncoder` | Encode categorical features |
| `ColumnTransformer` | Apply different preprocessing to different columns |
| `Pipeline` | Chain preprocessing and model |
| `train_test_split` | Split data into train and test sets |
| `LogisticRegression` | Classification model |
| `accuracy_score` | Overall percentage of correct predictions |
| `confusion_matrix` | Correct and wrong predictions per class |
| `classification_report` | Precision, recall and F1-score |

## Results

| Item | Value (approx.) |
|---|---|
| Training rows | 5,625 |
| Testing rows | 1,407 |
| Accuracy | 0.8053 (80.5%) |
| Precision (Churn) | 0.65 |
| Recall (Churn) | 0.57 |
| F1-score (Churn) | 0.61 |

Confusion matrix: 918 correct "No Churn", 215 correct "Churn", 115 false alarms, 159 missed churners.

## Limitations

About 73% of customers do not churn, so always predicting "No" would already give about 73% accuracy. The model beats that, but recall for churners is only 0.57, which means it misses about 43% of customers who actually leave. Adding `class_weight="balanced"` to `LogisticRegression` can improve this, with a small drop in overall accuracy.
Author 
Shalini Devi V 
