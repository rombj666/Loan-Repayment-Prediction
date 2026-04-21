import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.metrics import roc_auc_score

# 1. Load data
train = pd.read_csv("C:\\Users\\rombj\\Downloads\\learn_pytorch\\playground-series-s5e11\\train.csv")
test = pd.read_csv("C:\\Users\\rombj\\Downloads\\learn_pytorch\\playground-series-s5e11\\test.csv")

y = train['loan_paid_back']              # target
train_features = train.drop(columns=['loan_paid_back'])
test_features = test.copy()

# combine so that feature engineering + encoding are identical
data = pd.concat([train_features, test_features], ignore_index=True)

n_train = train_features.shape[0]

# 2.1 Loan-to-income ratio
data["loan_to_income"] = data["loan_amount"] / (data["annual_income"] + 1e-6)

# 2.2 Interest burden (loan size × interest rate)
data["interest_burden"] = data["loan_amount"] * data["interest_rate"]

# 2.3 High DTI flag
data["high_dti"] = (data["debt_to_income_ratio"] > 0.4).astype(int)

# 2.4 Income bins (5 quantiles)
data["income_bin"] = pd.qcut(
    data["annual_income"],
    q=5,
    labels=False,
    duplicates="drop"
)

# 2.5 Credit score bins (industry-style)
data["credit_bin"] = pd.cut(
    data["credit_score"],
    bins=[300, 580, 670, 740, 800, 900],
    labels=["Poor", "Fair", "Good", "VeryGood", "Excellent"],
    include_lowest=True
)

# 2.6 Extract grade + subgrade from grade_subgrade like "C3", "D1"
data["grade"] = data["grade_subgrade"].str[0]
data["subgrade"] = data["grade_subgrade"].str[1:].astype(int)

# 2.7 Simplify loan purpose (group very rare values into "Other")
purpose_counts = data["loan_purpose"].value_counts()
rare_purposes = purpose_counts[purpose_counts < 500].index
data["loan_purpose_simplified"] = data["loan_purpose"].replace(rare_purposes, "Other")

# 2.8 Simple employment flags
data["is_unemployed"]   = (data["employment_status"] == "Unemployed").astype(int)
data["is_self_employed"] = (data["employment_status"] == "Self-employed").astype(int)

# We no longer need these original columns as features
data = data.drop(columns=["grade_subgrade", "loan_purpose", "id"])

n_train = train.shape[0]
X       = data.iloc[:n_train, :]
test_X  = data.iloc[n_train:, :]

# 6.One-hot encode categoricals
data = pd.get_dummies(data)

# 7. Split back into TRAIN features and TEST features using row counts
X = data.iloc[:n_train, :]      # first part = train rows
test_X = data.iloc[n_train:, :] # remaining = test rows


# 8. Now we already have y from the original train
#XGBoost 
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42,stratify=y          
)

# Check class balance
pos = y_train.sum()
neg = len(y_train) - pos
scale_pos_weight = neg / pos
print("scale_pos_weight:", scale_pos_weight)

model = LGBMClassifier(
    n_estimators=2000,          # big, we’ll stop early
    learning_rate=0.03,
    num_leaves=63,             # complexity of trees
    max_depth=-1,              # -1 means no fixed max depth (controlled by num_leaves)
    subsample=0.8,             # row sampling
    colsample_bytree=0.8,      # column sampling
    reg_lambda=1.0,            # L2 regularization
    reg_alpha=0.0,             # L1 regularization
    objective='binary',
    metric='auc',
    scale_pos_weight=scale_pos_weight,
    random_state=42
)

    

model.fit(
    X_train, y_train,
    eval_set=[(X_valid, y_valid)],
    eval_metric='auc',
)

# validation AUC on your own split
valid_probs = model.predict_proba(X_valid)[:, 1]
val_auc = roc_auc_score(y_valid, valid_probs)
print("Validation AUC (LightGBM):", val_auc)

# import pandas as pd
# submission = pd.DataFrame({
#     "id": test["id"],
#     "loan_paid_back": valid_probs
# })
# submission.to_csv("submission.csv", index=False)
