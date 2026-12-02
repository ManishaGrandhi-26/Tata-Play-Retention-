import os
import numpy as np
import pandas as pd
import joblib

from scipy import sparse

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CLEAN_DIR = os.path.join(BASE_DIR, "data", "clean")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

SUBSCRIBERS_FILE = os.path.join(CLEAN_DIR, "subscribers.csv")
RECHARGES_FILE = os.path.join(CLEAN_DIR, "recharges.csv")


# --------------------------------------------------
# 2. LOAD CLEAN DATA
# --------------------------------------------------

subscribers = pd.read_csv(SUBSCRIBERS_FILE)
recharges = pd.read_csv(RECHARGES_FILE)

print("Subscribers shape:", subscribers.shape)
print("Recharges shape:", recharges.shape)


# --------------------------------------------------
# 3. PREPARE TARGET
# --------------------------------------------------

# Supports numeric 0/1 and common Yes/No labels.
if not pd.api.types.is_numeric_dtype(subscribers["churned"]):
    churn_mapping = {
        "yes": 1,
        "true": 1,
        "1": 1,
        "no": 0,
        "false": 0,
        "0": 0
    }

    subscribers["churned"] = (
        subscribers["churned"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(churn_mapping)
    )

subscribers["churned"] = pd.to_numeric(
    subscribers["churned"], errors="raise"
).astype(int)


# --------------------------------------------------
# 4. CREATE THREE RECHARGE FEATURES
# --------------------------------------------------

CUTOFF = pd.Timestamp("2026-03-31")
WINDOW_START = pd.Timestamp("2025-10-01")

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

recharges["status"] = (
    recharges["status"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Include only the six-month observation window.
recharges_6m = recharges[
    recharges["recharge_date"].between(
        WINDOW_START, CUTOFF, inclusive="both"
    )
].copy()

# Count successful and failed recharges.
recharge_counts = (
    recharges_6m[
        recharges_6m["status"].isin(["success", "failed"])
    ]
    .groupby(["subscriber_id", "status"])
    .size()
    .unstack(fill_value=0)
    .rename(columns={
        "success": "n_success_6m",
        "failed": "n_failed_6m"
    })
    .reset_index()
)

# Ensure both columns exist.
for col in ["n_success_6m", "n_failed_6m"]:
    if col not in recharge_counts.columns:
        recharge_counts[col] = 0

# Find the latest successful recharge for each subscriber.
last_success = (
    recharges_6m[
        recharges_6m["status"] == "success"
    ]
    .groupby("subscriber_id")["recharge_date"]
    .max()
    .reset_index(name="last_success_date")
)

last_success["recency_days"] = (
    CUTOFF - last_success["last_success_date"]
).dt.days

last_success = last_success[
    ["subscriber_id", "recency_days"]
]

# Join features to all subscribers.
df = subscribers.merge(
    recharge_counts,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

df = df.merge(
    last_success,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Subscribers with no successful/failed recharge receive zero counts.
df[["n_success_6m", "n_failed_6m"]] = (
    df[["n_success_6m", "n_failed_6m"]]
    .fillna(0)
    .astype(int)
)

# Do not fill missing recency_days.
print("\nRECHARGE FEATURE CHECK")
print("Missing recency_days:", df["recency_days"].isna().sum())
print("Expected missing recency_days: 76")


# --------------------------------------------------
# 5. DEFINE FEATURES AND TARGET
# --------------------------------------------------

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

target = "churned"

leakage_numeric = ["next_cycle_recharge_inr"]
leakage_categorical = ["closure_request_logged"]

# Check that all required columns exist.
required_columns = (
    numeric_features
    + categorical_features
    + leakage_numeric
    + leakage_categorical
    + [target, "subscriber_id"]
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing from subscribers.csv: {missing_columns}"
    )

# Convert numeric columns safely.
for col in numeric_features + leakage_numeric:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Keep the future numeric feature missing where blank.
# It will be imputed by the pipeline in the leakage experiment.

# Keep the future categorical feature categorical.
# Preserve missing values for the categorical imputer.
df["closure_request_logged"] = (
    df["closure_request_logged"]
    .astype(object)
    .where(df["closure_request_logged"].notna(), np.nan)
)

X = df[numeric_features + categorical_features].copy()

X_leaky = df[
    numeric_features
    + categorical_features
    + leakage_numeric
    + leakage_categorical
].copy()

y = df[target].copy()

print("\nMODELLING TABLE")
print("Rows:", len(df))
print("Churners:", int(y.sum()))
print("Churn percentage:", round(y.mean() * 100, 2))
# --------------------------------------------------
# 6. THREE-WAY STRATIFIED SPLIT
# --------------------------------------------------

# First hold out 20% for the final test set.
X_remaining, X_test, y_remaining, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Split the remaining 80% into training and validation.
X_train, X_val, y_train, y_val = train_test_split(
    X_remaining,
    y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)

# Reuse the exact same rows for the leakage experiment.
X_leaky_train = X_leaky.loc[X_train.index].copy()
X_leaky_val = X_leaky.loc[X_val.index].copy()
X_leaky_test = X_leaky.loc[X_test.index].copy()

print("\nDATA SPLIT")
for name, features, labels in [
    ("Training", X_train, y_train),
    ("Validation", X_val, y_val),
    ("Test", X_test, y_test)
]:
    print(
        name,
        "| Rows:", len(features),
        "| Churners:", int(labels.sum())
    )
    # --------------------------------------------------
# 7. PREPROCESSOR FACTORY
# --------------------------------------------------

def make_preprocessor(numeric_cols, categorical_cols):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])


# --------------------------------------------------
# 8. LEAKAGE EXPERIMENT
# --------------------------------------------------

leaky_preprocessor = make_preprocessor(
    numeric_features + leakage_numeric,
    categorical_features + leakage_categorical
)

leaky_model = Pipeline([
    ("preprocessor", leaky_preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

leaky_model.fit(X_leaky_train, y_train)

leaky_predictions = leaky_model.predict(X_leaky_val)

print("\nRANDOM FOREST WITH LEAKAGE")
print("Accuracy:", round(
    accuracy_score(y_val, leaky_predictions), 3
))
print("Churn F1:", round(
    f1_score(y_val, leaky_predictions), 3
))


# Without leakage
clean_preprocessor = make_preprocessor(
    numeric_features,
    categorical_features
)

clean_rf_model = Pipeline([
    ("preprocessor", clean_preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

clean_rf_model.fit(X_train, y_train)

clean_rf_predictions = clean_rf_model.predict(X_val)

print("\nRANDOM FOREST WITHOUT LEAKAGE")
print("Accuracy:", round(
    accuracy_score(y_val, clean_rf_predictions), 3
))
print("Churn F1:", round(
    f1_score(y_val, clean_rf_predictions), 3
))

# --------------------------------------------------
# 9. FIT PREPROCESSOR ON TRAINING DATA ONLY
# --------------------------------------------------

preprocessor = make_preprocessor(
    numeric_features,
    categorical_features
)

# Fit only on training rows.
preprocessor.fit(X_train)

# Transform all three sets.
X_train_transformed = preprocessor.transform(X_train)
X_val_transformed = preprocessor.transform(X_val)
X_test_transformed = preprocessor.transform(X_test)

# Output column count.
print("\nPREPROCESSING RESULTS")
print(
    "Output columns:",
    len(preprocessor.get_feature_names_out())
)

# Learned median age.
numeric_imputer = (
    preprocessor
    .named_transformers_["num"]
    .named_steps["imputer"]
)

age_index = numeric_features.index("age")

print(
    "Learned median age:",
    numeric_imputer.statistics_[age_index]
)

# Learned scaler mean for tenure_months.
scaler = (
    preprocessor
    .named_transformers_["num"]
    .named_steps["scaler"]
)

tenure_index = numeric_features.index("tenure_months")

print(
    "Scaler mean tenure_months:",
    round(scaler.mean_[tenure_index], 2)
)

print(
    "Full-data mean tenure_months:",
    round(df["tenure_months"].mean(), 2)
)


# --------------------------------------------------
# 10. CHECK MISSING VALUES AFTER TRANSFORMATION
# --------------------------------------------------

def count_missing_values(matrix):
    if sparse.issparse(matrix):
        return int(np.isnan(matrix.data).sum())

    return int(np.isnan(matrix).sum())


print(
    "Training missing values:",
    count_missing_values(X_train_transformed)
)

print(
    "Validation missing values:",
    count_missing_values(X_val_transformed)
)

print(
    "Test missing values:",
    count_missing_values(X_test_transformed)
)

# --------------------------------------------------
# 11. PIPELINE HELPER
# --------------------------------------------------

def make_model(classifier):
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ])


# --------------------------------------------------
# 12. MAJORITY-CLASS BASELINE
# --------------------------------------------------

baseline_predictions = np.zeros(len(y_val), dtype=int)

print("\nMAJORITY CLASS BASELINE")
print("Accuracy:", round(
    accuracy_score(y_val, baseline_predictions), 3
))
print("Churn F1:", round(
    f1_score(y_val, baseline_predictions, zero_division=0), 3
))


# --------------------------------------------------
# 13. LOGISTIC REGRESSION
# --------------------------------------------------

logistic_model = make_model(
    LogisticRegression(max_iter=1000)
)

logistic_model.fit(X_train, y_train)

logistic_val_predictions = logistic_model.predict(X_val)

print("\nLOGISTIC REGRESSION")
print("Validation accuracy:", round(
    accuracy_score(y_val, logistic_val_predictions), 3
))
print("Validation precision:", round(
    precision_score(y_val, logistic_val_predictions, zero_division=0), 3
))
print("Validation recall:", round(
    recall_score(y_val, logistic_val_predictions, zero_division=0), 3
))
print("Validation churn F1:", round(
    f1_score(y_val, logistic_val_predictions, zero_division=0), 3
))


# --------------------------------------------------
# 14. UNRESTRICTED DECISION TREE
# --------------------------------------------------

tree_model = make_model(
    DecisionTreeClassifier(random_state=42)
)

tree_model.fit(X_train, y_train)

tree_train_predictions = tree_model.predict(X_train)
tree_val_predictions = tree_model.predict(X_val)

print("\nUNRESTRICTED DECISION TREE")
print("Training accuracy:", round(
    accuracy_score(y_train, tree_train_predictions), 3
))
print("Validation churn F1:", round(
    f1_score(y_val, tree_val_predictions, zero_division=0), 3
))


# --------------------------------------------------
# 15. DEFAULT RANDOM FOREST
# --------------------------------------------------

default_rf_model = make_model(
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
)

default_rf_model.fit(X_train, y_train)

rf_train_predictions = default_rf_model.predict(X_train)
rf_val_predictions = default_rf_model.predict(X_val)

print("\nDEFAULT RANDOM FOREST")
print("Training accuracy:", round(
    accuracy_score(y_train, rf_train_predictions), 3
))
print("Validation churn F1:", round(
    f1_score(y_val, rf_val_predictions, zero_division=0), 3
))


# --------------------------------------------------
# 16. DECISION TREE MAX_DEPTH SWEEP
# --------------------------------------------------

depth_results = []

for depth in range(1, 11):

    depth_model = make_model(
        DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )
    )

    depth_model.fit(X_train, y_train)

    train_predictions = depth_model.predict(X_train)
    val_predictions = depth_model.predict(X_val)

    depth_results.append({
        "max_depth": depth,
        "training_accuracy": accuracy_score(
            y_train, train_predictions
        ),
        "validation_churn_f1": f1_score(
            y_val, val_predictions, zero_division=0
        )
    })

depth_results_df = pd.DataFrame(depth_results)

print("\nDECISION TREE DEPTH RESULTS")
print(depth_results_df.round(3).to_string(index=False))

# --------------------------------------------------
# 17. CROSS-VALIDATION SETUP
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 18. LOGISTIC REGRESSION GRID SEARCH
# --------------------------------------------------

logistic_pipeline = make_model(
    LogisticRegression(max_iter=1000)
)

logistic_param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

logistic_grid = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

logistic_grid.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION GRID SEARCH")
print("Combinations:", len(logistic_grid.cv_results_["params"]))
print("Model fits:", len(logistic_grid.cv_results_["params"]) * 5)
print("Best parameters:", logistic_grid.best_params_)
print("Best mean CV F1:", round(logistic_grid.best_score_, 3))

lr_best_index = logistic_grid.best_index_

print(
    "CV F1 standard deviation:",
    round(
        logistic_grid.cv_results_["std_test_score"][lr_best_index],
        3
    )
)


# --------------------------------------------------
# 19. RANDOM FOREST GRID SEARCH
# --------------------------------------------------

rf_pipeline = make_model(
    RandomForestClassifier(random_state=42)
)

rf_param_grid = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

rf_grid = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

print("\nRANDOM FOREST GRID SEARCH")
print("Combinations:", len(rf_grid.cv_results_["params"]))
print("Model fits:", len(rf_grid.cv_results_["params"]) * 5)
print("Best parameters:", rf_grid.best_params_)
print("Best mean CV F1:", round(rf_grid.best_score_, 3))

rf_best_index = rf_grid.best_index_

print(
    "CV F1 standard deviation:",
    round(
        rf_grid.cv_results_["std_test_score"][rf_best_index],
        3
    )
)
# --------------------------------------------------
# 20. BUSINESS COST FUNCTION
# --------------------------------------------------

COST_MISSED_CHURNER = 1200
COST_NEEDLESS_OFFER = 300

THRESHOLDS = np.round(
    np.arange(0.10, 0.901, 0.05), 2
)


def calculate_cost(y_true, predictions):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = (
        COST_MISSED_CHURNER * fn
        + COST_NEEDLESS_OFFER * fp
    )

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "cost": cost
    }


# --------------------------------------------------
# 21. VALIDATION THRESHOLD SEARCH
# --------------------------------------------------

def find_best_threshold(model, X_validation, y_validation):

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    results = []

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = calculate_cost(
            y_validation,
            predictions
        )

        metrics["threshold"] = threshold
        results.append(metrics)

    results_df = pd.DataFrame(results)

    # Select the cheapest threshold from validation.
    best_row = results_df.loc[
        results_df["cost"].idxmin()
    ]

    return float(best_row["threshold"]), results_df


# Retrieve best tuned pipelines.
best_logistic_model = logistic_grid.best_estimator_
best_rf_model = rf_grid.best_estimator_

# Find the cheapest validation threshold for each model.
lr_threshold, lr_cost_curve = find_best_threshold(
    best_logistic_model,
    X_val,
    y_val
)

rf_threshold, rf_cost_curve = find_best_threshold(
    best_rf_model,
    X_val,
    y_val
)

print("\nLOGISTIC REGRESSION VALIDATION COST CURVE")
print(lr_cost_curve.to_string(index=False))
print("Best threshold:", lr_threshold)
print("Minimum validation cost: INR", int(lr_cost_curve["cost"].min()))

print("\nRANDOM FOREST VALIDATION COST CURVE")
print(rf_cost_curve.to_string(index=False))
print("Best threshold:", rf_threshold)
print("Minimum validation cost: INR", int(rf_cost_curve["cost"].min()))

# Optional: save validation cost curves for your records.
lr_cost_curve.to_csv(
    os.path.join(OUTPUT_DIR, "logistic_validation_cost.csv"),
    index=False
)

rf_cost_curve.to_csv(
    os.path.join(OUTPUT_DIR, "rf_validation_cost.csv"),
    index=False
)

# --------------------------------------------------
# 22. TEST EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_test_model(model, threshold, X_test, y_test):

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    counts = calculate_cost(
        y_test,
        predictions
    )

    return {
        "threshold": threshold,
        "tn": counts["tn"],
        "fp": counts["fp"],
        "fn": counts["fn"],
        "tp": counts["tp"],
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "cost": counts["cost"],
        "probabilities": probabilities,
        "predictions": predictions
    }


# Evaluate both models using their validation-selected thresholds.
lr_test_result = evaluate_test_model(
    best_logistic_model,
    lr_threshold,
    X_test,
    y_test
)

rf_test_result = evaluate_test_model(
    best_rf_model,
    rf_threshold,
    X_test,
    y_test
)


# --------------------------------------------------
# 23. PRINT TEST RESULTS
# --------------------------------------------------

def print_test_result(name, result):

    print(f"\n{name}")

    print("Threshold:", result["threshold"])

    print(
        "TN / FP / FN / TP:",
        result["tn"],
        "/",
        result["fp"],
        "/",
        result["fn"],
        "/",
        result["tp"]
    )

    print("Precision:", round(result["precision"], 3))
    print("Recall:", round(result["recall"], 3))
    print("F1:", round(result["f1"], 3))
    print("Total cost: INR", result["cost"])


print_test_result(
    "TUNED LOGISTIC REGRESSION",
    lr_test_result
)

print_test_result(
    "TUNED RANDOM FOREST",
    rf_test_result
)


# --------------------------------------------------
# 24. REFERENCE POLICIES
# --------------------------------------------------

test_churners = int(y_test.sum())
test_non_churners = len(y_test) - test_churners

no_action_cost = (
    COST_MISSED_CHURNER * test_churners
)

offer_everybody_cost = (
    COST_NEEDLESS_OFFER * test_non_churners
)

print("\nREFERENCE POLICIES")

print("Test churners:", test_churners)
print("Test non-churners:", test_non_churners)

print("No-action cost: INR", no_action_cost)
print("Offer-everybody cost: INR", offer_everybody_cost)

# --------------------------------------------------
# 25. SELECT MODEL USING VALIDATION COST
# --------------------------------------------------

lr_validation_cost = int(
    lr_cost_curve["cost"].min()
)

rf_validation_cost = int(
    rf_cost_curve["cost"].min()
)

if rf_validation_cost < lr_validation_cost:

    selected_name = "Random Forest"
    selected_model = best_rf_model
    selected_threshold = rf_threshold
    selected_test_result = rf_test_result

else:

    selected_name = "Logistic Regression"
    selected_model = best_logistic_model
    selected_threshold = lr_threshold
    selected_test_result = lr_test_result


print("\nSELECTED MODEL")
print("Model:", selected_name)
print("Selected using validation cost.")
print(
    "Validation cost: INR",
    min(lr_validation_cost, rf_validation_cost)
)
print("Selected threshold:", selected_threshold)


# --------------------------------------------------
# 26. CHECK FINAL TEST REQUIREMENTS
# --------------------------------------------------

maximum_allowed_cost = 0.60 * no_action_cost

print("\nFINAL TEST REQUIREMENT CHECK")

print(
    "Test cost <= 60% of no-action cost:",
    selected_test_result["cost"] <= maximum_allowed_cost
)

print(
    "Test recall >= 0.55:",
    selected_test_result["recall"] >= 0.55
)

print(
    "Test F1 >= 0.50:",
    selected_test_result["f1"] >= 0.50
)

# --------------------------------------------------
# 27. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

rf_classifier = best_rf_model.named_steps["classifier"]

rf_preprocessor = best_rf_model.named_steps["preprocessor"]

rf_feature_names = rf_preprocessor.get_feature_names_out()

rf_importances = rf_classifier.feature_importances_

importance_df = pd.DataFrame({
    "feature": rf_feature_names,
    "importance": rf_importances
}).sort_values(
    by="importance",
    ascending=False
)

print("\nTOP FIVE RANDOM FOREST FEATURES")

print(
    importance_df.head(5).round(4).to_string(index=False)
)
# --------------------------------------------------
# 28. LOGISTIC REGRESSION COEFFICIENTS
# --------------------------------------------------

lr_classifier = best_logistic_model.named_steps["classifier"]

lr_preprocessor = best_logistic_model.named_steps["preprocessor"]

lr_feature_names = lr_preprocessor.get_feature_names_out()

lr_coefficients = lr_classifier.coef_[0]

coefficient_df = pd.DataFrame({
    "feature": lr_feature_names,
    "coefficient": lr_coefficients
})

features_to_explain = [
    "support_calls_90d",
    "tenure_months",
    "n_failed_6m"
]

print("\nLOGISTIC REGRESSION COEFFICIENTS")

for feature in features_to_explain:

    matching_rows = coefficient_df[
        coefficient_df["feature"].str.endswith("__" + feature)
    ]

    if matching_rows.empty:
        print(feature, "not found")

    else:
        print(
            matching_rows.round(4).to_string(index=False)
        )
# --------------------------------------------------
# 29. SAVE MODEL
# --------------------------------------------------

MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "churn_model.joblib"
)

THRESHOLD_PATH = os.path.join(
    OUTPUT_DIR,
    "churn_threshold.txt"
)

joblib.dump(selected_model, MODEL_PATH)

with open(
    THRESHOLD_PATH,
    "w",
    encoding="utf-8"
) as file:
    file.write(str(selected_threshold))

print("\nMODEL SAVED")
print(MODEL_PATH)
print(THRESHOLD_PATH)


# --------------------------------------------------
# 30. RELOAD MODEL
# --------------------------------------------------

loaded_model = joblib.load(MODEL_PATH)

with open(
    THRESHOLD_PATH,
    "r",
    encoding="utf-8"
) as file:
    loaded_threshold = float(file.read())


# --------------------------------------------------
# 31. VERIFY ORIGINAL AND RELOADED PREDICTIONS
# --------------------------------------------------

original_probabilities = selected_model.predict_proba(
    X_test
)[:, 1]

reloaded_probabilities = loaded_model.predict_proba(
    X_test
)[:, 1]

original_predictions = (
    original_probabilities >= selected_threshold
).astype(int)

reloaded_predictions = (
    reloaded_probabilities >= loaded_threshold
).astype(int)

print(
    "Original and reloaded probabilities identical:",
    np.array_equal(
        original_probabilities,
        reloaded_probabilities
    )
)

print(
    "Original and reloaded predictions identical:",
    np.array_equal(
        original_predictions,
        reloaded_predictions
    )
)
# --------------------------------------------------
# 32. EXPORT TEST SCORES
# --------------------------------------------------

test_scores = pd.DataFrame({
    "subscriber_id": df.loc[
        X_test.index, "subscriber_id"
    ].values,

    "churn_probability": reloaded_probabilities,

    "churned": y_test.values
})

SCORES_PATH = os.path.join(
    OUTPUT_DIR,
    "test_scores.csv"
)

test_scores.to_csv(
    SCORES_PATH,
    index=False
)

print("\nTEST SCORES EXPORTED")
print("File:", SCORES_PATH)
print("Rows:", len(test_scores))
print("Columns:", list(test_scores.columns))

print(test_scores.head())