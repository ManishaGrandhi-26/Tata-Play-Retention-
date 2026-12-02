
import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


# ============================================================
# 1. PATHS AND DATA LOADING
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SUBSCRIBERS_FILE = os.path.join(
    BASE_DIR, "data", "clean", "subscribers.csv"
)

TEST_SCORES_FILE = os.path.join(
    BASE_DIR, "outputs", "test_scores.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

subscribers = pd.read_csv(SUBSCRIBERS_FILE)
test_scores = pd.read_csv(TEST_SCORES_FILE)

print("Subscribers shape:", subscribers.shape)
print("Test scores shape:", test_scores.shape)

if len(subscribers) != 2400:
    raise ValueError("Expected 2,400 clean subscribers.")

if len(test_scores) != 480:
    raise ValueError("Expected 480 Part B test scores.")


# ============================================================
# TASK 1: K-MEANS CLUSTERING
# ============================================================

print("\n========== TASK 1: K-MEANS ==========")

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X_cluster = subscribers[cluster_features].copy()

# Standardise the three clustering features.
cluster_scaler = StandardScaler()
X_scaled = cluster_scaler.fit_transform(X_cluster)

# Test K from 2 to 8.
cluster_results = []
kmeans_models = {}

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    cluster_labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(
        X_scaled,
        cluster_labels
    )

    cluster_results.append({
        "K": k,
        "inertia": inertia,
        "silhouette": silhouette
    })

    kmeans_models[k] = kmeans

cluster_results_df = pd.DataFrame(cluster_results)

print("\nK-MEANS RESULTS")
print(cluster_results_df.round(3).to_string(index=False))

# Select K=4 using elbow and business interpretability.
CHOSEN_K = 4

kmeans = kmeans_models[CHOSEN_K]
subscribers["segment_id"] = kmeans.labels_


# ============================================================
# TASK 2: PROFILE AND NAME SEGMENTS
# ============================================================

print("\n========== TASK 2: SEGMENT PROFILES ==========")

segment_profile = (
    subscribers
    .groupby("segment_id")
    .agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    )
    .reset_index()
)

segment_profile["churn_rate"] *= 100

# Identify Premium and At-Risk clusters from their actual profiles.
premium_id = segment_profile.loc[
    segment_profile["mean_monthly_recharge"].idxmax(),
    "segment_id"
]

at_risk_id = segment_profile.loc[
    segment_profile["churn_rate"].idxmax(),
    "segment_id"
]

# Name the remaining segments by tenure.
other_segments = segment_profile[
    ~segment_profile["segment_id"].isin(
        [premium_id, at_risk_id]
    )
].sort_values(
    "mean_tenure",
    ascending=False
)

segment_names = {
    int(premium_id): "Premium Viewers",
    int(at_risk_id): "At-Risk New Subscribers"
}

remaining_names = [
    "Established Regulars",
    "Low-Engagement Budget"
]

for segment_id, name in zip(
    other_segments["segment_id"],
    remaining_names
):
    segment_names[int(segment_id)] = name

subscribers["segment_name"] = (
    subscribers["segment_id"].map(segment_names)
)

segment_profile["segment_name"] = (
    segment_profile["segment_id"].map(segment_names)
)

print("\nSEGMENT PROFILE")
print(
    segment_profile.round(2).to_string(index=False)
)

print("\nSEGMENT NAMES")
for segment_id, name in segment_names.items():
    print(segment_id, ":", name)

print("\nPremium segment ID:", premium_id)
print("At-Risk segment ID:", at_risk_id)

# Save all subscriber segment assignments.
segments_output = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments_output.to_csv(
    os.path.join(OUTPUT_DIR, "segments.csv"),
    index=False
)

print("\nsegments.csv saved.")
print("Rows:", len(segments_output))


# ============================================================
# NEW SUBSCRIBER: MANUAL CENTROID DISTANCE
# ============================================================

print("\nNEW SUBSCRIBER ASSIGNMENT")

new_subscriber = pd.DataFrame(
    [[4, 15, 520]],
    columns=cluster_features
)

# Use the already-fitted scaler.
new_scaled = cluster_scaler.transform(new_subscriber)

# Calculate Euclidean distance to every centroid.
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

distance_table = pd.DataFrame({
    "segment_id": range(CHOSEN_K),
    "segment_name": [
        segment_names[i] for i in range(CHOSEN_K)
    ],
    "distance": distances
}).sort_values("distance")

print("\nDISTANCE TO EACH CENTROID")
print(distance_table.round(4).to_string(index=False))

nearest_segment = int(np.argmin(distances))

# Verify using KMeans predict.
predicted_segment = int(
    kmeans.predict(new_scaled)[0]
)

print("\nNearest segment by manual calculation:", nearest_segment)
print("Nearest segment name:", segment_names[nearest_segment])
print("KMeans predict result:", predicted_segment)

assert nearest_segment == predicted_segment

print("Manual calculation and KMeans prediction agree.")


# ============================================================
# TASK 3A: CORRELATION MATRIX
# ============================================================

print("\n========== TASK 3A: COLLINEARITY ==========")

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[
    correlation_features
].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

print("\nPAIRS WITH ABSOLUTE CORRELATION ABOVE 0.9")

for i in range(len(correlation_features)):

    for j in range(i + 1, len(correlation_features)):

        feature_1 = correlation_features[i]
        feature_2 = correlation_features[j]

        value = correlation_matrix.loc[
            feature_1, feature_2
        ]

        if abs(value) > 0.9:
            print(
                feature_1,
                "<->",
                feature_2,
                ":",
                round(value, 3)
            )


# ============================================================
# TASK 3B: LINEAR REGRESSION, RIDGE AND LASSO
# ============================================================

print("\n========== TASK 3B: SPEND PREDICTION ==========")

regression_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# Use only subscribers who did not churn.
non_churned = subscribers[
    subscribers["churned"] == 0
].copy()

X = non_churned[regression_features]
y = non_churned["next_cycle_recharge_inr"]

# Required split.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Non-churned subscribers:", len(non_churned))
print("Training rows:", len(X_train))
print("Test rows:", len(X_test))

# Pipeline helper.
def make_regression_pipeline(model):

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])


# Linear Regression.
linear_model = make_regression_pipeline(
    LinearRegression()
)

linear_model.fit(X_train, y_train)

# Linear Regression five-fold cross-validation.
linear_cv_scores = cross_val_score(
    linear_model,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)


# Ridge GridSearchCV.
alpha_values = [
    0.001, 0.01, 0.1, 0.5, 1,
    2, 3, 10, 30, 100
]

ridge_pipeline = make_regression_pipeline(
    Ridge()
)

ridge_grid = GridSearchCV(
    ridge_pipeline,
    param_grid={
        "model__alpha": alpha_values
    },
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_grid.fit(X_train, y_train)

best_ridge = ridge_grid.best_estimator_


# Lasso GridSearchCV.
lasso_pipeline = make_regression_pipeline(
    Lasso(max_iter=10000)
)

lasso_grid = GridSearchCV(
    lasso_pipeline,
    param_grid={
        "model__alpha": alpha_values
    },
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_grid.fit(X_train, y_train)

best_lasso = lasso_grid.best_estimator_


# ============================================================
# REGRESSION MODEL EVALUATION
# ============================================================

def evaluate_regression_model(
    model_name,
    model,
    X_test,
    y_test,
    cv_r2,
    best_alpha=None
):

    predictions = model.predict(X_test)

    result = {
        "model": model_name,
        "best_alpha": best_alpha,
        "cv_r2": cv_r2,
        "test_r2": r2_score(y_test, predictions),
        "test_mae": mean_absolute_error(
            y_test, predictions
        ),
        "test_rmse": np.sqrt(
            mean_squared_error(y_test, predictions)
        )
    }

    return result


regression_results = []

regression_results.append(
    evaluate_regression_model(
        "Linear Regression",
        linear_model,
        X_test,
        y_test,
        linear_cv_scores.mean()
    )
)

regression_results.append(
    evaluate_regression_model(
        "Ridge",
        best_ridge,
        X_test,
        y_test,
        ridge_grid.best_score_,
        ridge_grid.best_params_["model__alpha"]
    )
)

regression_results.append(
    evaluate_regression_model(
        "Lasso",
        best_lasso,
        X_test,
        y_test,
        lasso_grid.best_score_,
        lasso_grid.best_params_["model__alpha"]
    )
)

regression_results_df = pd.DataFrame(
    regression_results
)

print("\nREGRESSION RESULTS")
print(regression_results_df.round(4).to_string(index=False))

print("\nBEST RIDGE PARAMETERS:", ridge_grid.best_params_)
print("BEST RIDGE CV R2:", round(ridge_grid.best_score_, 4))

print("\nBEST LASSO PARAMETERS:", lasso_grid.best_params_)
print("BEST LASSO CV R2:", round(lasso_grid.best_score_, 4))


# ============================================================
# TASK 3C: LASSO ZERO COEFFICIENTS
# ============================================================

print("\n========== TASK 3C: LASSO COEFFICIENTS ==========")

lasso_coefficients = pd.Series(
    best_lasso.named_steps["model"].coef_,
    index=regression_features
)

print("\nLASSO COEFFICIENTS")
print(lasso_coefficients)

zero_coefficients = lasso_coefficients[
    lasso_coefficients == 0
]

print("\nFEATURES WITH EXACTLY ZERO COEFFICIENTS")
print(zero_coefficients.index.tolist())


# ============================================================
# TASK 3D: COEFFICIENT STABILITY EXPERIMENT
# ============================================================

print("\n========== TASK 3D: STABILITY EXPERIMENT ==========")

linear_hours_coefficients = []
ridge_hours_coefficients = []

hours_index = regression_features.index(
    "hours_watched_per_week"
)

for random_state in range(5):

    # Required 80% sample.
    X_sample = X_train.sample(
        frac=0.8,
        random_state=random_state
    )

    y_sample = y_train.loc[X_sample.index]

    # Linear Regression.
    sample_linear = make_regression_pipeline(
        LinearRegression()
    )

    sample_linear.fit(X_sample, y_sample)

    linear_coefficient = (
        sample_linear
        .named_steps["model"]
        .coef_[hours_index]
    )

    linear_hours_coefficients.append(
        linear_coefficient
    )

    # Ridge alpha=30.
    sample_ridge = make_regression_pipeline(
        Ridge(alpha=30)
    )

    sample_ridge.fit(X_sample, y_sample)

    ridge_coefficient = (
        sample_ridge
        .named_steps["model"]
        .coef_[hours_index]
    )

    ridge_hours_coefficients.append(
        ridge_coefficient
    )


linear_std = np.std(
    linear_hours_coefficients,
    ddof=0
)

ridge_std = np.std(
    ridge_hours_coefficients,
    ddof=0
)

print("\nLINEAR REGRESSION COEFFICIENTS")
print(linear_hours_coefficients)

print("\nRIDGE COEFFICIENTS")
print(ridge_hours_coefficients)

print("\nPOPULATION STANDARD DEVIATION")
print("Linear Regression:", round(linear_std, 4))
print("Ridge alpha=30:", round(ridge_std, 4))


# ============================================================
# TASK 4: REVENUE AT RISK
# ============================================================

print("\n========== TASK 4: REVENUE AT RISK ==========")

# Match the 480 test subscribers to the full subscriber table.
priority_data = test_scores.merge(
    subscribers[
        ["subscriber_id"] + regression_features
    ],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

if priority_data[regression_features].isna().any().any():
    raise ValueError(
        "Missing regression features in test subscribers."
    )

# Predict next-cycle recharge for every test subscriber,
# including subscribers who actually churned.
priority_data["predicted_next_recharge_inr"] = (
    best_ridge.predict(
        priority_data[regression_features]
    )
)

# Revenue at risk = churn probability x predicted recharge.
priority_data["revenue_at_risk_inr"] = (
    priority_data["churn_probability"]
    * priority_data["predicted_next_recharge_inr"]
)

# Attach the segment assignment.
priority_data = priority_data.merge(
    segments_output,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Select the top 15 subscribers.
priority_list = (
    priority_data
    .sort_values(
        "revenue_at_risk_inr",
        ascending=False
    )
    .head(15)
    [
        [
            "subscriber_id",
            "churn_probability",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
            "segment_name",
            "churned"
        ]
    ]
)

# Save required priority file.
priority_path = os.path.join(
    OUTPUT_DIR,
    "retention_priority.csv"
)

priority_list.to_csv(
    priority_path,
    index=False
)

print("\nTOP 15 RETENTION PRIORITY SUBSCRIBERS")
print(priority_list.round(2).to_string(index=False))

print(
    "\nSUM OF TOP 15 REVENUE AT RISK: INR",
    round(priority_list["revenue_at_risk_inr"].sum(), 2)
)

print(
    "ACTUAL CHURNERS IN TOP 15:",
    int(priority_list["churned"].sum())
)

print("\nFILES CREATED:")
print(os.path.join(OUTPUT_DIR, "segments.csv"))
print(priority_path)
