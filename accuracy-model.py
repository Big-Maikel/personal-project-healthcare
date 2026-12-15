
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.metrics import make_scorer
from sklearn.base import clone


# ==========================================
# 1. EXPERIMENT SETTINGS
# ==========================================

DATASET_PATH = "data/combined_dataset.csv"

TARGET_COLUMN = "missed_appointment"

ACCURACY_REQUIREMENT = 90

results = []
cv_results_list = []


# ==========================================
# 2. LOAD ACTUAL DATASET
# ==========================================

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Original dataset shape:", df.shape)

# Remove rows without a target value
df = df.dropna(subset=[TARGET_COLUMN]).copy()

# Convert scheduled_date into date features
df["scheduled_date"] = pd.to_datetime(
    df["scheduled_date"],
    errors="coerce"
)

df["scheduled_month"] = df["scheduled_date"].dt.month
df["scheduled_day"] = df["scheduled_date"].dt.day

# Remove original date column
df = df.drop(columns=["scheduled_date"])

# Separate target and features
y = df[TARGET_COLUMN]

# Remove identifiers and columns that could cause data leakage
columns_to_drop = [
    TARGET_COLUMN,
    "patient_id",
    "appointment_id",
    "appointment_status",
    "duration_minutes"
]

X = df.drop(
    columns=columns_to_drop,
    errors="ignore"
)

print("\nTarget column:", TARGET_COLUMN)
print("Number of records:", len(df))
print("Number of features:", X.shape[1])

print("\nTarget distribution:")
print(y.value_counts())


# ==========================================
# 3. IDENTIFY FEATURE TYPES
# ==========================================

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool", "str"]
).columns.tolist()

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)


# ==========================================
# 4. PREPROCESSING
# ==========================================

numeric_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_preprocessor, numeric_features),
    ("categorical", categorical_preprocessor, categorical_features)
])


# ==========================================
# 5. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 6. DEFINE MODELS AND PARAMETERS
# ==========================================

models = {

    "kNN": {
        "classifier": KNeighborsClassifier(),
        "parameters": {
            "classifier__n_neighbors": [3, 5, 7, 9, 11]
        }
    },

    "Decision Tree": {
        "classifier": DecisionTreeClassifier(
            random_state=42
        ),
        "parameters": {
            "classifier__max_depth": [3, 5, 10, 15, None]
        }
    },

    "Logistic Regression": {
        "classifier": LogisticRegression(
            max_iter=1000
        ),
        "parameters": [{}]
    }
}


# ==========================================
# 7. DEFINE EVALUATION METRICS
# ==========================================

scoring = {
    "accuracy": "accuracy",

    "precision": make_scorer(
        precision_score,
        pos_label=1,
        zero_division=0
    ),

    "recall": make_scorer(
        recall_score,
        pos_label=1,
        zero_division=0
    ),

    "f1": make_scorer(
        f1_score,
        pos_label=1,
        zero_division=0
    )
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ==========================================
# 8. TRAIN AND COMPARE MODELS
# ==========================================

for name, settings in models.items():

    print(f"\n================================")
    print(f"Testing {name}")
    print("================================")

    # Create a separate preprocessing pipeline
    # for each model
    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", settings["classifier"])
    ])

    # Grid search using cross-validation
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=settings["parameters"],
        scoring=scoring,
        refit="f1",
        cv=cv,
        n_jobs=-1,
        return_train_score=True
    )

    search.fit(X_train, y_train)

    # Best model selected using validation F1-score
    best_model = search.best_estimator_

    print("Best parameters:", search.best_params_)
    print(
        "Best cross-validation F1-score:",
        round(search.best_score_ * 100, 2), "%"
    )

    # Save all cross-validation configurations
    cv_df = pd.DataFrame(search.cv_results_)

    for _, row in cv_df.iterrows():

        cv_results_list.append({
            "Model": name,
            "Parameters": str(row["params"]),
            "CV Accuracy (%)": round(
                row["mean_test_accuracy"] * 100, 2
            ),
            "CV Precision (%)": round(
                row["mean_test_precision"] * 100, 2
            ),
            "CV Recall (%)": round(
                row["mean_test_recall"] * 100, 2
            ),
            "CV F1-score (%)": round(
                row["mean_test_f1"] * 100, 2
            )
        })

    # ======================================
    # Evaluate best model on training data
    # ======================================

    train_predictions = best_model.predict(X_train)

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    ) * 100

    # ======================================
    # Evaluate best model on test data
    # ======================================

    test_predictions = best_model.predict(X_test)

    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    ) * 100

    test_precision = precision_score(
        y_test,
        test_predictions,
        pos_label=1,
        zero_division=0
    ) * 100

    test_recall = recall_score(
        y_test,
        test_predictions,
        pos_label=1,
        zero_division=0
    ) * 100

    test_f1 = f1_score(
        y_test,
        test_predictions,
        pos_label=1,
        zero_division=0
    ) * 100

    # Calculate overfitting gap
    overfitting_gap = train_accuracy - test_accuracy

    # Save final results
    results.append({
        "Model": name,
        "Best Parameters": str(search.best_params_),
        "Training Accuracy (%)": round(train_accuracy, 2),
        "Test Accuracy (%)": round(test_accuracy, 2),
        "Precision (%)": round(test_precision, 2),
        "Recall (%)": round(test_recall, 2),
        "F1-score (%)": round(test_f1, 2),
        "Overfitting Gap (%)": round(overfitting_gap, 2),
        "Meets 90% Accuracy": (
            test_accuracy >= ACCURACY_REQUIREMENT
        )
    })


# ==========================================
# 9. DISPLAY FINAL RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== FINAL TEST RESULTS ==========")
print(results_df.to_string(index=False))


# ==========================================
# 10. DISPLAY ALL HYPERPARAMETER RESULTS
# ==========================================

cv_results_df = pd.DataFrame(cv_results_list)

print("\n========== CROSS-VALIDATION RESULTS ==========")
print(cv_results_df.to_string(index=False))


# ==========================================
# 11. TEST ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["Test Accuracy (%)"]
)

plt.axhline(
    y=ACCURACY_REQUIREMENT,
    linestyle="--",
    label="90% Accuracy Requirement"
)

plt.ylim(0, 105)

plt.xlabel("Classification Algorithm")
plt.ylabel("Test Accuracy (%)")
plt.title("Test Accuracy on Actual Dataset")

plt.grid(axis="y")
plt.legend()
plt.tight_layout()

plt.savefig("actual_dataset_accuracy.png", dpi=300)
plt.show()


# ==========================================
# 12. PRECISION, RECALL AND F1 GRAPH
# ==========================================

metric_columns = [
    "Precision (%)",
    "Recall (%)",
    "F1-score (%)"
]

results_df.set_index("Model")[metric_columns].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.ylim(0, 105)
plt.ylabel("Score (%)")
plt.title("Precision, Recall and F1-score")
plt.xticks(rotation=0)
plt.grid(axis="y")
plt.tight_layout()

plt.savefig("classification_metrics.png", dpi=300)
plt.show()


# ==========================================
# 13. SAVE RESULTS
# ==========================================

results_df.to_csv(
    "actual_dataset_accuracy_results.csv",
    index=False
)

cv_results_df.to_csv(
    "hyperparameter_comparison_results.csv",
    index=False
)

print("\n========== EXPERIMENT COMPLETED ==========")
print("Test accuracy graph: actual_dataset_accuracy.png")
print("Classification metrics graph: classification_metrics.png")
print("Final results: actual_dataset_accuracy_results.csv")
print("Hyperparameter results: hyperparameter_comparison_results.csv")
