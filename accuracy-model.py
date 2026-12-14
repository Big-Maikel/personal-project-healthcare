
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==========================================
# 1. EXPERIMENT SETTINGS
# ==========================================

DATASET_PATH = "data/combined_dataset.csv"

TARGET_COLUMN = "missed_appointment"
ACCURACY_REQUIREMENT = 90

results = []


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

# Remove target and columns that should not be used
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
    include=["object", "category", "bool"]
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
# 6. DEFINE MODELS
# ==========================================

models = {
    "kNN": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", KNeighborsClassifier(n_neighbors=5))
    ]),

    "Decision Tree": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ]),

    "Logistic Regression": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
}


# ==========================================
# 7. TRAIN AND TEST MODELS
# ==========================================

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Train model
    model.fit(X_train, y_train)

    # Training accuracy
    train_predictions = model.predict(X_train)

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    ) * 100

    # Testing accuracy
    test_predictions = model.predict(X_test)

    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    ) * 100

    # Overfitting gap
    overfitting_gap = train_accuracy - test_accuracy

    results.append({
        "Model": name,
        "Training Accuracy (%)": round(train_accuracy, 2),
        "Test Accuracy (%)": round(test_accuracy, 2),
        "Overfitting Gap (%)": round(overfitting_gap, 2),
        "Meets Accuracy Requirement": (
            test_accuracy >= ACCURACY_REQUIREMENT
        )
    })


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== FINAL ACCURACY RESULTS ==========")
print(results_df.to_string(index=False))


# ==========================================
# 9. ACCURACY GRAPH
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
plt.title("Classification Accuracy on Actual Dataset")

plt.grid(axis="y")
plt.legend()
plt.tight_layout()

plt.savefig("actual_dataset_accuracy.png", dpi=300)
plt.show()


# ==========================================
# 10. SAVE RESULTS
# ==========================================

results_df.to_csv(
    "actual_dataset_accuracy_results.csv",
    index=False
)

print("\n========== EXPERIMENT COMPLETED ==========")
print("Accuracy graph saved as: actual_dataset_accuracy.png")
print("Results saved as: actual_dataset_accuracy_results.csv")
