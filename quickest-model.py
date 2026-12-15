
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

# --------------------------------------------------
# 1. Load and prepare the actual dataset
# --------------------------------------------------

df = pd.read_csv("data/combined_dataset.csv")

# Remove rows without a target value
df = df.dropna(subset=["missed_appointment"]).copy()

# Extract month and day from scheduled_date
df["scheduled_date"] = pd.to_datetime(
    df["scheduled_date"], errors="coerce"
)

df["scheduled_month"] = df["scheduled_date"].dt.month
df["scheduled_day"] = df["scheduled_date"].dt.day

df = df.drop(columns=["scheduled_date"])

# Separate target and features
y = df["missed_appointment"].astype(int)

X = df.drop(columns=[
    "missed_appointment",
    "patient_id",
    "appointment_id",
    "appointment_status",
    "duration_minutes"
])

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("Original dataset size:", len(df))
print("Number of features:", X.shape[1])


# --------------------------------------------------
# 2. Split into training and test data
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Use a fixed set of held-out records for prediction timing
n_queries = 5
X_queries = X_test.iloc[:n_queries]


# --------------------------------------------------
# 3. Create preprocessing pipeline
# --------------------------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# --------------------------------------------------
# 4. Function to create bootstrap datasets
# --------------------------------------------------

def create_bootstrap_sample(X, y, size, random_state=42):

    rng = np.random.default_rng(random_state)

    # Find the proportion of each target class
    classes, counts = np.unique(
        y.to_numpy(),
        return_counts=True
    )

    proportions = counts / counts.sum()

    # Allocate the requested sample size across classes
    class_sample_sizes = rng.multinomial(
        size, proportions
    )

    sampled_positions = []

    for class_label, class_size in zip(
        classes, class_sample_sizes
    ):

        # Find records belonging to this class
        positions = np.flatnonzero(
            y.to_numpy() == class_label
        )

        # Sample with replacement
        selected = rng.choice(
            positions,
            size=class_size,
            replace=True
        )

        sampled_positions.extend(selected)

    # Shuffle the sampled records
    sampled_positions = np.array(sampled_positions)
    rng.shuffle(sampled_positions)

    return (
        X.iloc[sampled_positions].reset_index(drop=True),
        y.iloc[sampled_positions].reset_index(drop=True)
    )


# --------------------------------------------------
# 5. Dataset sizes and benchmark settings
# --------------------------------------------------

dataset_sizes = [
    100, 1000, 10000, 100000, 1000000
]

results = {
    "kNN": [],
    "Decision Tree": [],
    "Logistic Regression": []
}

n_queries = 5
repetitions = 5


# --------------------------------------------------
# 6. Run the speed experiment
# --------------------------------------------------

for size in dataset_sizes:

    print(f"\nTesting dataset size: {size:,}")

    # Create a bootstrap sample from actual training data
    X_sample, y_sample = create_bootstrap_sample(
        X_train,
        y_train,
        size,
        random_state=42
    )

    # Create models with preprocessing
    models = {
        "kNN": Pipeline([
            ("preprocessor", preprocessor),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),

        "Decision Tree": Pipeline([
            ("preprocessor", preprocessor),
            ("model", DecisionTreeClassifier(
                max_depth=20,
                random_state=42
            ))
        ]),

        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000))
        ])
    }

    # Train and benchmark each model
    for name, model in models.items():

        print(f"Training {name}...")

        model.fit(X_sample, y_sample)

        # Warm-up prediction
        model.predict(X_queries.iloc[:1])

        times = []

        for _ in range(repetitions):

            start = time.perf_counter()

            model.predict(X_queries)

            end = time.perf_counter()

            # Average prediction time per record in milliseconds
            times.append(
                (end - start) / n_queries * 1000
            )

        median_time = np.median(times)

        results[name].append(median_time)

        print(f"{name}: {median_time:.5f} ms per record")

    # Release memory before next dataset size
    del X_sample, y_sample, models


# --------------------------------------------------
# 7. Display final results
# --------------------------------------------------

print("\n========== FINAL RESULTS ==========")

print(
    f"{'Records':<12} {'kNN':<15} "
    f"{'Decision Tree':<17} {'Logistic Regression'}"
)

for i, size in enumerate(dataset_sizes):

    print(
        f"{size:<12,} "
        f"{results['kNN'][i]:<15.5f} "
        f"{results['Decision Tree'][i]:<17.5f} "
        f"{results['Logistic Regression'][i]:.5f}"
    )


# --------------------------------------------------
# 8. Plot results
# --------------------------------------------------

plt.figure(figsize=(10, 6))

for name, times in results.items():

    plt.plot(
        dataset_sizes,
        times,
        marker="o",
        label=name
    )

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Number of training records")
plt.ylabel("Prediction time per record (ms)")
plt.title("Prediction time vs dataset size")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
