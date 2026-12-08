
import time
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

# Dataset sizes to investigate
dataset_sizes = [100, 1000, 10000, 100000, 1000000]

results = {
    "kNN": [],
    "Decision Tree": [],
    "Logistic Regression": []
}

# Benchmark settings
n_queries = 5
repetitions = 5

for size in dataset_sizes:

    print(f"\nTesting dataset size: {size:,}")

    # 1. Generate synthetic data
    X, y = make_classification(
        n_samples=size + 100,
        n_features=17,
        n_informative=6,
        n_redundant=2,
        random_state=42
    )

    # Split into training and test data
    X_train = X[:size]
    y_train = y[:size]

    X_test = X[size:size + 100]
    y_test = y[size:size + 100]

    # 2. Scale data for kNN and logistic regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Create models
    models = {
        "kNN": (
            KNeighborsClassifier(n_neighbors=5),
            X_train_scaled,
            X_test_scaled
        ),

        "Decision Tree": (
            DecisionTreeClassifier(
                max_depth=20,
                random_state=42
            ),
            X_train,
            X_test
        ),

        "Logistic Regression": (
            LogisticRegression(max_iter=200),
            X_train_scaled,
            X_test_scaled
        )
    }

    # 4. Train and benchmark
    for name, (model, train_x, test_x) in models.items():

        print(f"Training {name}...")

        model.fit(train_x, y_train)

        # Warm-up
        model.predict(test_x[:1])

        times = []

        for _ in range(repetitions):

            start = time.perf_counter()

            model.predict(test_x[:n_queries])

            end = time.perf_counter()

            # Average time per individual prediction
            times.append(
                (end - start) / n_queries * 1000
            )

        median_time = np.median(times)

        results[name].append(median_time)

        print(f"{name}: {median_time:.5f} ms")

    # Release large dataset before next iteration
    del X, y, X_train, X_test
    del X_train_scaled, X_test_scaled

# 5. Display results
print("\n========== FINAL RESULTS ==========")

print(f"{'Records':<12} {'kNN':<15} "
      f"{'Decision Tree':<17} {'Logistic Regression'}")

for i, size in enumerate(dataset_sizes):
    print(
        f"{size:<12,} "
        f"{results['kNN'][i]:<15.5f} "
        f"{results['Decision Tree'][i]:<17.5f} "
        f"{results['Logistic Regression'][i]:.5f}"
    )

# 6. Plot results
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
