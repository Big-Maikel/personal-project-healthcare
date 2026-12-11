
import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==========================================
# 1. EXPERIMENT SETTINGS
# ==========================================

dataset_sizes = [100, 1000, 10000, 100000, 1000000]

# Training percentage and testing percentage
splits = {
    "90/10": 0.10,
    "80/20": 0.20,
    "70/30": 0.30,
    "60/40": 0.40,
    "50/50": 0.50
}

ACCURACY_REQUIREMENT = 90
LATENCY_REQUIREMENT = 5 
results = []


# ==========================================
# 2. RUN EXPERIMENTS
# ==========================================

for size in dataset_sizes:

    print(f"\n{'=' * 50}")
    print(f"Testing dataset size: {size:,}")
    print(f"{'=' * 50}")

    # Generate mock dataset
    X, y = make_classification(
        n_samples=size,
        n_features=17,
        n_informative=10,
        n_redundant=4,
        random_state=42
    )

    # Test all five training/testing splits
    for split_name, test_fraction in splits.items():

        print(f"\nTesting split: {split_name}")

        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_fraction,
            random_state=42,
            stratify=y
        )

        # Define models
        models = {
            "kNN": make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(n_neighbors=5)
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),

            "Logistic Regression": make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000)
            )
        }

        # Test each model
        for name, model in models.items():

            # Train model
            model.fit(X_train, y_train)

            # Calculate training accuracy
            train_predictions = model.predict(X_train)

            train_accuracy = accuracy_score(
                y_train, train_predictions
            ) * 100

            # Warm-up prediction
            model.predict(X_test[:min(10, len(X_test))])

            # Measure test prediction time
            start = time.perf_counter()

            test_predictions = model.predict(X_test)

            elapsed = time.perf_counter() - start

            # Calculate testing accuracy
            test_accuracy = accuracy_score(
                y_test, test_predictions
            ) * 100

            # Calculate overfitting gap
            overfitting_gap = train_accuracy - test_accuracy

            # Calculate average batch prediction time per record
            latency = (elapsed / len(X_test)) * 1000

            # Save results
            results.append({
                "Dataset Size": size,
                "Split": split_name,
                "Model": name,
                "Training Accuracy (%)": round(train_accuracy, 2),
                "Testing Accuracy (%)": round(test_accuracy, 2),
                "Overfitting Gap (%)": round(overfitting_gap, 2),
                "Latency (ms/record)": round(latency, 5),
                "Batch Time (seconds)": round(elapsed, 5),
                "Meets Accuracy": test_accuracy >= ACCURACY_REQUIREMENT,
                "Meets Latency": elapsed < LATENCY_REQUIREMENT
            })

            print(
                f"{name}: "
                f"Train={train_accuracy:.2f}%, "
                f"Test={test_accuracy:.2f}%, "
                f"Gap={overfitting_gap:.2f}%, "
                f"Latency={latency:.5f} ms"
            )


# ==========================================
# 3. DISPLAY AND SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== FINAL RESULTS ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    "classification_results_splits.csv",
    index=False
)


# ==========================================
# 4. TEST ACCURACY GRAPHS
# ==========================================

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

axes = axes.flatten()

for i, split_name in enumerate(splits.keys()):

    ax = axes[i]

    split_data = results_df[
        results_df["Split"] == split_name
    ]

    for model_name in results_df["Model"].unique():

        model_data = split_data[
            split_data["Model"] == model_name
        ]

        ax.plot(
            model_data["Dataset Size"],
            model_data["Testing Accuracy (%)"],
            marker="o",
            label=model_name
        )

    ax.axhline(
        y=ACCURACY_REQUIREMENT,
        linestyle="--",
        label="90% Requirement"
    )

    ax.set_xscale("log")
    ax.set_ylim(0, 105)
    ax.set_title(f"Train/Test Split: {split_name}")
    ax.set_xlabel("Dataset Size")
    ax.set_ylabel("Testing Accuracy (%)")
    ax.set_xticks(dataset_sizes)
    ax.set_xticklabels(["100", "1K", "10K", "100K", "1M"])
    ax.grid(True)
    ax.legend(fontsize=8)

# Remove unused sixth subplot
fig.delaxes(axes[5])

plt.suptitle(
    "Testing Accuracy vs Dataset Size and Train/Test Split",
    fontsize=15
)

plt.tight_layout()
plt.savefig("accuracy_by_split.png", dpi=300)
plt.show()


# ==========================================
# 5. PREDICTION LATENCY GRAPHS
# ==========================================

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

axes = axes.flatten()

for i, split_name in enumerate(splits.keys()):

    ax = axes[i]

    split_data = results_df[
        results_df["Split"] == split_name
    ]

    for model_name in results_df["Model"].unique():

        model_data = split_data[
            split_data["Model"] == model_name
        ]

        ax.plot(
            model_data["Dataset Size"],
            model_data["Latency (ms/record)"],
            marker="o",
            label=model_name
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"Train/Test Split: {split_name}")
    ax.set_xlabel("Dataset Size")
    ax.set_ylabel("Latency (ms/record)")
    ax.set_xticks(dataset_sizes)
    ax.set_xticklabels(["100", "1K", "10K", "100K", "1M"])
    ax.grid(True)
    ax.legend(fontsize=8)

fig.delaxes(axes[5])

plt.suptitle(
    "Prediction Latency vs Dataset Size and Train/Test Split",
    fontsize=15
)

plt.tight_layout()
plt.savefig("latency_by_split.png", dpi=300)
plt.show()


# ==========================================
# 6. OVERFITTING GAP GRAPH
# ==========================================

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

axes = axes.flatten()

for i, split_name in enumerate(splits.keys()):

    ax = axes[i]

    split_data = results_df[
        results_df["Split"] == split_name
    ]

    for model_name in results_df["Model"].unique():

        model_data = split_data[
            split_data["Model"] == model_name
        ]

        ax.plot(
            model_data["Dataset Size"],
            model_data["Overfitting Gap (%)"],
            marker="o",
            label=model_name
        )

    ax.axhline(y=0, linestyle="--")

    ax.set_xscale("log")
    ax.set_title(f"Train/Test Split: {split_name}")
    ax.set_xlabel("Dataset Size")
    ax.set_ylabel("Training Accuracy - Testing Accuracy (pp)")
    ax.set_xticks(dataset_sizes)
    ax.set_xticklabels(["100", "1K", "10K", "100K", "1M"])
    ax.grid(True)
    ax.legend(fontsize=8)

fig.delaxes(axes[5])

plt.suptitle(
    "Overfitting Gap vs Dataset Size and Train/Test Split",
    fontsize=15
)

plt.tight_layout()
plt.savefig("overfitting_gap.png", dpi=300)
plt.show()


# ==========================================
# 7. EXPERIMENT COMPLETED
# ==========================================

print("\n========== EXPERIMENT COMPLETED ==========")

print("Generated files:")
print("- classification_results_splits.csv")
print("- accuracy_by_split.png")
print("- latency_by_split.png")
print("- overfitting_gap.png")
