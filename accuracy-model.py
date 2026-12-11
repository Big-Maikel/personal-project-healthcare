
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

ACCURACY_REQUIREMENT = 90
LATENCY_REQUIREMENT = 5  # Seconds for the entire test batch

results = []


# ==========================================
# 2. RUN EXPERIMENTS
# ==========================================

for size in dataset_sizes:

    print(f"\nTesting dataset size: {size:,}")

    # Generate mock dataset
    X, y = make_classification(
        n_samples=size,
        n_features=17,
        n_informative=10,
        n_redundant=4,
        random_state=42
    )

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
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

        # Warm-up prediction
        model.predict(X_test[:min(10, len(X_test))])

        # Measure prediction time
        start = time.perf_counter()
        predictions = model.predict(X_test)
        elapsed = time.perf_counter() - start

        # Calculate accuracy
        accuracy = accuracy_score(y_test, predictions) * 100

        # Calculate average batch prediction time per record
        latency = (elapsed / len(X_test)) * 1000

        # Save results
        results.append({
            "Dataset Size": size,
            "Model": name,
            "Accuracy (%)": round(accuracy, 2),
            "Latency (ms/record)": round(latency, 5),
            "Batch Time (seconds)": round(elapsed, 5),
            "Meets Accuracy": accuracy >= ACCURACY_REQUIREMENT,
            "Meets Latency": elapsed < LATENCY_REQUIREMENT
        })


# ==========================================
# 3. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== FINAL RESULTS ==========")
print(results_df.to_string(index=False))


# ==========================================
# 4. ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(10, 6))

for model_name in results_df["Model"].unique():

    model_data = results_df[
        results_df["Model"] == model_name
    ]

    plt.plot(
        model_data["Dataset Size"],
        model_data["Accuracy (%)"],
        marker="o",
        linewidth=2,
        label=model_name
    )

# Add 90% accuracy requirement
plt.axhline(
    y=ACCURACY_REQUIREMENT,
    linestyle="--",
    label="90% Accuracy Requirement"
)

plt.xscale("log")
plt.ylim(0, 105)

plt.xlabel("Number of Records")
plt.ylabel("Accuracy (%)")
plt.title("Classification Accuracy vs Dataset Size")

plt.xticks(
    dataset_sizes,
    ["100", "1K", "10K", "100K", "1M"]
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("accuracy_graph.png", dpi=300)
plt.show()


# ==========================================
# 5. PREDICTION LATENCY GRAPH
# ==========================================

plt.figure(figsize=(10, 6))

for model_name in results_df["Model"].unique():

    model_data = results_df[
        results_df["Model"] == model_name
    ]

    plt.plot(
        model_data["Dataset Size"],
        model_data["Latency (ms/record)"],
        marker="o",
        linewidth=2,
        label=model_name
    )

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Number of Records")
plt.ylabel("Average Prediction Time (ms/record)")
plt.title("Prediction Latency vs Dataset Size")

plt.xticks(
    dataset_sizes,
    ["100", "1K", "10K", "100K", "1M"]
)

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig("latency_graph.png", dpi=300)
plt.show()


# ==========================================
# 6. SAVE RESULTS TO CSV
# ==========================================

results_df.to_csv("classification_results.csv", index=False)

print("\n========== EXPERIMENT COMPLETED ==========")
print("Accuracy graph saved as: accuracy_graph.png")
print("Latency graph saved as: latency_graph.png")
print("Results saved as: classification_results.csv")
