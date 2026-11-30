
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/combined_dataset.csv")

df = df.dropna(subset=["missed_appointment"])

numeric_df = df.select_dtypes(include=["number"])

correlation_matrix = numeric_df.corr(method="pearson")

print("\n========== CORRELATION WITH NO-SHOW ==========")

print(
    correlation_matrix["missed_appointment"]
    .sort_values(ascending=False)
)

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    center=0
)

plt.title("Correlation Matrix - Patient No-Show Dataset")
plt.tight_layout()

plt.savefig("correlation_heatmap.png", dpi=300)

plt.show()
