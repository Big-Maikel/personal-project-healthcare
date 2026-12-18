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

INF = float("inf")

# Per variable: (group boundaries, group labels)
groups = {
    "booking_lead_days": (
        [-INF, 0, 7, 14, 21, 30, INF],
        ["<=0", "1-7", "8-14", "15-21", "22-30", "30+"],
    ),
    "distance_km": (
        [-INF, 5, 10, 20, 30, INF],
        ["0-5", "5-10", "10-20", "20-30", "30+"],
    ),
    "age": (
        [-INF, 25, 40, 55, 70, INF],
        ["<25", "25-40", "40-55", "55-70", "70+"],
    ),
    "duration_minutes": (
        [-INF, 15, 30, 45, INF],
        ["<=15", "16-30", "31-45", "45+"],
    ),
    "chronic_conditions_count": (
        [-INF, 0, 1, 2, INF],
        ["0", "1", "2", "3+"],
    ),
}

# Groups with fewer appointments than this are too small to be reliable
MIN_COUNT = 30

average_no_show = df["missed_appointment"].mean() * 100
print(f"\nAverage no-show percentage: {average_no_show:.1f}%")

summary = []

fig, axes = plt.subplots(len(groups), 1, figsize=(10, 4 * len(groups)))

for ax, (column, (bins, labels)) in zip(axes, groups.items()):
    group_column = pd.cut(df[column], bins=bins, labels=labels)

    table = (
        df.groupby(group_column, observed=True)["missed_appointment"]
        .agg(no_show_pct="mean", count="count")
    )
    table["no_show_pct"] = (table["no_show_pct"] * 100).round(1)

    print(f"\n========== NO-SHOW PER GROUP: {column} ==========")
    print(table)

    # Difference between highest and lowest group (only groups that are large enough)
    reliable = table[table["count"] >= MIN_COUNT]
    difference = reliable["no_show_pct"].max() - reliable["no_show_pct"].min()

    summary.append({
        "variable": column,
        "pearson_correlation": round(correlation_matrix.loc[column, "missed_appointment"], 3),
        "highest_group": reliable["no_show_pct"].idxmax(),
        "highest_pct": reliable["no_show_pct"].max(),
        "lowest_group": reliable["no_show_pct"].idxmin(),
        "lowest_pct": reliable["no_show_pct"].min(),
        "difference_pct_points": round(difference, 1),
    })

    # Bar chart per variable, with a line for the average
    sns.barplot(x=table.index.astype(str), y=table["no_show_pct"], ax=ax)
    ax.axhline(average_no_show, color="grey", linestyle="--", label="Average")
    for i, (pct, n) in enumerate(zip(table["no_show_pct"], table["count"])):
        ax.text(i, pct + 0.5, f"{pct}%\n(n={n})", ha="center", fontsize=9)
    ax.set_title(f"No-show percentage per group: {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("No-show percentage (%)")
    ax.set_ylim(0, table["no_show_pct"].max() + 8)
    ax.legend()

plt.tight_layout()
plt.savefig("no_show_per_group.png", dpi=300)
plt.show()

# Overview: regular correlation next to the difference between the groups
summary_df = (
    pd.DataFrame(summary)
    .sort_values("difference_pct_points", ascending=False)
)

print("\n========== SUMMARY: CORRELATION VS GROUPS ==========")
print(f"(only groups with at least {MIN_COUNT} appointments)")
print(summary_df.to_string(index=False))
