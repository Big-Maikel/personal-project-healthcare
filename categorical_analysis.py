import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/combined_dataset.csv")

df = df.dropna(subset=["missed_appointment"])

categorical_columns = [
    "department",
    "appointment_type",
    "appointment_status",
    "weekday",
    "preferred_language",
    "has_transport",
    "sms_sent",
    "reminder_language"
]

for column in categorical_columns:

    print(f"\n========== {column.upper()} ==========")

    analysis = (
        df.groupby(column, dropna=False)["missed_appointment"]
        .agg(
            appointments="count",
            no_shows="sum",
            no_show_rate="mean"
        )
        .reset_index()
    )

    analysis["no_show_rate"] = (
        analysis["no_show_rate"] * 100
    )

    analysis = analysis.sort_values(
        "no_show_rate",
        ascending=False
    )

    print(analysis.to_string(index=False))

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=analysis,
        x=column,
        y="no_show_rate"
    )

    plt.title(f"No-show percentage by {column}")
    plt.ylabel("No-show percentage (%)")
    plt.xlabel(column.replace("_", " ").title())

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        f"no_show_by_{column}.png",
        dpi=300
    )

    plt.show()
    plt.close()
