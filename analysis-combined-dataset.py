from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_DIRECTORY = Path(__file__).parent
DATA_FILE = PROJECT_DIRECTORY / "data" / "combined_dataset.csv"
PATIENTS_FILE = PROJECT_DIRECTORY / "data" / "patients.csv"
OUTPUT_FILE = PROJECT_DIRECTORY / "graphs" / "missed_appointment_by_duration.png"
AGE_OUTPUT_FILE = PROJECT_DIRECTORY / "graphs" / "appointment_count_by_age_group.png"
MONTHLY_OUTPUT_FILE = PROJECT_DIRECTORY / "graphs" / "missed_appointment_by_month.png"


def main() -> None:
    df = pd.read_csv(DATA_FILE)
    analysis_data = df.dropna(
        subset=["duration_minutes", "missed_appointment"]
    ).copy()

    duration_bins = [-float("inf"), 15, 30, 45, float("inf")]
    duration_labels = ["1-15 min", "16-30 min", "31-45 min", "46+ min"]
    analysis_data["duration_group"] = pd.cut(
        analysis_data["duration_minutes"],
        bins=duration_bins,
        labels=duration_labels,
    )

    summary = (
        analysis_data.groupby("duration_group", observed=True)["missed_appointment"]
        .agg(appointments="count", no_shows="sum", no_show_rate="mean")
        .reset_index()
    )
    summary["no_show_rate"] *= 100

    print(summary.to_string(index=False))

    overall_no_show_rate = analysis_data["missed_appointment"].mean() * 100
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(
        summary["duration_group"].astype(str),
        summary["no_show_rate"],
        color="steelblue",
    )
    ax.axhline(
        overall_no_show_rate,
        color="grey",
        linestyle="--",
        label=f"Overall rate ({overall_no_show_rate:.1f}%)",
    )

    for bar, rate, count in zip(
        bars, summary["no_show_rate"], summary["appointments"]
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{rate:.1f}%\n(n={count})",
            ha="center",
            va="bottom",
        )

    ax.set_title("Missed appointment rate by appointment duration")
    ax.set_xlabel("Appointment duration")
    ax.set_ylabel("Missed appointment rate (%)")
    ax.set_ylim(
        0,
        max(overall_no_show_rate, summary["no_show_rate"].max(), 1) * 1.2,
    )
    ax.legend()
    fig.tight_layout()

    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=300)
    print(f"\nGraph saved to {OUTPUT_FILE}")
    plt.show()
    plt.close(fig)

    age_data = df.dropna(subset=["age"]).copy()
    age_bins = [0, 20, 30, 40, 50, 60, 70, 80, 90, 100, float("inf")]
    age_labels = [
        "0-19",
        "20-29",
        "30-39",
        "40-49",
        "50-59",
        "60-69",
        "70-79",
        "80-89",
        "90-99",
        "100+",
    ]
    age_data["age_group"] = pd.cut(
        age_data["age"],
        bins=age_bins,
        labels=age_labels,
        right=False,
    )
    age_summary = (
        age_data.groupby("age_group", observed=False)
        .size()
        .rename("appointment_count")
        .reset_index()
    )

    print("\nAppointment count by patient age group:")
    print(age_summary.to_string(index=False))

    ages_over_100 = (
        age_data.loc[age_data["age"] > 100, "age"]
        .value_counts()
        .sort_index()
    )
    print("\nRecords by exact age above 100:")
    if ages_over_100.empty:
        print("No ages above 100.")
    else:
        print(ages_over_100.to_string())

    patients = pd.read_csv(PATIENTS_FILE)
    patients_age_222 = patients.loc[
        patients["age"] == 222, "patient_id"
    ].nunique()
    print(f"\nNumber of patients with age 222: {patients_age_222}")

    age_fig, age_ax = plt.subplots(figsize=(10, 6))
    age_bars = age_ax.bar(
        age_summary["age_group"].astype(str),
        age_summary["appointment_count"],
        color="darkseagreen",
    )
    for bar, count in zip(age_bars, age_summary["appointment_count"]):
        age_ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(count),
            ha="center",
            va="bottom",
        )

    age_ax.set_title("Appointment count by patient age group")
    age_ax.set_xlabel("Age group (years)")
    age_ax.set_ylabel("Appointment count")
    age_ax.set_ylim(0, max(age_summary["appointment_count"].max(), 1) * 1.15)
    age_fig.tight_layout()

    AGE_OUTPUT_FILE.parent.mkdir(exist_ok=True)
    age_fig.savefig(AGE_OUTPUT_FILE, dpi=300)
    print(f"\nAge graph saved to {AGE_OUTPUT_FILE}")
    plt.show()
    plt.close(age_fig)

    monthly_data = df.dropna(
        subset=["scheduled_date", "missed_appointment"]
    ).copy()
    monthly_data["scheduled_date"] = pd.to_datetime(
        monthly_data["scheduled_date"]
    )
    monthly_data["scheduled_month"] = monthly_data["scheduled_date"].dt.to_period(
        "M"
    )
    monthly_summary = (
        monthly_data.groupby("scheduled_month")["missed_appointment"]
        .agg(appointments="count", no_shows="sum", no_show_rate="mean")
        .reset_index()
    )
    monthly_summary["no_show_rate"] *= 100

    print("\nMissed appointments by scheduled month:")
    print(monthly_summary.to_string(index=False))

    monthly_overall_rate = monthly_data["missed_appointment"].mean() * 100
    month_labels = monthly_summary["scheduled_month"].astype(str)
    month_fig, month_ax = plt.subplots(figsize=(13, 6))
    month_ax.plot(
        month_labels,
        monthly_summary["no_show_rate"],
        marker="o",
        color="steelblue",
        label="Monthly missed-appointment rate",
    )
    month_ax.axhline(
        monthly_overall_rate,
        color="grey",
        linestyle="--",
        label=f"Overall rate ({monthly_overall_rate:.1f}%)",
    )
    month_ax.set_title("Missed appointment rate by scheduled month")
    month_ax.set_xlabel("Scheduled month")
    month_ax.set_ylabel("Missed appointment rate (%)")
    month_ax.set_ylim(
        0,
        max(
            monthly_overall_rate,
            monthly_summary["no_show_rate"].max(),
            1,
        )
        * 1.2,
    )
    month_ax.tick_params(axis="x", rotation=45)
    month_ax.legend()
    month_fig.tight_layout()

    MONTHLY_OUTPUT_FILE.parent.mkdir(exist_ok=True)
    month_fig.savefig(MONTHLY_OUTPUT_FILE, dpi=300)
    print(f"\nMonthly graph saved to {MONTHLY_OUTPUT_FILE}")
    plt.show()
    plt.close(month_fig)


if __name__ == "__main__":
    main()