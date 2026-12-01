
import pandas as pd

df = pd.read_csv("data/combined_dataset.csv")

comparison = pd.crosstab(
    df["appointment_status"],
    df["missed_appointment"],
    dropna=False
)

print("\n========== STATUS VS TARGET ==========")
print(comparison)

conflicts = df[
    (
        (df["appointment_status"] == "no_show") &
        (df["missed_appointment"] == 0)
    ) |
    (
        (df["appointment_status"] == "completed") &
        (df["missed_appointment"] == 1)
    )
]

print("\n========== CONFLICTING RECORDS ==========")

print(
    conflicts[
        [
            "appointment_id",
            "appointment_status",
            "missed_appointment"
        ]
    ].to_string(index=False)
)

print("\nNumber of conflicting records:", len(conflicts))
