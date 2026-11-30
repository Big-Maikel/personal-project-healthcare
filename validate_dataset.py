import pandas as pd

patients = pd.read_csv("data/patients.csv")
appointments = pd.read_csv("data/appointments.csv")
reminders = pd.read_csv("data/reminders.csv")
outcomes = pd.read_csv("data/appointment_outcomes.csv")

print("All datasets loaded successfully!")

combined = appointments.merge(
    patients,
    on="patient_id",
    how="left",
    validate="many_to_one"
)

combined = combined.merge(
    reminders,
    on="appointment_id",
    how="left",
    validate="one_to_one"
)

combined = combined.merge(
    outcomes,
    on="appointment_id",
    how="left",
    validate="one_to_one"
)

combined.to_csv("data/combined_dataset.csv", index=False)

print("\n========== DATASET VALIDATION ==========")

# Check row count
print("\n--- Row Count ---")

print("Original appointments:", len(appointments))
print("Combined rows:", len(combined))

if len(appointments) == len(combined):
    print("PASS: Row count is correct.")
else:
    print("FAIL: Row count does not match.")

print("\n--- Duplicate Appointments ---")

duplicates = combined["appointment_id"].duplicated().sum()

print("Duplicate appointment IDs:", duplicates)

if duplicates == 0:
    print("PASS: No duplicate appointments.")
else:
    print("FAIL: Duplicate appointments found.")

print("\n--- Missing Values ---")

missing = combined.isnull().sum()

print(missing[missing > 0])

if missing.sum() == 0:
    print("PASS: No missing values.")
else:
    print("WARNING: Missing values found. Investigate them.")

print("\n--- Patient Data ---")

missing_patients = combined["age"].isnull().sum()

print("Appointments without patient age:", missing_patients)

if missing_patients == 0:
    print("PASS: All appointments have patient data.")
else:
    print("FAIL: Some appointments have missing patient data.")

print("\n--- Outcome Data ---")

missing_outcomes = combined["missed_appointment"].isnull().sum()

print("Appointments without outcome:", missing_outcomes)

if missing_outcomes == 0:
    print("PASS: All appointments have outcome data.")
else:
    print("WARNING: Some appointments have missing outcomes.")

print("\n--- Target Values ---")

print(combined["missed_appointment"].value_counts(dropna=False))

valid_targets = combined["missed_appointment"].dropna().isin([0, 1]).all()

if valid_targets:
    print("PASS: Target values are valid.")
else:
    print("FAIL: Unexpected target values found.")

print("\n--- Expected Columns ---")

expected_columns = [
    "appointment_id",
    "patient_id",
    "age",
    "preferred_language",
    "distance_km",
    "department",
    "appointment_type",
    "scheduled_date",
    "booking_lead_days",
    "sms_sent",
    "missed_appointment"
]

missing_columns = [
    col for col in expected_columns
    if col not in combined.columns
]

if not missing_columns:
    print("PASS: All expected columns exist.")
else:
    print("FAIL: Missing columns:", missing_columns)

print("\n========== FINAL OVERVIEW ==========")

print("Total rows:", combined.shape[0])
print("Total columns:", combined.shape[1])
print("Unique appointments:", combined["appointment_id"].nunique())

print("\nCombined dataset saved to:")
print("data/combined_dataset.csv")

print("\n========== VALIDATION FINISHED ==========")

print("\n========== MISSING VALUE ANALYSIS ==========")

missing_analysis = pd.DataFrame({
    "Missing": combined.isnull().sum(),
    "Percentage": (
        combined.isnull().sum() / len(combined) * 100
    ).round(2)
})

missing_analysis = missing_analysis[
    missing_analysis["Missing"] > 0
].sort_values("Missing", ascending=False)

print(missing_analysis)

print("\n========== TARGET ANALYSIS ==========")

print("Total appointments:", len(combined))

print("Known outcomes:",
      combined["missed_appointment"].notna().sum())

print("Unknown outcomes:",
      combined["missed_appointment"].isna().sum())

print("\nNo-show distribution (%):")

print(
    combined["missed_appointment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\n========== PATIENT DATA CHECK ==========")

missing_language = patients[
    patients["preferred_language"].isnull()
]

missing_transport = patients[
    patients["has_transport"].isnull()
]

print(
    "Patients missing preferred_language:",
    len(missing_language)
)

print(
    "Patients missing has_transport:",
    len(missing_transport)
)


