
import pandas as pd

patients = pd.read_csv("data/patients.csv")
appointments = pd.read_csv("data/appointments.csv")
reminders = pd.read_csv("data/reminders.csv")
outcomes = pd.read_csv("data/appointment_outcomes.csv")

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

print("Combined dataset created!")
print(combined.shape)
print(combined.head())
