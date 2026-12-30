
import pandas as pd
import os

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

OUTPUT_DIR = os.path.join(BASE_DIR, "cleaned_data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load datasets
patients = pd.read_csv(
    os.path.join(BASE_DIR, "patients.csv")
)

labs = pd.read_json(
    os.path.join(BASE_DIR, "lab_results.json")
)

feedback = pd.read_csv(
    os.path.join(BASE_DIR, "patient_feedback.csv")
)

print("Datasets loaded successfully!")

# Remove duplicates
patients = patients.drop_duplicates(subset="patient_id")
labs = labs.drop_duplicates(subset="patient_id")
feedback = feedback.drop_duplicates(subset="feedback_id")

# Handle missing values
patients["age"] = patients["age"].fillna(
    patients["age"].median()
)

patients["primary_condition"] = patients[
    "primary_condition"
].fillna("Unknown")

patients["length_of_stay_days"] = patients[
    "length_of_stay_days"
].fillna(
    patients["length_of_stay_days"].median()
)

for col in [
    "hemoglobin_g_dl",
    "glucose_mg_dl",
    "creatinine_mg_dl",
    "systolic_bp_mmhg"
]:
    labs[col] = labs[col].fillna(labs[col].median())

feedback["feedback_text"] = feedback[
    "feedback_text"
].fillna("No feedback provided")

# Save cleaned files
patients.to_csv(
    os.path.join(OUTPUT_DIR, "cleaned_patients.csv"),
    index=False
)

labs.to_json(
    os.path.join(OUTPUT_DIR, "cleaned_labs.json"),
    orient="records",
    indent=4
)

feedback.to_csv(
    os.path.join(OUTPUT_DIR, "cleaned_feedback.csv"),
    index=False
)

print("\nPREPROCESSING COMPLETED!")
print("Patients:", len(patients))
print("Lab records:", len(labs))
print("Feedback:", len(feedback))
print("Cleaned files saved successfully!")
