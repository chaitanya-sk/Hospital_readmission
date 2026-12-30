
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "cleaned_data")
OUTPUT_DIR = os.path.join(BASE_DIR, "graphs", "charts")

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(
    os.path.join(DATA_DIR, "cleaned_patients.csv")
)

feedback = pd.read_csv(
    os.path.join(DATA_DIR, "cleaned_feedback.csv")
)

sns.set_theme(style="whitegrid")

# Graph 1: Patient age distribution
plt.figure(figsize=(9, 5))
sns.histplot(df["age"], bins=15, kde=True)
plt.title("Patient Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Patients")
plt.savefig(os.path.join(OUTPUT_DIR, "age_distribution.png"))
plt.close()

# Graph 2: Patient condition distribution
plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    y="primary_condition",
    order=df["primary_condition"].value_counts().index
)
plt.title("Patient Medical Conditions")
plt.xlabel("Number of Patients")
plt.ylabel("Medical Condition")
plt.savefig(os.path.join(OUTPUT_DIR, "medical_conditions.png"))
plt.close()

# Graph 3: Readmission distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="readmitted_30d")
plt.title("30-Day Patient Readmission")
plt.xlabel("Readmitted (0 = No, 1 = Yes)")
plt.ylabel("Number of Patients")
plt.savefig(os.path.join(OUTPUT_DIR, "readmission.png"))
plt.close()

# Graph 4: Admission type
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="admission_type",
    order=df["admission_type"].value_counts().index
)
plt.title("Patient Admission Types")
plt.xlabel("Admission Type")
plt.ylabel("Number of Patients")
plt.savefig(os.path.join(OUTPUT_DIR, "admission_types.png"))
plt.close()

# Graph 5: Feedback sentiment
plt.figure(figsize=(8, 5))
sns.countplot(
    data=feedback,
    x="sentiment_demo_label",
    order=["Positive", "Neutral", "Negative"]
)
plt.title("Patient Feedback Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Number of Feedback Records")
plt.savefig(os.path.join(OUTPUT_DIR, "sentiment.png"))
plt.close()

# Graph 6: Patient complaint categories
plt.figure(figsize=(10, 6))
sns.countplot(
    data=feedback,
    y="complaint_category",
    order=feedback["complaint_category"].value_counts().index
)
plt.title("Top Patient Complaint Categories")
plt.xlabel("Number of Feedback Records")
plt.ylabel("Complaint Category")
plt.savefig(os.path.join(OUTPUT_DIR, "complaints.png"))
plt.close()

print("ALL SIX GRAPHS CREATED SUCCESSFULLY!")
print("Graph location:", OUTPUT_DIR)
