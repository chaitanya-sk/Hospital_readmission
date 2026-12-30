
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# --------------------------------
# 1. PROJECT PATHS
# --------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "cleaned_data",
    "cleaned_patients.csv"
)

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

RESULT_DIR = os.path.join(MODEL_DIR, "results")

os.makedirs(RESULT_DIR, exist_ok=True)

# --------------------------------
# 2. LOAD DATASET
# --------------------------------

df = pd.read_csv(DATA_PATH)

print("\nDATASET LOADED SUCCESSFULLY")
print("Total patients:", len(df))

# Target variable
TARGET = "readmitted_30d"

# Remove rows without target
df = df.dropna(subset=[TARGET])

# Features and target
X = df.drop(columns=[
    TARGET,
    "patient_id",
    "admission_date",
    "data_type_note"
], errors="ignore")

y = df[TARGET].astype(int)

# --------------------------------
# 3. IDENTIFY COLUMN TYPES
# --------------------------------

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# --------------------------------
# 4. PREPROCESSING
# --------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# --------------------------------
# 5. TRAIN TEST SPLIT
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------
# 6. MACHINE LEARNING MODELS
# --------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        class_weight="balanced",
        random_state=42
    )
}

results = []
trained_models = {}

# --------------------------------
# 7. TRAIN AND EVALUATE
# --------------------------------

for name, algorithm in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    trained_models[name] = pipeline

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(auc, 4))

# --------------------------------
# 8. MODEL COMPARISON
# --------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(RESULT_DIR, "model_comparison.csv"),
    index=False
)

# --------------------------------
# 9. SELECT BEST MODEL
# --------------------------------

best_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_name]

print("\nBEST MODEL:", best_name)

joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "best_readmission_model.pkl")
)

# --------------------------------
# 10. CONFUSION MATRIX
# --------------------------------

best_predictions = best_model.predict(X_test)

cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Readmitted", "Readmitted"],
    yticklabels=["Not Readmitted", "Readmitted"]
)

plt.title("Readmission Prediction Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "confusion_matrix.png")
)

plt.close()

# --------------------------------
# 11. MODEL COMPARISON GRAPH
# --------------------------------

plot_data = results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
]

plot_data.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Machine Learning Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "model_comparison.png")
)

plt.close()

print("\n===================================")
print("MACHINE LEARNING COMPLETED!")
print("Best model:", best_name)
print("Model saved successfully!")
print("===================================")
