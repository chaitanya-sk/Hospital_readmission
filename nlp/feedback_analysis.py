
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==================================
# 1. PROJECT PATHS
# ==================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "cleaned_data",
    "cleaned_feedback.csv"
)

RESULT_DIR = os.path.join(
    BASE_DIR,
    "nlp",
    "results"
)

os.makedirs(RESULT_DIR, exist_ok=True)

# ==================================
# 2. LOAD FEEDBACK DATA
# ==================================

df = pd.read_csv(DATA_PATH)

df = df.dropna(
    subset=["feedback_text", "sentiment_demo_label"]
)

print("\nPATIENT FEEDBACK DATA LOADED")
print("Total feedback:", len(df))

# ==================================
# 3. TEXT PREPROCESSING
# ==================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-z\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    words = text.split()

    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    return " ".join(words)


df["cleaned_text"] = df["feedback_text"].apply(clean_text)

# Remove empty text
df = df[df["cleaned_text"].str.strip() != ""]

print("\nTEXT PREPROCESSING COMPLETED")

# ==================================
# 4. SENTIMENT DISTRIBUTION
# ==================================

print("\nSENTIMENT DISTRIBUTION")

print(df["sentiment_demo_label"].value_counts())

# ==================================
# 5. TF-IDF AND MACHINE LEARNING
# ==================================

X = df["cleaned_text"]

y = df["sentiment_demo_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=2000,
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        )
    )
])

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n========== NLP MODEL RESULTS ==========")

print("Accuracy:", round(accuracy, 4))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# Save model
joblib.dump(
    model,
    os.path.join(RESULT_DIR, "sentiment_model.pkl")
)

# ==================================
# 6. PREDICT ALL FEEDBACK
# ==================================

df["predicted_sentiment"] = model.predict(
    df["cleaned_text"]
)

df.to_csv(
    os.path.join(
        RESULT_DIR,
        "analysed_patient_feedback.csv"
    ),
    index=False
)

# ==================================
# 7. SENTIMENT GRAPH
# ==================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="predicted_sentiment",
    order=df["predicted_sentiment"].value_counts().index
)

plt.title("Patient Feedback Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Number of Feedback Records")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "sentiment_analysis.png")
)

plt.close()

# ==================================
# 8. COMPLAINT CATEGORY GRAPH
# ==================================

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    y="complaint_category",
    order=df["complaint_category"].value_counts().index
)

plt.title("Most Common Patient Complaints")
plt.xlabel("Number of Complaints")
plt.ylabel("Complaint Category")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "complaint_analysis.png")
)

plt.close()

# ==================================
# 9. FREQUENT WORDS
# ==================================

from collections import Counter

all_words = " ".join(
    df["cleaned_text"]
).split()

word_counts = Counter(all_words)

top_words = word_counts.most_common(15)

word_df = pd.DataFrame(
    top_words,
    columns=["Word", "Frequency"]
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=word_df,
    x="Frequency",
    y="Word"
)

plt.title("Most Frequently Used Patient Feedback Words")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "frequent_words.png")
)

plt.close()

# ==================================
# 10. CONFUSION MATRIX
# ==================================

labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("NLP Sentiment Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "nlp_confusion_matrix.png")
)

plt.close()

# ==================================
# 11. FINAL OUTPUT
# ==================================

print("\n====================================")
print("NLP ANALYSIS COMPLETED SUCCESSFULLY!")
print("Total feedback analysed:", len(df))
print("Model accuracy:", round(accuracy, 4))
print("Results saved in:", RESULT_DIR)
print("====================================")
