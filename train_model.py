
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from text_cleaning import clean_text


# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Dataset URL
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

# Download dataset
df = pd.read_csv(
    url,
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Save dataset
df.to_csv("data/spam.csv", index=False)

print("Dataset Loaded Successfully")
print(df.head())

# Check missing values
df = df.dropna(subset=["message", "label"])

# Convert labels
df["label"] = df["label"].str.lower().str.strip()

# Remove invalid labels
df = df[df["label"].isin(["ham", "spam"])]

# Convert text labels into numbers
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Clean messages
df["clean_message"] = df["message"].apply(clean_text)

# Features and target
X = df["clean_message"]
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create TF-IDF + Naive Bayes Pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2)
        )
    ),
    (
        "classifier",
        MultinomialNB()
    )
])

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n========== MODEL EVALUATION ==========")
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"]
))

# Save model
model_bundle = {
    "model": model,
    "model_version": "1.0.0",
    "labels": {
        0: "ham",
        1: "spam"
    }
}

joblib.dump(
    model_bundle,
    "models/spam_model.joblib"
)

print("\nModel saved successfully!")
print("Location: models/spam_model.joblib")
