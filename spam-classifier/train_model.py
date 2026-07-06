"""
train_model.py
----------------
Trains two spam-detection models (Multinomial Naive Bayes and Linear SVM)
on the SMS/email spam dataset, compares them, and saves the best pipeline
(TF-IDF vectorizer + classifier) to disk with joblib so the Flask web app
can load it instantly without retraining.

Run:
    python train_model.py
"""

import re
import string
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

DATA_PATH = "data/spam.csv"
MODEL_PATH = "model/spam_classifier.joblib"
RANDOM_STATE = 42


def clean_text(text: str) -> str:
    """Basic text cleaning: lowercase, strip punctuation/numbers, collapse spaces."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " URL ", text)          # URLs
    text = re.sub(r"\S+@\S+", " EMAIL ", text)                # emails
    text = re.sub(r"\d+", " NUM ", text)                      # numbers
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["label", "text"])
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])]
    df["clean_text"] = df["text"].apply(clean_text)
    return df


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, pos_label="spam")
    rec = recall_score(y_test, preds, pos_label="spam")
    f1 = f1_score(y_test, preds, pos_label="spam")
    print(f"\n=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("Confusion Matrix (rows=actual, cols=predicted) [ham, spam]:")
    print(confusion_matrix(y_test, preds, labels=["ham", "spam"]))
    print(classification_report(y_test, preds, target_names=["ham", "spam"]))
    return f1


def main():
    print("Loading data...")
    df = load_data(DATA_PATH)
    print(f"Total messages: {len(df)}  (spam: {(df.label=='spam').sum()}, "
          f"ham: {(df.label=='ham').sum()})")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"],
        test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
    )

    # ---------------- Naive Bayes pipeline ----------------
    nb_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)),
        ("clf", MultinomialNB()),
    ])
    nb_pipeline.fit(X_train, y_train)
    nb_f1 = evaluate("Multinomial Naive Bayes", nb_pipeline, X_test, y_test)

    # ---------------- SVM pipeline ----------------
    svm_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)),
        ("clf", LinearSVC(random_state=RANDOM_STATE)),
    ])
    svm_pipeline.fit(X_train, y_train)
    svm_f1 = evaluate("Linear SVM", svm_pipeline, X_test, y_test)

    # ---------------- Pick the best model on F1 ----------------
    if svm_f1 >= nb_f1:
        best_name, best_model = "Linear SVM", svm_pipeline
    else:
        best_name, best_model = "Multinomial Naive Bayes", nb_pipeline

    print(f"\nBest model selected: {best_name} (F1={max(nb_f1, svm_f1):.4f})")

    joblib.dump({"model": best_model, "model_name": best_name}, MODEL_PATH)
    print(f"Saved trained pipeline to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
