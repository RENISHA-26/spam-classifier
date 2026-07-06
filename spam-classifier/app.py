"""
app.py
-------
Flask web application that serves the trained spam-classifier model.
Users paste/type an email or SMS message into a web form and instantly
see whether it is predicted as SPAM or HAM (not spam), along with a
confidence score.

Run:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import re
import string
import joblib
from flask import Flask, render_template, request, jsonify

MODEL_PATH = "model/spam_classifier.joblib"

app = Flask(__name__)

# ---------------------------------------------------------------------
# Load the trained model once at startup
# ---------------------------------------------------------------------
_bundle = None
if os.path.exists(MODEL_PATH):
    _bundle = joblib.load(MODEL_PATH)
    MODEL = _bundle["model"]
    MODEL_NAME = _bundle["model_name"]
else:
    MODEL = None
    MODEL_NAME = "No model found - run train_model.py first"


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " URL ", text)
    text = re.sub(r"\S+@\S+", " EMAIL ", text)
    text = re.sub(r"\d+", " NUM ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_confidence(model, cleaned_text: str):
    """Return a confidence-like score for the prediction, works for both
    MultinomialNB (predict_proba) and LinearSVC (decision_function)."""
    clf = model.named_steps["clf"]
    vect = model.named_steps["tfidf"]
    X = vect.transform([cleaned_text])

    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X)[0]
        classes = clf.classes_
        return {cls: round(float(p) * 100, 2) for cls, p in zip(classes, proba)}
    elif hasattr(clf, "decision_function"):
        score = clf.decision_function(X)[0]
        # squash decision_function score into a pseudo-probability with sigmoid
        import math
        spam_conf = 1 / (1 + math.exp(-score))
        return {"ham": round((1 - spam_conf) * 100, 2), "spam": round(spam_conf * 100, 2)}
    return {}


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", model_name=MODEL_NAME)


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify({"error": "Model not trained yet. Run train_model.py first."}), 500

    data = request.get_json(silent=True) or request.form
    text = (data.get("message") or "").strip()

    if not text:
        return jsonify({"error": "Please enter some email/message text."}), 400

    cleaned = clean_text(text)
    prediction = MODEL.predict([cleaned])[0]
    confidence = get_confidence(MODEL, cleaned)

    return jsonify({
        "prediction": prediction,           # "spam" or "ham"
        "is_spam": prediction == "spam",
        "confidence": confidence,           # {"ham": x, "spam": y}
        "model_used": MODEL_NAME,
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL is not None})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
