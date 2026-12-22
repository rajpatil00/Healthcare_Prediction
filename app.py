import logging
import os
import pickle

import pandas as pd
import sklearn
from flask import Flask, jsonify, render_template, request

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = "Random_Forest.pkl"


def find_model_path():
    """Look for the model next to app.py (or in ./model), ignoring letter case."""
    for folder in (BASE_DIR, os.path.join(BASE_DIR, "model"), os.getcwd()):
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            if name.lower() == MODEL_FILE.lower():
                return os.path.join(folder, name)
    raise FileNotFoundError(
        f"{MODEL_FILE} not found. Files next to app.py: {sorted(os.listdir(BASE_DIR))}"
    )


try:
    MODEL_PATH = find_model_path()
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    FEATURES = list(model.feature_names_in_)  # must match training column order
    MODEL_ERROR = None
    log.info("Loaded model from %s (scikit-learn %s)", MODEL_PATH, sklearn.__version__)
except Exception as exc:  # keep the server alive so the real error shows in Render logs
    model, FEATURES, MODEL_ERROR = None, [], f"{type(exc).__name__}: {exc}"
    log.exception("Could not load model (running scikit-learn %s)", sklearn.__version__)

# Categorical encodings (alphabetical label encoding, as produced by sklearn's LabelEncoder).
# If you encoded these differently in your notebook, change the numbers here.
GENDER = {"Female": 0, "Male": 1}
BLOOD = {"A+": 0, "A-": 1, "AB+": 2, "AB-": 3, "B+": 4, "B-": 5, "O+": 6, "O-": 7}
CONDITION = {"Arthritis": 0, "Asthma": 1, "Cancer": 2, "Diabetes": 3, "Hypertension": 4, "Obesity": 5}
INSURANCE = {"Aetna": 0, "Blue Cross": 1, "Cigna": 2, "Medicare": 3, "UnitedHealthcare": 4}
ADMISSION = {"Elective": 0, "Emergency": 1, "Urgent": 2}
MEDICATION = {"Aspirin": 0, "Ibuprofen": 1, "Lipitor": 2, "Paracetamol": 3, "Penicillin": 4}

# Output classes (alphabetical): 0 = Abnormal, 1 = Inconclusive, 2 = Normal
CLASS_NAMES = {0: "Abnormal", 1: "Inconclusive", 2: "Normal"}


def build_row(form):
    row = {
        "Age": float(form["age"]),
        "Gender": GENDER[form["gender"]],
        "Blood Type": BLOOD[form["blood_type"]],
        "Medical Condition": CONDITION[form["condition"]],
        "Insurance Provider": INSURANCE[form["insurance"]],
        "Billing Amount": float(form["billing"]),
        "Admission Type": ADMISSION[form["admission"]],
        "Medication": MEDICATION[form["medication"]],
    }
    return pd.DataFrame([row], columns=FEATURES)


@app.route("/")
def index():
    return render_template(
        "index.html",
        blood=list(BLOOD),
        condition=list(CONDITION),
        insurance=list(INSURANCE),
        admission=list(ADMISSION),
        medication=list(MEDICATION),
    )


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify(error=f"Model is not available on the server ({MODEL_ERROR})"), 503
    try:
        data = request.get_json(silent=True) or request.form.to_dict()
        age = float(data["age"])
        if not 0 <= age <= 120:
            raise ValueError("Age must be between 0 and 120.")
        X = build_row(data)
        proba = model.predict_proba(X)[0]
        classes = [int(c) for c in model.classes_]
        best = classes[int(proba.argmax())]
        return jsonify(
            label=CLASS_NAMES.get(best, str(best)),
            confidence=round(float(proba.max()) * 100, 1),
            probabilities=[
                {"label": CLASS_NAMES.get(c, str(c)), "value": round(float(p) * 100, 1)}
                for c, p in zip(classes, proba)
            ],
        )
    except (KeyError, ValueError) as e:
        return jsonify(error=f"Invalid input: {e}"), 400


@app.route("/health")
def health():
    if model is None:
        return {"status": "error", "detail": MODEL_ERROR}, 503
    return {"status": "ok", "scikit_learn": sklearn.__version__}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
