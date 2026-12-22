import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Random_Forest.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Column order must match the training data exactly.
FEATURES = list(model.feature_names_in_)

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
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
