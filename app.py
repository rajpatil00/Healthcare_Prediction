import os
import pickle
import warnings

import pandas as pd
from flask import Flask, render_template, request

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Random_Forest.pkl")

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except TypeError as e:
    raise RuntimeError(
        "Could not load Random_Forest.pkl. It was saved with scikit-learn 1.7.2, "
        "so requirements.txt must pin scikit-learn==1.7.2 and the app must run "
        "on Python 3.11-3.13 (see .python-version)."
    ) from e

FEATURES = list(model.feature_names_in_)

GENDER = {"Female": 0, "Male": 1}
BLOOD_TYPE = {"A+": 0, "A-": 1, "AB+": 2, "AB-": 3, "B+": 4, "B-": 5, "O+": 6, "O-": 7}
MEDICAL_CONDITION = {
    "Arthritis": 0, "Asthma": 1, "Cancer": 2,
    "Diabetes": 3, "Hypertension": 4, "Obesity": 5,
}
INSURANCE_PROVIDER = {
    "Aetna": 0, "Blue Cross": 1, "Cigna": 2,
    "Medicare": 3, "UnitedHealthcare": 4,
}
ADMISSION_TYPE = {"Elective": 0, "Emergency": 1, "Urgent": 2}
MEDICATION = {
    "Aspirin": 0, "Ibuprofen": 1, "Lipitor": 2,
    "Paracetamol": 3, "Penicillin": 4,
}

OPTIONS = {
    "gender": GENDER,
    "blood_type": BLOOD_TYPE,
    "medical_condition": MEDICAL_CONDITION,
    "insurance_provider": INSURANCE_PROVIDER,
    "admission_type": ADMISSION_TYPE,
    "medication": MEDICATION,
}

app = Flask(__name__)


def build_input(form):
    """Validate form data and return a one-row DataFrame in model feature order."""
    age = int(form["age"])
    billing = float(form["billing_amount"])
    if not 0 <= age <= 120:
        raise ValueError("Age must be between 0 and 120.")
    if billing < 0:
        raise ValueError("Billing amount cannot be negative.")

    row = {
        "Age": age,
        "Gender": GENDER[form["gender"]],
        "Blood Type": BLOOD_TYPE[form["blood_type"]],
        "Medical Condition": MEDICAL_CONDITION[form["medical_condition"]],
        "Insurance Provider": INSURANCE_PROVIDER[form["insurance_provider"]],
        "Billing Amount": billing,
        "Admission Type": ADMISSION_TYPE[form["admission_type"]],
        "Medication": MEDICATION[form["medication"]],
    }
    return pd.DataFrame([row], columns=FEATURES)


@app.route("/", methods=["GET", "POST"])
def index():
    form_data = {}
    result = None
    error = None

    if request.method == "POST":
        form_data = request.form.to_dict()
        try:
            X = build_input(form_data)
            prediction = model.predict(X)[0]
            probs = model.predict_proba(X)[0]
            ranked = sorted(
                zip(model.classes_, probs), key=lambda p: p[1], reverse=True
            )
            result = {
                "label": prediction,
                "confidence": round(float(max(probs)) * 100, 1),
                "probabilities": [
                    {"name": c, "value": round(float(p) * 100, 1)} for c, p in ranked
                ],
            }
        except KeyError as e:
            error = f"Invalid selection: {e}. Please pick a value from the list."
        except (ValueError, TypeError) as e:
            error = str(e) if str(e) else "Please check your inputs and try again."

    return render_template(
        "index.html",
        options=OPTIONS,
        form_data=form_data,
        result=result,
        error=error,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON endpoint: POST a JSON object with the same keys as the form."""
    data = request.get_json(silent=True) or {}
    try:
        X = build_input({k: str(v) for k, v in data.items()})
    except KeyError as e:
        return {"error": f"Invalid or missing field: {e}"}, 400
    except (ValueError, TypeError) as e:
        return {"error": str(e)}, 400

    prediction = model.predict(X)[0]
    probs = model.predict_proba(X)[0]
    return {
        "prediction": prediction,
        "probabilities": {c: round(float(p), 4) for c, p in zip(model.classes_, probs)},
    }


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
