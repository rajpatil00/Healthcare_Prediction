import logging
import math
import os
import pickle

import pandas as pd
import sklearn
from flask import Flask, jsonify, render_template, request

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "random.pkl")
REQUIRED_SKLEARN = "1.7.2"  # version the model was trained and saved with


def load_model(path):
    """Load the pickled model and fail with a clear message on version problems."""
    try:
        with open(path, "rb") as f:
            loaded = pickle.load(f)
    except TypeError as e:
        raise RuntimeError(
            f"Could not load {path}. This usually means the scikit-learn version "
            f"does not match the one the model was saved with ({REQUIRED_SKLEARN}). "
            f"Installed version: {sklearn.__version__}. Pin scikit-learn=={REQUIRED_SKLEARN} "
            f"in requirements.txt and use Python 3.12 on Render."
        ) from e

    saved_version = loaded.__getstate__().get("_sklearn_version")
    if saved_version and saved_version != sklearn.__version__:
        log.warning(
            "Model was saved with scikit-learn %s but %s is installed. "
            "Predictions may be unreliable.", saved_version, sklearn.__version__,
        )
    return loaded


model = load_model(MODEL_PATH)

# Column names in the exact order the model was trained on
FEATURES = list(model.feature_names_in_)

NUMERIC_FIELDS = {
    "age": {"feature": "Age", "label": "Age", "min": 0, "max": 120, "step": 1},
    "billing_amount": {"feature": "Billing Amount", "label": "Billing Amount ($)",
                       "min": None, "max": None, "step": "any"},
    "room_number": {"feature": "Room Number", "label": "Room Number",
                    "min": 1, "max": 1000, "step": 1},
}

# The index of each option is the integer code the model was trained on
CATEGORICAL_FIELDS = {
    "gender": {"feature": "Gender", "label": "Gender",
               "options": ["Female", "Male"]},
    "blood_type": {"feature": "Blood Type", "label": "Blood Type",
                   "options": ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"]},
    "medical_condition": {"feature": "Medical Condition", "label": "Medical Condition",
                          "options": ["Arthritis", "Asthma", "Cancer", "Diabetes",
                                      "Hypertension", "Obesity"]},
    "insurance_provider": {"feature": "Insurance Provider", "label": "Insurance Provider",
                           "options": ["Aetna", "Blue Cross", "Cigna", "Medicare",
                                       "UnitedHealthcare"]},
    "admission_type": {"feature": "Admission Type", "label": "Admission Type",
                       "options": ["Elective", "Emergency", "Urgent"]},
    "medication": {"feature": "Medication", "label": "Medication",
                   "options": ["Aspirin", "Ibuprofen", "Lipitor", "Paracetamol", "Penicillin"]},
}

# Fail fast at startup if the model and the form definitions disagree
_expected = ({f["feature"] for f in NUMERIC_FIELDS.values()}
             | {f["feature"] for f in CATEGORICAL_FIELDS.values()})
if set(FEATURES) != _expected:
    raise RuntimeError(f"Model features {FEATURES} do not match app field definitions.")


def build_row(data):
    """Validate raw input and convert it to a model-ready row."""
    row = {}

    for key, cfg in NUMERIC_FIELDS.items():
        raw = data.get(key)
        if raw in (None, ""):
            raise ValueError(f"{cfg['label']} is required.")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{cfg['label']} must be a number.")
        if not math.isfinite(value):
            raise ValueError(f"{cfg['label']} must be a finite number.")
        if cfg["min"] is not None and value < cfg["min"]:
            raise ValueError(f"{cfg['label']} must be at least {cfg['min']}.")
        if cfg["max"] is not None and value > cfg["max"]:
            raise ValueError(f"{cfg['label']} must be at most {cfg['max']}.")
        row[cfg["feature"]] = value

    for key, cfg in CATEGORICAL_FIELDS.items():
        choice = data.get(key)
        if choice not in cfg["options"]:
            raise ValueError(f"Please select a valid {cfg['label'].lower()}.")
        row[cfg["feature"]] = float(cfg["options"].index(choice))

    return row


def predict(data):
    row = build_row(data)
    X = pd.DataFrame([row], columns=FEATURES)

    label = str(model.predict(X)[0])
    probs = model.predict_proba(X)[0]

    probabilities = sorted(
        ({"label": str(c), "pct": round(float(p) * 100, 1)}
         for c, p in zip(model.classes_, probs)),
        key=lambda r: r["pct"],
        reverse=True,
    )
    return {"prediction": label, "probabilities": probabilities}


@app.route("/", methods=["GET", "POST"])
def index():
    values, result, error = {}, None, None

    if request.method == "POST":
        values = request.form.to_dict()
        try:
            result = predict(values)
        except ValueError as e:
            error = str(e)

    return render_template(
        "index.html",
        numeric=NUMERIC_FIELDS,
        categorical=CATEGORICAL_FIELDS,
        values=values,
        result=result,
        error=error,
    )


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        return jsonify(predict(data))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.get("/health")
def health():
    return jsonify({"status": "ok", "sklearn": sklearn.__version__})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
