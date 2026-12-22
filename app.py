import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Random_Forest.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.feature_names_in_)
CLASSES = list(model.classes_)

# Categorical options shown in the form. The integer codes must match the
# encoding used during training. The order below is alphabetical, which is what
# sklearn's LabelEncoder produces by default. If you encoded the data differently,
# edit these lists to match your training encoders.
CATEGORY_OPTIONS = {
    "Gender": ["Female", "Male"],
    "Blood Type": ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"],
    "Medical Condition": ["Arthritis", "Asthma", "Cancer", "Diabetes", "Hypertension", "Obesity"],
    "Insurance Provider": ["Aetna", "Blue Cross", "Cigna", "Medicare", "UnitedHealthcare"],
    "Admission Type": ["Elective", "Emergency", "Urgent"],
    "Medication": ["Aspirin", "Ibuprofen", "Lipitor", "Paracetamol", "Penicillin"],
}

NUMERIC_FEATURES = ["Age", "Billing Amount"]


def encode_form(form):
    """Convert submitted form values into the numeric row the model expects."""
    row = {}
    for feature in FEATURES:
        raw = str(form.get(feature, "")).strip()
        if feature in NUMERIC_FEATURES:
            row[feature] = float(raw)
        else:
            options = CATEGORY_OPTIONS[feature]
            if raw not in options:
                raise ValueError(f"Invalid value for {feature}: {raw!r}")
            row[feature] = options.index(raw)
    return pd.DataFrame([row], columns=FEATURES)


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        options=CATEGORY_OPTIONS,
        numeric=NUMERIC_FEATURES,
        features=FEATURES,
        result=None,
        error=None,
        form_values={},
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        X = encode_form(request.form)
    except (ValueError, TypeError) as exc:
        return render_template(
            "index.html",
            options=CATEGORY_OPTIONS,
            numeric=NUMERIC_FEATURES,
            features=FEATURES,
            result=None,
            error=f"Please check your input. {exc}",
            form_values=request.form,
        ), 400

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    proba_map = {cls: round(float(p) * 100, 2) for cls, p in zip(CLASSES, probabilities)}

    result = {
        "prediction": str(prediction),
        "probabilities": dict(sorted(proba_map.items(), key=lambda kv: kv[1], reverse=True)),
    }
    return render_template(
        "index.html",
        options=CATEGORY_OPTIONS,
        numeric=NUMERIC_FEATURES,
        features=FEATURES,
        result=result,
        error=None,
        form_values=request.form,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON endpoint: POST {"Age": 45, "Gender": "Male", ...} with the same field names."""
    data = request.get_json(silent=True) or {}
    try:
        X = encode_form(data)
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    return jsonify({
        "prediction": str(prediction),
        "probabilities": {cls: float(p) for cls, p in zip(CLASSES, probabilities)},
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
