import logging
import math
import os
import pickle

import pandas as pd
import sklearn
from flask import Flask, jsonify, render_template_string, request

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "random.pkl")
REQUIRED_SKLEARN = "1.7.2"  # version the model was trained and saved with

app = Flask(__name__)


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


PAGE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Test Result Predictor</title>
  <style>
    :root {
      --primary: #4f46e5;
      --primary-dark: #4338ca;
      --accent: #0ea5e9;
      --text: #0f172a;
      --muted: #64748b;
      --border: #e2e8f0;
      --normal: #16a34a;
      --abnormal: #dc2626;
      --inconclusive: #d97706;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      color: var(--text);
      min-height: 100vh;
      padding: 2.5rem 1rem;
      background:
        radial-gradient(circle at top left, #e0e7ff, transparent 40%),
        radial-gradient(circle at bottom right, #cffafe, transparent 40%),
        #f8fafc;
    }
    .container { max-width: 900px; margin: 0 auto; }
    header { text-align: center; margin-bottom: 2rem; }
    .badge {
      display: inline-block; padding: .35rem .9rem; border-radius: 999px;
      background: #e0e7ff; color: var(--primary-dark);
      font-size: .75rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
    }
    h1 {
      font-size: 2.3rem; margin: .9rem 0 .5rem; line-height: 1.2;
      background: linear-gradient(90deg, var(--primary), var(--accent));
      -webkit-background-clip: text; background-clip: text; color: transparent;
    }
    header p { color: var(--muted); max-width: 560px; margin: 0 auto; }
    .card {
      background: #fff; border-radius: 18px; padding: 2rem; margin-bottom: 1.5rem;
      box-shadow: 0 12px 32px rgba(15, 23, 42, .08);
    }
    .card h2 { font-size: 1.05rem; color: var(--primary); margin-bottom: 1.25rem; }
    .grid {
      display: grid; gap: 1.1rem 1.25rem;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    }
    label { display: block; font-size: .85rem; font-weight: 600; color: #334155; margin-bottom: .4rem; }
    input, select {
      width: 100%; padding: .7rem .85rem; border: 1px solid var(--border); border-radius: 10px;
      font: inherit; font-size: .95rem; background: #fff; color: var(--text);
      transition: border-color .2s, box-shadow .2s;
    }
    input:focus, select:focus {
      outline: none; border-color: var(--primary); box-shadow: 0 0 0 4px rgba(79, 70, 229, .15);
    }
    button {
      width: 100%; margin-top: 1.5rem; padding: .95rem; border: none; border-radius: 12px;
      background: linear-gradient(90deg, var(--primary), #6366f1);
      color: #fff; font: inherit; font-size: 1rem; font-weight: 600; cursor: pointer;
      transition: transform .15s, box-shadow .2s;
    }
    button:hover { transform: translateY(-1px); box-shadow: 0 10px 24px rgba(79, 70, 229, .35); }
    .error {
      background: #fef2f2; color: #991b1b; border: 1px solid #fecaca;
      padding: .9rem 1rem; border-radius: 12px; margin-bottom: 1.5rem;
    }
    .result { border-left: 6px solid var(--muted); }
    .result[data-status="Normal"] { border-left-color: var(--normal); }
    .result[data-status="Abnormal"] { border-left-color: var(--abnormal); }
    .result[data-status="Inconclusive"] { border-left-color: var(--inconclusive); }
    .result-header { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 1rem; }
    .result-label { color: var(--muted); font-size: .85rem; }
    .prediction { font-size: 1.9rem; font-weight: 700; }
    .result[data-status="Normal"] .prediction { color: var(--normal); }
    .result[data-status="Abnormal"] .prediction { color: var(--abnormal); }
    .result[data-status="Inconclusive"] .prediction { color: var(--inconclusive); }
    .pill { padding: .45rem 1rem; border-radius: 999px; color: #fff; font-weight: 600; font-size: .85rem; background: var(--muted); }
    .result[data-status="Normal"] .pill { background: var(--normal); }
    .result[data-status="Abnormal"] .pill { background: var(--abnormal); }
    .result[data-status="Inconclusive"] .pill { background: var(--inconclusive); }
    .bar-row { margin-top: 1.1rem; }
    .bar-label { display: flex; justify-content: space-between; font-size: .9rem; font-weight: 600; margin-bottom: .35rem; }
    .bar { height: 10px; background: #f1f5f9; border-radius: 999px; overflow: hidden; }
    .bar span { display: block; height: 100%; border-radius: 999px; transition: width .6s ease; background: var(--muted); }
    .bar span[data-status="Normal"] { background: var(--normal); }
    .bar span[data-status="Abnormal"] { background: var(--abnormal); }
    .bar span[data-status="Inconclusive"] { background: var(--inconclusive); }
    .disclaimer { text-align: center; color: var(--muted); font-size: .8rem; margin-top: 1.5rem; }
    @media (max-width: 600px) {
      .card { padding: 1.4rem; }
      h1 { font-size: 1.7rem; }
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <span class="badge">Machine Learning Tool</span>
      <h1>Test Result Predictor</h1>
      <p>Enter patient admission details to estimate the likely test outcome using a Random Forest model.</p>
    </header>

    {% if error %}
    <div class="error">⚠️ {{ error }}</div>
    {% endif %}

    {% if result %}
    <section class="card result" data-status="{{ result.prediction }}">
      <div class="result-header">
        <div>
          <div class="result-label">Predicted test result</div>
          <div class="prediction">{{ result.prediction }}</div>
        </div>
        <span class="pill">{{ result.prediction }}</span>
      </div>

      {% for p in result.probabilities %}
      <div class="bar-row">
        <div class="bar-label"><span>{{ p.label }}</span><span>{{ p.pct }}%</span></div>
        <div class="bar"><span data-status="{{ p.label }}" style="width: {{ p.pct }}%"></span></div>
      </div>
      {% endfor %}
    </section>
    {% endif %}

    <section class="card">
      <h2>Patient Details</h2>
      <form method="post" action="/">
        <div class="grid">
          {% for key, f in numeric.items() %}
          <div>
            <label for="{{ key }}">{{ f.label }}</label>
            <input type="number" id="{{ key }}" name="{{ key }}"
                   value="{{ values.get(key, '') }}" step="{{ f.step }}"
                   {% if f.min is not none %}min="{{ f.min }}"{% endif %}
                   {% if f.max is not none %}max="{{ f.max }}"{% endif %}
                   required />
          </div>
          {% endfor %}

          {% for key, f in categorical.items() %}
          <div>
            <label for="{{ key }}">{{ f.label }}</label>
            <select id="{{ key }}" name="{{ key }}" required>
              <option value="" disabled {% if not values.get(key) %}selected{% endif %}>Select…</option>
              {% for opt in f.options %}
              <option value="{{ opt }}" {% if values.get(key) == opt %}selected{% endif %}>{{ opt }}</option>
              {% endfor %}
            </select>
          </div>
          {% endfor %}
        </div>
        <button type="submit">Predict Test Result</button>
      </form>
    </section>

    <p class="disclaimer">For demonstration purposes only. This is not a substitute for professional medical judgment.</p>
  </div>
</body>
</html>
"""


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

    return render_template_string(
        PAGE_HTML,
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
