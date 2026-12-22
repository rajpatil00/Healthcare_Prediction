import os
import logging

import joblib
import pandas as pd
from flask import Flask, render_template, request
from huggingface_hub import hf_hub_download

app = Flask(__name__)
app.logger.setLevel(logging.INFO)

REPO_ID = os.environ.get("HF_REPO_ID", "YOUR_USERNAME/Healthcare-RandomForest")
MODEL_FILENAME = "Random_Forest.pkl"
HF_TOKEN = os.environ.get("HF_TOKEN")

FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Blood Type",
    "Medical Condition",
    "Insurance Provider",
    "Billing Amount",
    "Admission Type",
    "Medication",
]

model = None


def load_model():
    global model

    if REPO_ID.startswith("YOUR_USERNAME/"):
        raise RuntimeError(
            "Set HF_REPO_ID in Render environment variables to your Hugging Face repo."
        )

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILENAME,
        repo_type="model",
        token=HF_TOKEN or None,
    )
    model = joblib.load(model_path)
    app.logger.info("Model loaded from Hugging Face: %s", REPO_ID)


# Load once when the web process starts.
load_model()


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    submitted = request.form.to_dict() if request.method == "POST" else {}

    if request.method == "POST":
        try:
            row = {
                "Age": float(request.form["age"]),
                "Gender": request.form["gender"],
                "Blood Type": request.form["blood_type"],
                "Medical Condition": request.form["medical_condition"],
                "Insurance Provider": request.form["insurance_provider"],
                "Billing Amount": float(request.form["billing_amount"]),
                "Admission Type": request.form["admission_type"],
                "Medication": request.form["medication"],
            }

            input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
            prediction = str(model.predict(input_df)[0])

        except (ValueError, KeyError):
            error = "Please enter valid values in every field."
        except Exception:
            app.logger.exception("Prediction failed")
            error = "Prediction failed. Check the application logs."

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        submitted=submitted,
    )


@app.route("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
