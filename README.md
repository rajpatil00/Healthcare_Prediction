# Healthcare Prediction System

Flask application for a Random Forest model predicting `Test Results`.

## Important
- The model is intentionally excluded from Git (`Random_Forest.pkl`).
- Put your source dataset in this folder as `healthcare_dataset.csv`.
- Check that the CSV contains the eight feature columns and target `Test Results`.
- The dropdown choices in `templates/index.html` are examples; confirm them against your dataset's actual unique values.
- This is an educational prediction demo, not a medical diagnostic tool.
- Only load pickle/joblib files from a source you trust.

## 1. Train the pipeline locally

Use Python 3.11 or 3.12 and install dependencies:

```bash
pip install -r requirements.txt
python train_model.py
```

The script saves `Random_Forest.pkl` and prints the file size and test accuracy.

## 2. Upload model to Hugging Face

Create a private Model repository on Hugging Face and create a write token.
Set environment variables in your terminal (do not commit the token):

PowerShell:
```powershell
$env:HF_TOKEN="your_write_token"
$env:HF_REPO_ID="your_username/Healthcare-RandomForest"
python upload_model.py
```

## 3. Run locally

Set the repository and a read token if the model repository is private:

PowerShell:
```powershell
$env:HF_REPO_ID="your_username/Healthcare-RandomForest"
$env:HF_TOKEN="your_read_token"
python app.py
```

Open http://127.0.0.1:10000

## 4. Push application to GitHub

Do not add `Random_Forest.pkl`, `healthcare_dataset.csv`, or `.env` to Git.

```bash
git init
git add .
git commit -m "Healthcare prediction application"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

## 5. Deploy on Render

Create a Python Web Service connected to your GitHub repository.

Build command:
```bash
pip install -r requirements.txt
```

Start command:
```bash
gunicorn --workers 1 --threads 2 --timeout 300 app:app
```

Set environment variables in Render:
- `HF_REPO_ID` = `your_username/Healthcare-RandomForest`
- `HF_TOKEN` = Hugging Face read token (required for a private repo; optional for public)

The app downloads the model at startup. A 500 MB–1 GB model may require substantial RAM while loading and serving. Start with an appropriately sized paid instance and monitor memory; no fixed RAM size can be guaranteed without measuring the actual model.

## Files
- `train_model.py`: preprocessing + model training pipeline
- `upload_model.py`: upload trained model to Hugging Face
- `app.py`: Flask web application
- `templates/index.html`: prediction form
- `static/style.css`: styling
- `requirements.txt`: dependencies
- `.gitignore`: excludes large/private files
