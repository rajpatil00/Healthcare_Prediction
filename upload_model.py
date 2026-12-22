import os
from huggingface_hub import HfApi

# Set HF_TOKEN in your terminal environment; do not paste secrets into this file.
token = os.environ.get("HF_TOKEN")
repo_id = os.environ.get("HF_REPO_ID", "YOUR_USERNAME/Healthcare-RandomForest")

if not token:
    raise RuntimeError("Set the HF_TOKEN environment variable first.")

api = HfApi(token=token)
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

api.upload_file(
    path_or_fileobj="Random_Forest.pkl",
    path_in_repo="Random_Forest.pkl",
    repo_id=repo_id,
    repo_type="model",
)

print("Model uploaded successfully.")
