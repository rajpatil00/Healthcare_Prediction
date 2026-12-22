import pandas as pd
import joblib
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# Put healthcare_dataset.csv in this folder before running this script.
DATASET = "healthcare_dataset.csv"
MODEL_OUTPUT = "Random_Forest.pkl"

FEATURES = [
    "Age",
    "Gender",
    "Blood Type",
    "Medical Condition",
    "Insurance Provider",
    "Billing Amount",
    "Admission Type",
    "Medication",
]
TARGET = "Test Results"

NUMERIC_FEATURES = ["Age", "Billing Amount"]
CATEGORICAL_FEATURES = [
    "Gender",
    "Blood Type",
    "Medical Condition",
    "Insurance Provider",
    "Admission Type",
    "Medication",
]

df = pd.read_csv(DATASET)
df = df.drop_duplicates()

missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing required columns: {missing}")

df = df.dropna(subset=[TARGET])
X = df[FEATURES].copy()
y = df[TARGET].astype(str)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        (
            "categorical",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            CATEGORICAL_FEATURES,
        ),
    ]
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=43,
                n_jobs=-1,
            ),
        ),
    ]
)

# Stratification requires at least two examples in every target class.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=43,
    stratify=y,
)

pipeline.fit(X_train, y_train)

print(f"Test accuracy: {pipeline.score(X_test, y_test):.4f}")
print(f"Scikit-learn version: {sklearn.__version__}")

joblib.dump(pipeline, MODEL_OUTPUT, compress=3)
print(f"Saved {MODEL_OUTPUT} ({os.path.getsize(MODEL_OUTPUT) / (1024**2):.2f} MB)")
