"""Shared paths, feature definitions, and valid option constants."""

from pathlib import Path

# Repo root is one level above python_pipeline/
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "train.csv"
SPLIT_PATH = REPO_ROOT / "data" / "split_indices.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

NUMERICAL_COLS = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_COLS = ["Sex", "Embarked"]
SELECTED_COLS = NUMERICAL_COLS + CATEGORICAL_COLS
EXCLUDED_COLS = ["PassengerId", "Name", "Ticket", "Cabin"]
TARGET_COL = "Survived"
RANDOM_STATE = 42

MISSING_METHODS = ["M1", "M2", "M3"]
ENCODING_METHODS = ["E1", "E2", "E3"]
SCALING_METHODS = ["S1", "S2", "S3", "S4"]

KNN_METRICS = ["euclidean", "manhattan"]
KNN_K_METHODS = ["manual", "val", "cv5"]
DEFAULT_K_CANDIDATES = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]

FF_ACTIVATIONS = [
    "Step",
    "Sigmoid",
    "Tanh",
    "Linear",
    "ReLU",
    "Leaky ReLU",
    "Softsign",
]
MLP_ACTIVATIONS = ["tanh", "sigmoid", "relu", "leaky_relu"]
