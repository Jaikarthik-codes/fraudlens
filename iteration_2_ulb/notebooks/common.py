"""
Shared settings for the training scripts (01-07).

Every script takes its paths and random seed from here, so the scripts work
from any folder and always use the same train/test split.

The pipeline, in order:
    02_preprocess.py   data/raw/creditcard.csv -> data/processed/train.csv, test.csv, models/scaler.pkl
    03_train_models.py train.csv               -> models/rf_model.pkl, gb_model.pkl, ada_model.pkl
    04_ensemble.py     models + test.csv       -> prints hard and soft voting results
    05_evaluate.py     models + test.csv       -> reports/metrics.json
"""
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # the iteration_2_ulb folder

RAW_DATA = ROOT / "data" / "raw" / "creditcard.csv"  # from Kaggle, too big for GitHub
TRAIN_FILE = ROOT / "data" / "processed" / "train.csv"  # made by 02_preprocess.py
TEST_FILE = ROOT / "data" / "processed" / "test.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SEED = 42  # same split, same SMOTE samples and same models on every run
TEST_SIZE = 0.2

MODEL_FILES = {
    "random_forest": MODELS_DIR / "rf_model.pkl",
    "gradient_boosting": MODELS_DIR / "gb_model.pkl",
    "adaboost": MODELS_DIR / "ada_model.pkl",
}


def load_raw():
    """The original ULB dataset: Time, V1-V28, Amount, Class."""
    if not RAW_DATA.exists():
        raise SystemExit(
            f"{RAW_DATA} not found.\n"
            "Download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and put it there."
        )
    return pd.read_csv(RAW_DATA)


def load_split(path):
    """Features and labels from train.csv or test.csv."""
    if not path.exists():
        raise SystemExit(f"{path} not found. Run 02_preprocess.py first.")
    df = pd.read_csv(path)
    return df.drop(columns="Class"), df["Class"]


def load_models():
    """The three trained models, keyed random_forest, gradient_boosting, adaboost."""
    missing = [path.name for path in MODEL_FILES.values() if not path.exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)}. Run 03_train_models.py first.")
    return {name: joblib.load(path) for name, path in MODEL_FILES.items()}
