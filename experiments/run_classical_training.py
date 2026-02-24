import numpy as np
import tensorflow as tf
import random
import os

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
import pandas as pd
from pathlib import Path
from src.train_classical import train_classical_models

ZIP_PATH = "MicronutrientDeficiencyData-1.zip"
BASE_DIR = Path(ZIP_PATH).resolve().parent

FEATURE_CSV = BASE_DIR / "micronutrient_features.csv"
SELECTED_FEATURES_CSV = BASE_DIR / "gwo_pso_selected_features.csv"

if not FEATURE_CSV.exists():
    raise FileNotFoundError("Run feature extraction first.")

if not SELECTED_FEATURES_CSV.exists():
    raise FileNotFoundError("Run GWO+PSO feature selection first.")

df = pd.read_csv(FEATURE_CSV)
sel_df = pd.read_csv(SELECTED_FEATURES_CSV)

selected_features = sel_df["selected_features"].tolist()

print("Selected features:")
print(selected_features)

results = train_classical_models(
    df=df,
    selected_features=selected_features,
    base_dir=BASE_DIR
)

print("\nTraining complete.")
print("Results summary:")
print(results)