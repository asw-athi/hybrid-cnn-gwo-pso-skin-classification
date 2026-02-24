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
from src.gwo_pso_balanced_math import run_gwo_pso_balanced_math

ZIP_PATH = "MicronutrientDeficiencyData-1.zip"
BASE_DIR = Path(ZIP_PATH).resolve().parent
FEATURE_CSV = BASE_DIR / "micronutrient_features.csv"
OUT_CSV = BASE_DIR / "gwo_pso_selected_features_balanced_MATH.csv"

if not FEATURE_CSV.exists():
    raise FileNotFoundError("Run feature extraction first.")

df = pd.read_csv(FEATURE_CSV)

meta_cols = ["subset","image_path","bbox_x1","bbox_y1",
             "bbox_x2","bbox_y2","class"]

selected_features, best_fit = run_gwo_pso_balanced_math(
    df=df,
    meta_cols=meta_cols
)

print("\n=== FINAL SELECTED FEATURES (Balanced MATH) ===")
print("Best fitness:", best_fit)
print("Selected features:", selected_features)

pd.DataFrame({"selected_features": selected_features}).to_csv(
    OUT_CSV,
    index=False
)

print("\nSaved to:", OUT_CSV)