import numpy as np
import tensorflow as tf
import random
import os

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

from pathlib import Path
from src.data_loader_multimodal import prepare_multimodal_data

ZIP_PATH = "MicronutrientDeficiencyData-1.zip"
BASE_DIR = Path(ZIP_PATH).resolve().parent

FEATURE_CSV = BASE_DIR / "micronutrient_features.csv"
SELECTED_FEATURES_CSV = BASE_DIR / "gwo_pso_selected_features_balanced_MATH.csv"

train_df, test_df, y_train, y_test, selected_features = prepare_multimodal_data(
    feature_csv_path=FEATURE_CSV,
    selected_features_csv_path=SELECTED_FEATURES_CSV,
    num_classes=6
)

print("Train samples:", len(train_df))
print("Test samples:", len(test_df))
print("Number of selected handcrafted features:", len(selected_features))