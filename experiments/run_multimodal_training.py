import numpy as np
import tensorflow as tf
import random
import os

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

from src.data_loader_multimodal import prepare_multimodal_data
from src.multimodal_dataset import make_dataset
from src.multimodal_model import build_multimodal_model

# Paths
ZIP_PATH = "MicronutrientDeficiencyData-1.zip"
BASE_DIR = Path(ZIP_PATH).resolve().parent

FEATURE_CSV = BASE_DIR / "micronutrient_features.csv"
SELECTED_FEATURES_CSV = BASE_DIR / "gwo_pso_selected_features_balanced_MATH.csv"

# Prepare data
train_df, test_df, y_train, y_test, selected_features = prepare_multimodal_data(
    feature_csv_path=FEATURE_CSV,
    selected_features_csv_path=SELECTED_FEATURES_CSV,
    num_classes=6
)

# Build datasets
train_ds = make_dataset(
    train_df,
    y_train,
    selected_features,
    num_classes=6,
    batch_size=32
)

test_ds = make_dataset(
    test_df,
    y_test,
    selected_features,
    num_classes=6,
    batch_size=32
)

# Build model
model = build_multimodal_model(
    num_handcrafted_features=len(selected_features),
    num_classes=6
)

model.summary()

# Train
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=15
)

# Evaluate
y_true = np.argmax(y_test, axis=1)
y_pred = np.argmax(model.predict(test_ds), axis=1)

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))