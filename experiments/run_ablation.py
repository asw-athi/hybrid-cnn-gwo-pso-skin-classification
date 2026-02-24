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
from sklearn.preprocessing import StandardScaler

from src.baselines import build_cnn_only, build_dnn, evaluate_model
from src.fusion_model import build_fusion

# ASSUMES:
# train_df, test_df
# y_train, y_test
# make_cnn_dataset
# make_fusion_dataset
# selected_features
# ALL_FEATURES

print("\n===== A1: CNN ONLY =====")
model_A1 = build_cnn_only()
model_A1.fit(train_ds_cnn, validation_data=test_ds_cnn, epochs=15)
acc_A1 = evaluate_model(model_A1, test_ds_cnn, y_test)

print("\n===== A2: HANDCRAFTED ONLY =====")
scaler = StandardScaler()
X_train = scaler.fit_transform(train_df[ALL_FEATURES])
X_test = scaler.transform(test_df[ALL_FEATURES])

model_A2 = build_dnn(X_train.shape[1])
model_A2.fit(X_train, y_train, epochs=15, batch_size=32)
acc_A2 = evaluate_model(model_A2, X_test, y_test, is_dataset=False)

print("\n===== A3: CNN + RAW FEATURES =====")
model_A3 = build_fusion(len(ALL_FEATURES))
model_A3.fit(train_ds_A3, validation_data=test_ds_A3, epochs=15)
acc_A3 = evaluate_model(model_A3, test_ds_A3, y_test)

print("\n===== A4: CNN + SELECTED FEATURES =====")
model_A4 = build_fusion(len(selected_features))
model_A4.fit(train_ds_A4, validation_data=test_ds_A4, epochs=15)
acc_A4 = evaluate_model(model_A4, test_ds_A4, y_test)

print("\n===== FINAL ACCURACIES =====")
print("A1 (CNN only):", acc_A1)
print("A2 (Handcrafted only):", acc_A2)
print("A3 (CNN + raw):", acc_A3)
print("A4 (CNN + selected):", acc_A4)