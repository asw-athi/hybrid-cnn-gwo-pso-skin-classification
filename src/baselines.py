import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Model


IMG_SIZE = (224, 224)
NUM_CLASSES = 6


def build_cnn_only():
    inp = Input(shape=(224,224,3))
    base = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
    base.trainable = False

    x = base(inp)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    out = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inp, out)
    model.compile("adam", "categorical_crossentropy", metrics=["accuracy"])
    return model


def build_dnn(input_dim):
    inp = Input(shape=(input_dim,))
    x = Dense(128, activation="relu")(inp)
    x = Dropout(0.4)(x)
    x = Dense(64, activation="relu")(x)
    out = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inp, out)
    model.compile("adam", "categorical_crossentropy", metrics=["accuracy"])
    return model


def evaluate_model(model, dataset_or_X, y_true, is_dataset=True):

    if is_dataset:
        y_pred = np.argmax(model.predict(dataset_or_X), axis=1)
    else:
        y_pred = np.argmax(model.predict(dataset_or_X), axis=1)

    y_true = np.argmax(y_true, axis=1)

    acc = (y_pred == y_true).mean()

    print(classification_report(y_true, y_pred))
    print(confusion_matrix(y_true, y_pred))

    return acc