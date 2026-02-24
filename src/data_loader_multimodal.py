import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical


def prepare_multimodal_data(
    feature_csv_path,
    selected_features_csv_path,
    num_classes=6,
    test_size=0.2,
    random_state=42
):

    # Load feature CSV
    df = pd.read_csv(feature_csv_path)

    # Load selected features
    fs = pd.read_csv(selected_features_csv_path)
    selected_features = fs["selected_features"].tolist()

    # Keep only labeled rows
    df = df[df["class"] != -1]

    # Keep only needed columns
    df = df[["image_path", "class"] + selected_features]

    # One-hot encode labels
    y = to_categorical(df["class"].values, num_classes)

    # Stratified split
    train_df, test_df, y_train, y_test = train_test_split(
        df,
        y,
        test_size=test_size,
        stratify=df["class"],
        random_state=random_state
    )

    return train_df, test_df, y_train, y_test, selected_features