import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import joblib


def train_classical_models(
    df,
    selected_features,
    base_dir
):

    # keep only labeled rows
    df_labeled = df[df["class"] != -1].copy()

    X = df_labeled[selected_features].fillna(0.0).astype(float)
    y = df_labeled["class"].astype(int)

    if X.shape[0] < 10:
        raise RuntimeError("Too few labeled samples for training.")

    # ---------- Train / Test Split ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # ---------- Scaling ----------
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    joblib.dump(scaler, base_dir / "scaler_gwo_pso.pkl")

    # ---------- Models ----------
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            random_state=42,
            n_jobs=-1
        ),
        "SVM_RBF": SVC(
            kernel="rbf",
            probability=True,
            random_state=42
        )
    }

    results = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():

        # Cross-validation on TRAIN set
        cv_acc = cross_val_score(
            model, X_train_s, y_train,
            cv=skf, scoring="accuracy", n_jobs=-1
        )

        cv_f1 = cross_val_score(
            model, X_train_s, y_train,
            cv=skf, scoring="f1_weighted", n_jobs=-1
        )

        # Fit on full TRAIN and evaluate on TEST
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)

        acc = accuracy_score(y_test, y_pred)
        prec_weighted = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec_weighted = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

        cm = confusion_matrix(y_test, y_pred)

        results[name] = {
            "cv_acc_mean": float(cv_acc.mean()),
            "cv_acc_std": float(cv_acc.std()),
            "cv_f1_mean": float(cv_f1.mean()),
            "cv_f1_std": float(cv_f1.std()),
            "test_acc": float(acc),
            "test_prec_weighted": float(prec_weighted),
            "test_rec_weighted": float(rec_weighted),
            "test_f1_weighted": float(f1_weighted),
            "test_prec_macro": float(prec_macro),
            "test_rec_macro": float(rec_macro),
            "test_f1_macro": float(f1_macro),
            "confusion_matrix": cm.tolist()
        }

        # save model
        model_path = base_dir / f"{name.lower()}_gwo_pso_model.pkl"
        joblib.dump(model, model_path)

    # save results
    results_path = base_dir / "gwo_pso_model_results.pkl"
    pd.to_pickle(results, results_path)

    return results