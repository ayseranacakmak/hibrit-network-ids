"""Aciklanabilirlik (XAI), FP/FN incelemesi ve overfitting kontrolu - Hatice."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from src.config import FEATURES, RANDOM_STATE
from src.evaluation import LABEL_NAMES, compute_metrics
from src.preprocessing import build_pipeline


# ---------------------------------------------------------------- overfitting
def overfitting_check(models, X_train, y_train, X_val, y_val):
    """Her model icin train ve validation F1'ini yan yana koyar."""
    report = {}
    for name, model in models.items():
        train_f1 = compute_metrics(y_train, model.predict(X_train[FEATURES]))["f1"]
        val_f1 = compute_metrics(y_val, model.predict(X_val[FEATURES]))["f1"]
        report[name] = {"train_f1": train_f1, "validation_f1": val_f1,
                        "gap": round(train_f1 - val_f1, 4)}
    return report


def decision_tree_depth_experiment(X_train, y_train, X_val, y_val,
                                   depths=(2, 4, 6, 8, 10, 15, 20, None)):
    """Decision Tree'yi farkli max_depth degerleriyle egitip train/val F1 karsilastirir."""
    rows = []
    for depth in depths:
        model = build_pipeline(
            DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE), scale=False)
        model.fit(X_train[FEATURES], y_train)
        train_f1 = compute_metrics(y_train, model.predict(X_train[FEATURES]))["f1"]
        val_f1 = compute_metrics(y_val, model.predict(X_val[FEATURES]))["f1"]
        rows.append({"max_depth": "None" if depth is None else depth,
                     "train_f1": train_f1, "validation_f1": val_f1,
                     "gap": round(train_f1 - val_f1, 4)})
    return rows