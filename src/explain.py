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


# ---------------------------------------------------------- genel aciklama
def get_feature_importance(tree_pipeline):
    """Decision Tree veya Random Forest'in feature importance degerleri (buyukten kucuge)."""
    model = tree_pipeline.named_steps["model"]
    names = tree_pipeline.named_steps["preprocessor"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names]          # "num__sttl" -> "sttl"
    pairs = sorted(zip(names, model.feature_importances_), key=lambda p: p[1], reverse=True)
    return [{"feature": n, "importance": round(float(v), 4)} for n, v in pairs]


def plot_feature_importance(importances, path):
    """Feature importance degerlerini yatay cubuk grafik olarak kaydeder."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [row["feature"] for row in importances][::-1]
    values = [row["importance"] for row in importances][::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(names, values)
    ax.set_xlabel("Onem (importance)")
    ax.set_title("Random Forest - Feature Importance")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------- tekil aciklama
def explain_tree_decision(tree_pipeline, row):
    """Decision Tree'nin TEK bir kayit icin izledigi yolu (sordugu sorulari) dondurur."""
    preprocessor = tree_pipeline.named_steps["preprocessor"]
    tree = tree_pipeline.named_steps["model"]
    names = [n.split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]
    x = preprocessor.transform(row[FEATURES])
    node_ids = tree.decision_path(x).indices
    leaf_id = tree.apply(x)[0]
    steps = []
    for node in node_ids:
        if node == leaf_id:
            continue
        feat_idx = tree.tree_.feature[node]
        threshold = tree.tree_.threshold[node]
        value = x[0, feat_idx]
        sign = "<=" if value <= threshold else ">"
        steps.append(f"{names[feat_idx]} = {value:g} {sign} {threshold:.4g}")
    prediction = LABEL_NAMES[int(tree.predict(x)[0])]
    return {"prediction": prediction, "path": steps}


def explain_logistic_decision(lr_pipeline, row, top_n=6):
    """Logistic Regression icin her ozelligin karara katkisi (katsayi x olceklenmis deger)."""
    preprocessor = lr_pipeline.named_steps["preprocessor"]
    model = lr_pipeline.named_steps["model"]
    names = [n.split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]
    x = preprocessor.transform(row[FEATURES])[0]
    contributions = model.coef_[0] * x
    order = np.argsort(-np.abs(contributions))[:top_n]
    return [{"feature": names[i], "contribution": round(float(contributions[i]), 4),
             "direction": LABEL_NAMES[1] if contributions[i] > 0 else LABEL_NAMES[0]}
            for i in order]


# ---------------------------------------------------------- FP / FN
def find_errors(model, X, y, max_examples=3):
    """False Positive ve False Negative orneklerinin satir siralarini bulur."""
    y_true = np.asarray(y)
    y_pred = model.predict(X[FEATURES])
    fp_idx = np.where((y_true == 0) & (y_pred == 1))[0][:max_examples]
    fn_idx = np.where((y_true == 1) & (y_pred == 0))[0][:max_examples]
    return {"false_positive": [int(i) for i in fp_idx],
            "false_negative": [int(i) for i in fn_idx]}


def describe_record(X, position):
    """Bir kaydin 6 ozelligini okunabilir sozluk olarak dondurur."""
    row = X.iloc[position]
    return {f: float(row[f]) for f in FEATURES}