import numpy as np
from sklearn.tree import DecisionTreeClassifier

from src.config import FEATURES, RANDOM_STATE
from src.evaluation import LABEL_NAMES, compute_metrics
from src.preprocessing import build_pipeline


# Eğitim ve validation F1 değerlerini karşılaştırıyoruz.
def overfitting_check(models, X_train, y_train, X_val, y_val):
    report = {}

    for name, model in models.items():
        train_pred = model.predict(X_train[FEATURES])
        val_pred = model.predict(X_val[FEATURES])

        train_f1 = compute_metrics(y_train, train_pred)["f1"]
        val_f1 = compute_metrics(y_val, val_pred)["f1"]

        gap = round(train_f1 - val_f1, 4)

        report[name] = {
            "train_f1": train_f1,
            "validation_f1": val_f1,
            "gap": gap
        }

    return report


# Farklı ağaç derinliklerini deniyoruz.
def decision_tree_depth_experiment(
    X_train, y_train, X_val, y_val,
    depths=(2, 4, 6, 8, 10, 15, 20, None)
):
    rows = []

    for depth in depths:
        tree = DecisionTreeClassifier(
            max_depth=depth,
            random_state=RANDOM_STATE
        )

        model = build_pipeline(tree, scale=False)

        model.fit(X_train[FEATURES], y_train)

        train_pred = model.predict(X_train[FEATURES])
        val_pred = model.predict(X_val[FEATURES])

        train_f1 = compute_metrics(y_train, train_pred)["f1"]
        val_f1 = compute_metrics(y_val, val_pred)["f1"]

        if depth is None:
            depth_name = "None"
        else:
            depth_name = depth

        rows.append({
            "max_depth": depth_name,
            "train_f1": train_f1,
            "validation_f1": val_f1,
            "gap": round(train_f1 - val_f1, 4)
        })

    return rows


# Derinlik deneyinin grafiğini oluşturuyoruz.
def plot_depth_experiment(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    depths = []
    train_scores = []
    val_scores = []

    for row in rows:
        depths.append(str(row["max_depth"]))
        train_scores.append(row["train_f1"])
        val_scores.append(row["validation_f1"])

    plt.figure(figsize=(9, 5))

    plt.plot(
        depths, train_scores,
        marker="o", label="Train F1"
    )

    plt.plot(
        depths, val_scores,
        marker="s", label="Validation F1"
    )

    plt.xlabel("Maksimum derinlik")
    plt.ylabel("F1 skoru")
    plt.title("Decision Tree derinlik deneyi")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(path, dpi=150)
    plt.close()


# Özelliklerin önem değerlerini buluyoruz.
def get_feature_importance(tree_pipeline):
    model = tree_pipeline.named_steps["model"]
    preprocessor = tree_pipeline.named_steps["preprocessor"]

    names = preprocessor.get_feature_names_out()
    names = [name.split("__", 1)[-1] for name in names]

    values = model.feature_importances_

    result = []

    for name, value in zip(names, values):
        result.append({
            "feature": name,
            "importance": float(value)
        })

    result.sort(
        key=lambda row: row["importance"],
        reverse=True
    )

    for row in result:
        row["importance"] = round(row["importance"], 4)

    return result


# Özellik önemlerini yüzde olarak gösteriyoruz.
def plot_feature_importance(importances, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = []
    values = []

    for row in importances:
        names.append(row["feature"])
        values.append(row["importance"] * 100)

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.barh(names, values, color="steelblue")

    ax.invert_yaxis()

    for bar, value in zip(bars, values):
        ax.text(
            value + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"%{value:.2f}",
            va="center"
        )

    ax.set_xlim(0, 105)
    ax.set_xlabel("Önem oranı (%)")
    ax.set_title("Random Forest - Feature Importance")

    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=150)
    plt.close(fig)


# Karar ağacının bir kayıt için izlediği yolu buluyoruz.
def explain_tree_decision(tree_pipeline, row):
    preprocessor = tree_pipeline.named_steps["preprocessor"]
    tree = tree_pipeline.named_steps["model"]

    names = preprocessor.get_feature_names_out()
    names = [name.split("__", 1)[-1] for name in names]

    # Karar ağacının kullandığı sayısal veri tipine dönüştürüyoruz.
    x = preprocessor.transform(row[FEATURES]).astype(np.float32)

    node_ids = tree.decision_path(x).indices
    leaf_id = tree.apply(x)[0]

    steps = []

    for node in node_ids:
        if node == leaf_id:
            continue

        feat_idx = tree.tree_.feature[node]
        threshold = tree.tree_.threshold[node]

        value = x[0, feat_idx]

        if value <= threshold:
            sign = "<="
        else:
            sign = ">"

        steps.append(
            f"{names[feat_idx]} = {value:g} "
            f"{sign} {threshold:.4g}"
        )

    prediction = LABEL_NAMES[int(tree.predict(x)[0])]

    return {
        "prediction": prediction,
        "path": steps
    }


# Logistic Regression özellik katkılarını hesaplıyoruz.
def explain_logistic_decision(lr_pipeline, row, top_n=6):
    preprocessor = lr_pipeline.named_steps["preprocessor"]
    model = lr_pipeline.named_steps["model"]

    names = preprocessor.get_feature_names_out()
    names = [name.split("__", 1)[-1] for name in names]

    x = preprocessor.transform(row[FEATURES])[0]

    contributions = model.coef_[0] * x

    order = np.argsort(-np.abs(contributions))[:top_n]

    result = []

    for i in order:
        if contributions[i] > 0:
            direction = LABEL_NAMES[1]

        elif contributions[i] < 0:
            direction = LABEL_NAMES[0]

        else:
            direction = "ETKİ YOK"

        result.append({
            "feature": names[i],
            "contribution": round(float(contributions[i]), 4),
            "direction": direction
        })

    return result


# Yanlış tahmin edilen kayıtları buluyoruz.
def find_errors(model, X, y, max_examples=3):
    if len(X) != len(y):
        raise ValueError("Veri ve etiket sayıları eşit olmalı.")

    if max_examples < 0:
        raise ValueError("Örnek sayısı negatif olamaz.")

    y_true = np.asarray(y)
    y_pred = model.predict(X[FEATURES])

    fp_idx = np.where(
        (y_true == 0) & (y_pred == 1)
    )[0][:max_examples]

    fn_idx = np.where(
        (y_true == 1) & (y_pred == 0)
    )[0][:max_examples]

    return {
        "false_positive": [int(i) for i in fp_idx],
        "false_negative": [int(i) for i in fn_idx]
    }


# Bir kaydın altı özelliğini sözlük olarak döndürüyoruz.
def describe_record(X, position):
    row = X.iloc[position]

    record = {}

    for feature in FEATURES:
        record[feature] = float(row[feature])

    return record