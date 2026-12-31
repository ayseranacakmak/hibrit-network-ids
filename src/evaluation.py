import json

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.config import ATTACK, NORMAL


LABEL_NAMES = {
    0: NORMAL,
    1: ATTACK
}


# Etiketleri 0 ve 1 olarak düzenliyoruz.
def to_numeric_labels(values):
    mapping = {
        NORMAL: 0,
        ATTACK: 1
    }

    labels = []

    for value in values:
        if isinstance(value, str):

            if value not in mapping:
                raise ValueError("Geçersiz sınıf etiketi.")

            labels.append(mapping[value])

        else:
            if value not in (0, 1):
                raise ValueError("Etiket sadece 0 veya 1 olabilir.")

            labels.append(int(value))

    return labels


# Modellerin başarı değerlerini hesaplıyoruz.
def compute_metrics(y_true, y_pred):
    y_true = to_numeric_labels(y_true)
    y_pred = to_numeric_labels(y_pred)

    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Etiket listeleri dolu ve aynı uzunlukta olmalı.")

    cm = confusion_matrix(
        y_true, y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        pos_label=1,
        zero_division=0
    )

    # Yanlış alarm oranını hesaplıyoruz.
    if fp + tn > 0:
        fpr = fp / (fp + tn)
    else:
        fpr = 0.0

    results = {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "fpr": round(float(fpr), 4),

        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)
        }
    }

    return results


# Normal ve saldırı sınıfları için ayrı performans raporu.
def compute_classification_report(y_true, y_pred):
    return classification_report(
        to_numeric_labels(y_true),
        to_numeric_labels(y_pred),
        labels=[0, 1],
        target_names=[NORMAL, ATTACK],
        zero_division=0,
        output_dict=True
    )


# Performans sonuçlarını DataFrame olarak hazırlıyoruz.
def metrics_table(results):
    rows = []

    for name, metrics in results.items():
        cm = metrics["confusion_matrix"]

        rows.append({
            "Model": name,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "fpr": metrics["fpr"],
            "TN": cm["tn"],
            "FP": cm["fp"],
            "FN": cm["fn"],
            "TP": cm["tp"]
        })

    return pd.DataFrame(rows)


# Sonuçları karşılaştırma tablosu şeklinde yazdırıyoruz.
def print_comparison_table(results):
    header = (
        f"{'Yaklaşım':<22}{'Acc':>8}{'Prec':>8}"
        f"{'Recall':>8}{'F1':>8}{'FPR':>8}"
        f"{'FP':>8}{'FN':>8}"
    )

    print(header)
    print("-" * len(header))

    for name, metrics in results.items():
        cm = metrics["confusion_matrix"]

        print(
            f"{name:<22}"
            f"{metrics['accuracy']:>8.4f}"
            f"{metrics['precision']:>8.4f}"
            f"{metrics['recall']:>8.4f}"
            f"{metrics['f1']:>8.4f}"
            f"{metrics['fpr']:>8.4f}"
            f"{cm['fp']:>8}"
            f"{cm['fn']:>8}"
        )


# Sonuçları JSON dosyasına kaydediyoruz.
def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )


# Confusion Matrix grafiğini oluşturuyoruz.
def plot_confusion_matrix(metrics, title, path):
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    cm = metrics["confusion_matrix"]

    matrix = [
        [cm["tn"], cm["fp"]],
        [cm["fn"], cm["tp"]]
    ]

    matrix_names = [
        ["TN", "FP"],
        ["FN", "TP"]
    ]

    fig, ax = plt.subplots(figsize=(5, 5))

    ax.imshow(matrix, cmap="Blues")

    labels = [NORMAL, ATTACK]

    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)

    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)

    # Kutulara hata türünü ve kayıt sayısını yazıyoruz.
    for i in range(2):
        for j in range(2):
            value = matrix[i][j]
            name = matrix_names[i][j]

            if value > max(cm.values()) / 2:
                color = "white"
            else:
                color = "black"

            ax.text(
                j,
                i,
                f"{name}\n{value}",
                ha="center",
                va="center",
                color=color
            )

    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(path, dpi=150)

    plt.close(fig)