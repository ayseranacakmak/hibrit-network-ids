"""Basari olcumleri (metrikler) - Hatice. ATTACK = 1 = pozitif sinif."""
import json

from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from src.config import ATTACK, NORMAL

LABEL_NAMES = {0: NORMAL, 1: ATTACK}


def to_numeric_labels(values):
    """'ATTACK'/'NORMAL' yazilarini 1/0'a cevirir; zaten sayiysa oldugu gibi birakir."""
    mapping = {NORMAL: 0, ATTACK: 1}
    return [mapping[v] if isinstance(v, str) else int(v) for v in values]


def compute_metrics(y_true, y_pred):
    """Accuracy, Precision, Recall, F1, FPR ve Confusion Matrix hesaplar."""
    y_true = to_numeric_labels(y_true)
    y_pred = to_numeric_labels(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "fpr": round(float(fpr), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def print_comparison_table(results):
    """results = {"Random Forest": metrik_sozlugu, ...} -> ekrana tablo basar."""
    header = (f"{'Yaklasim':<22}{'Acc':>8}{'Prec':>8}{'Recall':>8}"
              f"{'F1':>8}{'FPR':>8}{'FP':>8}{'FN':>8}")
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        cm = m["confusion_matrix"]
        print(f"{name:<22}{m['accuracy']:>8.4f}{m['precision']:>8.4f}{m['recall']:>8.4f}"
              f"{m['f1']:>8.4f}{m['fpr']:>8.4f}{cm['fp']:>8}{cm['fn']:>8}")


def save_json(data, path):
    """Sozlugu JSON dosyasina yazar (utf-8)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def plot_confusion_matrix(metrics, title, path):
    """Confusion matrix'i PNG resmi olarak kaydeder (rapor icin)."""
    import matplotlib
    matplotlib.use("Agg")  # ekran acmadan dosyaya ciz
    import matplotlib.pyplot as plt

    cm = metrics["confusion_matrix"]
    matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    labels = [LABEL_NAMES[0], LABEL_NAMES[1]]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)        