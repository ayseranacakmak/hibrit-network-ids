# kural, ml ve hibrit icin ortak metrik hesabi
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def compute_metrics(y_true, y_pred, name):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    sonuc = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "fpr": round(fp / (fp + tn), 4),
        "confusion_matrix": cm.tolist(),
    }

    print(f"\n {name}")
    for metrik, deger in sonuc.items():
        print(f"{metrik}: {deger}")
    return sonuc