# kural tabanli tespitimiz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from src.config import NORMAL, ATTACK
from src.data_loader import get_train_val_test


# tek baglanti icin karar, kural adi ve sebebini dondurur
def explain_rule(row):
    # kural 1: cevap donmemis ve sttl saldiri degerlerinde (254 veya 62)
    if row["dbytes"] == 0 and row["sttl"] in (254, 62):
        return (
            ATTACK,
            "RULE_1",
            "Cevap donmedi (dbytes=0) ve sttl saldiri profilinde (254 veya 62)",
        )

    # kural 2: cok kisa suren, az paketli ve cevapsiz baglanti
    if row["dbytes"] == 0 and row["spkts"] <= 2 and row["dur"] < 0.01:
        return (
            ATTACK,
            "RULE_2",
            "Cok kisa sureli (dur<0.01), az paketli (spkts<=2) ve cevapsiz (dbytes=0)",
        )

    return NORMAL, "NONE", "Saldiri kurali tetiklenmedi"


# tek baglanti icin sadece NORMAL veya ATTACK dondurur
def predict_rule(row):
    decision, _, _ = explain_rule(row)
    return decision


# tablodaki tum satirlar icin 0/1 tahmin uretir
def predict_batch(X):
    preds = X.apply(predict_rule, axis=1)
    return (preds == ATTACK).astype(int)


# validation veya test verisinde kural metriklerini hesaplar
def evaluate_rules(X, y, name="Validation"):
    y_pred = predict_batch(X)

    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred)
    rec = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)

    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn)

    print(f"\n {name}: Rule-Based Sonuclari")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"FPR       : {fpr:.4f}")
    print("Confusion Matrix ([[TN, FP], [FN, TP]]):")
    print(cm)

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "confusion_matrix": cm.tolist(),
    }


if __name__ == "__main__":
    _, X_val, _, _, y_val, _ = get_train_val_test()
    evaluate_rules(X_val, y_val, "Validation Set")