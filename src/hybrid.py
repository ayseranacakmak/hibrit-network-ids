# kural tabanli sistem ile ml tahminini birlestiren hibrit motor
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from src.config import NORMAL, ATTACK
from src.rules import explain_rule


# tek baglanti icin kural ve ml sonucunu birlestirip aciklamali sozluk dondurur
def predict_hybrid(row, ml_prediction, ml_probability):
    rule_decision, rule_id, rule_reason = explain_rule(row)

    # OR politikasi: ikisinden biri ATTACK derse sonuc ATTACK olur
    if rule_decision == ATTACK and ml_prediction == ATTACK:
        hybrid_decision = ATTACK
        reason = f"Hem kural ({rule_id}) hem ML modeli saldiri tespit etti"
    elif rule_decision == ATTACK:
        hybrid_decision = ATTACK
        reason = f"Kural tabanli tespit tetiklendi ({rule_id}): {rule_reason}"
    elif ml_prediction == ATTACK:
        hybrid_decision = ATTACK
        reason = f"ML modeli saldiri tespit etti (olasilik: {ml_probability:.2f})"
    else:
        hybrid_decision = NORMAL
        reason = "Hem kural motoru hem ML modeli trafigi NORMAL siniflandirdi"

    return {
        "rule_prediction": rule_decision,
        "ml_prediction": ml_prediction,
        "ml_probability": round(float(ml_probability), 4),
        "hybrid_decision": hybrid_decision,
        "reason": reason,
    }


# toplu validation veya test tahminlerini (0/1 dizisi) OR mantigiyla birlestirir
def combine_batch_predictions(rule_preds, ml_preds):
    return np.logical_or(rule_preds, ml_preds).astype(int)


# hibrit sistemin toplu performans metriklerini hesaplar
def evaluate_hybrid(y_true, rule_preds, ml_preds, name="Validation"):
    y_pred = combine_batch_predictions(rule_preds, ml_preds)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn)

    print(f"\n {name}: Hibrit IDS Sonuclari")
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