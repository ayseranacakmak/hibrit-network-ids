# kural ve ml sonucunu birlestiren hibrit motor
import numpy as np
from src.config import NORMAL, ATTACK
from src.rules import explain_rule
from src.metrics import compute_metrics


# tek baglanti icin: OR mantigi, biri ATTACK derse ATTACK
def predict_hybrid(record, ml_prediction, ml_probability):
    rule_karar, kural, rule_sebep = explain_rule(record)

    if rule_karar == ATTACK and ml_prediction == ATTACK:
        karar = ATTACK
        sebep = f"hem kural ({kural}) hem ML saldiri dedi"
    elif rule_karar == ATTACK:
        karar = ATTACK
        sebep = f"kural tetiklendi ({kural}): {rule_sebep}"
    elif ml_prediction == ATTACK:
        karar = ATTACK
        sebep = f"ML saldiri dedi (olasilik: {ml_probability:.2f})"
    else:
        karar = NORMAL
        sebep = "kural da ML de normal dedi"

    return {
        "rule_prediction": rule_karar,
        "ml_prediction": ml_prediction,
        "ml_probability": round(ml_probability, 4),
        "hybrid_decision": karar,
        "reason": sebep,
    }


# toplu tahminler icin OR (asil yontemimiz)
def combine_or(rule_preds, ml_preds):
    return np.logical_or(rule_preds, ml_preds).astype(int)


# karsilastirma icin AND (ikisi de saldiri derse)
def combine_and(rule_preds, ml_preds):
    return np.logical_and(rule_preds, ml_preds).astype(int)


def evaluate_hybrid(y_true, rule_preds, ml_preds, name="Validation"):
    sonuc_or = compute_metrics(y_true, combine_or(rule_preds, ml_preds), f"{name}: Hibrit OR")
    sonuc_and = compute_metrics(y_true, combine_and(rule_preds, ml_preds), f"{name}: Hibrit AND")
    return sonuc_or, sonuc_and