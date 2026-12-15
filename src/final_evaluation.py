"""Final degerlendirme - Hatice. TEST verisi SADECE burada ve TEK SEFER kullanilir.

Calistirma: python -m src.final_evaluation
"""
import json

import joblib
import pandas as pd

from src.config import FEATURES, OUTPUT_DIR
from src.data_loader import get_train_val_test
from src.evaluation import (LABEL_NAMES, compute_metrics, plot_confusion_matrix,
                            print_comparison_table, save_json)
from src.explain import (describe_record, explain_logistic_decision,
                         explain_tree_decision, find_errors)
from src.models import ALL_MODELS_PATH, METRICS_PATH, VALIDATION_RESULTS_PATH
from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES

# Rana'nin test seti icin urettigi kural ve hibrit tahminleri
RULE_HYBRID_CSV = OUTPUT_DIR / "rule_hybrid_test_predictions.csv"


def main():
    _X_tr, _X_val, X_test, _y_tr, _y_val, y_test = get_train_val_test()
    X_test = X_test.reset_index(drop=True)
    y_test = pd.Series(y_test).reset_index(drop=True)

    models = joblib.load(ALL_MODELS_PATH)
    with open(VALIDATION_RESULTS_PATH, encoding="utf-8") as f:
        validation = json.load(f)
    best_name = validation["best_model"]

    results = {}

    # --- Rule-Based (Rana'dan gelen tahminler) ---
    rule_hybrid = None
    if RULE_HYBRID_CSV.exists():
        rule_hybrid = pd.read_csv(RULE_HYBRID_CSV, encoding="utf-8")
        if len(rule_hybrid) != len(y_test):
            raise ValueError("Kural/hibrit tahmin dosyasinin satir sayisi test seti ile ayni degil!")
        results["Rule-Based"] = compute_metrics(y_test, rule_hybrid["rule_prediction"])
    else:
        print(f"UYARI: {RULE_HYBRID_CSV.name} yok; Rule-Based ve Hibrit atlandi.\n")

    # --- 3 ML modeli (ayni test verisi) ---
    for name, model in models.items():
        results[name] = compute_metrics(y_test, model.predict(X_test[FEATURES]))

    # --- Hibrit (OR ana sistem, AND karsilastirma icin) ---
    if rule_hybrid is not None:
        results["Hybrid (OR)"] = compute_metrics(y_test, rule_hybrid["hybrid_or"])
        if "hybrid_and" in rule_hybrid.columns:
            results["Hybrid (AND)"] = compute_metrics(y_test, rule_hybrid["hybrid_and"])

    print("=== TEST SONUCLARI (final) ===")
    print_comparison_table(results)

    for name, m in results.items():
        file_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plot_confusion_matrix(m, name, OUTPUT_DIR / f"cm_{file_name}.png")

    # --- FP / FN ornekleri (her model icin 1'er tane) ---
    error_examples = {}
    for name, model in models.items():
        errors = find_errors(model, X_test, y_test, max_examples=1)
        error_examples[name] = {
            kind: [{"test_row": i, "features": describe_record(X_test, i),
                    "true_label": LABEL_NAMES[int(y_test[i])]} for i in idx]
            for kind, idx in errors.items()}

    # --- Tekil aciklama: 1 NORMAL + 1 ATTACK ornegi ---
    single = {}
    for label_value in (0, 1):
        pos = int(y_test[y_test == label_value].index[0])
        row = X_test.iloc[[pos]]
        tree_exp = explain_tree_decision(models["Decision Tree"], row)
        best_pred = LABEL_NAMES[int(models[best_name].predict(row[FEATURES])[0])]
        single[LABEL_NAMES[label_value]] = {
            "test_row": pos,
            "features": describe_record(X_test, pos),
            "true_label": LABEL_NAMES[label_value],
            "best_model_prediction": best_pred,
            "is_correct": best_pred == LABEL_NAMES[label_value],
            "decision_tree_prediction": tree_exp["prediction"],
            "decision_tree_path": tree_exp["path"],
            "logistic_regression_contributions": explain_logistic_decision(
                models["Logistic Regression"], row),
        }

    metrics = {
        "algorithms": list(models.keys()),
        "best_model": best_name,
        "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
        "positive_class": "ATTACK (1)",
        "test_size": int(len(y_test)),
        "test_metrics": results,
        "validation_metrics": validation["validation_metrics"],
        "overfitting_check": validation["overfitting_check"],
        "decision_tree_depth_experiment": validation["decision_tree_depth_experiment"],
        "feature_importance": validation["feature_importance"],
        "error_examples": error_examples,
        "single_prediction_explanations": single,
    }
    save_json(metrics, METRICS_PATH)
    print(f"\nmetrics.json kaydedildi: {METRICS_PATH.name}")


if __name__ == "__main__":
    main()