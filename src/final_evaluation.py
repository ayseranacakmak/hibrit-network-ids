import json

import joblib
import pandas as pd

from src.config import FEATURES, OUTPUT_DIR
from src.data_loader import get_train_val_test

from src.evaluation import (
    LABEL_NAMES,
    compute_metrics,
    plot_confusion_matrix,
    print_comparison_table,
    save_json
)

from src.explain import (
    describe_record,
    explain_logistic_decision,
    explain_tree_decision,
    find_errors
)

from src.models import (
    ALL_MODELS_PATH,
    METRICS_PATH,
    VALIDATION_RESULTS_PATH
)

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES
)


RULE_HYBRID_CSV = OUTPUT_DIR / "rule_hybrid_test_predictions.csv"


def main():

    # Test verilerini alıyorum.
    _, _, X_test, _, _, y_test = get_train_val_test()

    X_test = X_test.reset_index(drop=True)
    y_test = pd.Series(y_test).reset_index(drop=True)

    print(f"Test kayit sayisi: {len(X_test)}")

    # Daha önce eğitilen modelleri yüklüyorum.
    models = joblib.load(ALL_MODELS_PATH)

    with open(VALIDATION_RESULTS_PATH, encoding="utf-8") as f:
        validation = json.load(f)

    best_name = validation["best_model"]

    results = {}

    # Kural ve hibrit tahminlerini okuyorum.
    if not RULE_HYBRID_CSV.exists():
        raise FileNotFoundError(
            "Kural ve hibrit tahmin dosyasi bulunamadi. "
            "Once src.rule_hybrid_predictions calistirin."
        )

    rule_hybrid = pd.read_csv(RULE_HYBRID_CSV, encoding="utf-8")

    if len(rule_hybrid) != len(y_test):
        raise ValueError("Test ve tahmin kayit sayilari esit degil.")

    required_columns = [
        "rule_prediction",
        "hybrid_or",
        "hybrid_and"
    ]

    for column in required_columns:

        if column not in rule_hybrid.columns:
            raise ValueError(f"Eksik sutun: {column}")

    # Kural tabanlı sistemin başarısı
    results["Rule-Based"] = compute_metrics(
        y_test,
        rule_hybrid["rule_prediction"]
    )

    # Üç ML modelinin test sonuçları
    for name, model in models.items():

        predictions = model.predict(X_test[FEATURES])

        results[name] = compute_metrics(
            y_test, predictions
        )

    # Hibrit sistemin iki farklı karar yöntemi
    results["Hybrid (OR)"] = compute_metrics(
        y_test,
        rule_hybrid["hybrid_or"]
    )

    results["Hybrid (AND)"] = compute_metrics(
        y_test,
        rule_hybrid["hybrid_and"]
    )

    print("\n=== TEST SONUCLARI ===")

    print_comparison_table(results)

    # Her yaklaşım için confusion matrix grafiği
    for name, metrics in results.items():

        file_name = name.lower()
        file_name = file_name.replace(" ", "_")
        file_name = file_name.replace("(", "")
        file_name = file_name.replace(")", "")

        path = OUTPUT_DIR / f"cm_{file_name}.png"

        plot_confusion_matrix(metrics, name, path)

        print(f"Grafik kaydedildi: {path.name}")

    # Karşılaştırma sonuçlarını CSV olarak kaydediyorum.
    table = []

    for name, metrics in results.items():

        cm = metrics["confusion_matrix"]

        table.append({
            "Model": name,
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1": metrics["f1"],
            "FPR": metrics["fpr"],
            "TN": cm["tn"],
            "FP": cm["fp"],
            "FN": cm["fn"],
            "TP": cm["tp"]
        })

    df = pd.DataFrame(table)

    df.to_csv(
        OUTPUT_DIR / "test_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("Test karsilastirma tablosu kaydedildi.")

    # Yanlış tahmin edilen kayıtları inceliyorum.
    error_examples = {}

    for name, model in models.items():

        errors = find_errors(
            model, X_test, y_test, max_examples=1
        )

        error_examples[name] = {}

        for kind, positions in errors.items():

            records = []

            for i in positions:

                records.append({
                    "test_row": i,
                    "features": describe_record(X_test, i),
                    "true_label": LABEL_NAMES[int(y_test[i])]
                })

            error_examples[name][kind] = records

    # Bir normal ve bir saldırı kaydını açıklıyorum.
    single = {}

    for label_value in (0, 1):

        position = int(y_test[y_test == label_value].index[0])

        row = X_test.iloc[[position]]

        tree_exp = explain_tree_decision(
            models["Decision Tree"], row
        )

        prediction = models[best_name].predict(row[FEATURES])[0]

        best_pred = LABEL_NAMES[int(prediction)]

        lr_exp = explain_logistic_decision(
            models["Logistic Regression"], row
        )

        single[LABEL_NAMES[label_value]] = {
            "test_row": position,
            "features": describe_record(X_test, position),
            "true_label": LABEL_NAMES[label_value],
            "best_model_prediction": best_pred,
            "is_correct": best_pred == LABEL_NAMES[label_value],
            "decision_tree_prediction": tree_exp["prediction"],
            "decision_tree_path": tree_exp["path"],
            "logistic_regression_contributions": lr_exp
        }

    # Tüm sonuçları tek bir JSON dosyasına kaydediyorum.
    metrics = {
        "algorithms": list(models.keys()),
        "best_model": best_name,

        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES
        },

        "positive_class": "ATTACK (1)",
        "test_size": int(len(y_test)),
        "test_metrics": results,
        "validation_metrics": validation["validation_metrics"],
        "overfitting_check": validation["overfitting_check"],
        "decision_tree_depth_experiment":
            validation["decision_tree_depth_experiment"],
        "feature_importance": validation["feature_importance"],
        "error_examples": error_examples,
        "single_prediction_explanations": single
    }

    save_json(metrics, METRICS_PATH)

    print("\nmetrics.json kaydedildi.")


if __name__ == "__main__":
    main()