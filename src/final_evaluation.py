import json

import joblib
import pandas as pd
import numpy as np

from src.config import FEATURES, OUTPUT_DIR
from src.data_loader import get_train_val_test

from src.evaluation import (
    LABEL_NAMES,
    compute_metrics,
    compute_classification_report,
    metrics_table,
    to_numeric_labels,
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

from src.rules import predict_batch
from src.hybrid import combine_or, combine_and


RULE_HYBRID_CSV = OUTPUT_DIR / "rule_hybrid_test_predictions.csv"


def main():

    # Test verilerini alıyoruz.
    _, _, X_test, _, _, y_test = get_train_val_test()

    X_test = X_test.reset_index(drop=True)
    y_test = pd.Series(y_test).reset_index(drop=True)

    print(f"Test kayit sayisi: {len(X_test)}")

    # Daha önce eğitilen modelleri yüklüyoruz.
    models = joblib.load(ALL_MODELS_PATH)

    with open(VALIDATION_RESULTS_PATH, encoding="utf-8") as f:
        validation = json.load(f)

    best_name = validation["best_model"]

    results = {}

    # Kural ve hibrit tahminlerini okuyoruz.
    if not RULE_HYBRID_CSV.exists():
        raise FileNotFoundError(
            "Kural ve hibrit tahmin dosyasi bulunamadi. "
            "Once src.rule_hybrid_predictions calistirin."
        )

    rule_hybrid = pd.read_csv(
        RULE_HYBRID_CSV,
        encoding="utf-8"
    )

    if len(rule_hybrid) != len(y_test):
        raise ValueError(
            "Test ve tahmin kayit sayilari esit degil."
        )

    required_columns = [
        "rule_prediction",
        "hybrid_or",
        "hybrid_and"
    ]

    for column in required_columns:
        if column not in rule_hybrid.columns:
            raise ValueError(f"Eksik sutun: {column}")

    # Kaydedilmiş tahminlerin güncel sistemle uyumunu kontrol ediyoruz.
    expected_rule = predict_batch(X_test)

    expected_ml = models[best_name].predict(
        X_test[FEATURES]
    )

    expected = {
        "rule_prediction": expected_rule,
        "hybrid_or": combine_or(expected_rule, expected_ml),
        "hybrid_and": combine_and(expected_rule, expected_ml)
    }

    for column, predictions in expected.items():
        actual = to_numeric_labels(rule_hybrid[column])

        if not np.array_equal(actual, predictions):
            raise ValueError(
                "Tahminler uyuşmuyor. "
                "Önce src.rule_hybrid_predictions çalıştırın."
            )

    # Sınıf bazlı raporlar için tahminleri saklıyoruz.
    prediction_sets = {
        "Rule-Based": rule_hybrid["rule_prediction"]
    }

    # Kural tabanlı sistemin başarısı
    results["Rule-Based"] = compute_metrics(
        y_test,
        rule_hybrid["rule_prediction"]
    )

    # Üç ML modelinin test sonuçları
    for name, model in models.items():

        predictions = model.predict(X_test[FEATURES])

        prediction_sets[name] = predictions

        results[name] = compute_metrics(
            y_test,
            predictions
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

    prediction_sets["Hybrid (OR)"] = rule_hybrid["hybrid_or"]
    prediction_sets["Hybrid (AND)"] = rule_hybrid["hybrid_and"]

    # Her yaklaşım için sınıf bazında performans raporu
    reports = {}

    for name, predictions in prediction_sets.items():
        reports[name] = compute_classification_report(
            y_test,
            predictions
        )

    print("\n=== TEST SONUCLARI ===")

    print_comparison_table(results)

    # Her yaklaşım için Confusion Matrix grafiği
    for name, metrics in results.items():

        file_name = name.lower()
        file_name = file_name.replace(" ", "_")
        file_name = file_name.replace("(", "")
        file_name = file_name.replace(")", "")

        path = OUTPUT_DIR / f"cm_{file_name}.png"

        plot_confusion_matrix(metrics, name, path)

        print(f"Grafik kaydedildi: {path.name}")

    # Karşılaştırma sonuçlarını CSV olarak kaydediyoruz.
    df = metrics_table(results).rename(columns={
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "fpr": "FPR"
    })

    df.to_csv(
        OUTPUT_DIR / "test_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("Test karsilastirma tablosu kaydedildi.")

    # Yanlış tahmin edilen kayıtları inceliyoruz.
    error_examples = {}

    for name, model in models.items():

        errors = find_errors(
            model,
            X_test,
            y_test,
            max_examples=1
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

    # Bir normal ve bir saldırı kaydını açıklıyoruz.
    single = {}

    for label_value in (0, 1):

        position = int(
            y_test[y_test == label_value].index[0]
        )

        row = X_test.iloc[[position]]

        tree_exp = explain_tree_decision(
            models["Decision Tree"],
            row
        )

        prediction = models[best_name].predict(
            row[FEATURES]
        )[0]

        best_pred = LABEL_NAMES[int(prediction)]

        lr_exp = explain_logistic_decision(
            models["Logistic Regression"],
            row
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

    # Tüm sonuçları tek bir JSON dosyasında topluyoruz.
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

        "classification_reports": reports,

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