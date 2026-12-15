"""Egitim betigi - Hatice. Calistirma: python -m src.train

TEST VERISINE BURADA HIC DOKUNULMAZ.
"""
import joblib

from src.config import OUTPUT_DIR
from src.data_loader import get_train_val_test
from src.evaluation import print_comparison_table, save_json
from src.explain import (decision_tree_depth_experiment, get_feature_importance,
                         overfitting_check, plot_feature_importance)
from src.models import (ALL_MODELS_PATH, VALIDATION_RESULTS_PATH, evaluate_on,
                        save_model, select_best_model, train_models)


def main():
    X_train, X_val, _X_test, y_train, y_val, _y_test = get_train_val_test()
    print(f"Train: {len(X_train)} kayit | Validation: {len(X_val)} kayit")

    models = train_models(X_train, y_train)

    print("\n=== VALIDATION SONUCLARI ===")
    val_results = evaluate_on(models, X_val, y_val)
    print_comparison_table(val_results)

    print("\n=== OVERFITTING KONTROLU (train F1 vs validation F1) ===")
    overfit = overfitting_check(models, X_train, y_train, X_val, y_val)
    for name, row in overfit.items():
        print(f"{name:<22} train={row['train_f1']:.4f}  val={row['validation_f1']:.4f}  "
              f"fark={row['gap']:.4f}")

    print("\n=== DECISION TREE max_depth DENEYI ===")
    depth_rows = decision_tree_depth_experiment(X_train, y_train, X_val, y_val)
    for row in depth_rows:
        print(f"max_depth={str(row['max_depth']):<5} train={row['train_f1']:.4f}  "
              f"val={row['validation_f1']:.4f}  fark={row['gap']:.4f}")

    best_name = select_best_model(val_results)
    print(f"\nSecilen en iyi model (validation'a gore): {best_name}")

    importances = get_feature_importance(models["Random Forest"])
    plot_feature_importance(importances, OUTPUT_DIR / "feature_importance.png")
    print("\n=== RANDOM FOREST FEATURE IMPORTANCE ===")
    for row in importances:
        print(f"{row['feature']:<8} {row['importance']:.4f}")

    save_model(models[best_name], best_name)
    joblib.dump(models, ALL_MODELS_PATH, compress=3)   # final degerlendirme icin 3 model birden
    save_json({"validation_metrics": val_results,
               "best_model": best_name,
               "overfitting_check": overfit,
               "decision_tree_depth_experiment": depth_rows,
               "feature_importance": importances},
              VALIDATION_RESULTS_PATH)
    print(f"Validation sonuclari kaydedildi: {VALIDATION_RESULTS_PATH.name}")


if __name__ == "__main__":
    main()