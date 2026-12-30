import time
import joblib

from src.config import OUTPUT_DIR
from src.data_loader import get_train_val_test
from src.evaluation import print_comparison_table, save_json

from src.explain import (
    decision_tree_depth_experiment,
    get_feature_importance,
    overfitting_check,
    plot_feature_importance,
    plot_depth_experiment
)

from src.models import (
    ALL_MODELS_PATH,
    VALIDATION_RESULTS_PATH,
    evaluate_on,
    save_model,
    select_best_model,
    train_models
)


def main():

    start_time = time.perf_counter()

    # Verileri alıyorum.
    X_train, X_val, _X_test, y_train, y_val, _y_test = get_train_val_test()

    print("=== VERI SAYILARI ===")
    print(f"Train: {len(X_train)} kayit")
    print(f"Validation: {len(X_val)} kayit")

    # Üç modelin eğitimi
    print("\n=== MODEL EGITIMI ===")

    models = train_models(X_train, y_train)

    # Validation sonuçları
    print("\n=== VALIDATION SONUCLARI ===")

    val_results = evaluate_on(models, X_val, y_val)

    print_comparison_table(val_results)

    # Overfitting kontrolü
    print("\n=== OVERFITTING KONTROLU ===")

    overfit = overfitting_check(
        models, X_train, y_train, X_val, y_val
    )

    for name, row in overfit.items():

        train_f1 = row["train_f1"]
        val_f1 = row["validation_f1"]
        gap = row["gap"]

        print(
            f"{name:<22} "
            f"Train F1={train_f1:.4f} "
            f"Validation F1={val_f1:.4f} "
            f"Fark={gap:.4f}"
        )

    # Farklı ağaç derinliklerini deniyorum.
    print("\n=== DECISION TREE DERINLIK DENEYI ===")

    depth_rows = decision_tree_depth_experiment(
        X_train, y_train, X_val, y_val
    )

    for row in depth_rows:

        depth = str(row["max_depth"])
        train_f1 = row["train_f1"]
        val_f1 = row["validation_f1"]
        gap = row["gap"]

        print(
            f"max_depth={depth:<5} "
            f"Train F1={train_f1:.4f} "
            f"Validation F1={val_f1:.4f} "
            f"Fark={gap:.4f}"
        )

    # Derinlik deneyi grafiği
    depth_path = OUTPUT_DIR / "decision_tree_depth.png"

    plot_depth_experiment(depth_rows, depth_path)

    print(f"Grafik kaydedildi: {depth_path.name}")

    # En iyi modeli seçiyorum.
    best_name = select_best_model(val_results)

    print("\n=== EN IYI MODEL ===")
    print(best_name)

    # Random Forest özellik önemleri
    print("\n=== FEATURE IMPORTANCE ===")

    importances = get_feature_importance(
        models["Random Forest"]
    )

    for row in importances:

        feature = row["feature"]
        importance = row["importance"] * 100

        print(f"{feature:<8} %{importance:.2f}")

    importance_path = OUTPUT_DIR / "feature_importance.png"

    plot_feature_importance(importances, importance_path)

    print(f"Grafik kaydedildi: {importance_path.name}")

    # Eğitilen modelleri kaydediyorum.
    save_model(models[best_name], best_name)

    joblib.dump(models, ALL_MODELS_PATH, compress=3)

    # Sonuçları JSON dosyasına kaydediyorum.
    results = {
        "validation_metrics": val_results,
        "best_model": best_name,
        "overfitting_check": overfit,
        "decision_tree_depth_experiment": depth_rows,
        "feature_importance": importances
    }

    save_json(results, VALIDATION_RESULTS_PATH)

    print("\nValidation sonuclari kaydedildi.")

    elapsed = time.perf_counter() - start_time

    print(f"Toplam islem suresi: {elapsed:.2f} saniye")


if __name__ == "__main__":
    main()