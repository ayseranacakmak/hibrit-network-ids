import time
import joblib

from sklearn.model_selection import train_test_split

from src.config import (
    OUTPUT_DIR,
    TRAIN_FILE,
    VALIDATION_SIZE,
    RANDOM_STATE
)

from src.data_loader import load_csv, split_features_target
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

    # Eğitim için sadece training CSV dosyasını okuyoruz.
    train_df = load_csv(TRAIN_FILE)

    if train_df.empty:
        raise ValueError("Eğitim CSV dosyası boş.")

    X, y = split_features_target(train_df)

    # Etiketlerin geçerli olup olmadığını kontrol ediyoruz.
    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError("Eğitim etiketleri 0 veya 1 olmalı.")

    y = y.astype(int)

    if y.nunique() != 2:
        raise ValueError("Eğitim verisinde iki sınıf da bulunmalı.")

    # Verinin %80'i eğitim, %20'si validation için ayrılıyor.
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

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

    # Farklı ağaç derinliklerini deniyoruz.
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

    # Derinlik deneyi grafiğini kaydediyoruz.
    depth_path = OUTPUT_DIR / "decision_tree_depth.png"

    plot_depth_experiment(depth_rows, depth_path)

    print(f"Grafik kaydedildi: {depth_path.name}")

    # Validation sonuçlarına göre en iyi modeli seçiyoruz.
    best_name = select_best_model(val_results)

    print("\n=== EN IYI MODEL ===")
    print(best_name)

    # Random Forest özellik önemlerini hesaplıyoruz.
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

    # Eğitilen modelleri kaydediyoruz.
    save_model(models[best_name], best_name)

    joblib.dump(models, ALL_MODELS_PATH, compress=3)

    # Deney sonuçlarını JSON dosyasına kaydediyoruz.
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