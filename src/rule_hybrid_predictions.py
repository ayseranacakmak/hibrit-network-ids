# kural ve hibrit tahminleri: validation'da sonuca bakiyoruz,
# test icin sadece tahmin uretip Hatice'nin final degerlendirmesine kaydediyoruz
import pandas as pd
from src.config import FEATURES, OUTPUT_DIR
from src.data_loader import get_train_val_test
from src.evaluation import compute_metrics, print_comparison_table
from src.hybrid import combine_or, combine_and, evaluate_hybrid
from src.models import load_model
from src.rules import predict_batch

TEST_PREDICTIONS_CSV = OUTPUT_DIR / "rule_hybrid_test_predictions.csv"


def main():
    _, X_val, X_test, _, y_val, _ = get_train_val_test()
    model = load_model()["model"]

    # validation sonuclari
    val_rule = predict_batch(X_val)
    val_ml = model.predict(X_val[FEATURES])
    sonuclar = {
        "Kural (R1)": compute_metrics(y_val, val_rule),
        "ML": compute_metrics(y_val, val_ml),
    }
    sonuclar.update(evaluate_hybrid(y_val, val_rule, val_ml))
    print("=== VALIDATION ===")
    print_comparison_table(sonuclar)

    # test: burada sonuca bakmiyoruz, sadece tahminleri kaydediyoruz
    test_rule = predict_batch(X_test)
    test_ml = model.predict(X_test[FEATURES])
    tablo = pd.DataFrame({
        "rule_prediction": test_rule,
        "hybrid_or": combine_or(test_rule, test_ml),
        "hybrid_and": combine_and(test_rule, test_ml),
    })
    tablo.to_csv(TEST_PREDICTIONS_CSV, index=False, encoding="utf-8")
    print(f"\nTest tahminleri kaydedildi: {TEST_PREDICTIONS_CSV.name} ({len(tablo)} satir)")


if __name__ == "__main__":
    main()