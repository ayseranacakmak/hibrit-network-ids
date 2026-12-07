"""Hatice'nin ML testleri. Calistirma (proje ana klasorunde): python -m pytest -v"""
import numpy as np
import pandas as pd
import pytest

from src import models as models_module
from src.config import FEATURES, LEAKAGE_COLUMNS
from src.evaluation import compute_metrics
from src.explain import find_errors
from src.models import get_models, load_model, predict_ml, save_model, validate_record
from src.preprocessing import build_preprocessor, check_no_leakage


@pytest.fixture
def fake_data():
    """200 satirlik sahte veri: saldirilarda sttl yuksek, dbytes dusuk."""
    rng = np.random.default_rng(0)
    n = 200
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    X = pd.DataFrame({
        "id": np.arange(n),
        "dur": rng.uniform(0, 2, n),
        "sbytes": rng.integers(100, 5000, n),
        "dbytes": np.where(y == 1, rng.integers(0, 50, n), rng.integers(500, 9000, n)),
        "spkts": rng.integers(1, 50, n),
        "dpkts": rng.integers(0, 50, n),
        "sttl": np.where(y == 1, 254, 31),
        "attack_cat": np.where(y == 1, "DoS", "Normal"),
        "label": y,
    })
    return X, pd.Series(y)


# Test 1: Veri sizintisi yok (label, attack_cat, id giris ozelligi degil)
def test_leakage_columns_are_not_features(fake_data):
    for col in LEAKAGE_COLUMNS:
        assert col not in FEATURES
    with pytest.raises(ValueError):
        check_no_leakage(["dur", "label"])
    # preprocessing ciktisinda da label / attack_cat / id olmamali
    pre = build_preprocessor().fit(fake_data[0], fake_data[1])
    out_names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
    assert set(out_names) == set(FEATURES)


# Test 2: Preprocessing sonrasi veri model tarafindan kullanilabilir
def test_preprocessing_output_is_numeric_and_has_no_nan(fake_data):
    X, y = fake_data
    X = X.copy()
    X.loc[0, "dur"] = np.nan                     # bilerek eksik deger koy
    out = build_preprocessor(scale=True).fit_transform(X, y)
    assert out.shape == (len(X), len(FEATURES))
    assert not np.isnan(out).any()


# Test 3: 3 model ayni veride egitilip tahmin uretebiliyor
def test_three_models_train_and_predict(fake_data):
    X, y = fake_data
    for name, pipe in get_models().items():
        pipe.fit(X[FEATURES], y)
        preds = pipe.predict(X[FEATURES])
        assert len(preds) == len(y), name


# Test 4: Metrik hesabi (ATTACK = pozitif sinif) dogru
def test_compute_metrics_known_values():
    y_true = [0, 0, 1, 1]
    y_pred = ["NORMAL", "ATTACK", "ATTACK", "NORMAL"]   # 1 TN, 1 FP, 1 TP, 1 FN
    m = compute_metrics(y_true, y_pred)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["accuracy"] == 0.5 and m["fpr"] == 0.5


# Test 5: En az bir FP ve bir FN ornegi bulunabiliyor
def test_find_false_positive_and_false_negative(fake_data):
    X, y = fake_data
    pipe = get_models()["Decision Tree"].fit(X[FEATURES], y)
    y_wrong = y.copy()
    y_wrong.iloc[0] = 1      # gercekte normal olani "saldiri" diye etiketle -> FN yaratir
    y_wrong.iloc[-1] = 0     # gercekte saldiri olani "normal" diye etiketle -> FP yaratir
    errors = find_errors(pipe, X, y_wrong)
    assert errors["false_negative"] == [0]
    assert errors["false_positive"] == [len(y) - 1]


# Test 6: Kaydedilen model yeniden yuklenip ayni tahmini uretiyor
def test_saved_model_reloads_and_predicts(fake_data, tmp_path, monkeypatch):
    X, y = fake_data
    pipe = get_models()["Random Forest"].fit(X[FEATURES], y)
    path = tmp_path / "model.joblib"
    save_model(pipe, "Random Forest", path)
    bundle = load_model(path)
    assert bundle["features"] == FEATURES
    assert (bundle["model"].predict(X[FEATURES]) == pipe.predict(X[FEATURES])).all()
    # predict_ml de bu dosyayla calismali
    monkeypatch.setattr(models_module, "_cached_bundle", bundle)
    attack = {"dur": 0.0, "sbytes": 200, "dbytes": 0, "spkts": 2, "dpkts": 0, "sttl": 254}
    decision, prob = predict_ml(attack)
    assert decision == "ATTACK"
    assert 0.0 <= prob <= 1.0


# Test 7: Bozuk veri kontrollu hata veriyor
def test_invalid_record_raises_value_error():
    with pytest.raises(ValueError):
        validate_record({"dur": 0.1})                          # eksik ozellik
    with pytest.raises(ValueError):
        validate_record({f: "abc" for f in FEATURES})          # yanlis tip
    with pytest.raises(ValueError):
        validate_record({f: -1 for f in FEATURES})             # negatif deger