"""Makine öğrenmesi testleri"""

import numpy as np
import pandas as pd
import pytest

from src import models as models_module
from src.config import FEATURES, LEAKAGE_COLUMNS

from src.evaluation import (
    compute_metrics,
    compute_classification_report
)

from src.explain import find_errors

from src.models import (
    get_models,
    load_model,
    predict_ml,
    save_model,
    validate_record
)

from src.preprocessing import (
    build_preprocessor,
    check_no_leakage
)


# Testlerde kullanmak için 200 kayıt oluşturuyoruz.
@pytest.fixture
def fake_data():

    rng = np.random.default_rng(0)

    n = 200

    y = np.array([0] * (n // 2) + [1] * (n // 2))

    X = pd.DataFrame({
        "id": np.arange(n),

        "dur": rng.uniform(0, 2, n),

        "sbytes": rng.integers(100, 5000, n),

        "dbytes": np.where(
            y == 1,
            rng.integers(0, 50, n),
            rng.integers(500, 9000, n)
        ),

        "spkts": rng.integers(1, 50, n),

        "dpkts": rng.integers(0, 50, n),

        "sttl": np.where(y == 1, 254, 31),

        "attack_cat": np.where(y == 1, "DoS", "Normal"),

        "label": y
    })

    return X, pd.Series(y)


# Test 1: Veri sızıntısı kontrolü
def test_leakage_columns_are_not_features(fake_data):

    for col in LEAKAGE_COLUMNS:
        assert col not in FEATURES

    with pytest.raises(ValueError):
        check_no_leakage(["dur", "label"])

    X, y = fake_data

    pre = build_preprocessor().fit(X, y)

    out_names = [
        n.split("__", 1)[-1]
        for n in pre.get_feature_names_out()
    ]

    assert set(out_names) == set(FEATURES)


# Test 2: Eksik değer kontrolü
def test_preprocessing_output_is_numeric_and_has_no_nan(fake_data):

    X, y = fake_data

    X = X.copy()

    X.loc[0, "dur"] = np.nan

    pre = build_preprocessor(scale=True)

    out = pre.fit_transform(X, y)

    assert out.shape == (len(X), len(FEATURES))

    assert not np.isnan(out).any()


# Test 3: Üç model de eğitilip tahmin yapabiliyor mu?
def test_three_models_train_and_predict(fake_data):

    X, y = fake_data

    models = get_models()

    for name, model in models.items():

        model.fit(X[FEATURES], y)

        predictions = model.predict(X[FEATURES])

        assert len(predictions) == len(y), name


# Test 4: Performans metriklerinin doğruluğu
def test_compute_metrics_known_values():

    y_true = [0, 0, 1, 1]

    y_pred = ["NORMAL", "ATTACK", "ATTACK", "NORMAL"]

    m = compute_metrics(y_true, y_pred)

    assert m["confusion_matrix"] == {
        "tn": 1,
        "fp": 1,
        "fn": 1,
        "tp": 1
    }

    assert m["accuracy"] == 0.5
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5
    assert m["fpr"] == 0.5


# Test 5: Yanlış tahmin edilen kayıtların bulunması
def test_find_false_positive_and_false_negative(fake_data):

    X, y = fake_data

    model = get_models()["Decision Tree"]

    model.fit(X[FEATURES], y)

    y_wrong = y.copy()

    # Kontrol için iki etiketi değiştiriyoruz.
    y_wrong.iloc[0] = 1
    y_wrong.iloc[-1] = 0

    errors = find_errors(model, X, y_wrong)

    assert errors["false_negative"] == [0]

    assert errors["false_positive"] == [len(y) - 1]


# Test 6: Model kaydetme ve tekrar yükleme
def test_saved_model_reloads_and_predicts(
    fake_data, tmp_path, monkeypatch
):

    X, y = fake_data

    model = get_models()["Random Forest"]

    model.fit(X[FEATURES], y)

    path = tmp_path / "model.joblib"

    save_model(model, "Random Forest", path)

    bundle = load_model(path)

    assert bundle["features"] == FEATURES

    old_predictions = model.predict(X[FEATURES])

    new_predictions = bundle["model"].predict(X[FEATURES])

    assert np.array_equal(old_predictions, new_predictions)

    monkeypatch.setattr(
        models_module,
        "_cached_bundle",
        bundle
    )

    attack = {
        "dur": 0.0,
        "sbytes": 200,
        "dbytes": 0,
        "spkts": 2,
        "dpkts": 0,
        "sttl": 254
    }

    decision, probability = predict_ml(attack)

    assert decision == "ATTACK"

    assert 0.0 <= probability <= 1.0


# Test 7: Geçersiz giriş değerleri
def test_invalid_record_raises_value_error():

    with pytest.raises(ValueError):
        validate_record({"dur": 0.1})

    with pytest.raises(ValueError):
        validate_record({f: "abc" for f in FEATURES})

    with pytest.raises(ValueError):
        validate_record({f: -1 for f in FEATURES})


# Test 8: Aynı özellik iki kez kullanılmamalı.
def test_duplicate_features():

    with pytest.raises(ValueError):

        check_no_leakage(["dur", "sttl", "sttl"])


# Test 9: STTL değeri 255'i geçmemeli.
def test_invalid_sttl():

    record = {
        "dur": 0.1,
        "sbytes": 200,
        "dbytes": 100,
        "spkts": 2,
        "dpkts": 1,
        "sttl": 256
    }

    with pytest.raises(ValueError):

        validate_record(record)


# Test 10: Sınıf etiketleri geçerli olmalı.
def test_invalid_class_label():

    with pytest.raises(ValueError):
        compute_metrics([0, 1], [0, 2])

    with pytest.raises(ValueError):
        compute_metrics([0, 1], ["NORMAL", "UNKNOWN"])

    with pytest.raises(ValueError):
        compute_metrics([0, 1], [0, 0.5])


# Test 11: Veri ve etiket sayıları eşit olmalı.
def test_error_record_length(fake_data):

    X, y = fake_data

    model = get_models()["Decision Tree"]

    model.fit(X[FEATURES], y)

    with pytest.raises(ValueError):

        find_errors(model, X, y.iloc[:-1])


# Test 12: Negatif sayıda hata örneği istenmemeli.
def test_negative_example_count(fake_data):

    X, y = fake_data

    model = get_models()["Decision Tree"]

    model.fit(X[FEATURES], y)

    with pytest.raises(ValueError):

        find_errors(model, X, y, max_examples=-1)


# Test 13: Olasılıklar eşit olduğunda tahminler tutarlı olmalı.
def test_equal_probability_predict_consistency(monkeypatch):

    class EqualProbabilityModel:

        classes_ = np.array([0, 1])

        def predict_proba(self, row):

            return np.array([[0.5, 0.5]])

        def predict(self, row):

            return np.array([0])

    bundle = {
        "model": EqualProbabilityModel(),
        "features": FEATURES
    }

    monkeypatch.setattr(
        models_module,
        "_cached_bundle",
        bundle
    )

    record = {feature: 1 for feature in FEATURES}

    decision, probability = predict_ml(record)

    assert decision == "NORMAL"

    assert probability == 0.5


# Test 14: Sınıf bazlı performans raporu
def test_classification_report():

    y_true = [0, 0, 1, 1]

    y_pred = [0, 1, 0, 1]

    report = compute_classification_report(
        y_true,
        y_pred
    )

    assert report["NORMAL"]["support"] == 2

    assert report["ATTACK"]["support"] == 2

    assert report["ATTACK"]["precision"] == 0.5

    assert report["ATTACK"]["recall"] == 0.5

    assert report["ATTACK"]["f1-score"] == 0.5

    assert report["accuracy"] == 0.5


# Test 15: Boş listelerle metrik hesaplanmamalı.
def test_empty_metrics():

    with pytest.raises(ValueError):

        compute_metrics([], [])