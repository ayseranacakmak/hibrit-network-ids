import math
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import FEATURES, OUTPUT_DIR, RANDOM_STATE
from src.evaluation import LABEL_NAMES, compute_metrics
from src.preprocessing import build_pipeline


# Model ve sonuç dosyalarının konumları
MODEL_PATH = OUTPUT_DIR / "best_model.joblib"
ALL_MODELS_PATH = OUTPUT_DIR / "all_models.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
VALIDATION_RESULTS_PATH = OUTPUT_DIR / "validation_results.json"


# Kullanacağımız üç modeli oluşturuyoruz.
def get_models():
    logistic = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    tree = DecisionTreeClassifier(
        max_depth=15,
        random_state=RANDOM_STATE
    )

    forest = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    models = {
        "Logistic Regression": build_pipeline(logistic, scale=True),
        "Decision Tree": build_pipeline(tree, scale=False),
        "Random Forest": build_pipeline(forest, scale=False)
    }

    return models


# Üç modeli de aynı eğitim verisiyle eğitiyoruz.
def train_models(X_train, y_train):
    trained = {}

    models = get_models()

    for name, model in models.items():
        print("Eğitiliyor:", name)

        model.fit(X_train[FEATURES], y_train)

        trained[name] = model

    return trained


# Tahminleri gerçek etiketlerle karşılaştırıyoruz.
def evaluate_on(models, X, y):
    results = {}

    for name, model in models.items():
        predictions = model.predict(X[FEATURES])

        results[name] = compute_metrics(y, predictions)

    return results


# Validation sonuçlarına göre en iyi modeli seçiyoruz.
def select_best_model(validation_results):
    best_name = None
    best_score = None

    for name, metrics in validation_results.items():
        f1 = metrics["f1"]
        recall = metrics["recall"]
        fpr = metrics["fpr"]

        # Önce F1'e, eşitlik varsa Recall ve FPR'ye bakıyoruz.
        score = (f1, recall, -fpr)

        if best_score is None or score > best_score:
            best_score = score
            best_name = name

    if best_name is None:
        raise ValueError("Seçilecek model bulunamadı.")

    return best_name


# Eğitilmiş modeli kaydediyoruz.
def save_model(model, model_name, path=MODEL_PATH):
    path = Path(path)

    if path.suffix != ".joblib":
        raise ValueError("Model uzantısı .joblib olmalı.")

    path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model": model,
        "model_name": model_name,
        "features": FEATURES
    }

    joblib.dump(bundle, path, compress=3)

    size_mb = path.stat().st_size / (1024 * 1024)

    print("Model kaydedildi:", path.name)
    print("Dosya boyutu:", round(size_mb, 1), "MB")


# Kendi oluşturduğumuz güvenilir modeli tekrar yüklüyoruz.
def load_model(path=MODEL_PATH):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            "Model bulunamadı. Önce python -m src.train çalıştırın."
        )

    return joblib.load(path)


_cached_bundle = None


# Her tahminde modeli yeniden yüklememek için bellekte tutuyoruz.
def _get_bundle():
    global _cached_bundle

    if _cached_bundle is None:
        _cached_bundle = load_model()

    return _cached_bundle


# Gelen kaydın özelliklerini kontrol ediyoruz.
def validate_record(record):
    if not isinstance(record, dict):
        raise ValueError("Kayıt sözlük olmalı.")

    missing = []

    for feature in FEATURES:
        if feature not in record:
            missing.append(feature)

    if missing:
        raise ValueError(f"Eksik özellikler: {missing}")

    clean = {}

    for feature in FEATURES:
        value = record[feature]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{feature} sayısal olmalı.")

        if not math.isfinite(value):
            raise ValueError(f"{feature} geçerli bir sayı değil.")

        if value < 0:
            raise ValueError(f"{feature} negatif olamaz.")

        if feature == "sttl" and value > 255:
            raise ValueError("STTL değeri 255'ten büyük olamaz.")

        clean[feature] = float(value)

    return clean


# Tek bir ağ bağlantısı için tahmin yapıyoruz.
def predict_ml(record):
    clean = validate_record(record)

    bundle = _get_bundle()

    model = bundle["model"]

    row = pd.DataFrame(
        [clean],
        columns=bundle["features"]
    )

    probabilities = model.predict_proba(row)

    attack_index = list(model.classes_).index(1)
    attack_probability = float(probabilities[0][attack_index])

    # Tekil ve toplu tahminlerde aynı karar yöntemini kullanıyoruz.
    decision = LABEL_NAMES[int(model.predict(row)[0])]

    return decision, round(attack_probability, 4)