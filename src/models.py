"""ML modelleri - Hatice."""
import math

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import FEATURES, OUTPUT_DIR, RANDOM_STATE
from src.evaluation import LABEL_NAMES, compute_metrics
from src.preprocessing import build_pipeline

# ML tarafinin kaydedecegi dosyalar
MODEL_PATH = OUTPUT_DIR / "best_model.joblib"
ALL_MODELS_PATH = OUTPUT_DIR / "all_models.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
VALIDATION_RESULTS_PATH = OUTPUT_DIR / "validation_results.json"


def get_models():
    """3 modeli, on islemeleriyle birlikte Pipeline olarak dondurur."""
    return {
        "Logistic Regression": build_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), scale=True),
        # max_depth=15: validation deneyine gore secildi (val F1 0.9577, fark 0.0037)
        "Decision Tree": build_pipeline(
            DecisionTreeClassifier(max_depth=15, random_state=RANDOM_STATE), scale=False),
        "Random Forest": build_pipeline(
            RandomForestClassifier(n_estimators=100, max_depth=15,
                                   random_state=RANDOM_STATE, n_jobs=-1), scale=False),
    }


def train_models(X_train, y_train):
    """Her modeli SADECE train verisiyle egitir."""
    trained = {}
    for name, pipeline in get_models().items():
        print(f"Egitiliyor: {name} ...")
        pipeline.fit(X_train[FEATURES], y_train)
        trained[name] = pipeline
    return trained


def evaluate_on(models, X, y):
    """Her model icin verilen kume (orn. validation) uzerinde metrikleri hesaplar."""
    return {name: compute_metrics(y, m.predict(X[FEATURES])) for name, m in models.items()}


def select_best_model(validation_results):
    """En iyi modeli VALIDATION sonuclarina gore secer (test'e bakmadan!).

    Ana olcut F1; esitlikte recall'u yuksek olan, o da esitse FPR'si dusuk olan.
    """
    return max(validation_results,
               key=lambda name: (validation_results[name]["f1"],
                                 validation_results[name]["recall"],
                                 -validation_results[name]["fpr"]))


def save_model(model, model_name, path=MODEL_PATH):
    """Modeli (on isleme dahil) sikistirarak kaydeder; boyutu ekrana yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "model_name": model_name, "features": FEATURES},
                path, compress=3)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Model kaydedildi: {path.name} ({size_mb:.1f} MB)")


def load_model(path=MODEL_PATH):
    """Kaydedilmis modeli yukler. Sadece KENDI urettigimiz dosyalari yukle!"""
    if not path.exists():
        raise FileNotFoundError("Model dosyasi bulunamadi. Once 'python -m src.train' calistirin.")
    return joblib.load(path)


_cached_bundle = None  # model her istekte yeniden yuklenmesin diye hafizada tutulur


def _get_bundle():
    global _cached_bundle
    if _cached_bundle is None:
        _cached_bundle = load_model()
    return _cached_bundle


def validate_record(record):
    """Gelen kaydin 6 ozelligi de icerdigini ve gecerli sayi oldugunu kontrol eder."""
    if not isinstance(record, dict):
        raise ValueError("Kayit bir sozluk (dict) olmali.")
    missing = [f for f in FEATURES if f not in record]
    if missing:
        raise ValueError(f"Eksik ozellik(ler): {missing}")
    clean = {}
    for f in FEATURES:
        value = record[f]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"'{f}' sayi olmali, gelen deger: {value!r}")
        if not math.isfinite(value):
            raise ValueError(f"'{f}' gecerli bir sayi degil: {value}")
        if value < 0:
            raise ValueError(f"'{f}' negatif olamaz: {value}")
        clean[f] = float(value)
    return clean


def predict_ml(record):
    """Tek bir ag trafigi kaydi icin ML tahmini.

    Girdi : {"dur": 0.12, "sbytes": 258, "dbytes": 172, "spkts": 6, "dpkts": 4, "sttl": 31}
    Cikti : ("ATTACK", 0.87) -> (karar, ATTACK olasiligi 0-1 arasi)
    """
    clean = validate_record(record)
    bundle = _get_bundle()
    row = pd.DataFrame([clean], columns=bundle["features"])
    attack_probability = float(bundle["model"].predict_proba(row)[0][1])  # [P(NORMAL), P(ATTACK)]
    decision = LABEL_NAMES[1] if attack_probability >= 0.5 else LABEL_NAMES[0]
    return decision, round(attack_probability, 4)