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
        "Decision Tree": build_pipeline(
            DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE), scale=False),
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