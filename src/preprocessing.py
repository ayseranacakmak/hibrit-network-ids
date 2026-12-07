"""Veri on isleme (preprocessing) - Hatice.

Secilen feature'lari ML modellerinin kullanabilecegi ortak formata getirir.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import FEATURES, LEAKAGE_COLUMNS

# Simdilik kategorik feature yok (6 feature'in hepsi sayisal).
# Yedek plan: modeller zayif kalirsa buraya ["proto"] eklenir
# (o zaman config.py'deki FEATURES listesine de "proto" eklenmeli).
CATEGORICAL_FEATURES = []
NUMERIC_FEATURES = [f for f in FEATURES if f not in CATEGORICAL_FEATURES]


def check_no_leakage(feature_list):
    """Ozellik listesinde label / attack_cat / id varsa hata firlatir."""
    bad = [col for col in feature_list if col in LEAKAGE_COLUMNS]
    if bad:
        raise ValueError(f"Veri sizintisi! Bu sutunlar ozellik olamaz: {bad}")


def build_preprocessor(scale=True,
                       numeric_features=NUMERIC_FEATURES,
                       categorical_features=CATEGORICAL_FEATURES):
    """Sayisal ve kategorik sutunlar icin donusum adimlarini kurar.

    scale=True  -> StandardScaler uygulanir (Logistic Regression icin)
    scale=False -> olcekleme yok (Decision Tree / Random Forest icin)
    """
    check_no_leakage(list(numeric_features) + list(categorical_features))

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    transformers = [("num", Pipeline(numeric_steps), list(numeric_features))]

    if categorical_features:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("cat", categorical_pipeline, list(categorical_features)))

    # remainder="drop": listede olmayan her sutun (label, attack_cat, id ...) atilir
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pipeline(model, scale=True):
    """On isleme + modeli tek bir nesnede birlestirir; fit sadece train'e yapilir."""
    return Pipeline([
        ("preprocessor", build_preprocessor(scale=scale)),
        ("model", model),
    ])
    