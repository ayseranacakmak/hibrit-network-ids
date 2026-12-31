from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import FEATURES, LEAKAGE_COLUMNS


# CyberGuard Hafta 4: ColumnTransformer ve Pipeline örneği temel alındı.
# Final projesinde seçtiğimiz 6 özellik sayısal.
NUMERIC_FEATURES = FEATURES.copy()
CATEGORICAL_FEATURES = []


# Özellik listesini kontrol ediyoruz.
def check_no_leakage(feature_list):
    bad = []

    for feature in feature_list:
        if feature in LEAKAGE_COLUMNS:
            bad.append(feature)

    if bad:
        raise ValueError(f"Bu sütunlar modele verilemez: {bad}")

    # Aynı özellik birden fazla kez kullanılmasın.
    if len(feature_list) != len(set(feature_list)):
        raise ValueError("Tekrarlanan özellik var.")


def build_preprocessor(scale=True,
                       numeric_features=NUMERIC_FEATURES,
                       categorical_features=CATEGORICAL_FEATURES):

    numeric_features = list(numeric_features)
    categorical_features = list(categorical_features)

    check_no_leakage(numeric_features + categorical_features)

    if not numeric_features and not categorical_features:
        raise ValueError("En az bir özellik gerekli.")

    # Eksik değerleri medyan ile dolduruyoruz.
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    # Logistic Regression için ölçeklendirme yapıyoruz.
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)

    transformers = [
        ("num", numeric_pipeline, list(numeric_features))
    ]

    # İleride kategorik özellik eklersek bu bölüm kullanılacak.
    if categorical_features:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append(
            ("cat", categorical_pipeline, list(categorical_features))
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


# Ön işleme ile modeli birleştiriyoruz.
def build_pipeline(model, scale=True):
    preprocessor = build_preprocessor(scale=scale)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline