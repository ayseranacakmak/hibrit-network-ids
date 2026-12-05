
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    TRAIN_FILE, TEST_FILE, FEATURES, TARGET, VALIDATION_SIZE, RANDOM_STATE
)

#csv okuma, yoksa hata verir
def load_csv(path):
    
    if not path.exists():
        raise FileNotFoundError(
            f"Veri dosyasi bulunamadi: {path.name}. "
            "Dosyayi data/ klasorune koydugundan emin ol."
        )
    return pd.read_csv(path, encoding="utf-8")

#2csv birlikte oku
def load_train_test():
    train_df = load_csv(TRAIN_FILE)
    test_df = load_csv(TEST_FILE)
    return train_df, test_df

#feature ve cevabı ayırır
def split_features_target(df):
    
    X = df[FEATURES]
    y = df[TARGET]
    return X, y

#train in %20 sini böl, test setine dokunma 
def get_train_val_test():
    
    train_df, test_df = load_train_test()

    X_train_full, y_train_full = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train_full,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test