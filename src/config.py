#kulanilacak ortak ayarlarimiz
from pathlib import Path

#proje klasoru, src nin bir ust klasoru
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"

# sectigimiz featurlar
FEATURES = ["dur", "sbytes", "dbytes", "spkts", "dpkts", "sttl"]

# feature olarak kulanmayacaklarımız
TARGET = "label"
LEAKAGE_COLUMNS = ["id", "attack_cat", "label"]

# Validation ayarları 
VALIDATION_SIZE = 0.2
RANDOM_STATE = 42

# Etiket isimleri 
NORMAL = "NORMAL"
ATTACK = "ATTACK"