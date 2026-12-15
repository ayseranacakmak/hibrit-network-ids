# kural tabanli tespitimiz
from src.config import NORMAL, ATTACK
from src.data_loader import get_train_val_test
from src.evaluation import compute_metrics, print_comparison_table
# esikler (train EDA'sina bakarak sectik)
ATTACK_TTLS = (254, 62)



# karar, kural adi ve sebep dondurur
def explain_rule(record):
    # R1: cevap donmemis ve sttl saldirilarda gordugumuz degerlerden biri
    if record["dbytes"] == 0 and record["sttl"] in ATTACK_TTLS:
        return ATTACK, "R1", "cevap donmedi (dbytes=0) ve sttl 254 ya da 62"

    # R2 (dur<0.01, spkts<=2, dbytes=0) denendi; validation'da yanlis alarmi
    # neredeyse 2 katina cikardigi icin cikarildi
    return NORMAL, "-", "hicbir kural tetiklenmedi"

# odevdeki imza: (karar, sebep)
def predict_rule(record):
    karar, kural, sebep = explain_rule(record)
    return karar, f"{kural}: {sebep}"


# tablodaki her satir icin 0/1 tahmin
def predict_batch(X):
    tahminler = []
    for _, record in X.iterrows():
        karar, _, _ = explain_rule(record)
        if karar == ATTACK:
            tahminler.append(1)
        else:
            tahminler.append(0)
    return tahminler


if __name__ == "__main__":
    _, X_val, _, _, y_val, _ = get_train_val_test()
    rule_preds = predict_batch(X_val)

    # cikardigimiz R2'nin olcumu (rapor icin)
    r2 = ((X_val["dbytes"] == 0) & (X_val["spkts"] <= 2) & (X_val["dur"] < 0.01)).astype(int)

    sonuclar = {
        "Kural (R1)": compute_metrics(y_val, rule_preds),
        "Denenen R2": compute_metrics(y_val, r2),
    }
    print_comparison_table(sonuclar)