# kural, hibrit ve API testleri (Rana)
from fastapi.testclient import TestClient
from src.api import app
from src.config import ATTACK, NORMAL
from src.hybrid import combine_and, combine_or, predict_hybrid
from src.rules import predict_rule

client = TestClient(app)

# ornek kayitlar (EDA'daki saldiri ve normal medyanlarina benziyor)
SALDIRI = {"dur": 0.00001, "sbytes": 200, "dbytes": 0, "spkts": 2, "dpkts": 0, "sttl": 254}
NORMAL_KAYIT = {"dur": 0.04, "sbytes": 1470, "dbytes": 1112, "spkts": 12, "dpkts": 10, "sttl": 31}


# Test 1: R1 tetiklenince ATTACK ve R1 sebebi donmeli
def test_r1_tetiklenir():
    karar, sebep = predict_rule(SALDIRI)
    assert karar == ATTACK
    assert sebep.startswith("R1")


# Test 2: normal kayit kurala takilmamali
def test_normal_kayit_kurala_takilmaz():
    karar, _ = predict_rule(NORMAL_KAYIT)
    assert karar == NORMAL


# Test 3: OR'da biri saldiri derse saldiri, AND'de ikisi de demeli
def test_or_ve_and():
    kural = [1, 0, 1, 0]
    ml = [1, 1, 0, 0]
    assert list(combine_or(kural, ml)) == [1, 1, 1, 0]
    assert list(combine_and(kural, ml)) == [1, 0, 0, 0]


# Test 4: kural normal dese bile ML saldiri derse hibrit ATTACK demeli
def test_hibrit_sadece_ml_saldiri():
    sonuc = predict_hybrid(NORMAL_KAYIT, ATTACK, 0.9)
    assert sonuc["hybrid_decision"] == ATTACK
    assert "ML" in sonuc["reason"]


# Test 5: gecersiz deger gelince API 422 donmeli
def test_api_gecersiz_deger():
    yanlis = SALDIRI.copy()
    yanlis["sttl"] = 999
    cevap = client.post("/api/predict", json=yanlis)
    assert cevap.status_code == 422


# Test 6: eksik alan gelince API 422 donmeli
def test_api_eksik_alan():
    eksik = {"dur": 0.1, "sbytes": 100}
    cevap = client.post("/api/predict", json=eksik)
    assert cevap.status_code == 422


# Test 7: gecerli istekte 200 ve hibrit karar donmeli
def test_api_tahmin():
    cevap = client.post("/api/predict", json=SALDIRI)
    assert cevap.status_code == 200
    assert cevap.json()["hybrid_decision"] == ATTACK