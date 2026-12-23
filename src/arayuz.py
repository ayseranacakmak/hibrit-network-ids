# basit arayuz: degerleri girip API'ye soruyoruz
import requests
import streamlit as st
import pandas as pd
st.title("Hibrit Network IDS")

# saldiri ornegi varsayilan olarak geliyor
dur = st.number_input("dur", min_value=0.0, value=0.00001, format="%.5f")
sbytes = st.number_input("sbytes", min_value=0, value=200)
dbytes = st.number_input("dbytes", min_value=0, value=0)
spkts = st.number_input("spkts", min_value=0, value=2)
dpkts = st.number_input("dpkts", min_value=0, value=0)
sttl = st.number_input("sttl", min_value=0, max_value=255, value=254)

if st.button("Analiz et"):
    baglanti = {"dur": dur, "sbytes": sbytes, "dbytes": dbytes,
                "spkts": spkts, "dpkts": dpkts, "sttl": sttl}
    try:
        cevap = requests.post("http://127.0.0.1:8000/api/predict", json=baglanti)
        sonuc = cevap.json()
        if sonuc["hybrid_decision"] == "ATTACK":
            st.error("Sonuc: ATTACK")
        else:
            st.success("Sonuc: NORMAL")
        st.write("Kural:", sonuc["rule_prediction"], "| ML:", sonuc["ml_prediction"])
        st.write("Neden:", sonuc["reason"])
    except requests.exceptions.ConnectionError:
        st.error("API calismiyor, once uvicorn'u baslat")

st.header("Model sonuclari (test seti)")
if st.button("Sonuclari getir"):
    cevap = requests.get("http://127.0.0.1:8000/api/model-stats")
    stats = cevap.json()
    st.write("Secilen model:", stats["best_model"])
    tablo = pd.DataFrame(stats["test_metrics"]).T
    st.dataframe(tablo[["accuracy", "precision", "recall", "f1", "fpr"]])