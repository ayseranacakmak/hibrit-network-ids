import requests
import streamlit as st
import pandas as pd
from pathlib import Path


API_URL = "http://127.0.0.1:8000"

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
GRAPH_DIR = OUTPUT_DIR / "visualizations"


st.set_page_config(
    page_title="Hibrit Network IDS",
    layout="wide"
)

st.title("Hibrit Network IDS")
st.write("Kural tabanlı ve makine öğrenmesi tabanlı saldırı tespit sistemi")


# Grafikleri göstermek için
def show_graph(name):
    path = GRAPH_DIR / f"{name}.png"

    if path.exists():
        st.image(str(path))
    else:
        st.warning("Grafik bulunamadı.")


# CSV tablolarını göstermek için
def show_table(name):
    path = GRAPH_DIR / f"{name}.csv"

    if path.exists():
        df = pd.read_csv(path)
        st.dataframe(df)
    else:
        st.warning("Tablo bulunamadı.")


# Menü
page = st.sidebar.radio(
    "Menü",
    [
        "Saldırı Tespiti",
        "Veri Seti ve Ön İşleme",
        "Model Performansları",
        "Model Deneyleri ve XAI",
        "Kural ve Hibrit Sistem"
    ]
)


# 1. Saldırı tespiti
if page == "Saldırı Tespiti":

    st.header("Ağ Bağlantısı Analizi")

    col1, col2 = st.columns(2)

    with col1:
        dur = st.number_input(
            "dur - Bağlantı süresi",
            min_value=0.0,
            value=0.00001,
            format="%.5f"
        )

        sbytes = st.number_input(
            "sbytes - Gönderilen bayt",
            min_value=0,
            value=200
        )

        dbytes = st.number_input(
            "dbytes - Alınan bayt",
            min_value=0,
            value=0
        )

    with col2:
        spkts = st.number_input(
            "spkts - Gönderilen paket",
            min_value=0,
            value=2
        )

        dpkts = st.number_input(
            "dpkts - Alınan paket",
            min_value=0,
            value=0
        )

        sttl = st.number_input(
            "sttl - Kaynak TTL",
            min_value=0,
            max_value=255,
            value=254
        )

    if st.button("Analiz et"):

        baglanti = {
            "dur": dur,
            "sbytes": sbytes,
            "dbytes": dbytes,
            "spkts": spkts,
            "dpkts": dpkts,
            "sttl": sttl
        }

        try:
            cevap = requests.post(
                API_URL + "/api/predict",
                json=baglanti,
                timeout=10
            )

            cevap.raise_for_status()
            sonuc = cevap.json()

            st.subheader("Tahmin Sonucu")

            if sonuc["hybrid_decision"] == "ATTACK":
                st.error("Hibrit karar: ATTACK")
            else:
                st.success("Hibrit karar: NORMAL")

            st.write("Kural kararı:", sonuc["rule_prediction"])
            st.write("ML kararı:", sonuc["ml_prediction"])

            olasilik = sonuc["ml_probability"] * 100

            st.write(f"ML saldırı olasılığı: %{olasilik:.2f}")
            st.write("Kararın nedeni:", sonuc["reason"])

        except requests.exceptions.RequestException:
            st.error("API bağlantısını kontrol ediniz.")


# 2. Veri seti ve ön işleme
elif page == "Veri Seti ve Ön İşleme":

    st.header("UNSW-NB15 Veri Seti")

    st.write("Toplam kayıt sayısı: 257.673")

    show_graph("veri_seti_dagilim_grafigi")

    st.subheader("Kullanılan Özellikler")

    features = pd.DataFrame({
        "Özellik": [
            "dur",
            "sbytes",
            "dbytes",
            "spkts",
            "dpkts",
            "sttl"
        ],
        "Açıklama": [
            "Bağlantı süresi",
            "Gönderilen bayt miktarı",
            "Alınan bayt miktarı",
            "Gönderilen paket sayısı",
            "Alınan paket sayısı",
            "Kaynak TTL değeri"
        ]
    })

    st.dataframe(features)

    st.subheader("Veri Ön İşleme")

    st.write("- Veri sızıntısı kontrolü")
    st.write("- SimpleImputer ile eksik değer yönetimi")
    st.write("- Logistic Regression için StandardScaler")
    st.write("- ColumnTransformer ve Pipeline")

    with st.expander("Eksik değer ve medyan tabloları"):
        show_table("eksik_deger_tablosu")
        show_table("feature_medyanlari")


# 3. Model performansları
elif page == "Model Performansları":

    st.header("Model Karşılaştırması")

    section = st.radio(
        "Veri kümesi",
        ["Validation", "Test"]
    )

    prefix = section.lower()

    show_table(f"{prefix}_metrikleri")

    show_graph(f"{prefix}_performans_karsilastirma")

    st.subheader("Confusion Matrix")

    matrices = sorted(
        GRAPH_DIR.glob(f"{prefix}_cm_*.png")
    )

    if matrices:

        names = [path.name for path in matrices]

        selected = st.selectbox(
            "Model seçiniz",
            names
        )

        st.image(str(GRAPH_DIR / selected))

    else:
        st.warning("Confusion Matrix bulunamadı.")

    st.write(
        "Random Forest, validation kümesinde en yüksek "
        "F1 skorunu elde ettiği için seçilmiştir."
    )

    with st.expander("Performans metriklerinin formülleri"):

        st.latex(r"Accuracy=\frac{TP+TN}{TP+TN+FP+FN}")

        st.latex(r"Precision=\frac{TP}{TP+FP}")

        st.latex(r"Recall=\frac{TP}{TP+FN}")

        st.latex(r"F1=\frac{2TP}{2TP+FP+FN}")

        st.latex(r"FPR=\frac{FP}{FP+TN}")

        show_table("metrik_formulleri")


# 4. Model deneyleri ve XAI
elif page == "Model Deneyleri ve XAI":

    st.header("Model Deneyleri")

    experiment = st.selectbox(
        "İncelenecek deney",
        [
            "Overfitting",
            "Maksimum Derinlik",
            "Feature Importance",
            "Karar Yolu ve Özellik Katkıları",
            "FP ve FN Analizi"
        ]
    )

    if experiment == "Overfitting":

        st.write(
            "Train ve validation F1 değerleri "
            "karşılaştırılmıştır."
        )

        st.latex(r"Fark=F1_{train}-F1_{validation}")

        show_table("overfitting_tablosu")

        show_graph("overfitting_karsilastirma")

    elif experiment == "Maksimum Derinlik":

        st.write(
            "Decision Tree sekiz farklı derinlikte "
            "eğitilmiştir."
        )

        show_graph("derinlik_deneyi")

        with st.expander("Derinlik deneyi sonuçları"):
            show_table("derinlik_deneyi_tablosu")

    elif experiment == "Feature Importance":

        st.write("Random Forest özellik önem değerleri.")

        show_graph("feature_importance")

    elif experiment == "Karar Yolu ve Özellik Katkıları":

        label = st.radio(
            "Kayıt türü",
            ["NORMAL", "ATTACK"]
        )

        st.subheader("Decision Tree Karar Yolu")

        show_table(f"karar_yolu_{label}")

        st.subheader("Logistic Regression Katkıları")

        show_graph(f"logistic_katki_grafigi_{label}")

    elif experiment == "FP ve FN Analizi":

        st.write("FP: Yanlış saldırı alarmı")
        st.write("FN: Kaçırılan saldırı")

        show_graph("test_fp_fn")

        with st.expander("Yanlış tahmin edilen kayıtlar"):
            show_table("fp_fn_ornekleri")


# 5. Kural ve hibrit sistem
elif page == "Kural ve Hibrit Sistem":

    st.header("Kural Tabanlı Sistem")

    st.subheader("R1 Kuralı")

    st.code(
        "dbytes == 0 and sttl in (254, 62)",
        language="python"
    )

    st.write(
        "Cevap dönmeyen ve kaynak TTL değeri "
        "254 veya 62 olan bağlantılar saldırı "
        "olarak değerlendirilir."
    )

    st.subheader("Denenen R2 Kuralı")

    st.code(
        "dur < 0.01 and spkts <= 2 and dbytes == 0",
        language="python"
    )

    show_table("kural_deneyi_metrikleri")

    st.write(
        "R1 daha yüksek F1 ve daha düşük FPR "
        "elde ettiği için kullanılmıştır."
    )

    st.header("Hibrit Sistemin Çalışma Mantığı")

    st.code(
        """
             Ağ bağlantısı
                   |
          -------------------
          |                 |
      Kural tabanlı     Random Forest
          |                 |
       Kural kararı      ML kararı
          |                 |
          -------------------
                   |
             Hibrit motor
                   |
            NORMAL / ATTACK
        """
    )

    st.subheader("Hybrid OR")

    st.latex(r"Hybrid_{OR}=Kural \lor ML")

    st.write(
        "Sistemlerden en az biri ATTACK derse "
        "hibrit sonuç ATTACK olur."
    )

    st.subheader("Hybrid AND")

    st.latex(r"Hybrid_{AND}=Kural \land ML")

    st.write(
        "Her iki sistem ATTACK derse "
        "hibrit sonuç ATTACK olur."
    )

    show_table("hibrit_mantik_tablosu")

    st.subheader("Hibrit Validation Sonuçları")

    show_table("hibrit_validation_metrikleri")

    st.write(
        "OR yöntemi daha fazla saldırı yakalarken "
        "AND yöntemi yanlış alarmları azaltır."
    )

    st.info("Canlı tahmin sistemimizde OR mantığı kullanılmaktadır.")