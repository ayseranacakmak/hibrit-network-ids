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


# Grafik dosyasını ekranda gösteriyorum.
def show_graph(name):

    path = GRAPH_DIR / f"{name}.png"

    if path.exists():
        st.image(str(path))
    else:
        st.warning(f"Grafik bulunamadı: {name}")


# CSV dosyasını tablo olarak gösteriyorum.
def show_table(name):

    path = GRAPH_DIR / f"{name}.csv"

    if path.exists():
        df = pd.read_csv(path)
        st.dataframe(df)
    else:
        st.warning(f"Tablo bulunamadı: {name}")


# Sol taraftaki menü
page = st.sidebar.radio(
    "Menü",
    [
        "Saldırı Tespiti",
        "Veri Seti",
        "Model Karşılaştırması",
        "Model Deneyleri",
        "Kural ve Hibrit Sistem",
        "XAI ve Hata Analizi",
        "Tüm Grafikler ve Tablolar"
    ]
)


# 1. SALDIRI TESPITI
if page == "Saldırı Tespiti":

    st.header("Ağ Bağlantısı Analizi")

    st.write("Ağ bağlantısına ait altı özelliği giriniz.")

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

            st.error(
                "API'ye bağlanılamadı veya istek başarısız oldu. "
                "API terminalini kontrol ediniz."
            )


# 2. VERI SETI
elif page == "Veri Seti":

    st.header("UNSW-NB15 Veri Seti")

    st.write(
        "Veri seti normal ağ bağlantıları ve saldırı "
        "kayıtlarından oluşmaktadır."
    )

    st.subheader("Veri Dağılımı")

    show_table("veri_seti_dagilimi")
    show_graph("veri_seti_dagilim_grafigi")
    show_graph("veri_seti_oranlari")

    st.subheader("Kullanılan Özellikler")

    features = pd.DataFrame({
        "Özellik": [
            "dur", "sbytes", "dbytes",
            "spkts", "dpkts", "sttl"
        ],
        "Açıklama": [
            "Bağlantı süresi",
            "Kaynak tarafından gönderilen bayt",
            "Hedef tarafından gönderilen bayt",
            "Kaynak paket sayısı",
            "Hedef paket sayısı",
            "Kaynak TTL değeri"
        ]
    })

    st.dataframe(features)

    st.subheader("Eksik Değer Kontrolü")

    show_table("eksik_deger_tablosu")

    st.subheader("Normal ve Saldırı Kayıtlarının Medyanları")

    show_table("feature_medyanlari")

    st.subheader("Veri Ön İşleme")

    st.write("- Veri sızıntısı kontrolü")
    st.write("- SimpleImputer ile eksik değer yönetimi")
    st.write("- Logistic Regression için StandardScaler")
    st.write("- ColumnTransformer ve Pipeline kullanımı")


# 3. MODEL KARSILASTIRMASI
elif page == "Model Karşılaştırması":

    st.header("Model Performansları")

    st.write("Kullanılan ML algoritmaları:")

    st.write("- Logistic Regression")
    st.write("- Decision Tree")
    st.write("- Random Forest")

    section = st.radio(
        "Veri kümesi",
        ["Validation", "Test"]
    )

    prefix = section.lower()

    st.subheader(f"{section} Sonuçları")

    show_table(f"{prefix}_metrikleri")

    show_graph(f"{prefix}_performans_karsilastirma")

    metric = st.selectbox(
        "İncelenecek performans metriği",
        ["accuracy", "precision", "recall", "f1", "fpr"]
    )

    show_graph(f"{prefix}_{metric}")

    st.subheader("Yanlış Alarm ve Kaçırılan Saldırılar")

    show_graph(f"{prefix}_fp_fn")

    st.subheader("Confusion Matrix")

    matrices = sorted(
        GRAPH_DIR.glob(f"{prefix}_cm_*.png")
    )

    if matrices:

        names = [path.name for path in matrices]

        selected = st.selectbox(
            "Confusion Matrix seçiniz",
            names
        )

        st.image(str(GRAPH_DIR / selected))

    st.subheader("Validation ve Test F1 Karşılaştırması")

    show_graph("validation_test_f1")

    st.write(
        "Random Forest, validation kümesinde en yüksek "
        "F1 skorunu elde ettiği için seçilmiştir."
    )


# 4. MODEL DENEYLERI
elif page == "Model Deneyleri":

    st.header("Model Deneyleri")

    st.subheader("Overfitting Kontrolü")

    st.write(
        "Eğitim ve validation F1 değerleri karşılaştırılarak "
        "modelin eğitim verisini ezberleme durumu incelenmiştir."
    )

    st.latex(r"Fark = F1_{train} - F1_{validation}")

    show_table("overfitting_tablosu")

    show_graph("overfitting_karsilastirma")

    show_graph("overfitting_farki")

    st.subheader("Decision Tree Derinlik Deneyi")

    st.write(
        "Karar ağacı sekiz farklı maksimum derinlik "
        "değeriyle eğitilmiştir."
    )

    show_table("derinlik_deneyi_tablosu")

    show_graph("derinlik_deneyi")

    show_graph("derinlik_farki")

    st.subheader("Random Forest Feature Importance")

    show_table("feature_importance_tablosu")

    show_graph("feature_importance")


# 5. KURAL VE HIBRIT SISTEM
elif page == "Kural ve Hibrit Sistem":

    st.header("Kural Tabanlı Sistem")

    st.subheader("R1 Kuralı")

    st.code(
        "dbytes == 0 and sttl in (254, 62)",
        language="python"
    )

    st.write(
        "Hedef tarafından cevap dönmemesi ve kaynak TTL "
        "değerinin belirlenen değerlerden biri olması "
        "durumunda bağlantı ATTACK olarak işaretlenir."
    )

    st.subheader("Denenen R2 Kuralı")

    st.code(
        "dur < 0.01 and spkts <= 2 and dbytes == 0",
        language="python"
    )

    show_table("kural_deneyi_metrikleri")

    show_graph("kural_deneyi_performans_karsilastirma")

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

    st.write(
        "Kural tabanlı sistem veya ML saldırı kararı "
        "verirse sonuç ATTACK olur."
    )

    st.latex(r"Hybrid_{OR} = Kural \lor ML")

    st.subheader("Hybrid AND")

    st.write(
        "Her iki sistem de saldırı kararı verirse "
        "sonuç ATTACK olur."
    )

    st.latex(r"Hybrid_{AND} = Kural \land ML")

    st.subheader("Hibrit Karar Tablosu")

    show_table("hibrit_mantik_tablosu")

    st.subheader("Validation Karşılaştırması")

    show_table("hibrit_validation_metrikleri")

    show_graph("hibrit_validation_performans_karsilastirma")

    show_graph("hibrit_validation_recall")

    show_graph("hibrit_validation_fpr")

    st.write(
        "OR yöntemi saldırı kaçırma sayısını azaltmayı, "
        "AND yöntemi ise yanlış alarmları azaltmayı amaçlar."
    )

    st.info(
        "Projemizin canlı saldırı tespit sisteminde "
        "OR mantığı kullanılmaktadır."
    )


# 6. XAI VE HATA ANALIZI
elif page == "XAI ve Hata Analizi":

    st.header("Açıklanabilir Yapay Zekâ")

    label = st.radio(
        "İncelenecek kayıt",
        ["NORMAL", "ATTACK"]
    )

    st.subheader("Decision Tree Karar Yolu")

    show_table(f"karar_yolu_{label}")

    st.subheader("Logistic Regression Özellik Katkıları")

    show_table(f"logistic_katki_{label}")

    show_graph(f"logistic_katki_grafigi_{label}")

    st.subheader("False Positive ve False Negative")

    st.write("FP: Normal bağlantının saldırı olarak tahmin edilmesi.")
    st.write("FN: Saldırının normal olarak tahmin edilmesi.")

    show_table("fp_fn_ornekleri")

    show_graph("test_fp_fn")

    st.header("Performans Metriklerinin Hesaplanması")

    st.latex(r"Accuracy = \frac{TP+TN}{TP+TN+FP+FN}")

    st.latex(r"Precision = \frac{TP}{TP+FP}")

    st.latex(r"Recall = \frac{TP}{TP+FN}")

    st.latex(
        r"F1 = 2 \times "
        r"\frac{Precision \times Recall}{Precision+Recall}"
    )

    st.latex(r"FPR = \frac{FP}{FP+TN}")

    st.subheader("Gerçek Test Verileriyle Hesaplama")

    show_table("metrik_formulleri")


# 7. TUM GRAFIKLER VE TABLOLAR
elif page == "Tüm Grafikler ve Tablolar":

    st.header("Proje Çıktıları")

    graphs = sorted(GRAPH_DIR.glob("*.png"))
    tables = sorted(GRAPH_DIR.glob("*.csv"))

    st.write("PNG dosya sayısı:", len(graphs))
    st.write("CSV dosya sayısı:", len(tables))

    file_type = st.radio(
        "Dosya türü",
        ["Grafikler", "Tablolar"]
    )

    if file_type == "Grafikler":

        if graphs:

            names = [path.name for path in graphs]

            selected = st.selectbox("Grafik seçiniz", names)

            st.image(str(GRAPH_DIR / selected))

        else:
            st.warning("Grafik bulunamadı.")

    else:

        if tables:

            names = [path.name for path in tables]

            selected = st.selectbox("Tablo seçiniz", names)

            df = pd.read_csv(GRAPH_DIR / selected)

            st.dataframe(df)

        else:
            st.warning("Tablo bulunamadı.")