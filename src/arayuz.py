import json
import requests
import streamlit as st
import pandas as pd
from pathlib import Path

from src.config import TRAIN_FILE
from src.data_loader import load_csv

from src.reports import (
    validate_report_data,
    load_uploaded_csv,
    filter_traffic,
    dashboard_metrics,
    protocol_attack_summary,
    attack_category_summary,
    build_analysis_summary,
    with_metadata,
    dataframe_to_csv_bytes
)


API_URL = "http://127.0.0.1:8000"

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
GRAPH_DIR = OUTPUT_DIR / "visualizations"


st.set_page_config(
    page_title="Hibrit Network IDS",
    layout="wide"
)

st.title("Hibrit Network IDS")

st.write(
    "Kural tabanlı ve makine öğrenmesi tabanlı saldırı tespit sistemi"
)

st.caption(
    "Sistem kayıtlar üzerinde analiz yapmaktadır. "
    "Canlı ağ trafiğini izlememektedir."
)


# Grafikleri gösterme
def show_graph(name):

    path = GRAPH_DIR / f"{name}.png"

    if path.exists():
        st.image(str(path))
    else:
        st.warning("Grafik bulunamadı.")


# CSV tablolarını gösterme
def show_table(name):

    path = GRAPH_DIR / f"{name}.csv"

    if path.exists():
        df = pd.read_csv(path)
        st.dataframe(df)
    else:
        st.warning("Tablo bulunamadı.")


# Veri setini her işlemde yeniden okumamak için
@st.cache_data
def get_training_data(file_modified):

    df = load_csv(TRAIN_FILE)

    return validate_report_data(df)


# Raporları CSV olarak indirme
def show_download(table, filename, dataset_name):

    report = with_metadata(table, dataset_name)

    st.download_button(
        "CSV indir",
        dataframe_to_csv_bytes(report),
        file_name=filename,
        mime="text/csv",
        key=filename
    )


# Veri analizi ve raporlama
def show_data_reports():

    st.subheader("Veri Analizi ve Raporlama")

    uploaded = st.file_uploader(
        "İsteğe bağlı etiketli CSV dosyası yükleyiniz",
        type=["csv"]
    )

    st.caption(
        "Yüklenen CSV yalnızca raporlama amacıyla kullanılır. "
        "Model yeniden eğitilmez."
    )

    try:

        if uploaded is None:
            data = get_training_data(
                TRAIN_FILE.stat().st_mtime_ns
            )

            source = TRAIN_FILE.name

        else:
            data = load_uploaded_csv(uploaded)
            source = uploaded.name

    except (OSError, ValueError) as error:

        st.warning(f"Veri okunamadı: {error}")
        return

    st.write("Veri kaynağı:", source)

    # Protokol ve servis seçenekleri
    protocol_options = (
        [None] +
        sorted(data["proto"].dropna().astype(str).unique())
    )

    service_options = (
        [None] +
        sorted(data["service"].dropna().astype(str).unique())
    )

    col1, col2 = st.columns(2)

    proto = col1.selectbox(
        "Protokol",
        protocol_options,
        format_func=lambda v: "Tümü" if v is None else v
    )

    service = col2.selectbox(
        "Servis",
        service_options,
        format_func=lambda v: "Tümü" if v is None else v
    )

    # Seçilen değerlere göre filtreleme
    filtered = filter_traffic(
        data,
        proto=proto,
        service=service
    )

    if filtered.empty:

        st.info("Seçilen filtrelere uygun kayıt yok.")
        return

    summary = dashboard_metrics(filtered)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Toplam kayıt",
        summary["Toplam kayıt"]
    )

    col2.metric(
        "Normal kayıt",
        summary["Normal kayıt"]
    )

    col3.metric(
        "Saldırı kaydı",
        summary["Saldırı kaydı"]
    )

    col4.metric(
        "Saldırı oranı",
        f"%{summary['Saldırı oranı (%)']:.2f}"
    )

    st.write("Eksik hücre sayısı:", summary["Eksik hücre"])

    # Genel analiz raporu
    report = build_analysis_summary(filtered, source)

    report["proto_filtresi"] = proto or "Tümü"
    report["service_filtresi"] = service or "Tümü"

    st.download_button(
        "Analiz özetini indir",
        dataframe_to_csv_bytes(report),
        file_name="analiz_ozeti.csv",
        mime="text/csv"
    )

    analysis = st.radio(
        "Analiz türü",
        [
            "Protokol dağılımı",
            "Saldırı kategorileri"
        ]
    )

    if analysis == "Protokol dağılımı":

        table = protocol_attack_summary(filtered)

        file_name = "protokol_raporu.csv"

        st.caption(
            "Saldırı oranı her protokolün kendi "
            "toplam kayıt sayısına göre hesaplanır."
        )

    else:

        table = attack_category_summary(filtered)

        file_name = "saldiri_kategorileri.csv"

        st.caption(
            "Kategori oranı toplam saldırı "
            "kayıtlarına göre hesaplanır."
        )

    st.dataframe(table.head(10))

    st.caption(
        "Tabloda ilk 10 sonuç gösterilmektedir. "
        "CSV dosyasında tüm sonuçlar bulunmaktadır."
    )

    table["proto_filtresi"] = proto or "Tümü"
    table["service_filtresi"] = service or "Tümü"

    show_download(table, file_name, source)


# Sol menü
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


# 1. SALDIRI TESPİTİ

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

            st.write(
                "Kural kararı:",
                sonuc["rule_prediction"]
            )

            st.write(
                "ML kararı:",
                sonuc["ml_prediction"]
            )

            olasilik = sonuc["ml_probability"] * 100

            st.write(
                f"ML saldırı olasılığı: %{olasilik:.2f}"
            )

            st.write(
                "Kararın nedeni:",
                sonuc["reason"]
            )

        except requests.exceptions.RequestException:

            st.error("API bağlantısını kontrol ediniz.")


# 2. VERİ SETİ VE ÖN İŞLEME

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
    st.write("- Tekrarlanan özellik kontrolü")
    st.write("- SimpleImputer ile eksik değer yönetimi")
    st.write("- Logistic Regression için StandardScaler")
    st.write("- ColumnTransformer ve Pipeline")

    with st.expander("Eksik değer ve medyan tabloları"):

        show_table("eksik_deger_tablosu")
        show_table("feature_medyanlari")

    with st.expander("Etkileşimli veri analizi ve CSV raporları"):

        show_data_reports()


# 3. MODEL PERFORMANSLARI

elif page == "Model Performansları":

    st.header("Model Karşılaştırması")

    section = st.radio(
        "Veri kümesi",
        ["Validation", "Test"]
    )

    prefix = section.lower()

    show_table(f"{prefix}_metrikleri")

    show_graph(f"{prefix}_performans_karsilastirma")

    metrics_file = GRAPH_DIR / f"{prefix}_metrikleri.csv"

    if metrics_file.exists():

        if section == "Validation":
            source = "Eğitim CSV / validation"
        else:
            source = "UNSW_NB15_testing-set.csv"

        show_download(
            pd.read_csv(metrics_file),
            f"{prefix}_performans.csv",
            source
        )

    # Sınıf bazlı performans değerlendirmesi
    if section == "Test":

        with st.expander("Sınıf bazında performans raporu"):

            try:

                with open(
                    OUTPUT_DIR / "metrics.json",
                    encoding="utf-8"
                ) as file:

                    metrics = json.load(file)

                reports = metrics.get(
                    "classification_reports", {}
                )

                if not reports:

                    st.info(
                        "Önce final değerlendirmeyi çalıştırınız."
                    )

                else:

                    name = st.selectbox(
                        "Rapor modeli",
                        list(reports)
                    )

                    report = pd.DataFrame(
                        reports[name]
                    ).T

                    report = report.loc[
                        [
                            "NORMAL",
                            "ATTACK",
                            "macro avg",
                            "weighted avg"
                        ]
                    ]

                    report = report.rename_axis(
                        "Sınıf"
                    ).reset_index()

                    st.dataframe(report.round(4))

                    show_download(
                        report.round(4),
                        "sinif_performansi.csv",
                        f"UNSW_NB15_testing-set.csv / {name}"
                    )

            except (OSError, ValueError, KeyError) as error:

                st.warning(f"Rapor okunamadı: {error}")

    # Confusion matrix grafikleri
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


# 4. MODEL DENEYLERİ VE XAI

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

        st.latex(
            r"Fark=F1_{train}-F1_{validation}"
        )

        show_table("overfitting_tablosu")

        show_graph("overfitting_karsilastirma")

    elif experiment == "Maksimum Derinlik":

        st.write(
            "Decision Tree sekiz farklı derinlik ayarıyla "
            "eğitilmiştir."
        )

        show_graph("derinlik_deneyi")

        with st.expander("Derinlik deneyi sonuçları"):

            show_table("derinlik_deneyi_tablosu")

    elif experiment == "Feature Importance":

        st.write(
            "Random Forest özellik önem değerleri."
        )

        show_graph("feature_importance")

        with st.expander("Özellik önem tablosu"):

            show_table("feature_importance_tablosu")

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


# 5. KURAL VE HİBRİT SİSTEM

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

    st.info(
        "Tekil kayıt tahmininde OR mantığı kullanılmaktadır."
    )