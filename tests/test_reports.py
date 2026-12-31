"""Veri analizi ve raporlama testleri"""

from io import BytesIO

import pandas as pd
import pytest

from src.reports import (
    validate_report_data,
    load_uploaded_csv,
    filter_traffic,
    dashboard_metrics,
    protocol_attack_summary,
    attack_category_summary,
    build_analysis_summary,
    dataframe_to_csv_bytes
)


# Testlerde kullanmak için dört örnek kayıt oluşturuyoruz.
@pytest.fixture
def example_data():

    return pd.DataFrame({
        "label": [0, 1, 1, 0],

        "attack_cat": [
            "Normal", "DoS", "Generic", "Normal"
        ],

        "proto": [
            "tcp", "tcp", "udp", "udp"
        ],

        "service": [
            "http", "http", "dns", "dns"
        ]
    })


# Test 1: Protokol bazlı saldırı oranı
def test_protocol_summary(example_data):

    table = protocol_attack_summary(example_data)

    # TCP ve UDP kayıtlarının yarısı saldırıdır.
    assert list(table["saldiri_orani"]) == [50.0, 50.0]


# Test 2: Filtreye uygun kayıt bulunamaması
def test_empty_filter(example_data):

    filtered = filter_traffic(
        example_data,
        proto="icmp"
    )

    assert filtered.empty

    summary = dashboard_metrics(filtered)

    assert summary["Toplam kayıt"] == 0

    assert summary["Saldırı oranı (%)"] == 0


# Test 3: Saldırı kategorilerinin yüzdelik dağılımı
def test_category_denominator(example_data):

    table = attack_category_summary(example_data)

    assert table["kayit_sayisi"].sum() == 2

    assert table["oran_yuzde"].sum() == 100


# Test 4: Gerekli sütunların kontrolü
def test_missing_label(example_data):

    data = example_data.drop(columns="label")

    with pytest.raises(ValueError):

        validate_report_data(data)


# Test 5: Yüklenen CSV'de geçersiz etiket kontrolü
def test_invalid_uploaded_label(example_data):

    data = example_data.copy()

    # Bilerek geçersiz bir sınıf etiketi veriyoruz.
    data.loc[0, "label"] = 3

    uploaded = BytesIO(
        data.to_csv(index=False).encode()
    )

    uploaded.name = "bad.csv"

    uploaded.size = len(uploaded.getvalue())

    with pytest.raises(ValueError):

        load_uploaded_csv(uploaded)


# Test 6: CSV raporunun oluşturulması
def test_csv_download(example_data):

    table = build_analysis_summary(
        example_data,
        "egitim.csv"
    )

    assert "rapor_tarihi" in table.columns

    assert "veri_seti" in table.columns

    # Excel'de formül olarak yorumlanabilecek bir örnek.
    example = pd.DataFrame({
        "metin": ["=1+1"]
    })

    data = dataframe_to_csv_bytes(example)

    # Türkçe karakterlerin doğru gösterilmesi için UTF-8 BOM.
    assert data.startswith(b"\xef\xbb\xbf")

    # Metnin Excel tarafından formül olarak çalıştırılmasını önlüyoruz.
    assert "'=1+1" in data.decode("utf-8-sig")