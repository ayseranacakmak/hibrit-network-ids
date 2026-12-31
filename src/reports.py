from datetime import datetime

import pandas as pd

from src.config import TARGET


# Raporlama için gerekli sütunlar
REQUIRED_COLUMNS = {
    "label",
    "attack_cat",
    "proto",
    "service"
}

MAX_CSV_SIZE = 50 * 1024 * 1024


# Veri setini kontrol ediyoruz.
def validate_report_data(df):

    if df.empty:
        raise ValueError("CSV dosyası boş.")

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            "Eksik sütunlar: " + ", ".join(sorted(missing))
        )

    labels = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(
            "label sütununda sadece 0 ve 1 olmalı."
        )

    result = df.copy()

    result[TARGET] = labels.astype(int)

    for column in ("proto", "service", "attack_cat"):
        result[column] = result[column].astype("string")

    return result


# Kullanıcının yüklediği CSV dosyasını okuyoruz.
def load_uploaded_csv(uploaded_file):

    if not uploaded_file.name.lower().endswith(".csv"):
        raise ValueError("Yalnızca CSV yükleyebilirsiniz.")

    if uploaded_file.size > MAX_CSV_SIZE:
        raise ValueError(
            "En fazla 50 MiB CSV yükleyebilirsiniz."
        )

    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file)

    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeError
    ) as error:
        raise ValueError("CSV okunamadı.") from error

    return validate_report_data(df)


# Kayıtları etiket, protokol ve servise göre filtreliyoruz.
def filter_traffic(
    df,
    label=None,
    proto=None,
    service=None
):

    if label not in (None, 0, 1):
        raise ValueError("Etiket 0, 1 veya None olmalı.")

    mask = pd.Series(True, index=df.index)

    if label is not None:
        mask &= df[TARGET] == label

    if proto is not None:
        mask &= df["proto"] == proto

    if service is not None:
        mask &= df["service"] == service

    return df.loc[mask].copy()


# Toplam, normal ve saldırı sayılarını hesaplıyoruz.
def dashboard_metrics(df):

    total = len(df)

    normal = int((df[TARGET] == 0).sum())

    attack = int((df[TARGET] == 1).sum())

    if total > 0:
        attack_rate = round(100 * attack / total, 2)
    else:
        attack_rate = 0.0

    return {
        "Toplam kayıt": total,
        "Normal kayıt": normal,
        "Saldırı kaydı": attack,
        "Saldırı oranı (%)": attack_rate,
        "Eksik hücre": int(df.isna().sum().sum())
    }


# Her protokol için saldırı oranını hesaplıyoruz.
def protocol_attack_summary(df):

    table = df.groupby("proto", dropna=False).agg(
        toplam=(TARGET, "size"),
        saldiri=(TARGET, "sum")
    ).reset_index()

    table["normal"] = (
        table["toplam"] - table["saldiri"]
    )

    table["saldiri_orani"] = (
        100 * table["saldiri"] / table["toplam"]
    ).round(2)

    return table.sort_values(
        "toplam",
        ascending=False
    ).reset_index(drop=True)


# Saldırı kategorilerine göre kayıt sayılarını buluyoruz.
def attack_category_summary(df):

    attacks = df[df[TARGET] == 1]

    counts = attacks["attack_cat"].fillna(
        "Bilinmiyor"
    ).value_counts()

    table = counts.rename_axis(
        "kategori"
    ).reset_index(name="kayit_sayisi")

    table["oran_yuzde"] = (
        100 * table["kayit_sayisi"] /
        max(len(attacks), 1)
    ).round(2)

    return table


# Raporun tarihini ve veri kaynağını ekliyoruz.
def with_metadata(table, dataset_name, now=None):

    report = table.copy()

    report.insert(
        0,
        "veri_seti",
        dataset_name
    )

    report_date = (
        now or datetime.now()
    ).strftime("%Y-%m-%d %H:%M:%S")

    report.insert(
        0,
        "rapor_tarihi",
        report_date
    )

    return report


# Genel veri analizi raporunu oluşturuyoruz.
def build_analysis_summary(df, dataset_name):

    summary = dashboard_metrics(df)

    table = pd.DataFrame(
        list(summary.items()),
        columns=["metrik", "deger"]
    )

    return with_metadata(table, dataset_name)


# CSV dosyasını indirmeye hazır hale getiriyoruz.
def dataframe_to_csv_bytes(df):

    safe = df.copy()

    # Metin hücrelerinin Excel'de formül olarak çalışmasını önlüyoruz.
    for column in safe.columns:

        if (
            pd.api.types.is_object_dtype(safe[column])
            or pd.api.types.is_string_dtype(safe[column])
        ):

            safe[column] = safe[column].map(
                lambda value: "'" + value
                if isinstance(value, str)
                and value.lstrip().startswith(
                    ("=", "+", "-", "@")
                )
                else value
            )

    return safe.to_csv(
        index=False
    ).encode("utf-8-sig")