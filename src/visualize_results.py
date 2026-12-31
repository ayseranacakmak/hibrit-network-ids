import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.config import OUTPUT_DIR, FEATURES
from src.data_loader import get_train_val_test

from src.evaluation import (
    compute_metrics,
    plot_confusion_matrix,
    metrics_table
)

from src.explain import (
    plot_depth_experiment,
    plot_feature_importance
)

from src.models import load_model
from src.rules import predict_batch
from src.hybrid import combine_or, combine_and


GRAPH_DIR = OUTPUT_DIR / "visualizations"

METRICS = ["accuracy", "precision", "recall", "f1", "fpr"]


# Grafikleri kaydediyoruz.
def save_graph(name):
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / f"{name}.png", dpi=150)
    plt.close()


# Tabloları CSV ve PNG olarak kaydediyoruz.
def save_table(df, name):
    df.to_csv(
        GRAPH_DIR / f"{name}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    width = max(9, len(df.columns) * 1.6)
    height = max(3, len(df) * 0.5 + 1)

    fig, ax = plt.subplots(figsize=(width, height))

    ax.axis("off")

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    table.auto_set_column_width(
        list(range(len(df.columns)))
    )

    fig.savefig(
        GRAPH_DIR / f"{name}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# Ortak metrik fonksiyonunu kullanarak tablo oluşturuyoruz.
def create_metrics_table(results):
    return metrics_table(results)


# Model performans grafiklerini oluşturuyoruz.
def performance_graphs(results, section):
    df = create_metrics_table(results)

    save_table(df, f"{section}_metrikleri")

    values = df.set_index("Model")[METRICS] * 100

    values.plot(
        kind="bar",
        figsize=(12, 6),
        rot=20
    )

    plt.title(f"{section} - Model performanslari")
    plt.ylabel("Yuzde (%)")
    plt.ylim(0, 110)
    plt.grid(axis="y", alpha=0.3)

    save_graph(f"{section}_performans_karsilastirma")

    # Her metrik için ayrı grafik
    for metric in METRICS:
        plt.figure(figsize=(10, 5))

        bars = plt.bar(
            df["Model"],
            df[metric] * 100,
            color="steelblue"
        )

        plt.bar_label(bars, fmt="%.2f%%", padding=3)

        plt.title(f"{section} - {metric.upper()}")
        plt.ylabel("Yuzde (%)")
        plt.xticks(rotation=20)
        plt.ylim(0, 110)

        save_graph(f"{section}_{metric}")

    # FP ve FN karşılaştırması
    df.set_index("Model")[["FP", "FN"]].plot(
        kind="bar",
        figsize=(11, 5),
        rot=20
    )

    plt.title(f"{section} - FP ve FN")
    plt.ylabel("Kayit sayisi")

    save_graph(f"{section}_fp_fn")

    # Confusion Matrix grafikleri
    for name, m in results.items():
        filename = name.lower()
        filename = filename.replace(" ", "_")
        filename = filename.replace("(", "")
        filename = filename.replace(")", "")

        plot_confusion_matrix(
            m,
            name,
            GRAPH_DIR / f"{section}_cm_{filename}.png"
        )


# Overfitting sonuçlarını görselleştiriyoruz.
def overfitting_graphs(data):
    df = pd.DataFrame.from_dict(
        data["overfitting_check"],
        orient="index"
    )

    df = df.rename_axis("Model").reset_index()

    save_table(df, "overfitting_tablosu")

    values = df.set_index("Model")[
        ["train_f1", "validation_f1"]
    ] * 100

    values.plot(
        kind="bar",
        figsize=(9, 5),
        rot=15
    )

    plt.title("Train ve Validation F1 karsilastirmasi")
    plt.ylabel("F1 (%)")
    plt.ylim(0, 105)

    save_graph("overfitting_karsilastirma")

    plt.figure(figsize=(8, 5))

    plt.bar(df["Model"], df["gap"] * 100)

    plt.axhline(0, color="black")
    plt.xticks(rotation=15)
    plt.ylabel("Yuzde puan")
    plt.title("Overfitting farki")

    save_graph("overfitting_farki")


# Validation ve test F1 sonuçlarını karşılaştırıyoruz.
def validation_test_graph(data):
    rows = []

    for name in data["validation_metrics"]:
        rows.append({
            "Model": name,
            "Validation F1":
                data["validation_metrics"][name]["f1"],
            "Test F1":
                data["test_metrics"][name]["f1"]
        })

    df = pd.DataFrame(rows)

    save_table(df, "validation_test_tablosu")

    values = df.set_index("Model") * 100

    values.plot(
        kind="bar",
        figsize=(9, 5),
        rot=15
    )

    plt.title("Validation ve Test F1")
    plt.ylabel("F1 (%)")
    plt.ylim(0, 105)

    save_graph("validation_test_f1")


# Veri setindeki sınıf dağılımlarını inceliyoruz.
def dataset_graphs(
    X_train, X_val, X_test,
    y_train, y_val, y_test
):
    rows = []

    sets = [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test)
    ]

    for name, y in sets:
        rows.append({
            "Veri kumesi": name,
            "NORMAL": int((y == 0).sum()),
            "ATTACK": int((y == 1).sum()),
            "Toplam": len(y)
        })

    df = pd.DataFrame(rows)

    save_table(df, "veri_seti_dagilimi")

    df.set_index("Veri kumesi")[["NORMAL", "ATTACK"]].plot(
        kind="bar",
        stacked=True,
        figsize=(8, 5),
        rot=0
    )

    plt.title("Normal ve saldiri kayitlarinin dagilimi")
    plt.ylabel("Kayit sayisi")

    save_graph("veri_seti_dagilim_grafigi")

    # Veri kümelerinin oranları
    plt.figure(figsize=(7, 5))

    plt.pie(
        df["Toplam"],
        labels=df["Veri kumesi"],
        autopct="%1.1f%%"
    )

    plt.title("Train, Validation ve Test oranlari")

    save_graph("veri_seti_oranlari")

    # Altı özelliğin eksik değerleri
    missing = pd.DataFrame({
        "Feature": FEATURES,
        "Train": X_train[FEATURES].isna().sum().values,
        "Validation": X_val[FEATURES].isna().sum().values,
        "Test": X_test[FEATURES].isna().sum().values
    })

    save_table(missing, "eksik_deger_tablosu")

    # Normal ve saldırı kayıtlarının medyan değerleri
    medians = []

    for feature in FEATURES:
        medians.append({
            "Feature": feature,
            "NORMAL medyan":
                X_train.loc[y_train == 0, feature].median(),
            "ATTACK medyan":
                X_train.loc[y_train == 1, feature].median()
        })

    save_table(
        pd.DataFrame(medians).round(4),
        "feature_medyanlari"
    )


# Derinlik deneyi ve XAI grafikleri
def xai_graphs(data):
    depth = pd.DataFrame(
        data["decision_tree_depth_experiment"]
    )

    save_table(depth, "derinlik_deneyi_tablosu")

    plot_depth_experiment(
        data["decision_tree_depth_experiment"],
        GRAPH_DIR / "derinlik_deneyi.png"
    )

    plt.figure(figsize=(9, 5))

    plt.bar(
        depth["max_depth"].astype(str),
        depth["gap"] * 100
    )

    plt.axhline(0, color="black")
    plt.xlabel("Max depth")
    plt.ylabel("Yuzde puan")
    plt.title("Derinlige gore Train - Validation farki")

    save_graph("derinlik_farki")

    # Özellik önem değerleri
    importance = pd.DataFrame(
        data["feature_importance"]
    )

    importance["Yuzde"] = importance["importance"] * 100

    save_table(
        importance.round(4),
        "feature_importance_tablosu"
    )

    plot_feature_importance(
        data["feature_importance"],
        GRAPH_DIR / "feature_importance.png"
    )

    # Tekil kayıtların karar açıklamaları
    for label, example in data[
        "single_prediction_explanations"
    ].items():

        path = example["decision_tree_path"]

        path_df = pd.DataFrame({
            "Adim": range(1, len(path) + 1),
            "Karar kosulu": path
        })

        save_table(path_df, f"karar_yolu_{label}")

        contributions = pd.DataFrame(
            example["logistic_regression_contributions"]
        )

        save_table(
            contributions,
            f"logistic_katki_{label}"
        )

        plt.figure(figsize=(9, 5))

        plt.barh(
            contributions["feature"],
            contributions["contribution"]
        )

        plt.axvline(0, color="black")
        plt.xlabel("Karar skoruna katki")
        plt.title(f"Logistic Regression - {label}")

        save_graph(f"logistic_katki_grafigi_{label}")

    # Yanlış tahmin edilen kayıtlar
    errors = []

    for model, types in data["error_examples"].items():
        for error_type, examples in types.items():
            for example in examples:

                row = {
                    "Model": model,
                    "Hata": error_type,
                    "Test satiri": example["test_row"],
                    "Gercek sinif": example["true_label"]
                }

                row.update(example["features"])

                errors.append(row)

    save_table(
        pd.DataFrame(errors),
        "fp_fn_ornekleri"
    )


# Kural ve hibrit yöntemleri validation verisinde karşılaştırıyoruz.
def hybrid_graphs(X_val, y_val):
    model = load_model()["model"]

    rule_predictions = predict_batch(X_val)

    ml_predictions = model.predict(X_val[FEATURES])

    hybrid_or = combine_or(
        rule_predictions,
        ml_predictions
    )

    hybrid_and = combine_and(
        rule_predictions,
        ml_predictions
    )

    results = {
        "Rule-Based": compute_metrics(
            y_val, rule_predictions
        ),

        "ML": compute_metrics(
            y_val, ml_predictions
        ),

        "Hybrid OR": compute_metrics(
            y_val, hybrid_or
        ),

        "Hybrid AND": compute_metrics(
            y_val, hybrid_and
        )
    }

    performance_graphs(
        results,
        "hibrit_validation"
    )

    # Daha önce denenip kullanılmayan R2 kuralı
    r2 = (
        (X_val["dur"] < 0.01) &
        (X_val["spkts"] <= 2) &
        (X_val["dbytes"] == 0)
    ).astype(int)

    rule_results = {
        "R1": compute_metrics(y_val, rule_predictions),
        "R2": compute_metrics(y_val, r2)
    }

    performance_graphs(
        rule_results,
        "kural_deneyi"
    )

    # OR ve AND mantık tablosu
    truth_table = pd.DataFrame({
        "Kural": [0, 0, 1, 1],
        "ML": [0, 1, 0, 1],
        "Hybrid OR": [0, 1, 1, 1],
        "Hybrid AND": [0, 0, 0, 1]
    })

    save_table(
        truth_table,
        "hibrit_mantik_tablosu"
    )


# Metrik formüllerini gerçek test sonuçlarıyla gösteriyoruz.
def formula_table(data):
    best = data["best_model"]

    m = data["test_metrics"][best]

    cm = m["confusion_matrix"]

    tp = cm["tp"]
    tn = cm["tn"]
    fp = cm["fp"]
    fn = cm["fn"]

    total = tp + tn + fp + fn

    rows = [
        {
            "Metrik": "Accuracy",
            "Formul": "(TP+TN)/(TP+TN+FP+FN)",
            "Hesap": f"({tp}+{tn})/{total}",
            "Sonuc": m["accuracy"]
        },
        {
            "Metrik": "Precision",
            "Formul": "TP/(TP+FP)",
            "Hesap": f"{tp}/({tp}+{fp})",
            "Sonuc": m["precision"]
        },
        {
            "Metrik": "Recall",
            "Formul": "TP/(TP+FN)",
            "Hesap": f"{tp}/({tp}+{fn})",
            "Sonuc": m["recall"]
        },
        {
            "Metrik": "F1",
            "Formul": "2TP/(2TP+FP+FN)",
            "Hesap": f"(2*{tp})/(2*{tp}+{fp}+{fn})",
            "Sonuc": m["f1"]
        },
        {
            "Metrik": "FPR",
            "Formul": "FP/(FP+TN)",
            "Hesap": f"{fp}/({fp}+{tn})",
            "Sonuc": m["fpr"]
        }
    ]

    save_table(
        pd.DataFrame(rows),
        "metrik_formulleri"
    )


def main():
    GRAPH_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_DIR / "metrics.json",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    X_train, X_val, X_test, y_train, y_val, y_test = (
        get_train_val_test()
    )

    print("Model performans grafikleri olusturuluyor...")

    performance_graphs(
        data["validation_metrics"],
        "validation"
    )

    performance_graphs(
        data["test_metrics"],
        "test"
    )

    print("Overfitting grafikleri olusturuluyor...")

    overfitting_graphs(data)
    validation_test_graph(data)

    print("Veri seti grafikleri olusturuluyor...")

    dataset_graphs(
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )

    print("XAI grafikleri olusturuluyor...")

    xai_graphs(data)

    print("Kural ve hibrit grafikleri olusturuluyor...")

    hybrid_graphs(X_val, y_val)

    print("Metrik formul tablosu olusturuluyor...")

    formula_table(data)

    print("\nTum grafikler ve tablolar kaydedildi.")

    print(f"PNG sayisi: {len(list(GRAPH_DIR.glob('*.png')))}")
    print(f"CSV sayisi: {len(list(GRAPH_DIR.glob('*.csv')))}")

    print(f"Dosya konumu: {GRAPH_DIR}")


if __name__ == "__main__":
    main()