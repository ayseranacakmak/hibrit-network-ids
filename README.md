# Hibrit Network IDS

## 1. Projenin Amacı

Bu projede kural tabanlı saldırı tespiti ile makine öğrenmesini
birleştiren hibrit bir saldırı tespit sistemi geliştirilmiştir.

UNSW-NB15 veri seti kullanılarak ağ bağlantıları iki sınıfa ayrılmıştır:

- NORMAL (0): Normal ağ bağlantısı
- ATTACK (1): Saldırı içerikli ağ bağlantısı

Projenin amacı farklı saldırı tespit yöntemlerini karşılaştırmak,
saldırıların yakalanma oranını artırmak ve yanlış alarm oranlarını
incelemektir.

Sistem, girilen ağ bağlantısı özellikleri ve etiketli veri setleri
üzerinde çalışmaktadır. Gerçek zamanlı ağ paketi toplamaz.

---

## 2. Görev Paylaşımı

Projenin ilk sürümü Hatice ve Rana tarafından ortak geliştirilmiştir.

| Ayşe Rana Çakmak'ın Çalışmaları | Hatice Yöney'in Çalışmaları |
|---|---|
| Repository kurulumu ve ortak proje ayarları | Veri setinin hazırlanması |
| Train, validation ve test ayrımı | Veri ön işleme |
| | Veri sızıntısı kontrolü |
| Keşifsel veri analizi (EDA) | Makine öğrenmesi modelleri |
| Normal ve saldırı kayıtlarının incelenmesi | Performans metrikleri |
| R1 ve R2 kurallarının oluşturulması | Model seçimi |
| Kural tabanlı saldırı tespiti | Overfitting kontrolü |
| Hibrit OR ve AND sistemi | Maksimum derinlik deneyi |
| FastAPI geliştirme | Model kaydetme ve yükleme |
| İlk Streamlit arayüzü | Açıklanabilir yapay zekâ (XAI) |
| Kural ve API testleri | FP ve FN analizi |
| | Nihai model karşılaştırması |
| | Grafik ve tablo oluşturma |
| | Veri filtreleme ve CSV raporlama |
| | Arayüz geliştirme |
| | ML ve raporlama testleri |
| | Proje dokümantasyonu |

---

## 3. Hibrit Sistemin Çalışma Mantığı

Ağ bağlantısına ait altı özellik kural tabanlı sisteme ve
makine öğrenmesi modeline gönderilir.

İki sistemin kararları hibrit karar motorunda birleştirilir.

```mermaid
flowchart TD
    A[Ağ Bağlantısı] --> B[Altı Giriş Özelliği]
    B --> C[Kural Tabanlı Sistem]
    B --> D[Veri Ön İşleme]
    D --> E[Random Forest]
    C --> F[Kural Kararı]
    E --> G[ML Kararı]
    F --> H[Hibrit Karar Motoru]
    G --> H
    H --> I[OR / AND]
    I --> J[NORMAL veya ATTACK]
```

### Hibrit OR

Kural veya makine öğrenmesi sistemlerinden en az biri ATTACK
derse sonuç ATTACK olur.

$$Hybrid_{OR}=Kural \lor ML$$

```python
np.logical_or(rule_preds, ml_preds).astype(int)
```

### Hibrit AND

Her iki sistem de ATTACK derse sonuç ATTACK olur.

$$Hybrid_{AND}=Kural \land ML$$

```python
np.logical_and(rule_preds, ml_preds).astype(int)
```

### Hibrit Karar Tablosu

| Kural Kararı | ML Kararı | OR Sonucu | AND Sonucu |
|---|---|---|---|
| NORMAL | NORMAL | NORMAL | NORMAL |
| NORMAL | ATTACK | ATTACK | NORMAL |
| ATTACK | NORMAL | ATTACK | NORMAL |
| ATTACK | ATTACK | ATTACK | ATTACK |

Tekil ağ bağlantısı tahmininde OR yöntemi kullanılmaktadır.
AND yöntemi performans karşılaştırması amacıyla değerlendirilmiştir.

---

## 4. Veri Seti

Projede UNSW-NB15 veri seti kullanılmıştır.

Orijinal eğitim veri seti %80 train ve %20 validation
olarak ayrılmıştır. Test veri seti ayrı tutulmuştur.

Veri bölme işleminde `random_state=42` ve sınıf oranlarını
korumak için `stratify` kullanılmıştır.

| Veri Kümesi | NORMAL | ATTACK | Toplam |
|---|---:|---:|---:|
| Train | 44.800 | 95.472 | 140.272 |
| Validation | 11.200 | 23.869 | 35.069 |
| Test | 37.000 | 45.332 | 82.332 |
| **Toplam** | **93.000** | **164.673** | **257.673** |

![Veri Seti Dağılımı](output/visualizations/veri_seti_dagilim_grafigi.png)

- Train: Model eğitimi
- Validation: Model karşılaştırması ve seçimi
- Test: Nihai performans değerlendirmesi

### Kullanılan Özellikler

| Özellik | Ne anlatıyor | Saldırı tespitine katkısı |
|---|---|---|
| dur | Bağlantı süresi (saniye) | Saldırıların çoğu çok kısa sürüyor. Medyan saldırıda 0,000009 sn, normalde 0,0386 sn. |
| sbytes | Kaynaktan giden bayt | Saldırılarda genelde az veri gidiyor. Medyan saldırıda 200, normalde 1470. |
| dbytes | Hedeften dönen bayt | 0 ise karşı taraf hiç cevap vermemiş demek. Tarama gibi saldırılarda bu çok oluyor. |
| spkts | Kaynaktan giden paket | Saldırılarda az paket gidiyor. Medyan saldırıda 2, normalde 12. |
| dpkts | Hedeften dönen paket | Saldırılarda çoğu zaman hiç paket dönmüyor. Medyan saldırıda 0, normalde 10. |
| sttl | Kaynak paketin TTL değeri | Saldırılar neredeyse hep 254 ya da 62, normaller çoğunlukla 31. Random Forest'ta da en önemli özellik bu çıktı. |

Özellikleri seçerken önce yapay zekâya hangi sütunların işe yarayabileceğini sorduk.
Sonra EDA'da normal ve saldırı kayıtlarının medyanlarına bakıp gerçekten fark var mı
diye kontrol ettik. Başka sütunlardan hesaplanmayan, ağ trafiğinden direkt gelen
sütunları seçmeye dikkat ettik. Bütün sütunları otomatik karşılaştırarak seçmedik,
bunu sınırlılıklarda da yazdık.

Hedef değişken `label` sütunudur.

`id`, `attack_cat` ve `label` sütunları modelin giriş özelliği
olarak kullanılmamıştır.

---

## 5. Veri Analizi ve Ön İşleme

### Keşifsel Veri Analizi (EDA)

`src/eda.py` dosyasında veri seti incelenmiş, normal ve saldırı
kayıtları karşılaştırılmıştır.

Eğitim verisindeki özellik medyanları:

| Özellik | NORMAL | ATTACK |
|---|---:|---:|
| dur | 0,0386 | 0,000009 |
| sbytes | 1470 | 200 |
| dbytes | 1112 | 0 |
| spkts | 12 | 2 |
| dpkts | 10 | 0 |
| sttl | 31 | 254 |

Veri analizi sonuçlarından yararlanılarak kural tabanlı
sistem geliştirilmiştir.

### Veri Ön İşleme

`src/preprocessing.py` dosyasında aşağıdaki işlemler yapılmıştır.

| İşlem | Kullanım Amacı |
|---|---|
| Veri sızıntısı kontrolü | Hedef ve yasaklı sütunların modele verilmesini engellemek |
| Tekrarlanan özellik kontrolü | Aynı özelliğin iki kez kullanılmasını önlemek |
| SimpleImputer | Eksik sayısal değerleri medyan ile doldurmak |
| StandardScaler | Logistic Regression özelliklerini standartlaştırmak |
| OneHotEncoder | Kategorik özellikler için altyapı oluşturmak |
| ColumnTransformer | Özelliklere uygulanacak işlemleri düzenlemek |
| Pipeline | Ön işleme ve modeli tek yapıda birleştirmek |

Mevcut modellerde altı sayısal özellik kullanılmıştır.
Kategorik özellikler model eğitimine dahil edilmemiştir.

```mermaid
flowchart LR
    A[Ham Veri] --> B[Özellik Seçimi]
    B --> C[Veri Sızıntısı Kontrolü]
    C --> D[Eksik Değer Yönetimi]
    D --> E[Gerekirse Ölçeklendirme]
    E --> F[ML Modeli]
    F --> G[Tahmin]
```

Ön işleme adımları yalnızca eğitim verisi üzerinde fit edilmiştir.

StandardScaler yalnızca Logistic Regression modelinde
kullanılmıştır.

Ayrıntılı veri tabloları:

- [Eksik değer tablosu](output/visualizations/eksik_deger_tablosu.csv)
- [Özellik medyanları](output/visualizations/feature_medyanlari.csv)

---

## 6. Kural Tabanlı Saldırı Tespiti

`src/rules.py` dosyasında iki farklı kural değerlendirilmiştir.

### Kural Seçim Gerekçesi ve Eşikler

Eşikleri eğitim verisindeki EDA sonuçlarına bakarak seçtik. Test setine bakmadık.

**dbytes = 0:** dbytes değeri 0 olan 84.282 bağlantının yaklaşık %92'si saldırı.
Yani cevap dönmeyen bağlantılar büyük ihtimalle saldırı oluyor.

**sttl 254 ya da 62:** Saldırı kayıtlarının %86,7'sinde sttl 254, %13,0'ünde 62.
İkisi toplam saldırıların neredeyse hepsini kapsıyor. Normal kayıtlarda ise en çok
31 var (%70,5). Ama normallerin %20,1'inde de sttl 254 olduğu için sttl'yi tek başına
kural yapmadık, dbytes = 0 ile birlikte kullandık. Böylece yanlış alarm azaldı.

**R2'deki dur < 0.01 ve spkts <= 2:** Saldırıların medyan süresi 0,000009 sn,
normallerin 0,0386 sn. 0,01'i bu ikisinin arasında kaba bir sınır olarak koyduk,
en iyi değeri aramadık. spkts <= 2 de saldırıların medyan paket sayısından geliyor.
R2'yi R1'e eklediğimizde validation'da 66 saldırı daha yakaladı ama 573 yanlış alarm
daha çıktı. Bu yüzden R2'yi kullanmadık, sadece R1 kaldı.

### R1 Kuralı

```python
dbytes == 0 and sttl in (254, 62)
```

Cevap dönmeyen ve kaynak TTL değeri 254 veya 62 olan
bağlantılar ATTACK olarak değerlendirilir.

### R2 Kuralı

```python
dur < 0.01 and spkts <= 2 and dbytes == 0
```

Kısa süreli, az paket gönderen ve cevap dönmeyen bağlantıları
tespit etmek amacıyla denenmiştir.

### Kural Karşılaştırması (Validation)

| Metrik | R1 | R2 |
|---|---:|---:|
| Accuracy | %73,95 | %70,79 |
| Precision | %95,68 | %92,55 |
| Recall | %64,64 | %62,08 |
| F1 | %77,16 | %74,31 |
| FPR | %6,21 | %10,64 |
| FP | 696 | 1.192 |
| FN | 8.439 | 9.051 |

R1 daha yüksek F1 ve daha düşük FPR elde ettiği için seçilmiştir.

---

## 7. Makine Öğrenmesi Modelleri

`src/models.py` dosyasında üç farklı denetimli öğrenme
algoritması kullanılmıştır.

| Model | Çalışma Mantığı | Parametreler |
|---|---|---|
| Logistic Regression | Matematiksel skor ve olasılık hesaplar. | max_iter=1000 |
| Decision Tree | Özellikleri eşik değerlerine göre ayırır. | max_depth=15 |
| Random Forest | Birden fazla karar ağacının sonuçlarını birleştirir. | n_estimators=100, max_depth=15, n_jobs=-1 |

Tüm modellerde `random_state=42` kullanılmıştır.

Modeller 140.272 eğitim kaydı ve altı giriş özelliğiyle
eğitilmiştir.

### Model Tahmini

Modelin sınıf kararı `predict()` fonksiyonu ile belirlenir.

```python
model.predict(row)
```

Saldırı olasılığı ise `predict_proba()` fonksiyonu ile hesaplanır.

```python
model.predict_proba(row)
```

Tekil tahmin ve toplu tahmin işlemlerinde aynı karar yöntemi
kullanılmaktadır. Böylece eşit sınıf olasılığı oluştuğunda
iki işlem arasında farklı karar verilmesi önlenmiştir.

### Validation Sonuçları

| Model | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | %85,63 | %90,47 | %88,18 | %89,31 | %19,80 |
| Decision Tree | %94,20 | %95,16 | %96,38 | %95,77 | %10,46 |
| Random Forest | %94,42 | %93,75 | %98,36 | %96,00 | %13,96 |

![Validation Performansı](output/visualizations/validation_performans_karsilastirma.png)

### Model Seçimi

| Model | Yanlış Alarm (FP) | Kaçırılan Saldırı (FN) |
|---|---:|---:|
| Logistic Regression | 2.218 | 2.822 |
| Decision Tree | 1.171 | 863 |
| Random Forest | 1.564 | 392 |

Model seçiminde öncelikle F1, eşitlik durumunda Recall ve
ardından FPR dikkate alınmıştır.

Random Forest, %96,00 F1 ve %98,36 Recall elde ettiği için
hibrit sisteme entegre edilmiştir.

Model seçiminde test sonuçları kullanılmamıştır.

Eğitilen model Joblib ile kaydedilmiştir.

- Seçilen model: Random Forest
- Model boyutu: Yaklaşık 3,2 MB
- Son eğitim, deney ve kayıt süresi: 7,60 saniye

İşlem süresi kullanılan donanıma göre değişebilir.

---

## 8. Performans Metrikleri

`src/evaluation.py` dosyasında aşağıdaki metrikler
hesaplanmaktadır.

### Confusion Matrix

| Gerçek / Tahmin | NORMAL | ATTACK |
|---|---|---|
| NORMAL | TN | FP |
| ATTACK | FN | TP |

- TN: Doğru normal tahmini
- TP: Doğru saldırı tahmini
- FP: Normal kayda saldırı denilmesi
- FN: Saldırı kaydına normal denilmesi

### Metrik Formülleri

| Metrik | Formül | Anlamı |
|---|---|---|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) | Doğru tahmin oranı |
| Precision | TP / (TP + FP) | Saldırı tahminlerinin doğruluğu |
| Recall | TP / (TP + FN) | Saldırı yakalama oranı |
| F1 | 2TP / (2TP + FP + FN) | Precision ve Recall dengesi |
| FPR | FP / (FP + TN) | Yanlış alarm oranı |

### Classification Report

Nihai değerlendirmede NORMAL ve ATTACK sınıfları için ayrı
performans raporları oluşturulmaktadır.

```python
classification_report(
    y_true,
    y_pred,
    output_dict=True
)
```

Raporda Precision, Recall, F1 ve Support değerleri bulunur.

Support, ilgili sınıfa ait gerçek kayıt sayısını ifade eder.

Raporlar `output/metrics.json` dosyasına kaydedilir ve
arayüz üzerinden görüntülenebilir.

---

## 9. Model Deneyleri

### Overfitting Kontrolü

Modellerin train ve validation F1 değerleri karşılaştırılmıştır.

$$Fark=F1_{train}-F1_{validation}$$

| Model | Train F1 | Validation F1 | Fark (Yüzde Puan) |
|---|---:|---:|---:|
| Logistic Regression | %89,16 | %89,31 | -0,15 |
| Decision Tree | %96,14 | %95,77 | 0,37 |
| Random Forest | %96,27 | %96,00 | 0,27 |

![Overfitting Kontrolü](output/visualizations/overfitting_karsilastirma.png)

Farkların düşük olması bu veri bölünmesinde belirgin bir
overfitting gözlenmediğini desteklemektedir.

Logistic Regression farkının negatif olması validation
performansının train performansından biraz yüksek
olmasından kaynaklanmaktadır.

### Decision Tree Maksimum Derinlik Deneyi

Sekiz farklı maksimum derinlik ayarı denenmiştir.

| Max Depth | Train F1 | Validation F1 | Fark (Yüzde Puan) |
|---|---:|---:|---:|
| 2 | %94,45 | %94,57 | -0,12 |
| 4 | %94,73 | %94,83 | -0,10 |
| 6 | %95,26 | %95,27 | -0,01 |
| 8 | %95,53 | %95,51 | 0,02 |
| 10 | %95,68 | %95,61 | 0,07 |
| 15 | %96,14 | %95,77 | 0,37 |
| 20 | %97,03 | %95,81 | 1,22 |
| None | %99,20 | %95,56 | 3,64 |

![Derinlik Deneyi](output/visualizations/derinlik_deneyi.png)

Derinlik arttıkça eğitim performansı yükselmiştir.
Ancak yüksek derinliklerde train ve validation arasındaki
fark büyümüştür.

Validation performansı ve overfitting riski birlikte
değerlendirilerek `max_depth=15` tercih edilmiştir.

---

## 10. Açıklanabilir Yapay Zekâ (XAI)

`src/explain.py` dosyasında modellerin kararları incelenmiştir.

### Random Forest Feature Importance

| Özellik | Önem Oranı |
|---|---:|
| sttl | %47,25 |
| dur | %17,32 |
| sbytes | %13,30 |
| dbytes | %10,02 |
| dpkts | %7,81 |
| spkts | %4,30 |

![Feature Importance](output/visualizations/feature_importance.png)

Random Forest modelinde en yüksek önem değerine sahip
özellik sttl olmuştur.

Bu sonuç sttl'nin model kararlarında önemli olduğunu gösterir.
Tek başına saldırının nedeni olduğunu göstermez.

### Diğer XAI Çalışmaları

- Decision Tree karar yolunun incelenmesi
- Logistic Regression özellik katkılarının hesaplanması
- Yanlış pozitif ve yanlış negatif kayıtların incelenmesi

<details>
<summary>Ayrıntılı XAI tabloları</summary>

- [NORMAL karar yolu](output/visualizations/karar_yolu_NORMAL.csv)
- [ATTACK karar yolu](output/visualizations/karar_yolu_ATTACK.csv)
- [NORMAL Logistic Regression katkıları](output/visualizations/logistic_katki_NORMAL.csv)
- [ATTACK Logistic Regression katkıları](output/visualizations/logistic_katki_ATTACK.csv)
- [FP ve FN kayıtları](output/visualizations/fp_fn_ornekleri.csv)

</details>

---

## 11. Hibrit Validation Sonuçları

| Yaklaşım | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| Rule-Based | %73,95 | %95,68 | %64,64 | %77,16 | %6,21 |
| Random Forest | %94,42 | %93,75 | %98,36 | %96,00 | %13,96 |
| Hybrid OR | %93,86 | %92,63 | %98,84 | %95,63 | %16,76 |
| Hybrid AND | %74,52 | %97,56 | %64,16 | %77,41 | %3,42 |

| Yaklaşım | FP | FN |
|---|---:|---:|
| Rule-Based | 696 | 8.439 |
| Random Forest | 1.564 | 392 |
| Hybrid OR | 1.877 | 277 |
| Hybrid AND | 383 | 8.554 |

![Hibrit Validation Karşılaştırması](output/visualizations/hibrit_validation_performans_karsilastirma.png)

Hybrid OR saldırı kaçırma sayısını azaltırken Hybrid AND
yanlış alarm sayısını azaltmıştır.

---

## 12. Nihai Test Sonuçları

Eğitimde kullanılmayan 82.332 test kaydı üzerinde altı
farklı yaklaşım değerlendirilmiştir.

| Yaklaşım | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| Rule-Based | %74,76 | %85,16 | %65,59 | %74,10 | %14,01 |
| Logistic Regression | %74,85 | %72,41 | %87,76 | %79,35 | %40,96 |
| Decision Tree | %87,84 | %83,71 | %96,73 | %89,75 | %23,06 |
| Random Forest | %84,69 | %78,96 | %98,43 | %87,62 | %32,14 |
| Hybrid OR | %81,83 | %75,66 | %98,78 | %85,69 | %38,95 |
| Hybrid AND | %77,62 | %91,73 | %65,24 | %76,25 | %7,21 |

![Test Performans Karşılaştırması](output/visualizations/test_performans_karsilastirma.png)

### Confusion Matrix Sonuçları

| Yaklaşım | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Rule-Based | 31.817 | 5.183 | 15.598 | 29.734 |
| Logistic Regression | 21.843 | 15.157 | 5.547 | 39.785 |
| Decision Tree | 28.468 | 8.532 | 1.481 | 43.851 |
| Random Forest | 25.107 | 11.893 | 712 | 44.620 |
| Hybrid OR | 22.590 | 14.410 | 551 | 44.781 |
| Hybrid AND | 34.334 | 2.666 | 15.759 | 29.573 |

![Random Forest Confusion Matrix](output/visualizations/test_cm_random_forest.png)

<details>
<summary>Diğer Confusion Matrix görselleri</summary>

- [Rule-Based](output/visualizations/test_cm_rule-based.png)
- [Logistic Regression](output/visualizations/test_cm_logistic_regression.png)
- [Decision Tree](output/visualizations/test_cm_decision_tree.png)
- [Hybrid OR](output/visualizations/test_cm_hybrid_or.png)
- [Hybrid AND](output/visualizations/test_cm_hybrid_and.png)

</details>

### Sonuçların Karşılaştırılması

| Kriter | En Başarılı Yaklaşım | Sonuç |
|---|---|---:|
| Accuracy | Decision Tree | %87,84 |
| Precision | Hybrid AND | %91,73 |
| Recall | Hybrid OR | %98,78 |
| F1 | Decision Tree | %89,75 |
| En düşük FPR | Hybrid AND | %7,21 |
| En az kaçırılan saldırı | Hybrid OR | 551 |

Hybrid OR, Random Forest modeline göre 161 ek saldırıyı
yakalamış ancak 2.517 ek yanlış alarm üretmiştir.

Hybrid AND yanlış alarm sayısını azaltmış fakat daha fazla
saldırının kaçırılmasına neden olmuştur.

Decision Tree test kümesinde en yüksek F1 değerini elde etmiştir.
Ancak Random Forest validation sonuçlarına göre seçildiği için
test sonuçlarına bakılarak model seçimi değiştirilmemiştir.

---

## 13. Veri Analizi ve Raporlama

`src/reports.py` dosyasında etiketli veri setleri için
raporlama fonksiyonları oluşturulmuştur.

| Fonksiyon | Görevi |
|---|---|
| validate_report_data() | Gerekli sütun ve etiket kontrolü |
| load_uploaded_csv() | Yüklenen CSV dosyasını doğrulama |
| filter_traffic() | Kayıtları filtreleme |
| dashboard_metrics() | Toplam, normal ve saldırı sayılarını hesaplama |
| protocol_attack_summary() | Protokol bazlı saldırı analizi |
| attack_category_summary() | Saldırı kategorilerinin dağılımı |
| build_analysis_summary() | Genel analiz raporu hazırlama |
| with_metadata() | Rapora tarih ve veri kaynağı ekleme |
| dataframe_to_csv_bytes() | CSV indirme çıktısı oluşturma |

### Protokol Bazlı Örnek Analiz

Orijinal 175.341 kayıtlık eğitim CSV dosyasından elde
edilen örnek sonuçlar:

| Protokol | Toplam | ATTACK | NORMAL | Saldırı Oranı |
|---|---:|---:|---:|---:|
| tcp | 79.946 | 40.825 | 39.121 | %51,07 |
| udp | 63.283 | 49.361 | 13.922 | %78,00 |
| unas | 12.084 | 12.084 | 0 | %100 |
| arp | 2.859 | 0 | 2.859 | %0 |
| ospf | 2.595 | 2.531 | 64 | %97,53 |

Saldırı oranı aşağıdaki formülle hesaplanmaktadır:

$$Saldırı\ Oranı=\frac{Saldırı\ Sayısı}{Toplam\ Kayıt}\times100$$

CSV yükleme sırasında:

- Dosya uzantısı kontrol edilir.
- Dosya boyutu kontrol edilir (en fazla 50 MiB).
- Gerekli sütunlar kontrol edilir.
- Sınıf etiketlerinin 0 veya 1 olması kontrol edilir.
- Boş dosyalar reddedilir.

Yüklenen veriler yalnızca raporlama amacıyla kullanılır.
Model eğitimine dahil edilmez.

Protokol ve servis bilgileri raporlamada kullanılır;
ML modelinin altı giriş özelliği değiştirilmemiştir.

CSV raporlarında Türkçe karakter desteği için UTF-8 BOM
kullanılmıştır. Formül olarak yorumlanabilecek metin
hücrelerine karşı ek kontrol uygulanmıştır.

---

## 14. API ve Kullanıcı Arayüzü

FastAPI ile tahmin işlemleri, Streamlit ile kullanıcı
arayüzü geliştirilmiştir.

```mermaid
flowchart LR
    A[Kullanıcı] --> B[Streamlit Arayüzü]
    B --> C[FastAPI]
    C --> D[ML Modeli]
    C --> E[Kural Tabanlı Sistem]
    D --> F[Hibrit Motor]
    E --> F
    F --> C
    C --> B
```

### API

| Metot | Adres | Görev |
|---|---|---|
| POST | /api/predict | Ağ bağlantısı tahmini |
| GET | /api/model-stats | Model istatistikleri |

API; kural kararı, ML kararı, saldırı olasılığı,
hibrit karar ve karar nedenini döndürür.

### Arayüz Bölümleri

| Menü | İçerik |
|---|---|
| Saldırı Tespiti | Tekil ağ bağlantısı analizi |
| Veri Seti ve Ön İşleme | Veri dağılımı, filtreleme, CSV yükleme ve raporlama |
| Model Performansları | Validation, test, Confusion Matrix ve Classification Report |
| Model Deneyleri ve XAI | Overfitting, derinlik, özellik önemi ve hata analizi |
| Kural ve Hibrit Sistem | R1/R2 kuralları ve OR/AND çalışma mantığı |

Arayüzde gereksiz grafik tekrarları azaltılmıştır.
Ayrıntılı tablolar açılır bölümlerde gösterilmektedir.

### Örnek Tahmin Kayıtları

| Özellik | ATTACK Örneği | NORMAL Örneği |
|---|---:|---:|
| dur | 0,00001 | 0,12 |
| sbytes | 200 | 258 |
| dbytes | 0 | 172 |
| spkts | 2 | 6 |
| dpkts | 0 | 4 |
| sttl | 254 | 31 |
| Beklenen hibrit karar | ATTACK | NORMAL |

### API Hata Kodları

| HTTP Kodu | Açıklama |
|---|---|
| 400 | Geçersiz kayıt |
| 404 | Metrik dosyası bulunamadı |
| 422 | Eksik alan veya geçersiz giriş değeri |
| 503 | Model dosyası bulunamadı |

---

## 15. Yazılım Testleri

Pytest kullanılarak ML, raporlama, kural tabanlı sistem,
hibrit sistem ve API testleri gerçekleştirilmiştir.

| Test Dosyası | Test Sayısı | Başarılı | Başarısız |
|---|---:|---:|---:|
| test_ml.py | 15 | 15 | 0 |
| test_reports.py | 6 | 6 | 0 |
| test_rules_api.py | 9 | 9 | 0 |
| **Toplam** | **30** | **30** | **0** |

Son test sonucu:

```text
30 passed, 1 warning in 2.51s
```

### Test Edilen Başlıca İşlemler

| Alan | Kontroller |
|---|---|
| Veri ön işleme | Eksik değer, veri sızıntısı, tekrarlanan özellik |
| ML modelleri | Eğitim, tahmin, kaydetme ve yükleme |
| Performans metrikleri | Accuracy, Precision, Recall, F1, FPR |
| Classification Report | Sınıf bazlı hesaplamalar |
| Tahmin tutarlılığı | Tekil ve toplu tahmin kararları |
| Girdi doğrulama | Geçersiz sınıf, STTL ve boş veri |
| XAI | FP ve FN örneklerinin bulunması |
| Raporlama | CSV doğrulama, filtreleme ve oran hesaplama |
| Kural ve hibrit sistem | R1, OR ve AND kararları |
| API | Geçerli ve geçersiz istekler |

### Testlerde Beklenen ve Gerçekleşen Sonuçlar

| Test | Ne denedik | Beklenen | Gerçekleşen |
|---|---|---|---|
| test_leakage_columns_are_not_features | id, attack_cat, label özelliklerde var mı | Yok | Yok, geçti |
| test_preprocessing_output_is_numeric_and_has_no_nan | Ön işleme sonrası veri | Sayısal, boş değer yok | Aynı, geçti |
| test_three_models_train_and_predict | LR, DT, RF aynı veriyle eğitim ve tahmin | Üçü de her kayıt için tahmin üretir | Aynı, geçti |
| test_compute_metrics_known_values | Sonucunu bildiğimiz küçük örnek | Confusion matrix elle hesapladığımızla aynı | Aynı, geçti |
| test_find_false_positive_and_false_negative | İki etiketi bilerek değiştirdik | 1 FP ve 1 FN bulunur | Bulundu, geçti |
| test_saved_model_reloads_and_predicts | Modeli kaydedip tekrar yükledik | Aynı tahminler, saldırı kaydı ATTACK | Aynı, geçti |
| test_invalid_record_raises_value_error | Eksik alan, "abc", negatif değer | ValueError | ValueError, geçti |
| test_duplicate_features | Aynı özellik iki kez | ValueError | ValueError, geçti |
| test_invalid_sttl | sttl = 256 | ValueError | ValueError, geçti |
| test_invalid_class_label | 0 ve 1 dışında etiket | ValueError | ValueError, geçti |
| test_error_record_length | Veri ve etiket sayısı farklı | ValueError | ValueError, geçti |
| test_negative_example_count | Negatif sayıda hata örneği istendi | ValueError | ValueError, geçti |
| test_equal_probability_predict_consistency | Olasılıklar eşit | Tekil ve toplu tahmin aynı karar | Aynı, geçti |
| test_classification_report | Küçük örnekte sınıf bazlı rapor | NORMAL support = 2 | 2, geçti |
| test_empty_metrics | Boş veri | ValueError | ValueError, geçti |
| test_protocol_summary | Protokol bazlı saldırı oranı | %50 ve %50 | Aynı, geçti |
| test_empty_filter | Hiç kayıt kalmayan filtre | Boş tablo, toplam 0 | Aynı, geçti |
| test_category_denominator | Saldırı kategorisi oranları | Oranların toplamı %100 | %100, geçti |
| test_missing_label | label sütunu yok | ValueError | ValueError, geçti |
| test_invalid_uploaded_label | Yüklenen CSV'de label = 3 | ValueError | ValueError, geçti |
| test_csv_download | İndirilen rapor | Tarih ve veri seti sütunu var | Var, geçti |
| test_r1_tetiklenir | dbytes=0, sttl=254 | ATTACK, R1 | ATTACK, R1, geçti |
| test_normal_kayit_kurala_takilmaz | Normal medyan değerleri | NORMAL | NORMAL, geçti |
| test_or_ve_and | Kural ve ML farklı karar verince | OR saldırı der, AND demez | Aynı, geçti |
| test_hibrit_sadece_ml_saldiri | Kural NORMAL, ML ATTACK | Hibrit ATTACK | ATTACK, geçti |
| test_api_gecersiz_deger | sttl = 999 | 422 | 422, geçti |
| test_api_eksik_alan | sttl gönderilmedi | 422 | 422, geçti |
| test_veri_okunur_ve_etiket_ayrilir | 2 satırlık mini CSV | label ayrılır, X'te label yok | Aynı, geçti |
| test_api_yanlis_veri_tipi | sbytes = "abc" | 422 | 422, geçti |
| test_api_tahmin | Geçerli saldırı kaydı | 200, kural ATTACK, hibrit ATTACK | Aynı, geçti |

30 yazılım testinin tamamı başarılı olmuştur.
Bir uyarı alınmış ancak başarısız test bulunmamıştır.

Bu sonuç modelin %100 doğruluğa sahip olduğunu değil,
test edilen yazılım senaryolarının başarılı olduğunu gösterir.

---

## 16. Kullanılan Teknolojiler

| Teknoloji | Kullanım Amacı |
|---|---|
| Python | Programlama |
| Pandas | Veri analizi |
| NumPy | Sayısal ve mantıksal işlemler |
| Scikit-learn | Makine öğrenmesi |
| Matplotlib | Grafik oluşturma |
| Joblib | Model kaydetme ve yükleme |
| FastAPI | REST API |
| Uvicorn | API sunucusu |
| Streamlit | Kullanıcı arayüzü |
| Requests | API istekleri |
| Pytest | Yazılım testleri |
| Git ve GitHub | Sürüm kontrolü |

---

## 17. Proje Dosya Yapısı

```text
hibrit-network-ids/
│
├── data/
│   ├── UNSW_NB15_training-set.csv
│   └── UNSW_NB15_testing-set.csv
│
├── docs/
│   └── ml_notlari.md
│
├── output/
│   ├── best_model.joblib
│   ├── all_models.joblib
│   ├── metrics.json
│   ├── validation_results.json
│   ├── test_comparison.csv
│   ├── rule_hybrid_test_predictions.csv
│   └── visualizations/
│
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── arayuz.py
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluation.py
│   ├── explain.py
│   ├── final_evaluation.py
│   ├── hybrid.py
│   ├── models.py
│   ├── preprocessing.py
│   ├── reports.py
│   ├── rule_hybrid_predictions.py
│   ├── rules.py
│   ├── train.py
│   └── visualize_results.py
│
├── tests/
│   ├── __init__.py
│   ├── test_ml.py
│   ├── test_reports.py
│   └── test_rules_api.py
│
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

### Dosyaların Görevleri

| Dosya | Görevi |
|---|---|
| config.py | Ortak proje ayarları |
| data_loader.py | Veri okuma ve bölme |
| eda.py | Keşifsel veri analizi |
| rules.py | Kural tabanlı saldırı tespiti |
| preprocessing.py | Veri ön işleme |
| models.py | Model eğitimi, seçimi ve tahmin |
| evaluation.py | Performans metrikleri |
| explain.py | XAI ve model deneyleri |
| train.py | Model eğitim süreci |
| hybrid.py | Hibrit karar mekanizması |
| rule_hybrid_predictions.py | Kural ve hibrit tahminleri |
| final_evaluation.py | Nihai test değerlendirmesi |
| visualize_results.py | Grafik ve tablo oluşturma |
| reports.py | Veri filtreleme ve CSV raporlama |
| api.py | API işlemleri |
| arayuz.py | Kullanıcı arayüzü |
| test_ml.py | Makine öğrenmesi testleri |
| test_reports.py | Veri raporlama testleri |
| test_rules_api.py | Kural, hibrit ve API testleri |

`deneme.py` geliştirme sırasında kullanılan yerel deneme
dosyasıdır. Projenin çalıştırılması için gerekli değildir.

Veri seti ve bazı çıktı dosyaları repository içerisinde hazır
bulunmayabilir. Çalıştırma adımları ile çıktılar oluşturulur.

---

## 18. Grafikler ve Çıktı Dosyaları

`src/visualize_results.py` dosyası çalıştırıldığında
grafikler ve tablolar otomatik olarak oluşturulur.

Son çalıştırmada:

| Çıktı Türü | Sayı |
|---|---:|
| PNG | 71 |
| CSV | 18 |
| Toplam | 89 |

README içerisinde yalnızca önemli grafiklere yer verilmiştir.

Diğer sonuçlar:

- [Tüm grafikler ve tablolar](output/visualizations/)
- [Validation metrikleri](output/visualizations/validation_metrikleri.csv)
- [Test metrikleri](output/visualizations/test_metrikleri.csv)
- [Hibrit validation metrikleri](output/visualizations/hibrit_validation_metrikleri.csv)
- [Maksimum derinlik deneyi](output/visualizations/derinlik_deneyi_tablosu.csv)
- [Test karşılaştırma tablosu](output/test_comparison.csv)
- [ML çalışma notları](docs/ml_notlari.md)

---

## 19. Kurulum ve Çalıştırma

Proje Python 3.13.5 ile test edilmiştir.

### 1. Sanal Ortam Oluşturma

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Kütüphaneleri Kurma

```powershell
python -m pip install -r requirements.txt
```

### 3. Veri Setini Hazırlama

Aşağıdaki dosyalar data klasörüne yerleştirilmelidir.

```text
data/UNSW_NB15_training-set.csv
data/UNSW_NB15_testing-set.csv
```

Veri seti dosyaları GitHub repository'sine dahil edilmemiştir.

### 4. Veri Analizi, Eğitim ve Değerlendirme

Komutlar proje ana klasöründe sırasıyla çalıştırılmalıdır.

```powershell
python -m src.eda
python -m src.train
python -m src.rule_hybrid_predictions
python -m src.final_evaluation
python -m src.visualize_results
```

### 5. Yazılım Testleri

```powershell
python -m pytest -v
```

### 6. API Başlatma

Birinci terminal:

```powershell
python -m uvicorn src.api:app
```

API adresi:

http://127.0.0.1:8000

Swagger dokümantasyonu:

http://127.0.0.1:8000/docs

### 7. Kullanıcı Arayüzünü Başlatma

İkinci terminal:

```powershell
python -m streamlit run src/arayuz.py
```

Arayüz adresi:

http://localhost:8501

Tahmin işlemleri için API ve Streamlit terminalleri aynı
anda açık olmalıdır.

---

## 20. Ders İçeriklerinden Yararlanılan Yapılar

CyberGuard laboratuvar föylerinde kullanılan yöntemlerden
projenin ihtiyaçlarına uygun olarak yararlanılmıştır.

| Ders İçeriği | Projede Kullanımı |
|---|---|
| Veri okuma ve inceleme | CSV ve Pandas işlemleri |
| Veri filtreleme | Protokol ve servis bazlı filtreleme |
| Veri gruplama | Saldırı kategorisi ve protokol analizi |
| Makine öğrenmesi | Model eğitimi ve değerlendirme |
| Classification Report | Sınıf bazlı performans analizi |
| Streamlit | Kullanıcı arayüzü |
| CSV raporlama | Tarihli analiz raporları ve indirme işlemleri |

---

## 21. Projenin Sınırlılıkları

- Yalnızca altı sayısal giriş özelliği kullanılmıştır.
- Kategorik özellikler model eğitimine dahil edilmemiştir.
- Eğitim ve test veri dağılımları farklıdır.
- Tekrarlanan kayıtlar validation performansını olduğundan yüksek gösterebilir.
- Saldırı türü değil, NORMAL veya ATTACK sınıfı tahmin edilmektedir.
- Model olasılıkları ayrıca kalibre edilmemiştir.
- Karar eşiği optimizasyonu yapılmamıştır.
- Hibrit OR yanlış alarm sayısını artırabilmektedir.
- Hibrit AND daha fazla saldırı kaçırabilmektedir.
- Sistem gerçek zamanlı ağ trafiğini izlememektedir.
- Farklı veri setlerinde aynı başarı oranları garanti edilemez.
- Özellik seçimi bütün sütunların otomatik olarak karşılaştırılmasıyla yapılmamıştır.
- Model ve R1 kuralı sttl özelliğine büyük ölçüde bağlıdır.
- Veri setinin toplandığı ortamdaki TTL dağılımı farklı ağ ortamlarını temsil etmeyebilir.

---

## 22. Sonuç

Bu projede kural tabanlı yaklaşım ve makine öğrenmesi
birleştirilerek hibrit bir saldırı tespit sistemi geliştirilmiştir.

Validation sonuçlarına göre Random Forest modeli %96,00
F1 skoru ile seçilmiştir.

Nihai test sonuçlarında:

- Decision Tree en yüksek F1 skorunu elde etmiştir: %89,75.
- Hybrid OR en yüksek Recall değerini elde etmiştir: %98,78.
- Hybrid AND en düşük FPR değerini elde etmiştir: %7,21.
- Hybrid OR en az saldırı kaçıran yöntem olmuştur: 551 FN.

Sonuçlar hibrit sistemin her performans ölçütünde tek başına
makine öğrenmesinden daha başarılı olmadığını göstermektedir.

Saldırı yakalama oranı ve yanlış alarm sayısı birlikte
değerlendirilmelidir.

Projenin son sürümünde 30 yazılım testinin tamamı
başarıyla gerçekleştirilmiştir.

---

## 23. Yapay Zekâ Kullanımı

Projede yapay zekâdan yardım aldık. Nerede kullandığımızı ve nasıl kontrol ettiğimizi aşağıya yazdık.

| Nerede kullandık | Nasıl kontrol ettik |
|---|---|
| Kodları satır satır anlamak ve bilmediğimiz kısımları sormak | Kodları kendimiz yazıp çalıştırdık, çıktılara baktık |
| Hangi özellikleri seçebileceğimizi sormak | EDA'da normal ve saldırı medyanlarını karşılaştırdık |
| Kod yazarken takıldığımız yerler | Testleri çalıştırdık, hepsinin geçtiğini gördük |
| Test senaryosu fikirleri | PDF'teki minimum test listesiyle tek tek karşılaştırdık |
| README'deki tabloları GitHub'da düzgün göstermek | GitHub'da açıp kontrol ettik |

Yapay zekânın önerdiği her şeyi direkt kullanmadık. Mesela R2 kuralını denedik ama
validation'da yanlış alarmı artırdığı için çıkardık. Rapordaki sayıları da
metrics.json ve çıktı dosyalarıyla karşılaştırdık.

---

## 24. Kaynaklar

- UNSW-NB15 veri seti
- CyberGuard Yazılım Laboratuvarı I, Hafta 1-5 ders föyleri
- [Scikit-learn]
- [Pandas]
- [NumPy]
- [Matplotlib]
- [FastAPI]
- [Streamlit]
- [Pytest]