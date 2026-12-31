# Makine Öğrenmesi Çalışma Notları (Hatice)

Bu belgede Hibrit Network IDS projesinin makine öğrenmesi
tarafında gerçekleştirilen çalışmalar, model deneyleri ve
elde edilen sonuçlar açıklanmaktadır.

## 1. Gerçekleştirilen Çalışmalar

- Veri ön işleme ve veri sızıntısı kontrolü
- Üç farklı makine öğrenmesi modelinin eğitilmesi
- Performans metriklerinin hesaplanması
- Validation sonuçlarına göre model seçimi
- Overfitting kontrolü
- Decision Tree maksimum derinlik deneyi
- Model kaydetme ve yükleme
- Tekil ağ bağlantısı tahmini
- Açıklanabilir yapay zekâ (XAI)
- FP ve FN analizi
- Altı farklı yaklaşımın test karşılaştırması
- Grafik ve tablo oluşturma
- CSV veri analizi ve raporlama
- Streamlit arayüzünün geliştirilmesi
- Yazılım testleri

---

## 2. Veri Seti ve Özellikler

Projede UNSW-NB15 veri seti kullanılmıştır.

| Veri Kümesi | NORMAL | ATTACK | Toplam |
|---|---:|---:|---:|
| Train | 44.800 | 95.472 | 140.272 |
| Validation | 11.200 | 23.869 | 35.069 |
| Test | 37.000 | 45.332 | 82.332 |

Orijinal eğitim dosyası %80 train ve %20 validation
olarak ayrılmıştır.

Veri bölme işleminde random_state=42 ve stratify kullanılmıştır.

### Kullanılan Altı Özellik

| Özellik | Açıklama |
|---|---|
| dur | Bağlantı süresi |
| sbytes | Gönderilen bayt miktarı |
| dbytes | Alınan bayt miktarı |
| spkts | Gönderilen paket sayısı |
| dpkts | Alınan paket sayısı |
| sttl | Kaynak TTL değeri |

Hedef değişken label sütunudur.

- NORMAL = 0
- ATTACK = 1

---

## 3. Veri Ön İşleme

İlgili dosya: `src/preprocessing.py`

| Fonksiyon | Görevi |
|---|---|
| check_no_leakage() | Yasaklı ve tekrarlanan özellikleri kontrol eder. |
| build_preprocessor() | Ön işleme adımlarını oluşturur. |
| build_pipeline() | Ön işleme ve modeli birleştirir. |

### Yapılan İşlemler

- id, label ve attack_cat sütunlarının model girişine dahil edilmesi engellenmiştir.
- Aynı özelliğin birden fazla kez kullanılması engellenmiştir.
- Boş özellik listesi kontrolü yapılmıştır.
- SimpleImputer ile eksik sayısal değerler medyan kullanılarak doldurulur.
- Logistic Regression için StandardScaler kullanılır.
- Decision Tree ve Random Forest için ölçeklendirme yapılmaz.
- ColumnTransformer ve Pipeline ile işlemler birleştirilir.

```mermaid
flowchart LR
    A[Giriş Verisi] --> B[Özellik Kontrolü]
    B --> C[SimpleImputer]
    C --> D[Gerekirse StandardScaler]
    D --> E[ML Modeli]
    E --> F[Tahmin]
```

Ön işleme işlemleri eğitim verisinden öğrenilir.
Validation ve test verilerine yalnızca gerekli dönüşümler uygulanır.

---

## 4. Makine Öğrenmesi Modelleri

İlgili dosya: `src/models.py`

Üç farklı model aynı eğitim verisi üzerinde eğitilmiştir.

| Model | Parametreler |
|---|---|
| Logistic Regression | max_iter=1000 |
| Decision Tree | max_depth=15 |
| Random Forest | n_estimators=100, max_depth=15, n_jobs=-1 |

Tüm modellerde random_state=42 kullanılmıştır.

### Model Fonksiyonları

| Fonksiyon | Görevi |
|---|---|
| get_models() | Üç modeli oluşturur. |
| train_models() | Modelleri eğitim verisinde eğitir. |
| evaluate_on() | Model performanslarını hesaplar. |
| select_best_model() | Validation sonuçlarına göre model seçer. |
| save_model() | Eğitilen modeli kaydeder. |
| load_model() | Kaydedilen modeli yükler. |
| validate_record() | Tahmin için gelen veriyi kontrol eder. |
| predict_ml() | Tekil bağlantı tahmini yapar. |

### Validation Sonuçları

| Model | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | %85,63 | %90,47 | %88,18 | %89,31 | %19,80 |
| Decision Tree | %94,20 | %95,16 | %96,38 | %95,77 | %10,46 |
| Random Forest | %94,42 | %93,75 | %98,36 | %96,00 | %13,96 |

![Validation Sonuçları](../output/visualizations/validation_performans_karsilastirma.png)

### Model Seçimi

Model seçiminde sırasıyla şu kriterler kullanılmıştır:

1. En yüksek F1
2. F1 eşitse en yüksek Recall
3. Recall da eşitse en düşük FPR

Random Forest %96,00 F1 ve %98,36 Recall değerleriyle
seçilmiştir.

Validation kümesinde yalnızca 392 saldırıyı kaçırmıştır.

Model seçiminde test sonuçları kullanılmamıştır.

### Tahmin Tutarlılığı

Tekil ve toplu tahmin işlemlerinde modelin predict()
fonksiyonu kullanılmaktadır.

```python
decision = model.predict(row)
```

Saldırı olasılığı predict_proba() ile hesaplanır.

Bu düzenleme sayesinde eşit sınıf olasılıklarının
tekil ve toplu tahminlerde farklı karara yol açması önlenmiştir.

---

## 5. Performans Metrikleri

İlgili dosya: `src/evaluation.py`

| Metrik | Formül |
|---|---|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2TP / (2TP + FP + FN) |
| FPR | FP / (FP + TN) |

### Confusion Matrix

| Gerçek / Tahmin | NORMAL | ATTACK |
|---|---|---|
| NORMAL | TN | FP |
| ATTACK | FN | TP |

- TN: Doğru normal tahmini
- TP: Doğru saldırı tahmini
- FP: Yanlış saldırı alarmı
- FN: Kaçırılan saldırı

### Classification Report

NORMAL ve ATTACK sınıfları için ayrı ayrı Precision,
Recall, F1 ve Support değerleri hesaplanmaktadır.

Support ilgili sınıfa ait gerçek kayıt sayısıdır.

Raporlar metrics.json dosyasına kaydedilmekte ve
arayüzde gösterilmektedir.

Geçersiz sınıf etiketleri, boş veri ve farklı uzunluktaki
etiket listeleri metrik hesaplamasında kontrol edilmektedir.

---

## 6. Overfitting Kontrolü

İlgili dosya: `src/explain.py`

Modellerin eğitim ve validation F1 değerleri karşılaştırılmıştır.

$$Fark=F1_{train}-F1_{validation}$$

| Model | Train F1 | Validation F1 | Fark |
|---|---:|---:|---:|
| Logistic Regression | 0,8916 | 0,8931 | -0,0015 |
| Decision Tree | 0,9614 | 0,9577 | 0,0037 |
| Random Forest | 0,9627 | 0,9600 | 0,0027 |

![Overfitting Kontrolü](../output/visualizations/overfitting_karsilastirma.png)

Train ve validation F1 farklarının düşük olması
bu veri bölünmesinde belirgin overfitting gözlenmediğini
desteklemektedir.

Logistic Regression farkının negatif olması,
validation F1 değerinin train F1 değerinden yüksek
olmasından kaynaklanmaktadır.

---

## 7. Decision Tree Maksimum Derinlik Deneyi

Sekiz farklı derinlik ayarı değerlendirilmiştir.

| Max Depth | Train F1 | Validation F1 | Fark |
|---|---:|---:|---:|
| 2 | 0,9445 | 0,9457 | -0,0012 |
| 4 | 0,9473 | 0,9483 | -0,0010 |
| 6 | 0,9526 | 0,9527 | -0,0001 |
| 8 | 0,9553 | 0,9551 | 0,0002 |
| 10 | 0,9568 | 0,9561 | 0,0007 |
| 15 | 0,9614 | 0,9577 | 0,0037 |
| 20 | 0,9703 | 0,9581 | 0,0122 |
| None | 0,9920 | 0,9556 | 0,0364 |

![Derinlik Deneyi](../output/visualizations/derinlik_deneyi.png)

Sınırsız derinlikte eğitim F1 değeri yükselirken
validation F1 değeri düşmüştür.

Bu durum overfitting riskinin arttığını göstermektedir.

Validation başarısı ve model karmaşıklığı birlikte
değerlendirilerek max_depth=15 tercih edilmiştir.

---

## 8. Açıklanabilir Yapay Zekâ (XAI)

### Random Forest Feature Importance

| Özellik | Önem Oranı |
|---|---:|
| sttl | %47,25 |
| dur | %17,32 |
| sbytes | %13,30 |
| dbytes | %10,02 |
| dpkts | %7,81 |
| spkts | %4,30 |

![Feature Importance](../output/visualizations/feature_importance.png)

Model kararlarında en yüksek önem değerine sahip
özellik sttl olmuştur.

Bu değer neden-sonuç ilişkisini değil,
özelliğin modeldeki önemini göstermektedir.

### Diğer XAI Çalışmaları

| Fonksiyon | Görevi |
|---|---|
| get_feature_importance() | Özellik önem değerlerini hesaplar. |
| explain_tree_decision() | Karar ağacının izlediği yolu gösterir. |
| explain_logistic_decision() | Özelliklerin karara katkısını hesaplar. |
| find_errors() | FP ve FN kayıtlarını bulur. |
| describe_record() | Bir kaydın özelliklerini gösterir. |

Logistic Regression özellik katkısı:

$$Katkı_i=w_i \times x_i$$

Burada w model katsayısını, x ise ölçeklendirilmiş
özellik değerini ifade eder.

---

## 9. Model Eğitim Süreci

İlgili dosya: `src/train.py`

```mermaid
flowchart TD
    A[Eğitim CSV] --> B[Train ve Validation Ayrımı]
    B --> C[Üç Modelin Eğitilmesi]
    C --> D[Validation Karşılaştırması]
    D --> E[Overfitting ve Derinlik Deneyi]
    E --> F[Model Seçimi]
    F --> G[Model ve Sonuçları Kaydetme]
```

Eğitim sırasında test CSV dosyası okunmamaktadır.

Son eğitim sonucunda:

| Bilgi | Sonuç |
|---|---|
| Seçilen model | Random Forest |
| Validation F1 | %96,00 |
| Model boyutu | Yaklaşık 3,2 MB |
| Eğitim, deney ve kayıt süresi | 7,60 saniye |

İşlem süresi bilgisayar donanımına göre değişebilir.

| Çıktı Dosyası | İçerik |
|---|---|
| best_model.joblib | Seçilen model |
| all_models.joblib | Üç eğitilmiş model |
| validation_results.json | Validation ve deney sonuçları |
| feature_importance.png | Özellik önem grafiği |
| decision_tree_depth.png | Derinlik deneyi grafiği |

---

## 10. Hibrit Sistem Entegrasyonu

Random Forest modeli kural tabanlı sistemle birleştirilmiştir.

| Kural | ML | Hybrid OR | Hybrid AND |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 |
| 1 | 0 | 1 | 0 |
| 1 | 1 | 1 | 1 |

OR sistemi saldırı kaçırma sayısını azaltmayı,
AND sistemi yanlış alarm sayısını azaltmayı hedefler.

Tekil bağlantı analizinde OR kullanılmaktadır.

Kural tabanlı ve hibrit motorun mevcut çalışma mantığı
ML revizyonu sırasında değiştirilmemiştir.

---

## 11. Nihai Test Sonuçları

İlgili dosya: `src/final_evaluation.py`

82.332 test kaydı üzerinde altı farklı yaklaşım
değerlendirilmiştir.

| Model | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| Rule-Based | %74,76 | %85,16 | %65,59 | %74,10 | %14,01 |
| Logistic Regression | %74,85 | %72,41 | %87,76 | %79,35 | %40,96 |
| Decision Tree | %87,84 | %83,71 | %96,73 | %89,75 | %23,06 |
| Random Forest | %84,69 | %78,96 | %98,43 | %87,62 | %32,14 |
| Hybrid OR | %81,83 | %75,66 | %98,78 | %85,69 | %38,95 |
| Hybrid AND | %77,62 | %91,73 | %65,24 | %76,25 | %7,21 |

![Nihai Test Sonuçları](../output/visualizations/test_performans_karsilastirma.png)

| Model | FP | FN |
|---|---:|---:|
| Rule-Based | 5.183 | 15.598 |
| Logistic Regression | 15.157 | 5.547 |
| Decision Tree | 8.532 | 1.481 |
| Random Forest | 11.893 | 712 |
| Hybrid OR | 14.410 | 551 |
| Hybrid AND | 2.666 | 15.759 |

Hybrid OR en yüksek Recall değerini elde etmiştir.

Random Forest'a göre 161 ek saldırı yakalamış ancak
2.517 ek yanlış alarm üretmiştir.

Decision Tree testte en yüksek F1 skorunu elde etmiştir.
Ancak model seçimi validation sonuçlarına göre yapıldığı
için Random Forest değiştirilmemiştir.

Nihai değerlendirmede sınıf bazlı performans raporu
ve tahmin tutarlılığı kontrolleri de bulunmaktadır.

---

## 12. Grafik ve Tablo Oluşturma

İlgili dosya: `src/visualize_results.py`

Oluşturulan başlıca çıktılar:

- Veri seti dağılımı
- Validation ve test performans karşılaştırmaları
- Confusion Matrix
- Overfitting grafikleri
- Maksimum derinlik deneyi
- Feature Importance
- FP ve FN karşılaştırmaları
- Kural deneyi sonuçları
- Hibrit sistem karşılaştırmaları
- Metrik formülleri
- XAI tabloları

| Çıktı Türü | Sayı |
|---|---:|
| PNG | 71 |
| CSV | 18 |
| Toplam | 89 |

[Tüm grafikler ve tablolar](../output/visualizations/)

---

## 13. Veri Analizi ve Raporlama

İlgili dosya: `src/reports.py`

Derslerde kullanılan Pandas, filtreleme ve CSV raporlama
yapılarından yararlanılarak ek analiz fonksiyonları oluşturulmuştur.

| Fonksiyon | Görevi |
|---|---|
| validate_report_data() | Veri ve etiket kontrolü |
| load_uploaded_csv() | CSV dosyasını yükleme |
| filter_traffic() | Veri filtreleme |
| dashboard_metrics() | Temel veri istatistikleri |
| protocol_attack_summary() | Protokol bazlı saldırı analizi |
| attack_category_summary() | Saldırı kategorisi analizi |
| build_analysis_summary() | Genel analiz raporu |
| with_metadata() | Tarih ve veri kaynağı bilgisi |
| dataframe_to_csv_bytes() | CSV indirme çıktısı |

### Eğitim CSV Verisi Üzerindeki Kontrol

| Metrik | Sonuç |
|---|---:|
| Toplam kayıt | 175.341 |
| Normal kayıt | 56.000 |
| Saldırı kaydı | 119.341 |
| Saldırı oranı | %68,06 |
| Eksik hücre | 0 |

### Protokol Analizi

| Protokol | Toplam | ATTACK | NORMAL | Saldırı Oranı |
|---|---:|---:|---:|---:|
| tcp | 79.946 | 40.825 | 39.121 | %51,07 |
| udp | 63.283 | 49.361 | 13.922 | %78,00 |
| unas | 12.084 | 12.084 | 0 | %100 |
| arp | 2.859 | 0 | 2.859 | %0 |

CSV yüklemelerinde dosya uzantısı, boyutu, gerekli
sütunlar ve sınıf etiketleri kontrol edilmektedir.

Yüklenen CSV dosyaları yalnızca analiz ve raporlama
amacıyla kullanılmaktadır.

---

## 14. Kullanıcı Arayüzü

İlgili dosya: `src/arayuz.py`

Streamlit arayüzü beş bölümden oluşmaktadır:

1. Saldırı Tespiti
2. Veri Seti ve Ön İşleme
3. Model Performansları
4. Model Deneyleri ve XAI
5. Kural ve Hibrit Sistem

Eklenen özellikler:

- CSV yükleme
- Protokol ve servis filtreleme
- Saldırı oranı hesaplama
- Saldırı kategorisi analizi
- CSV raporu indirme
- Sınıf bazlı performans raporu

Mevcut FastAPI, kural tabanlı sistem ve hibrit motor
korunmuştur.

---

## 15. Yazılım Testleri

### Makine Öğrenmesi Testleri

İlgili dosya: `tests/test_ml.py`

| Test | Kontrol | Sonuç |
|---|---|---|
| 1 | Veri sızıntısı | PASSED |
| 2 | Eksik değer yönetimi | PASSED |
| 3 | Üç modelin eğitimi | PASSED |
| 4 | Performans metrikleri | PASSED |
| 5 | FP ve FN örnekleri | PASSED |
| 6 | Model kaydetme ve yükleme | PASSED |
| 7 | Geçersiz giriş | PASSED |
| 8 | Tekrarlanan özellik | PASSED |
| 9 | Geçersiz STTL | PASSED |
| 10 | Geçersiz sınıf etiketi | PASSED |
| 11 | Veri ve etiket uzunluğu | PASSED |
| 12 | Negatif örnek sayısı | PASSED |
| 13 | Eşit olasılıkta tahmin tutarlılığı | PASSED |
| 14 | Classification Report | PASSED |
| 15 | Boş veriyle metrik hesaplama | PASSED |

### Veri Raporlama Testleri

İlgili dosya: `tests/test_reports.py`

| Test | Kontrol | Sonuç |
|---|---|---|
| 1 | Protokol saldırı oranları | PASSED |
| 2 | Boş filtre sonucu | PASSED |
| 3 | Saldırı kategorisi yüzdeleri | PASSED |
| 4 | Eksik sütun | PASSED |
| 5 | Geçersiz CSV etiketi | PASSED |
| 6 | CSV raporu oluşturma | PASSED |

### Genel Proje Test Sonuçları

| Test Grubu | Başarılı | Başarısız |
|---|---:|---:|
| ML | 15 | 0 |
| Raporlama | 6 | 0 |
| Kural, Hibrit ve API | 9 | 0 |
| Toplam | 30 | 0 |

```text
30 passed, 1 warning in 2.51s
```

Test edilen yazılım senaryolarının tamamı başarılıdır.

---

## 16. Yerel Geliştirme Denemeleri

deneme.py dosyası geliştirme sırasında küçük ölçekli
kontroller yapmak amacıyla kullanılmıştır.

- Veri seti boyutları
- Model giriş özellikleri
- Performans metrikleri
- ATTACK ve NORMAL tahminleri
- Overfitting kontrolü
- Feature Importance
- Confusion Matrix

Bu dosya yerel geliştirme amaçlıdır ve projenin
çalıştırılması için zorunlu değildir.

---

## 17. Çalıştırma Komutları

```powershell
python -m src.eda
python -m src.train
python -m src.rule_hybrid_predictions
python -m src.final_evaluation
python -m src.visualize_results
python -m pytest -v
```

API:

```powershell
python -m uvicorn src.api:app
```

Arayüz:

```powershell
python -m streamlit run src/arayuz.py
```

---

## 18. Sınırlılıklar

- Yalnızca altı sayısal özellik kullanılmıştır.
- Kategorik özellikler model eğitiminde kullanılmamıştır.
- Train, validation ve test dağılımları farklılık göstermektedir.
- Tekrarlanan kayıtlar validation sonuçlarını iyimser gösterebilir.
- Saldırı türü tahmin edilmemektedir.
- Model olasılıkları ayrıca kalibre edilmemiştir.
- Karar eşiği optimizasyonu yapılmamıştır.
- Sistem gerçek zamanlı ağ trafiğini izlememektedir.

---

## 19. Genel Sonuç

Makine öğrenmesi tarafında üç farklı model eğitilmiş ve
validation sonuçlarına göre Random Forest seçilmiştir.

Model deneyleri, açıklanabilirlik analizleri, performans
karşılaştırmaları ve yazılım testleri gerçekleştirilmiştir.

Random Forest kural tabanlı sistemle birleştirilerek
hibrit saldırı tespit yaklaşımı oluşturulmuştur.

Sonuçlar hibrit OR ve AND yöntemlerinin saldırı yakalama
ve yanlış alarm oranlarında farklı avantajlara sahip
olduğunu göstermektedir.

Son sürümde veri raporlama ve sınıf bazlı performans
analizi özellikleri eklenmiştir.

Projenin 30 yazılım testinin tamamı başarılı olmuştur.

---

## 20. Yapay Zekâ Kullanımı

Projenin geliştirilmesi, kodların düzenlenmesi, test süreçleri
ve dokümantasyon çalışmalarında yapay zekâ araçlarından
yararlanılmıştır.

---

Projenin tamamına ilişkin bilgiler:

[README.md](../README.md)