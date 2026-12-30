# ML Tarafı Çalışma Notları (Hatice)

Bu belge makine öğrenmesi tarafında yapılan çalışmaları,
kullanılan yöntemleri, deneyleri ve elde edilen sonuçları
açıklamak amacıyla hazırlanmıştır.

## 1. Veri Seti Özeti

Projede UNSW-NB15 ağ saldırısı veri seti kullanılmıştır.

| Özellik | Training CSV | Testing CSV |
|---|---:|---:|
| Kayıt sayısı | 175.341 | 82.332 |
| Sütun sayısı | 45 | 45 |
| NORMAL (label=0) | 56.000 (%31,9) | 37.000 (%44,9) |
| ATTACK (label=1) | 119.341 (%68,1) | 45.332 (%55,1) |
| Eksik değer | 0 | 0 |

Training CSV dosyasının %80'i eğitim, %20'si validation
olarak ayrılmıştır.

| Veri kümesi | NORMAL | ATTACK | Toplam |
|---|---:|---:|---:|
| Train | 44.800 | 95.472 | 140.272 |
| Validation | 11.200 | 23.869 | 35.069 |
| Test | 37.000 | 45.332 | 82.332 |
| Toplam | 93.000 | 164.673 | 257.673 |

Veri bölme işlemi sırasında random_state=42 ve stratify
kullanılmıştır.

Stratify ile sınıf oranlarının korunması sağlanmıştır.

Test verisi model eğitimi ve model seçiminde kullanılmamıştır.

Train ve test veri dağılımları farklıdır. Test verisindeki
normal trafik oranının daha yüksek olması performans
sonuçlarını etkileyebilir.

---

## 2. Özellik Seçimi

Üç makine öğrenmesi modelinde aynı altı sayısal özellik
kullanılmıştır.

| Özellik | Anlamı | Saldırı tespitine olası katkısı |
|---|---|---|
| dur | Bağlantı süresi (saniye) | Çok kısa bağlantıların incelenmesi |
| sbytes | Kaynaktan hedefe gönderilen bayt | Küçük veya olağan dışı veri gönderimleri |
| dbytes | Hedeften dönen bayt | Hedeften cevap gelmemesi |
| spkts | Kaynağın gönderdiği paket sayısı | Olağan dışı paket sayıları |
| dpkts | Hedefin gönderdiği paket sayısı | Hedeften paket gelmemesi |
| sttl | Kaynak paketin TTL değeri | Normal ve saldırı trafiğindeki farklı TTL dağılımları |

### EDA Sırasında Elde Edilen Medyanlar

| Sınıf | dur | sbytes | dbytes | spkts | dpkts | sttl |
|---|---:|---:|---:|---:|---:|---:|
| NORMAL | 0,0386 | 1470 | 1112 | 12 | 10 | 31 |
| ATTACK | 0,000009 | 200 | 0 | 2 | 0 | 254 |

Bu değerler önceki EDA çalışmasında elde edilen medyanlardır.

Özellikle sttl, dbytes ve dur değerlerinde normal ve
saldırı kayıtları arasında farklılıklar görülmektedir.

Bu özellikler hem kural tabanlı sistemde hem makine
öğrenmesi tarafında ortak bir giriş yapısının kurulmasını
sağlamaktadır.

proto, service ve state gibi kategorik özellikler mevcut
deneylerde kullanılmamıştır.

İleride kategorik özelliklerin eklenebilmesi için OneHotEncoder
altyapısı hazırlanmıştır. Ancak bu özelliklerin eklenmesi
durumunda model giriş doğrulaması, API ve arayüz de buna uygun
olarak düzenlenmeli ve modeller yeniden eğitilmelidir.

---

## 3. Veri Ön İşleme

İlgili dosya: `src/preprocessing.py`

### 3.1. Veri Sızıntısı Kontrolü

Aşağıdaki sütunlar modelin giriş özelliklerinden çıkarılmıştır:

- id
- label
- attack_cat

check_no_leakage fonksiyonu ile bu sütunların giriş özelliklerine
eklenmesi engellenmiştir.

Ayrıca aynı özelliğin birden fazla kez kullanılmasını önleyen
tekrarlanan özellik kontrolü eklenmiştir.

### 3.2. Eksik Değer Yönetimi

```python
SimpleImputer(strategy="median")
```

Eksik sayısal değerlerin eğitim verisinden hesaplanan medyan
ile doldurulması sağlanmıştır.

Mevcut veri setinde eksik değer bulunmadığı belirtilmiştir.
Ancak ileride eksik değer içeren eğitim verileri kullanılması
ihtimaline karşı bu ön işleme adımı hazırlanmıştır.

API üzerinden gelen eksik özellikler ise giriş doğrulaması
sırasında reddedilmektedir.

### 3.3. Ölçeklendirme

Logistic Regression modelinde StandardScaler kullanılmıştır.

$$z=\frac{x-\mu}{\sigma}$$

- x: Özelliğin değeri
- μ: Eğitim verisinin ortalaması
- σ: Eğitim verisinin standart sapması

Decision Tree ve Random Forest modellerinde ölçeklendirme
kullanılmamıştır.

Ağaç tabanlı modeller özellikleri eşik değerlerine göre
böldüğü için ölçeklendirmeye ihtiyaç duymaz.

### 3.4. ColumnTransformer ve Pipeline

Ön işleme adımları ColumnTransformer ve Pipeline kullanılarak
birleştirilmiştir.

Böylece imputer ve scaler yalnızca eğitim verisi üzerinde
fit edilmiştir.

Validation ve test verilerine öğrenilen dönüşümler uygulanmıştır.

remainder="drop" kullanılarak seçilen özellikler dışındaki
sütunlar çıkarılmıştır.

---

## 4. Makine Öğrenmesi Modelleri

İlgili dosya: `src/models.py`

| Model | Parametreler | Ölçeklendirme |
|---|---|---|
| Logistic Regression | max_iter=1000 | Var |
| Decision Tree | max_depth=15 | Yok |
| Random Forest | n_estimators=100, max_depth=15, n_jobs=-1 | Yok |

Üç modelde random_state=42 kullanılmıştır.

Bu değer rastgelelik kullanılan işlemlerde deneylerin
tekrarlanabilirliğini desteklemektedir.

### 4.1. Model Seçim Ölçütü

En iyi model validation sonuçlarına göre seçilmiştir.

Model seçim sıralaması:

1. En yüksek F1 skoru
2. F1 eşitse en yüksek Recall
3. Recall eşitse en düşük FPR

Accuracy tek başına kullanılmamıştır.

Validation kümesindeki kayıtların yaklaşık %68,1'i saldırıdır.
Bu nedenle bütün kayıtlara ATTACK diyen bir model de yaklaşık
%68,1 Accuracy elde edebilir.

F1 skoru Precision ve Recall değerlerini birlikte
değerlendirdiği için temel seçim ölçütü olarak kullanılmıştır.

### 4.2. Validation Sonuçları

ATTACK pozitif sınıf olarak belirlenmiştir.

| Model | Accuracy | Precision | Recall | F1 | FPR | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0,8563 | 0,9047 | 0,8818 | 0,8931 | 0,1980 | 2.218 | 2.822 |
| Decision Tree | 0,9420 | 0,9516 | 0,9638 | 0,9577 | 0,1046 | 1.171 | 863 |
| Random Forest | 0,9442 | 0,9375 | 0,9836 | 0,9600 | 0,1396 | 1.564 | 392 |

**Seçilen model: Random Forest**

Seçim gerekçeleri:

- En yüksek validation F1 skorunu elde etmiştir.
- En yüksek Recall değerini elde etmiştir.
- En az saldırıyı kaçıran ML modeli olmuştur.
- Decision Tree daha az yanlış alarm üretmesine rağmen
  Random Forest daha az saldırı kaçırmıştır.

Logistic Regression'ın doğrusal karar sınırı, ağ trafiğindeki
karmaşık ve doğrusal olmayan ilişkileri öğrenmesini
sınırlayabilir.

### 4.3. Model Kaydetme

Eğitilmiş modeller Joblib kullanılarak kaydedilmiştir.

| Dosya | İçerik |
|---|---|
| best_model.joblib | Seçilen Random Forest modeli ve pipeline |
| all_models.joblib | Üç eğitilmiş model |
| validation_results.json | Validation ve deney sonuçları |

Son eğitim çalıştırmasında en iyi model yaklaşık 3,2 MB
olarak kaydedilmiştir.

Eğitim, deney ve kayıt işlemleri toplam 8,34 saniye sürmüştür.

### 4.4. Tahmin Fonksiyonu

predict_ml fonksiyonu tek bir ağ bağlantısı için tahmin
gerçekleştirmektedir.

Gelen kayıtta:

- Altı özelliğin de bulunması
- Değerlerin sayısal olması
- Değerlerin negatif olmaması
- Değerlerin sonlu olması
- STTL değerinin 255'i geçmemesi

kontrol edilmektedir.

Modelin saldırı sınıfına ait olasılığı predict_proba
fonksiyonuyla hesaplanmaktadır.

```text
P(ATTACK) >= 0.5 : ATTACK
P(ATTACK) < 0.5  : NORMAL
```

Bu karar ile saldırı olasılığı hibrit sisteme iletilmektedir.

---

## 5. Overfitting Kontrolü

İlgili dosya: `src/explain.py`

Modelin eğitim verisini ezberleme durumunu incelemek için
train ve validation F1 değerleri karşılaştırılmıştır.

$$Fark=F1_{train}-F1_{validation}$$

### 5.1. Train ve Validation Karşılaştırması

| Model | Train F1 | Validation F1 | Fark |
|---|---:|---:|---:|
| Logistic Regression | 0,8916 | 0,8931 | -0,0015 |
| Decision Tree | 0,9614 | 0,9577 | 0,0037 |
| Random Forest | 0,9627 | 0,9600 | 0,0027 |

Farkların mutlak değerleri 0,004'ün altındadır.

Bu sonuçlar seçilen veri bölünmesinde belirgin bir
overfitting görülmediğini desteklemektedir.

Logistic Regression modelindeki negatif fark, validation
performansının eğitim performansından biraz daha yüksek
olduğunu göstermektedir.

Ancak düşük fark tek başına modelin bütün yeni veri
kümelerinde başarılı olacağını garanti etmez.

### 5.2. Decision Tree Max Depth Deneyi

| Max Depth | Train F1 | Validation F1 | Fark |
|---|---:|---:|---:|
| 2 | 0,9445 | 0,9457 | -0,0012 |
| 4 | 0,9473 | 0,9483 | -0,0010 |
| 6 | 0,9526 | 0,9527 | -0,0001 |
| 8 | 0,9553 | 0,9551 | 0,0002 |
| 10 | 0,9568 | 0,9561 | 0,0007 |
| 15 | 0,9614 | 0,9577 | 0,0037 |
| 20 | 0,9703 | 0,9581 | 0,0122 |
| Sınırsız | 0,9920 | 0,9556 | 0,0364 |

![Maksimum derinlik deneyi](../output/visualizations/derinlik_deneyi.png)

20 derinliği, 15 derinliğine göre validation F1 skorunu
yalnızca 0,04 yüzde puan artırmıştır.

Ancak train ve validation arasındaki fark büyümüştür.

Sınırsız derinlikte train F1 skoru %99,20'ye çıkmış,
validation F1 skoru ise düşmüştür.

Bu nedenle performans ve overfitting arasında dengeli
bir sonuç sağlayan max_depth=15 tercih edilmiştir.

Karar test sonuçlarına bakılmadan verilmiştir.

---

## 6. Açıklanabilir Yapay Zekâ (XAI)

İlgili dosya: `src/explain.py`

### 6.1. Random Forest Feature Importance

| Sıra | Özellik | Önem değeri | Önem yüzdesi |
|---|---|---:|---:|
| 1 | sttl | 0,4725 | %47,25 |
| 2 | dur | 0,1732 | %17,32 |
| 3 | sbytes | 0,1330 | %13,30 |
| 4 | dbytes | 0,1002 | %10,02 |
| 5 | dpkts | 0,0781 | %7,81 |
| 6 | spkts | 0,0430 | %4,30 |

![Feature Importance](../output/visualizations/feature_importance.png)

Feature Importance analizi sonucunda en önemli özelliğin
sttl olduğu belirlenmiştir.

EDA medyanlarına göre saldırı kayıtlarının sttl değeri 254,
normal kayıtların sttl değeri ise 31'dir.

Bu farklılık modelin sttl özelliğine yüksek önem vermesinin
olası bir nedenidir.

Feature Importance neden-sonuç ilişkisini kanıtlamaz.
Model, saldırı davranışlarının yanı sıra veri setinin
toplandığı ağ ortamına özgü ilişkileri de öğrenmiş olabilir.

### 6.2. Decision Tree Karar Yolu

Decision Tree modelinin bir kayıt için hangi soruları
sorduğu incelenmiştir.

Önceki validation denemesinde kullanılan örnek kayıt:

| Özellik | Değer |
|---|---:|
| dur | 1,96 |
| sbytes | 864 |
| dbytes | 1754 |
| spkts | 10 |
| dpkts | 10 |
| sttl | 254 |

Gerçek sınıf: ATTACK

Decision Tree tahmini: ATTACK

İlk karar koşulu:

```text
sttl = 254 > 61
```

Model daha sonra sbytes, dbytes ve dur gibi özellikleri
kontrol ederek karar vermiştir.

### 6.3. Logistic Regression Özellik Katkıları

Özelliklerin karar skoruna yaptığı katkılar hesaplanmıştır.

$$Katki_i=w_i\times x_i$$

Önceki validation örneğinde öne çıkan katkılar:

| Özellik | Katkı | Yön |
|---|---:|---|
| sttl | +1,16 | ATTACK |
| spkts | +0,36 | ATTACK |
| sbytes | -0,31 | NORMAL |

Pozitif katkı saldırı yönünde, negatif katkı normal sınıf
yönünde etki etmektedir.

### 6.4. False Positive ve False Negative

ML modellerinin yanlış tahmin ettiği kayıtlar belirlenmiştir.

- FP: Normal kaydın saldırı olarak tahmin edilmesi
- FN: Saldırı kaydının normal olarak tahmin edilmesi

Nihai değerlendirmede her ML modeli için bir FP ve bir FN
örneği kaydedilmiştir.

Ayrıca test kümesindeki bir NORMAL ve bir ATTACK kaydının
tekil açıklaması metrics.json dosyasına eklenmiştir.

İlgili dosyalar:

- [NORMAL karar yolu](../output/visualizations/karar_yolu_NORMAL.csv)
- [ATTACK karar yolu](../output/visualizations/karar_yolu_ATTACK.csv)
- [NORMAL özellik katkıları](../output/visualizations/logistic_katki_NORMAL.csv)
- [ATTACK özellik katkıları](../output/visualizations/logistic_katki_ATTACK.csv)
- [FP ve FN örnekleri](../output/visualizations/fp_fn_ornekleri.csv)

---

## 7. Makine Öğrenmesi Testleri

İlgili dosya: `tests/test_ml.py`

Çalıştırma komutu:

```powershell
python -m pytest tests/test_ml.py -v
```

| Test | Beklenen sonuç | Gerçekleşen |
|---|---|---|
| test_leakage_columns_are_not_features | Veri sızıntısının engellenmesi | PASSED |
| test_preprocessing_output_is_numeric_and_has_no_nan | Altı sütunlu ve eksik değersiz çıktı | PASSED |
| test_three_models_train_and_predict | Üç modelin tahmin üretebilmesi | PASSED |
| test_compute_metrics_known_values | Accuracy, Precision, Recall, F1 ve FPR değerlerinin doğru hesaplanması | PASSED |
| test_find_false_positive_and_false_negative | Hatalı kayıtların doğru bulunması | PASSED |
| test_saved_model_reloads_and_predicts | Kaydedilmiş modelin aynı tahmini üretebilmesi | PASSED |
| test_invalid_record_raises_value_error | Geçersiz girdilerde ValueError oluşması | PASSED |
| test_duplicate_features | Tekrarlanan özelliklerin engellenmesi | PASSED |
| test_invalid_sttl | 255 üzerindeki STTL değerinin reddedilmesi | PASSED |
| test_invalid_class_label | Geçersiz sınıf etiketlerinin reddedilmesi | PASSED |
| test_error_record_length | Veri ve etiket uzunluklarının kontrol edilmesi | PASSED |
| test_negative_example_count | Negatif örnek sayısının reddedilmesi | PASSED |

Sonuç: 12 ML testi başarılı.

### Genel Proje Testleri

| Test grubu | Başarılı | Başarısız |
|---|---:|---:|
| ML testleri | 12 | 0 |
| Kural, hibrit ve API testleri | 9 | 0 |
| Toplam | 21 | 0 |

Son genel test çıktısı:

```text
21 passed, 1 warning in 3.08s
```

Alınan uyarı kütüphane uyumluluğu ile ilgilidir.
Herhangi bir test başarısız olmamıştır.

---

## 8. Çalıştırma Sırası

### Veri analizi

```powershell
python -m src.eda
```

### Model eğitimi

```powershell
python -m src.train
```

### Kural ve hibrit tahminleri

```powershell
python -m src.rule_hybrid_predictions
```

### Nihai test değerlendirmesi

```powershell
python -m src.final_evaluation
```

### Grafik ve tablo oluşturma

```powershell
python -m src.visualize_results
```

### Genel testler

```powershell
python -m pytest -v
```

### API

Birinci terminal:

```powershell
python -m uvicorn src.api:app
```

### Streamlit arayüzü

İkinci terminal:

```powershell
python -m streamlit run src/arayuz.py
```

Model seçimi ve parametre belirleme işlemleri test seti
kullanılmadan gerçekleştirilmiştir.

Test verisi nihai performans değerlendirmesinde kullanılmıştır.
Teknik kontroller sırasında değerlendirme yeniden çalıştırılmış,
ancak test sonuçlarına göre model parametreleri veya kural
eşikleri değiştirilmemiştir.

---

## 9. Bilinen Sınırlılıklar (ML)

- Yalnızca altı sayısal özellik kullanılmıştır.
- proto, service ve state gibi kategorik özellikler kullanılmamıştır.
- Train ve test veri dağılımları farklıdır.
- Test performansları validation performanslarından düşük çıkmıştır.
- Ön veri incelemesinde eğitim CSV dosyasında id hariç
  67.601 tekrarlanan satır bulunduğu belirtilmiştir.
- Benzer veya tekrarlanan kayıtların train ve validation
  kümelerinde bulunması validation sonuçlarının iyimser
  olmasına neden olabilir.
- Aynı giriş özelliklerine sahip ancak farklı sınıf etiketli
  kayıtların tamamının deterministik bir model tarafından
  doğru sınıflandırılması mümkün değildir.
- Yalnızca NORMAL ve ATTACK sınıflandırması yapılmaktadır.
- Saldırı türü tahmin edilmemektedir.
- Saldırı olasılıkları ayrıca kalibre edilmemiştir.
- Farklı karar eşikleri optimize edilmemiştir.
- Farklı ağ ortamlarında aynı başarı garanti edilemez.

---

## 10. Nihai Test Sonuçları

İlgili dosya: `src/final_evaluation.py`

82.332 test kaydı üzerinde altı yaklaşım değerlendirilmiştir.

| Yaklaşım | Accuracy | Precision | Recall | F1 | FPR | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rule-Based | 0,7476 | 0,8516 | 0,6559 | 0,7410 | 0,1401 | 5.183 | 15.598 |
| Logistic Regression | 0,7485 | 0,7241 | 0,8776 | 0,7935 | 0,4096 | 15.157 | 5.547 |
| Decision Tree | 0,8784 | 0,8371 | 0,9673 | 0,8975 | 0,2306 | 8.532 | 1.481 |
| Random Forest | 0,8469 | 0,7896 | 0,9843 | 0,8762 | 0,3214 | 11.893 | 712 |
| Hybrid OR | 0,8183 | 0,7566 | 0,9878 | 0,8569 | 0,3895 | 14.410 | 551 |
| Hybrid AND | 0,7762 | 0,9173 | 0,6524 | 0,7625 | 0,0721 | 2.666 | 15.759 |

![Test performansı](../output/visualizations/test_performans_karsilastirma.png)

### Sonuçların Yorumlanması

- Random Forest validation kümesinde en yüksek F1 skoru
  olan %96,00 değerini elde etmiştir.
- Test kümesinde en yüksek F1 skoru Decision Tree
  modeline aittir: %89,75.
- Hybrid OR en yüksek Recall değerini elde etmiştir: %98,78.
- Hybrid AND en düşük FPR değerini elde etmiştir: %7,21.
- Hybrid OR yalnızca 551 saldırıyı kaçırmıştır.
- Canlı tahmin sisteminde Hybrid OR kullanılmaktadır.

Hybrid OR, Random Forest'a göre 161 ek saldırı yakalamış
ancak 2.517 ek yanlış alarm üretmiştir.

Hibrit sistemin bütün metriklerde daha başarılı olduğu
söylenemez. Saldırı yakalama ve yanlış alarm oranları
birlikte değerlendirilmelidir.

---

## 11. Hibrit Sistem ile ML Entegrasyonu

ML tarafında eğitilen ve kaydedilen Random Forest modeli,
Rana'nın geliştirdiği kural tabanlı sistem ile birleştirilmiştir.

```text
          Ağ bağlantısı
                |
        Altı giriş özelliği
                |
      ---------------------
      |                   |
Kural tabanlı         Random Forest
      |                   |
 Kural kararı          ML kararı
      |                   |
      ---------------------
                |
          Hibrit motor
                |
          NORMAL / ATTACK
```

### Hybrid OR

$$Hybrid_{OR}=Rule\lor ML$$

### Hybrid AND

$$Hybrid_{AND}=Rule\land ML$$

| Kural | ML | OR | AND |
|---|---|---|---|
| NORMAL | NORMAL | NORMAL | NORMAL |
| NORMAL | ATTACK | ATTACK | NORMAL |
| ATTACK | NORMAL | ATTACK | NORMAL |
| ATTACK | ATTACK | ATTACK | ATTACK |

OR yaklaşımı saldırı kaçırma sayısını azaltmayı,
AND yaklaşımı ise yanlış alarm sayısını azaltmayı amaçlamaktadır.

---

## 12. Grafik ve Tablo Çalışmaları

İlgili dosya: `src/visualize_results.py`

Deney sonuçlarından otomatik olarak grafik ve tablo
oluşturulması sağlanmıştır.

Hazırlanan çıktılar:

- Veri seti dağılımları
- Eksik değer tabloları
- Özellik medyanları
- Validation ve test karşılaştırmaları
- Accuracy, Precision, Recall, F1 ve FPR grafikleri
- Confusion Matrix grafikleri
- Overfitting kontrolü
- Maksimum derinlik deneyi
- Feature Importance
- Logistic Regression özellik katkıları
- Decision Tree karar yolları
- FP ve FN analizleri
- R1 ve R2 kural karşılaştırmaları
- Hibrit OR ve AND karşılaştırmaları
- Metrik formülleri ve örnek hesaplamalar

Toplam çıktı sayısı:

| Dosya türü | Sayı |
|---|---:|
| PNG | 71 |
| CSV | 18 |
| Toplam | 89 |

[Tüm grafikler ve tablolar](../output/visualizations/)

---

## 13. Kullanıcı Arayüzü

İlgili dosya: `src/arayuz.py`

Mevcut Streamlit arayüzü sadeleştirilmiş ve beş bölüm
halinde düzenlenmiştir.

1. Saldırı Tespiti
2. Veri Seti ve Ön İşleme
3. Model Performansları
4. Model Deneyleri ve XAI
5. Kural ve Hibrit Sistem

Model performansları ve deney sonuçları oluşturulan
grafik ve tablolardan okunmaktadır.

API, kural tabanlı sistem ve hibrit motorun mevcut
çalışma mantığı korunmuştur.

### Demo Sonuçları

| Kontrol | ATTACK örneği | NORMAL örneği |
|---|---|---|
| Kural kararı | ATTACK | NORMAL |
| ML kararı | ATTACK | NORMAL |
| ML saldırı olasılığı | %99,97 | %2,00 |
| Hibrit karar | ATTACK | NORMAL |
| Demo durumu | Başarılı | Başarılı |

---

## 14. Yerel Geliştirme Denemeleri

Geliştirme sırasında deneme.py dosyası kullanılarak
küçük ölçekli kontroller gerçekleştirilmiştir.

- Veri seti boyutlarının kontrol edilmesi
- Ön işleme çıktısının incelenmesi
- Metriklerin küçük örneklerle doğrulanması
- ATTACK ve NORMAL tahminleri
- Overfitting kontrolü
- Maksimum derinlik deneyi
- Feature Importance analizi
- FP ve FN kayıtlarının bulunması
- Confusion Matrix çizimi

deneme.py yerel geliştirme amaçlı kullanılmıştır.
Projenin çalıştırılması için gerekli değildir.

---

## 15. Yapay Zekâ Kullanımı

ML modüllerinin ilk kod iskeleti ve açıklamalarının
hazırlanmasında Claude (Anthropic) desteğinden yararlanılmıştır.

Kodların hazırlanması, açıklanması, düzenlenmesi,
testlerin geliştirilmesi, görselleştirme, arayüz düzenleme
ve dokümantasyon çalışmalarında ChatGPT desteğinden
kapsamlı olarak yararlanılmıştır.

Kodlar proje ortamında çalıştırılmış, deney sonuçları
elde edilmiş ve yazılım testleri gerçekleştirilmiştir.

---

## 16. Genel Sonuç

Makine öğrenmesi tarafında üç farklı model eğitilmiş
ve validation sonuçlarına göre Random Forest seçilmiştir.

Modelin performansı metrikler, overfitting kontrolü,
maksimum derinlik deneyi ve açıklanabilirlik yöntemleri
kullanılarak incelenmiştir.

Seçilen model kural tabanlı sistem ile birleştirilerek
hibrit saldırı tespit sistemi oluşturulmuştur.

Nihai test sonuçları, farklı yaklaşımların saldırı tespiti
ve yanlış alarm oranları açısından farklı avantajlara
sahip olduğunu göstermiştir.

Projenin tamamına ilişkin ayrıntılı dokümantasyon:

[README.md](../README.md)