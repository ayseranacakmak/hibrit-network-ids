# Hibrit Network IDS

## 1. Projenin Amacı

Bu projede ağ bağlantılarının normal veya saldırı içerikli
olduğunu belirleyen hibrit bir saldırı tespit sistemi geliştirilmiştir.

IDS (Intrusion Detection System), Türkçede Saldırı Tespit Sistemi
anlamına gelmektedir.

Projede iki farklı saldırı tespit yaklaşımı kullanılmıştır:

- Kural tabanlı saldırı tespiti
- Makine öğrenmesi tabanlı saldırı tespiti

Bu iki yaklaşımın sonuçları OR ve AND mantığı kullanılarak
birleştirilmiştir.

Projenin amacı farklı saldırı tespit yöntemlerinin performanslarını
karşılaştırmak, saldırı kaçırma ve yanlış alarm oranlarını incelemek
ve hibrit bir karar mekanizması oluşturmaktır.

Sınıf etiketleri:

- NORMAL (0): Normal ağ bağlantısı
- ATTACK (1): Saldırı içerikli ağ bağlantısı

---

## 2. Görev Paylaşımı

Projenin ilk sürümü Hatice ve Rana tarafından ortak olarak
geliştirilmiştir.

### Rana'nın Çalışmaları

- UNSW-NB15 veri setinin hazırlanması
- CSV dosyalarının okunması
- Train, validation ve test kümelerinin oluşturulması
- Keşifsel veri analizi (EDA)
- Normal ve saldırı kayıtlarının karşılaştırılması
- Kural tabanlı sistemin geliştirilmesi
- R1 ve R2 kurallarının denenmesi
- Hibrit OR ve AND karar mekanizmasının oluşturulması
- FastAPI ile API geliştirilmesi
- İlk Streamlit arayüzünün oluşturulması
- Kural, hibrit sistem ve API testlerinin yazılması

### Hatice'nin Çalışmaları

- Veri ön işleme
- Veri sızıntısı ve tekrarlanan özellik kontrolü
- Eksik değer yönetimi
- Özelliklerin ölçeklendirilmesi
- ColumnTransformer ve Pipeline oluşturulması
- Logistic Regression, Decision Tree ve Random Forest modellerinin eğitilmesi
- Performans metriklerinin hesaplanması
- Validation sonuçlarına göre model seçimi
- Overfitting kontrolü
- Maksimum derinlik deneyi
- Joblib ile model kaydetme ve yükleme
- ML tahmin fonksiyonunun oluşturulması
- Feature Importance analizi
- Açıklanabilir yapay zekâ (XAI)
- False Positive ve False Negative analizi
- Altı yaklaşımın nihai test değerlendirmesi
- Makine öğrenmesi testlerinin geliştirilmesi
- Deney grafiklerinin ve tablolarının oluşturulması
- Streamlit arayüzünün düzenlenmesi
- Proje dokümantasyonunun hazırlanması

---

## 3. Kullanılan Teknolojiler

| Teknoloji | Kullanım amacı |
|---|---|
| Python | Projenin geliştirilmesi |
| Pandas | Veri okuma, analiz ve düzenleme |
| NumPy | Sayısal ve mantıksal işlemler |
| Scikit-learn | Makine öğrenmesi ve veri ön işleme |
| Matplotlib | Grafik ve tablo oluşturma |
| Joblib | Eğitilmiş modelleri kaydetme ve yükleme |
| FastAPI | REST API oluşturma |
| Uvicorn | API sunucusunu çalıştırma |
| Streamlit | Kullanıcı arayüzü |
| Requests | Arayüz ile API arasındaki iletişim |
| Pytest | Yazılım testleri |
| Git ve GitHub | Sürüm kontrolü |
| JSON | Deney sonuçlarının saklanması |
| CSV | Veri seti ve karşılaştırma tabloları |

---

## 4. Veri Seti

Projede UNSW-NB15 ağ saldırısı veri seti kullanılmıştır.

Kullanılan dosyalar:

- UNSW_NB15_training-set.csv
- UNSW_NB15_testing-set.csv

Orijinal eğitim veri setinin %80'i train, %20'si validation
olarak ayrılmıştır. Orijinal test dosyası ayrı tutulmuştur.

Veri bölme işlemlerinde random_state=42 kullanılmıştır.
Stratify sayesinde train ve validation kümelerindeki sınıf
oranları korunmuştur.

### 4.1. Veri Dağılımı

| Veri kümesi | NORMAL | ATTACK | Toplam |
|---|---:|---:|---:|
| Train | 44.800 | 95.472 | 140.272 |
| Validation | 11.200 | 23.869 | 35.069 |
| Test | 37.000 | 45.332 | 82.332 |
| **Toplam** | **93.000** | **164.673** | **257.673** |

![Veri dağılımı](output/visualizations/veri_seti_dagilim_grafigi.png)

- Train: Modellerin eğitilmesinde kullanılmıştır.
- Validation: Model karşılaştırması ve seçiminde kullanılmıştır.
- Test: Nihai model performansının ölçülmesinde kullanılmıştır.

### 4.2. Kullanılan Özellikler

Projede altı sayısal özellik kullanılmıştır.

| Özellik | Açıklama |
|---|---|
| dur | Ağ bağlantısının saniye cinsinden süresi |
| sbytes | Kaynaktan hedefe gönderilen bayt miktarı |
| dbytes | Hedeften kaynağa gönderilen bayt miktarı |
| spkts | Kaynaktan hedefe gönderilen paket sayısı |
| dpkts | Hedeften kaynağa gönderilen paket sayısı |
| sttl | Kaynak paketlerinin Time To Live değeri |

Bu özellikler bağlantı süresi, veri miktarı, paket sayısı ve
TTL bilgisi gibi temel ağ trafiği davranışlarını temsil etmektedir.

Altı özellik kullanılması hem model girişlerini sade tutmakta
hem de kural tabanlı sistem ile ML sisteminin ortak özellikler
üzerinden çalışmasını sağlamaktadır.

### 4.3. Hedef Değişken

Modelin tahmin etmeye çalıştığı değişken label sütunudur.

- label = 0: NORMAL
- label = 1: ATTACK

---

## 5. Keşifsel Veri Analizi (EDA)

İlgili dosya: `src/eda.py`

Veri setini anlamak ve saldırı kayıtlarındaki ortak özellikleri
belirlemek amacıyla keşifsel veri analizi yapılmıştır.

Gerçekleştirilen işlemler:

- Veri setinin satır ve sütun sayılarının incelenmesi
- Veri tiplerinin kontrol edilmesi
- Eksik değerlerin belirlenmesi
- Normal ve saldırı kayıtlarının sayılması
- Sınıf oranlarının hesaplanması
- Saldırı türlerinin incelenmesi
- En sık kullanılan protokollerin incelenmesi
- Normal ve saldırı kayıtlarının özellik medyanlarının karşılaştırılması
- dbytes=0 olan bağlantıların incelenmesi
- Normal ve saldırı kayıtlarındaki sttl değerlerinin karşılaştırılması

EDA sonuçlarından yararlanılarak kural tabanlı sistem
geliştirilmiştir.

İlgili tablolar:

- [Eksik değer tablosu](output/visualizations/eksik_deger_tablosu.csv)
- [Özellik medyanları](output/visualizations/feature_medyanlari.csv)
- [Veri dağılımı](output/visualizations/veri_seti_dagilimi.csv)

---

## 6. Veri Ön İşleme

İlgili dosya: `src/preprocessing.py`

Verilerin makine öğrenmesi modellerinin kullanabileceği
bir formata getirilmesi amacıyla ön işleme yapılmıştır.

### 6.1. Veri Sızıntısı Kontrolü

Aşağıdaki sütunlar modelin giriş özelliklerine dahil edilmemiştir:

- id
- label
- attack_cat

label hedef değişkendir. attack_cat ise saldırı türü hakkında
doğrudan bilgi içermektedir.

Bu sütunların model girdisi olarak kullanılması yanıltıcı
performans sonuçlarına neden olabilir.

Ayrıca aynı özelliğin birden fazla kez kullanılmasını engelleyen
tekrarlanan özellik kontrolü eklenmiştir.

### 6.2. Eksik Değer Yönetimi

Eksik sayısal değerler SimpleImputer kullanılarak yönetilmiştir.

```python
SimpleImputer(strategy="median")
```

Eksik değerler eğitim verisinden hesaplanan medyan değerlerle
doldurulmaktadır.

### 6.3. Ölçeklendirme

Logistic Regression modelinde StandardScaler kullanılmıştır.

Standartlaştırma formülü:

$$z=\frac{x-\mu}{\sigma}$$

- x: Özelliğin mevcut değeri
- μ: Eğitim verisinin ortalaması
- σ: Eğitim verisinin standart sapması

Decision Tree ve Random Forest modelleri eşik değerlerine göre
çalıştıkları için ölçeklendirme kullanılmamıştır.

### 6.4. Kategorik Özellikler

Mevcut altı özelliğin tamamı sayısaldır.

İleride kategorik özellik kullanılabilmesi için OneHotEncoder
altyapısı hazırlanmıştır. Mevcut deneylerde aktif olarak
kullanılmamıştır.

### 6.5. Pipeline

ColumnTransformer ile seçilen sütunlara uygun ön işleme
uygulanmaktadır.

Pipeline ile ön işleme ve makine öğrenmesi modeli tek bir
yapı içerisinde birleştirilmiştir.

```text
Ham veri
    |
Eksik değer yönetimi
    |
Gerekirse ölçeklendirme
    |
Makine öğrenmesi modeli
    |
Tahmin
```

Ön işleme parametreleri ve modeller yalnızca train verisi
üzerinde fit edilmiştir.

---

## 7. Kural Tabanlı Saldırı Tespit Sistemi

İlgili dosya: `src/rules.py`

Kural tabanlı sistem EDA sırasında gözlemlenen ağ trafiği
davranışlarından yararlanarak geliştirilmiştir.

### 7.1. R1 Kuralı

```python
dbytes == 0 and sttl in (254, 62)
```

Hedef tarafından cevap dönmemesi ve kaynak TTL değerinin
254 veya 62 olması durumunda bağlantı ATTACK olarak
değerlendirilmektedir.

Matematiksel gösterimi:

$$R1=(dbytes=0)\land(sttl=254\lor sttl=62)$$

Koşul sağlanmazsa kural tabanlı sistem NORMAL kararı verir.

### 7.2. R2 Kuralı

Deneme amacıyla ikinci bir kural oluşturulmuştur.

```python
dur < 0.01 and spkts <= 2 and dbytes == 0
```

Bu kural kısa süreli, az paket gönderen ve cevap dönmeyen
bağlantıları saldırı olarak değerlendirmektedir.

### 7.3. R1 ve R2 Validation Sonuçları

| Metrik | R1 | R2 |
|---|---:|---:|
| Accuracy | %73,95 | %70,79 |
| Precision | %95,68 | %92,55 |
| Recall | %64,64 | %62,08 |
| F1 | %77,16 | %74,31 |
| FPR | %6,21 | %10,64 |
| FP | 696 | 1.192 |
| FN | 8.439 | 9.051 |

R1 kuralı R2'ye göre daha yüksek F1 ve daha düşük FPR
elde etmiştir.

Bu nedenle mevcut sistemde R1 kullanılmaktadır.

---

## 8. Makine Öğrenmesi Modelleri

İlgili dosyalar:

- `src/models.py`
- `src/train.py`

Projemiz denetimli öğrenmeye dayalı bir ikili sınıflandırma
problemidir.

Üç farklı algoritma aynı eğitim verileriyle eğitilmiş ve
validation kümesinde karşılaştırılmıştır.

### 8.1. Logistic Regression

Logistic Regression, özelliklerin katsayılarını öğrenerek
bir kaydın saldırı sınıfına ait olma olasılığını hesaplamaktadır.

Matematiksel skor:

$$z=b+w_1x_1+w_2x_2+\cdots+w_6x_6$$

Sigmoid fonksiyonu:

$$P(ATTACK)=\frac{1}{1+e^{-z}}$$

Kullanılan model:

```python
LogisticRegression(
    max_iter=1000,
    random_state=42
)
```

- max_iter: Maksimum optimizasyon iterasyonu
- random_state: Rastgelelik kullanılan işlemlerin tekrarlanabilirliği

Bu algoritmada StandardScaler kullanılmıştır.

Logistic Regression daha basit bir sınıflandırma modeli
olarak diğer algoritmalarla karşılaştırılmıştır.

### 8.2. Decision Tree

Decision Tree, veri setini özelliklere ve eşik değerlerine
göre bölerek sınıflandırma yapmaktadır.

Model en uygun bölmeleri eğitim verilerinden öğrenir.

Varsayılan Gini safsızlığı formülü:

$$Gini=1-\sum_{i=1}^{k}p_i^2$$

Kullanılan model:

```python
DecisionTreeClassifier(
    max_depth=15,
    random_state=42
)
```

Maksimum derinlik 15 ile sınırlandırılmıştır.

Karar ağacının tercih edilme nedenlerinden biri modelin
verdiği kararların adım adım açıklanabilir olmasıdır.

### 8.3. Random Forest

Random Forest, birden fazla karar ağacının sonuçlarını
birleştiren bir topluluk öğrenmesi algoritmasıdır.

Karar ağaçları rastgele eğitim örnekleri ve özellik alt
kümeleri kullanılarak oluşturulur.

Ağaçların sınıf olasılıkları ortalanarak tahmin yapılır.

$$P(ATTACK)=\frac{1}{N}\sum_{i=1}^{N}P_i(ATTACK)$$

Kullanılan model:

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
```

| Parametre | Açıklama |
|---|---|
| n_estimators=100 | 100 karar ağacı oluşturur |
| max_depth=15 | Her ağacın maksimum derinliğini sınırlar |
| random_state=42 | Deneylerin tekrarlanabilirliğini sağlar |
| n_jobs=-1 | Kullanılabilir işlemci kaynaklarından yararlanır |

### 8.4. Karar Eşiği

ML tahmin fonksiyonunda 0,5 karar eşiği kullanılmaktadır.

```text
Saldırı olasılığı >= 0.5 : ATTACK
Saldırı olasılığı < 0.5  : NORMAL
```

0,5 temel ikili sınıflandırma eşiği olarak kullanılmıştır.
Farklı karar eşikleri için optimizasyon yapılmamıştır.

---

## 9. Performans Metrikleri

İlgili dosya: `src/evaluation.py`

Projede ATTACK pozitif sınıf olarak belirlenmiştir.

### 9.1. Confusion Matrix

| Gerçek / Tahmin | NORMAL | ATTACK |
|---|---|---|
| NORMAL | TN | FP |
| ATTACK | FN | TP |

- TP: Saldırının doğru tespit edilmesi
- TN: Normal kaydın doğru tespit edilmesi
- FP: Normal kaydın yanlışlıkla saldırı olarak değerlendirilmesi
- FN: Saldırı kaydının yanlışlıkla normal olarak değerlendirilmesi

### 9.2. Accuracy

Toplam doğru tahmin oranıdır.

$$Accuracy=\frac{TP+TN}{TP+TN+FP+FN}$$

### 9.3. Precision

Saldırı olarak tahmin edilen kayıtların ne kadarının
gerçekten saldırı olduğunu gösterir.

$$Precision=\frac{TP}{TP+FP}$$

### 9.4. Recall

Gerçek saldırıların ne kadarının tespit edildiğini gösterir.

$$Recall=\frac{TP}{TP+FN}$$

### 9.5. F1-Score

Precision ve Recall değerlerinin harmonik ortalamasıdır.

$$F1=2\times\frac{Precision\times Recall}{Precision+Recall}$$

Confusion Matrix değerleriyle de hesaplanabilir.

$$F1=\frac{2TP}{2TP+FP+FN}$$

Model seçiminde temel ölçüt olarak F1 skoru kullanılmıştır.

### 9.6. False Positive Rate (FPR)

Normal kayıtların ne kadarının yanlışlıkla saldırı olarak
değerlendirildiğini gösterir.

$$FPR=\frac{FP}{FP+TN}$$

### 9.7. Gerçek Verilerle Metrik Hesaplaması

Random Forest modelinin test kayıtları:

| Değer | Sonuç |
|---|---:|
| TP | 44.620 |
| TN | 25.107 |
| FP | 11.893 |
| FN | 712 |
| Toplam | 82.332 |

| Metrik | Hesaplama | Sonuç |
|---|---|---:|
| Accuracy | (44620 + 25107) / 82332 | %84,69 |
| Precision | 44620 / (44620 + 11893) | %78,96 |
| Recall | 44620 / (44620 + 712) | %98,43 |
| F1 | (2 × 44620) / (2 × 44620 + 11893 + 712) | %87,62 |
| FPR | 11893 / (11893 + 25107) | %32,14 |

---

## 10. Model Eğitimi ve Validation Sonuçları

Üç model 140.272 eğitim kaydı ve altı giriş özelliği
kullanılarak eğitilmiştir.

35.069 validation kaydı üzerinde performansları
karşılaştırılmıştır.

| Model | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | %85,63 | %90,47 | %88,18 | %89,31 | %19,80 |
| Decision Tree | %94,20 | %95,16 | %96,38 | %95,77 | %10,46 |
| Random Forest | %94,42 | %93,75 | %98,36 | %96,00 | %13,96 |

![Validation F1](output/visualizations/validation_f1.png)

### FP ve FN Karşılaştırması

| Model | Yanlış alarm (FP) | Kaçırılan saldırı (FN) |
|---|---:|---:|
| Logistic Regression | 2.218 | 2.822 |
| Decision Tree | 1.171 | 863 |
| Random Forest | 1.564 | 392 |

### Model Seçimi

Model seçiminde aşağıdaki sıralama kullanılmıştır:

1. En yüksek F1 skoru
2. F1 eşitse en yüksek Recall
3. Recall eşitse en düşük FPR

Random Forest %96,00 F1 ve %98,36 Recall değerleriyle
validation kümesinde seçilen model olmuştur.

Model seçimi sırasında test sonuçları kullanılmamıştır.

---

## 11. Overfitting Kontrolü

İlgili dosya: `src/explain.py`

Overfitting, modelin eğitim verilerini fazla öğrenmesi ve yeni
veriler üzerindeki genelleme performansının düşmesi durumudur.

Train ve validation F1 skorları karşılaştırılarak
overfitting kontrolü yapılmıştır.

$$Gap=F1_{train}-F1_{validation}$$

| Model | Train F1 | Validation F1 | Fark (yüzde puan) |
|---|---:|---:|---:|
| Logistic Regression | %89,16 | %89,31 | -0,15 |
| Decision Tree | %96,14 | %95,77 | 0,37 |
| Random Forest | %96,27 | %96,00 | 0,27 |

Eğitim ve validation sonuçları arasındaki farkların düşük
olması, ilgili veri bölünmesinde belirgin bir overfitting
gözlenmediğini desteklemektedir.

Logistic Regression modelindeki negatif fark, validation
performansının eğitim performansından biraz daha yüksek
olduğunu göstermektedir.

[Overfitting karşılaştırma grafiği](output/visualizations/overfitting_karsilastirma.png)

---

## 12. Maksimum Derinlik Deneyi

Decision Tree modelinde sekiz farklı maksimum derinlik
değeri denenmiştir.

| Max Depth | Train F1 | Validation F1 | Fark (yüzde puan) |
|---|---:|---:|---:|
| 2 | %94,45 | %94,57 | -0,12 |
| 4 | %94,73 | %94,83 | -0,10 |
| 6 | %95,26 | %95,27 | -0,01 |
| 8 | %95,53 | %95,51 | 0,02 |
| 10 | %95,68 | %95,61 | 0,07 |
| 15 | %96,14 | %95,77 | 0,37 |
| 20 | %97,03 | %95,81 | 1,22 |
| None | %99,20 | %95,56 | 3,64 |

![Derinlik deneyi](output/visualizations/derinlik_deneyi.png)

20 derinliği, 15 derinliğine göre validation F1 skorunu
yalnızca 0,04 yüzde puan artırmıştır.

Buna karşılık train ve validation arasındaki fark
0,37'den 1,22 yüzde puana yükselmiştir.

Bu nedenle performans ve overfitting arasında daha dengeli
olan 15 derinliği tercih edilmiştir.

Sınırsız derinlikte train F1 skoru %99,20'ye çıkmasına
rağmen validation performansı düşmüştür.

---

## 13. Model Kaydetme ve Yükleme

Eğitilmiş modeller Joblib kullanılarak kaydedilmiştir.

```python
joblib.dump(...)
joblib.load(...)
```

| Dosya | İçerik |
|---|---|
| best_model.joblib | Seçilen model ve ön işleme pipeline'ı |
| all_models.joblib | Üç eğitilmiş model |
| validation_results.json | Validation ve deney sonuçları |
| metrics.json | Nihai değerlendirme sonuçları |

Son eğitim çalıştırmasında:

- Seçilen model: Random Forest
- Model boyutu: Yaklaşık 3,2 MB
- Eğitim, deney ve kayıt süresi: 8,34 saniye

Kaydedilen model sayesinde her tahmin isteğinde tekrar
model eğitilmesine ihtiyaç duyulmamaktadır.

İşlem süresi kullanılan bilgisayarın donanımına göre değişebilir.

---

## 14. Açıklanabilir Yapay Zekâ (XAI)

XAI (Explainable Artificial Intelligence), modelin verdiği
kararların anlaşılmasını sağlayan yöntemleri ifade etmektedir.

### 14.1. Feature Importance

Random Forest modelinin özellik önem değerleri hesaplanmıştır.

| Özellik | Önem oranı |
|---|---:|
| sttl | %47,25 |
| dur | %17,32 |
| sbytes | %13,30 |
| dbytes | %10,02 |
| dpkts | %7,81 |
| spkts | %4,30 |

![Feature Importance](output/visualizations/feature_importance.png)

Modelde en yüksek önem değerine sahip özellik sttl olmuştur.

Bu sonuç sttl özelliğinin model tarafından yapılan bölmelerde
önemli olduğunu göstermektedir. Tek başına saldırının nedeni
olduğunu kanıtlamamaktadır.

### 14.2. Decision Tree Karar Yolu

Karar ağacının tek bir kayıt için hangi özellikleri ve eşik
değerlerini kontrol ettiği incelenmiştir.

- [NORMAL kayıt karar yolu](output/visualizations/karar_yolu_NORMAL.csv)
- [ATTACK kayıt karar yolu](output/visualizations/karar_yolu_ATTACK.csv)

### 14.3. Logistic Regression Özellik Katkıları

Özelliklerin karar skoruna katkısı, model katsayısı ve
ölçeklendirilmiş özellik değerinin çarpılmasıyla hesaplanmıştır.

$$Katki_i=w_i\times x_i$$

Pozitif değer saldırı yönünde, negatif değer normal sınıf
yönünde katkı sağlamaktadır.

- [NORMAL kayıt özellik katkıları](output/visualizations/logistic_katki_NORMAL.csv)
- [ATTACK kayıt özellik katkıları](output/visualizations/logistic_katki_ATTACK.csv)

### 14.4. False Positive ve False Negative Analizi

ML modellerinin yanlış tahmin ettiği örnek kayıtlar bulunmuş
ve bu kayıtların altı özelliği incelenmiştir.

[Yanlış tahmin edilen kayıtlar](output/visualizations/fp_fn_ornekleri.csv)

---

## 15. Hibrit Sistemin Çalışma Mantığı

İlgili dosyalar:

- `src/rules.py`
- `src/models.py`
- `src/hybrid.py`
- `src/rule_hybrid_predictions.py`
- `src/api.py`

Hibrit sistemde aynı ağ bağlantısı iki farklı yöntem
tarafından incelenmektedir.

Kural tabanlı sistem R1 kuralına göre karar verir.
Makine öğrenmesi sistemi ise daha önce eğitim verilerinden
öğrendiği ilişkiler üzerinden karar verir.

İki sistemin kararları hibrit motor içerisinde birleştirilir.

### 15.1. Sistem Mimarisi

```mermaid
flowchart TD
    A[Ağ bağlantısı] --> B[Altı giriş özelliği]
    B --> C[Kural tabanlı sistem - R1]
    B --> D[ML ön işleme]
    D --> E[Random Forest]
    C --> F[Kural kararı]
    E --> G[ML kararı]
    F --> H[Hibrit karar motoru]
    G --> H
    H --> I[OR veya AND]
    I --> J[NORMAL veya ATTACK]
```

### 15.2. Hybrid OR

İki sistemden en az biri ATTACK kararı verirse hibrit
sonuç ATTACK olur.

$$Hybrid_{OR}=Rule\lor ML$$

İkili değerlerle eşdeğer formülü:

$$Hybrid_{OR}=\max(Rule,ML)$$

Kodda kullanılan işlem:

```python
np.logical_or(rule_preds, ml_preds).astype(int)
```

Bu yöntemin amacı saldırı kaçırma sayısını azaltmaktır.

Canlı tahmin sisteminde OR mantığı kullanılmaktadır.

### 15.3. Hybrid AND

Her iki sistem de ATTACK kararı verirse hibrit sonuç
ATTACK olur.

$$Hybrid_{AND}=Rule\land ML$$

İkili değerlerle eşdeğer formülü:

$$Hybrid_{AND}=Rule\times ML$$

Kodda kullanılan işlem:

```python
np.logical_and(rule_preds, ml_preds).astype(int)
```

Bu yöntemin amacı yanlış alarm sayısını azaltmaktır.

### 15.4. Hibrit Karar Tablosu

| Kural | ML | Hybrid OR | Hybrid AND |
|---|---|---|---|
| NORMAL | NORMAL | NORMAL | NORMAL |
| NORMAL | ATTACK | ATTACK | NORMAL |
| ATTACK | NORMAL | ATTACK | NORMAL |
| ATTACK | ATTACK | ATTACK | ATTACK |

Örneğin kural sistemi NORMAL, ML sistemi ATTACK kararı
verirse OR yöntemi saldırıyı tespit eder.

AND yönteminde ise iki sistem de saldırı demediği için
sonuç NORMAL olur.

### 15.5. Hibrit Validation Sonuçları

| Yaklaşım | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| Rule-Based | %73,95 | %95,68 | %64,64 | %77,16 | %6,21 |
| Random Forest | %94,42 | %93,75 | %98,36 | %96,00 | %13,96 |
| Hybrid OR | %93,86 | %92,63 | %98,84 | %95,63 | %16,76 |
| Hybrid AND | %74,52 | %97,56 | %64,16 | %77,41 | %3,42 |

![Hibrit validation karşılaştırması](output/visualizations/hibrit_validation_performans_karsilastirma.png)

| Yaklaşım | FP | FN |
|---|---:|---:|
| Rule-Based | 696 | 8.439 |
| Random Forest | 1.564 | 392 |
| Hybrid OR | 1.877 | 277 |
| Hybrid AND | 383 | 8.554 |

Hybrid OR en az saldırı kaçıran yaklaşım olmuştur.

Hybrid AND en az yanlış alarm üreten yaklaşım olmuştur.

---

## 16. Nihai Test Sonuçları

İlgili dosya: `src/final_evaluation.py`

Model eğitiminde kullanılmamış 82.332 test kaydı üzerinde
altı farklı yaklaşım karşılaştırılmıştır.

### 16.1. Performans Tablosu

| Yaklaşım | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| Rule-Based | %74,76 | %85,16 | %65,59 | %74,10 | %14,01 |
| Logistic Regression | %74,85 | %72,41 | %87,76 | %79,35 | %40,96 |
| Decision Tree | %87,84 | %83,71 | %96,73 | %89,75 | %23,06 |
| Random Forest | %84,69 | %78,96 | %98,43 | %87,62 | %32,14 |
| Hybrid OR | %81,83 | %75,66 | %98,78 | %85,69 | %38,95 |
| Hybrid AND | %77,62 | %91,73 | %65,24 | %76,25 | %7,21 |

![Nihai test sonuçları](output/visualizations/test_performans_karsilastirma.png)

### 16.2. Confusion Matrix Sonuçları

| Yaklaşım | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Rule-Based | 31.817 | 5.183 | 15.598 | 29.734 |
| Logistic Regression | 21.843 | 15.157 | 5.547 | 39.785 |
| Decision Tree | 28.468 | 8.532 | 1.481 | 43.851 |
| Random Forest | 25.107 | 11.893 | 712 | 44.620 |
| Hybrid OR | 22.590 | 14.410 | 551 | 44.781 |
| Hybrid AND | 34.334 | 2.666 | 15.759 | 29.573 |

### Random Forest Confusion Matrix

![Random Forest Confusion Matrix](output/visualizations/test_cm_random_forest.png)

Diğer Confusion Matrix görselleri:

- [Rule-Based](output/visualizations/test_cm_rule-based.png)
- [Logistic Regression](output/visualizations/test_cm_logistic_regression.png)
- [Decision Tree](output/visualizations/test_cm_decision_tree.png)
- [Hybrid OR](output/visualizations/test_cm_hybrid_or.png)
- [Hybrid AND](output/visualizations/test_cm_hybrid_and.png)

### 16.3. En Başarılı Yaklaşımlar

| Metrik | En başarılı yaklaşım | Sonuç |
|---|---|---:|
| Accuracy | Decision Tree | %87,84 |
| Precision | Hybrid AND | %91,73 |
| Recall | Hybrid OR | %98,78 |
| F1 | Decision Tree | %89,75 |
| En düşük FPR | Hybrid AND | %7,21 |
| En düşük FN | Hybrid OR | 551 |

Random Forest validation kümesinde en yüksek F1 skorunu
elde ettiği için seçilmiştir.

Decision Tree test kümesinde daha yüksek F1 elde etmiştir.
Ancak test sonuçlarına göre geriye dönük model seçimi
yapılmamıştır.

### 16.4. Hibrit Sistemin Değerlendirilmesi

| Yaklaşım | Recall | FPR | FP | FN |
|---|---:|---:|---:|---:|
| Random Forest | %98,43 | %32,14 | 11.893 | 712 |
| Hybrid OR | %98,78 | %38,95 | 14.410 | 551 |
| Hybrid AND | %65,24 | %7,21 | 2.666 | 15.759 |

Hybrid OR, Random Forest'a göre 161 ek saldırıyı
tespit etmiş fakat 2.517 ek yanlış alarm üretmiştir.

Hybrid AND yanlış alarm sayısını önemli ölçüde azaltmış
ancak daha fazla saldırının kaçırılmasına neden olmuştur.

Bu sonuçlar hibrit sistemin her performans metriğinde
daha başarılı olmadığını göstermektedir.

Saldırı yakalama ve yanlış alarm oranları, güvenlik
sisteminin kullanım amacına göre birlikte değerlendirilmelidir.

---

## 17. API

İlgili dosya: `src/api.py`

FastAPI kullanılarak kullanıcı arayüzü ile saldırı tespit
sistemi arasında iletişim kurulmuştur.

| Metot | Endpoint | Görevi |
|---|---|---|
| POST | /api/predict | Ağ bağlantısını analiz eder |
| GET | /api/model-stats | Model istatistiklerini döndürür |

### Örnek API Girdisi

```json
{
    "dur": 0.00001,
    "sbytes": 200,
    "dbytes": 0,
    "spkts": 2,
    "dpkts": 0,
    "sttl": 254
}
```

API tarafından döndürülen bilgiler:

- rule_prediction: Kural tabanlı sistemin kararı
- ml_prediction: Makine öğrenmesi modelinin kararı
- ml_probability: ML saldırı olasılığı
- hybrid_decision: Hibrit sistemin kararı
- reason: Kararın nedeni

Eksik özellik, yanlış veri tipi ve negatif değer kontrolleri
yapılmaktadır.

STTL değeri 0 ile 255 arasında olmalıdır.

---

## 18. Kullanıcı Arayüzü

İlgili dosya: `src/arayuz.py`

Streamlit kullanılarak sade ve anlaşılır bir kullanıcı
arayüzü geliştirilmiştir.

Arayüz beş bölümden oluşmaktadır.

| Menü | İçerik |
|---|---|
| Saldırı Tespiti | Altı özellik ile canlı tahmin, kural ve ML kararları |
| Veri Seti ve Ön İşleme | Veri dağılımı, özellikler, eksik değer ve medyan tabloları |
| Model Performansları | Validation ve test sonuçları, Confusion Matrix ve metrik formülleri |
| Model Deneyleri ve XAI | Overfitting, derinlik deneyi, Feature Importance, karar yolları ve hata analizi |
| Kural ve Hibrit Sistem | R1/R2 karşılaştırması, sistem mimarisi ve OR/AND karar mantığı |

Arayüzde birbirini tekrar eden grafikler azaltılmıştır.

Model deneyleri açılır menü üzerinden seçilebilmektedir.
Ayrıntılı tablolar gerektiğinde açılabilen bölümlerde
gösterilmektedir.

Kullanıcı ağ bağlantısına ait altı özelliği girerek
canlı saldırı tahmini yapabilmektedir.

### Demo Girdileri

| Özellik | ATTACK örneği | NORMAL örneği |
|---|---:|---:|
| dur | 0,00001 | 0,12 |
| sbytes | 200 | 258 |
| dbytes | 0 | 172 |
| spkts | 2 | 6 |
| dpkts | 0 | 4 |
| sttl | 254 | 31 |

### Demo Sonuçları

| Sistem | ATTACK örneği | NORMAL örneği |
|---|---|---|
| Kural kararı | ATTACK | NORMAL |
| ML kararı | ATTACK | NORMAL |
| ML saldırı olasılığı | %99,97 | %2,00 |
| Hibrit karar | ATTACK | NORMAL |
| Demo durumu | Başarılı | Başarılı |

---

## 19. Yazılım Testleri

Pytest kullanılarak makine öğrenmesi, kural tabanlı sistem,
hibrit sistem ve API testleri gerçekleştirilmiştir.

### 19.1. ML Testleri

İlgili dosya: `tests/test_ml.py`

| Test | Beklenen sonuç | Gerçekleşen |
|---|---|---|
| Veri sızıntısı | Yasak sütunların engellenmesi | PASSED |
| Veri ön işleme | Eksik değer kalmaması | PASSED |
| Üç modelin eğitimi | Modellerin tahmin üretebilmesi | PASSED |
| Metrik hesaplama | Bilinen değerlerin doğru hesaplanması | PASSED |
| FP/FN analizi | Hatalı kayıtların bulunması | PASSED |
| Model kaydetme | Aynı tahminin tekrar üretilmesi | PASSED |
| Geçersiz kayıt | ValueError oluşması | PASSED |
| Tekrarlanan özellik | ValueError oluşması | PASSED |
| Geçersiz STTL | 255 üzerindeki değerlerin reddedilmesi | PASSED |
| Geçersiz sınıf | ValueError oluşması | PASSED |
| Veri/etiket uzunluğu | Farklı uzunlukların reddedilmesi | PASSED |
| Negatif örnek sayısı | ValueError oluşması | PASSED |

### 19.2. Kural, Hibrit ve API Testleri

İlgili dosya: `tests/test_rules_api.py`

| Test | Beklenen sonuç | Gerçekleşen |
|---|---|---|
| R1 kuralı | ATTACK ve R1 nedeni | PASSED |
| Normal kayıt | NORMAL kararı | PASSED |
| OR ve AND | Doğru mantıksal karar | PASSED |
| Sadece ML saldırı diyor | Hibrit ATTACK kararı | PASSED |
| Geçersiz API değeri | HTTP 422 | PASSED |
| Eksik API alanı | HTTP 422 | PASSED |
| Veri okuma | Özellik ve etiketlerin ayrılması | PASSED |
| Yanlış veri tipi | HTTP 422 | PASSED |
| API tahmini | HTTP 200 ve kararların dönmesi | PASSED |

### 19.3. Genel Test Sonuçları

| Test grubu | Toplam | Başarılı | Başarısız |
|---|---:|---:|---:|
| ML | 12 | 12 | 0 |
| Kural, hibrit ve API | 9 | 9 | 0 |
| **Toplam** | **21** | **21** | **0** |

```text
21 passed, 1 warning in 3.08s
```

Yazılım testlerinin başarı oranı %100'dür.

Bu değer makine öğrenmesi modelinin doğruluk oranı değil,
yazılım testlerinin başarı oranıdır.

Bir kütüphane uyumluluk uyarısı alınmış ancak herhangi
bir test başarısız olmamıştır.

---

## 20. Grafik ve Tablo Oluşturma

İlgili dosya: `src/visualize_results.py`

Model eğitimleri, deneyler ve test sonuçlarından otomatik
olarak grafik ve tablolar oluşturulmaktadır.

| Çıktı türü | Sayı |
|---|---:|
| PNG grafik ve tablo görseli | 71 |
| CSV tablosu | 18 |
| Toplam | 89 |

README içerisinde yalnızca temel grafiklere yer verilmiştir.

Streamlit arayüzünde önemli grafikler ve karşılaştırma tabloları
gösterilmektedir.

Diğer deney çıktılarına output/visualizations klasöründen
ulaşılabilmektedir.

- [Tüm grafikler ve tablolar](output/visualizations/)
- [Nihai test sonuçları](output/visualizations/test_metrikleri.csv)
- [Validation sonuçları](output/visualizations/validation_metrikleri.csv)
- [Hibrit validation sonuçları](output/visualizations/hibrit_validation_metrikleri.csv)
- [Derinlik deneyi](output/visualizations/derinlik_deneyi_tablosu.csv)
- [Metrik formülleri](output/visualizations/metrik_formulleri.csv)

---

## 21. Proje Dosya Yapısı

```text
hibrit-network-ids/
|
├── data/
├── docs/
│   └── ml_notlari.md
|
├── output/
│   ├── best_model.joblib
│   ├── all_models.joblib
│   ├── validation_results.json
│   ├── metrics.json
│   ├── test_comparison.csv
│   ├── rule_hybrid_test_predictions.csv
│   └── visualizations/
|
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
│   ├── rule_hybrid_predictions.py
│   ├── rules.py
│   ├── train.py
│   └── visualize_results.py
|
├── tests/
│   ├── __init__.py
│   ├── test_ml.py
│   └── test_rules_api.py
|
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

### Dosyaların Görevleri

| Dosya | Görevi |
|---|---|
| config.py | Ortak proje ayarları |
| data_loader.py | Veri yükleme ve bölme |
| eda.py | Keşifsel veri analizi |
| rules.py | Kural tabanlı saldırı tespiti |
| preprocessing.py | Veri ön işleme |
| models.py | ML modelleri, eğitim ve tahmin |
| evaluation.py | Performans metrikleri |
| explain.py | XAI ve model deneyleri |
| train.py | Model eğitim süreci |
| hybrid.py | Hibrit karar mantığı |
| rule_hybrid_predictions.py | Kural ve hibrit tahminleri |
| final_evaluation.py | Nihai test değerlendirmesi |
| visualize_results.py | Grafik ve tablo oluşturma |
| api.py | REST API |
| arayuz.py | Streamlit kullanıcı arayüzü |
| test_ml.py | ML testleri |
| test_rules_api.py | Kural, hibrit ve API testleri |

Bazı output dosyaları eğitim ve değerlendirme komutları
çalıştırıldığında otomatik olarak oluşturulmaktadır.

---

## 22. Geliştirme Denemeleri

Geliştirme sırasında yerel bilgisayarda deneme.py dosyası
kullanılarak küçük ölçekli deneyler gerçekleştirilmiştir.

- Veri seti boyutlarının kontrol edilmesi
- Ön işleme çıktılarının incelenmesi
- Küçük örneklerle metrik hesaplama
- NORMAL ve ATTACK tahminleri
- Overfitting ve maksimum derinlik deneyleri
- Feature Importance analizi
- FP ve FN kayıtlarının bulunması
- Confusion Matrix çizimi

deneme.py geliştirme amaçlı yerel bir dosyadır.
Projenin çalıştırılması için gerekli değildir.

---

## 23. Kurulum ve Çalıştırma

### 23.1. Sanal Ortam Oluşturma

```powershell
python -m venv venv
```

Windows üzerinde sanal ortamı etkinleştirme:

```powershell
.\venv\Scripts\Activate.ps1
```

### 23.2. Kütüphanelerin Kurulması

```powershell
python -m pip install -r requirements.txt
```

Projenin testleri Python 3.13.5 ile gerçekleştirilmiştir.

### 23.3. Veri Setinin Hazırlanması

Aşağıdaki dosyalar data klasörüne yerleştirilmelidir.

```text
UNSW_NB15_training-set.csv
UNSW_NB15_testing-set.csv
```

Veri seti dosyaları GitHub reposuna dahil edilmemiştir.

### 23.4. Veri Analizi

```powershell
python -m src.eda
```

### 23.5. Model Eğitimi

```powershell
python -m src.train
```

### 23.6. Kural ve Hibrit Tahminleri

```powershell
python -m src.rule_hybrid_predictions
```

### 23.7. Nihai Test Değerlendirmesi

```powershell
python -m src.final_evaluation
```

### 23.8. Grafik ve Tablo Oluşturma

```powershell
python -m src.visualize_results
```

### 23.9. Yazılım Testleri

```powershell
python -m pytest -v
```

### 23.10. API Başlatma

Birinci terminal:

```powershell
python -m uvicorn src.api:app
```

API adresi:

http://127.0.0.1:8000

Swagger dokümantasyonu:

http://127.0.0.1:8000/docs

### 23.11. Arayüz Başlatma

İkinci terminal:

```powershell
python -m streamlit run src/arayuz.py
```

Arayüz adresi:

http://localhost:8501

Canlı tahmin için API ve Streamlit terminalleri aynı anda
açık olmalıdır.

---

## 24. Projenin Sınırlılıkları
- Tekrarlanan kayıtların train ve validation kümelerinde bulunması,
  validation performansının olduğundan yüksek görünmesine neden olabilir.
- Sistem gerçek zamanlı ağ paketi toplamak yerine verilen
  bağlantı özellikleri üzerinden tahmin yapmaktadır.
- Modeller yalnızca UNSW-NB15 veri setinde değerlendirilmiştir.
- Altı özellik kullanılması bazı saldırı davranışlarının
  öğrenilememesine neden olabilir.
- Hybrid OR daha fazla yanlış alarm üretmektedir.
- Hybrid AND daha fazla saldırı kaçırmaktadır.
- Test ve validation performansları arasında fark bulunmaktadır.
- ML olasılıkları ayrıca kalibre edilmemiştir.
- Farklı karar eşikleri için optimizasyon yapılmamıştır.
- Farklı ağ ortamlarında aynı performans garanti edilemez.

Gelecekte farklı veri setleri, ek özellikler, yeni karar eşikleri
ve farklı hibrit yöntemler kullanılabilir.

---

## 25. Genel Sonuç

Bu çalışmada kural tabanlı ve makine öğrenmesi tabanlı
saldırı tespit yöntemleri birleştirilmiştir.

Validation sonuçlarında Random Forest %96,00 F1 skoru ile
en başarılı ML modeli olarak seçilmiştir.

Nihai test sonuçlarında:

- Decision Tree en yüksek F1 skorunu elde etmiştir: %89,75.
- Hybrid OR en yüksek Recall değerini elde etmiştir: %98,78.
- Hybrid AND en düşük FPR değerini elde etmiştir: %7,21.
- Hybrid OR en az saldırı kaçıran yaklaşım olmuştur: 551 FN.

Sonuçlar hibrit yöntemlerin farklı avantaj ve dezavantajlara
sahip olduğunu göstermektedir.

Saldırı kaçırma ve yanlış alarm oranları, sistemin
kullanım amacına göre birlikte değerlendirilmelidir.

Proje kapsamında veri analizi, veri ön işleme, denetimli
öğrenme, model değerlendirme, kural geliştirme, hibrit
karar mekanizmaları, API, kullanıcı arayüzü ve yazılım
testleri üzerine çalışmalar gerçekleştirilmiştir.

---

## 26. Yapay Zekâ Kullanım Açıklaması

ML modüllerinin ilk kod iskeleti ve açıklamalarının
hazırlanmasında Claude (Anthropic) desteğinden yararlanılmıştır.

Hatice'nin makine öğrenmesi kodlarının hazırlanması,
açıklanması, düzenlenmesi, testlerin geliştirilmesi,
görselleştirme, arayüz düzenleme ve dokümantasyon
çalışmalarında ChatGPT desteğinden kapsamlı olarak
yararlanılmıştır.

Kodlar proje ortamında çalıştırılmış, deney sonuçları
alınmış ve yazılım testleri gerçekleştirilmiştir.

---

## 27. Kaynaklar

- UNSW-NB15 veri seti
- [Scikit-learn](https://scikit-learn.org/)
- [Pandas](https://pandas.pydata.org/)
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://docs.streamlit.io/)
- [Pytest](https://docs.pytest.org/) 
- Ders kapsamında kullanılan eğitim materyalleri