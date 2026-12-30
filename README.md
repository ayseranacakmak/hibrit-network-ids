# Hibrit Network IDS

Yazılım Laboratuvarı I final projesi (Proje 5). Ağ trafiğindeki bir bağlantıya bakıp saldırı mı normal mi olduğuna karar veren bir sistem yaptık. Bir kural ve bir makine öğrenmesi modeli kullandık, ikisinin kararını birleştirdik. Sonucu nedeniyle birlikte bir API ve basit bir arayüz üzerinden gösteriyoruz.

IDS: Intrusion Detection System (Saldırı Tespit Sistemi)

## Ne yaptık?

| Kısım | Ne yaptık | Dosya |
|---|---|---|
| Ayarlar | Dosya yolları, feature'lar, etiketler ve bölme ayarlarını tek yerde topladık | `config.py` |
| Veri | CSV'leri okuduk, train'i %80 eğitim / %20 validation olarak böldük | `data_loader.py` |
| EDA | Veriye baktık, feature'ları ve kural eşiklerini buradan kontrol ettik | `eda.py` |
| Kural | `dbytes = 0` ve `sttl` 254 ya da 62 ise saldırı diyen kuralı (R1) yazdık | `rules.py` |
| Ön işleme | Eksik değer doldurma, ölçekleme ve modeli tek bir Pipeline'da birleştirdik | `preprocessing.py` |
| Modeller | Logistic Regression, Decision Tree ve Random Forest eğittik, validation'a göre en iyisini seçtik | `models.py`, `train.py` |
| Metrikler | Accuracy, precision, recall, F1, FPR ve confusion matrix'i hesaplayan ortak fonksiyonu yazdık | `evaluation.py` |
| XAI | Feature importance, karar ağacı yolu ve LR katkılarına baktık, overfitting kontrolü yaptık | `explain.py` |
| Hibrit | Kural ve ML'in kararını OR ile birleştirdik, karşılaştırmak için AND'i de ölçtük | `hybrid.py`, `rule_hybrid_predictions.py` |
| Test sonuçları | Bütün yöntemleri test setinde bir kez değerlendirip `metrics.json`'a yazdık | `final_evaluation.py` |
| API | Tek bağlantı için karar veren ve sonuçları gösteren iki endpoint yazdık | `api.py` |
| Arayüz | Streamlit ile değer girip sonucu görebileceğimiz bir sayfa yaptık | `arayuz.py` |
| Testler | 16 test yazdık | `tests/` |

## Ekip ve görev dağılımı

| Kişi | Yaptıkları |
|---|---|
| Ayşe Rana Çakmak | Repo kurulumu, `config`, veri yükleme ve bölme, EDA, kural, hibrit, API, arayüz, kural/hibrit/API testleri |
| Hatice Yöney | Ön işleme, üç ML modeli, model seçimi, metrikler, overfitting kontrolü, XAI, final test değerlendirmesi, ML testleri |

İşi sistem tarafı ve ML tarafı olarak böldük. Başlamadan önce feature'larda, etiket isimlerinde, validation ayarlarında ve fonksiyonların ne döndüreceğinde anlaştık. Sonra ikimiz kendi branch'imizde çalıştık (`feature/data-rules`, `feature/ml-models`) ve pull request ile `main`'e birleştirdik.

## Kurulum

Python 3.13 ile denedik, Mac ve Windows'ta çalışıyor.

```bash
git clone https://github.com/ayseranacakmak/hibrit-network-ids.git
cd hibrit-network-ids
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Veri seti

Hocamızın istediği **UNSW-NB15** veri setini kullandık (UNSW Canberra, Nour Moustafa ve ekibi). Resmi sayfasındaki hazır train ve test dosyalarını indirdik:

- `UNSW_NB15_training-set.csv`: 175.341 satır, 45 sütun
- `UNSW_NB15_testing-set.csv`: 82.332 satır, 45 sütun

Dosyalar büyük olduğu için repoda yok. İndirip `data/` klasörüne koymak gerekiyor. Dosya yoksa program bunu söyleyen bir hata veriyor.

Her satır bir ağ bağlantısı. `label` 0 ise normal, 1 ise saldırı.

| | Train | Test |
|---|---|---|
| Saldırı | 119.341 (%68) | 45.332 (%55) |
| Normal | 56.000 (%32) | 37.000 (%45) |

Eksik değer yoktu. Veri dengesiz olduğu için sonuçlara sadece accuracy ile bakmadık; her şeye saldırı diyen bir model bile train'de %68 accuracy alırdı.

**Veriyi nasıl kullandık:**

| Parça | Kayıt | Ne için |
|---|---|---|
| Train | 140.272 | Modelleri eğitmek |
| Validation | 35.069 | Kural ve model seçimi gibi kararlar |
| Test | 82.332 | Sadece en sonda sonuçları raporlamak |

- Training dosyasını `stratify` ile böldük, iki parçada da saldırı/normal oranı aynı kaldı. `random_state=42` ile bölme her seferinde aynı oluyor.
- Kural eşiklerini train'e bakarak seçtik, test setine karar verirken hiç bakmadık.
- `label`, `attack_cat` ve `id` sütunlarını feature olarak kullanmadık, çünkü cevabı ele veriyorlar.

## Feature seçimi

| Feature | Anlamı | Normal medyan | Saldırı medyan |
|---|---|---|---|
| `dur` | Bağlantının süresi (sn) | 0,0386 | 0,000009 |
| `sbytes` | Kaynaktan giden byte | 1470 | 200 |
| `dbytes` | Hedeften dönen byte | 1112 | 0 |
| `spkts` | Kaynaktan giden paket sayısı | 12 | 2 |
| `dpkts` | Hedeften dönen paket sayısı | 10 | 0 |
| `sttl` | Kaynağın paketlerindeki TTL değeri | 31 | 254 |

Seçerken sayısal olmasına, başka sütunlardan hesaplanmamasına, tek bir bağlantıya bakınca bilinebilmesine ve bağlantının farklı yönlerini anlatmasına dikkat ettik. `proto`, `service`, `state` gibi yazı sütunlarını, `sload` ve `smean` gibi bu sütunlardan hesaplanan sütunları ve geçmiş bağlantılara bakan `ct_` sütunlarını almadık.

Seçtiğimiz feature'ların normal ve saldırıda gerçekten farklı olduğunu EDA'da kontrol ettik (yukarıdaki medyanlar). Saldırılarda karşı taraftan genelde hiç veri dönmüyor, bağlantı çok kısa ve sttl çoğunlukla 254.

## Proje yapısı

```
src/
  config.py                  ortak ayarlar
  data_loader.py             CSV okuma, train/validation/test bölme
  eda.py                     veri analizi
  rules.py                   kural tabanlı tespit
  preprocessing.py           ön işleme pipeline'ı
  models.py                  ML modelleri, model seçimi, predict_ml
  evaluation.py              metrikler
  explain.py                 XAI ve overfitting deneyleri
  train.py                   eğitim
  hybrid.py                  kural ve ML'i birleştirme
  rule_hybrid_predictions.py kural ve hibrit tahminleri
  final_evaluation.py        test değerlendirmesi, metrics.json
  api.py                     REST API (FastAPI)
  arayuz.py                  arayüz (Streamlit)
tests/                       testler
output/                      model ve sonuç dosyaları
docs/                        ML notları
data/                        CSV dosyaları (repoda yok)
```

Sistem şöyle çalışıyor:

```
veri (data_loader) -> kural (rules) + ML (models) -> hibrit (hybrid) -> API (api) -> arayüz (arayuz)
```

## Çalıştırma

```bash
python -m src.eda                        # veri analizi
python -m src.train                      # modelleri eğitir, en iyisini kaydeder
python -m src.rules                      # kuralın validation sonucu
python -m src.rule_hybrid_predictions    # kural, ML ve hibrit karşılaştırması
python -m src.final_evaluation           # test sonuçları ve metrics.json
python -m pytest -v                      # testler
```

API ve arayüz için iki ayrı terminal gerekiyor:

```bash
uvicorn src.api:app --reload             # 1. terminal
streamlit run src/arayuz.py              # 2. terminal
```

Eğitilmiş model (`output/best_model.joblib`) ve `output/metrics.json` repoda olduğu için API ve arayüzü denemek için eğitim yapmak gerekmiyor.

## Kural tabanlı tespit

| ID | Feature'lar | Koşul | Karar | Durum |
|---|---|---|---|---|
| R1 | `dbytes`, `sttl` | `dbytes == 0` ve `sttl` 254 ya da 62 | ATTACK | Kullanılıyor |
| R2 | `dbytes`, `spkts`, `dur` | `dbytes == 0`, `spkts <= 2`, `dur < 0.01` | ATTACK | Denendi, çıkarıldı |

Hiçbir kural tetiklenmezse karar NORMAL.

**R1'in eşikleri:** Train'de `dbytes = 0` olan 84.282 bağlantı vardı, bunların %92'si saldırıydı. Saldırıların %86,7'sinde sttl 254, %13'ünde 62'ydi. Normal trafiğin %20'sinde de sttl 254 olduğu için sttl'yi tek başına kullanmadık, iki koşulu birlikte istedik.

**Neden saldırıyla ilgili olabilir:** Normal bir bağlantıda iki taraf da veri gönderiyor. Saldırılarda (tarama, DoS gibi) çoğu zaman karşı taraftan cevap gelmiyor. sttl'nin bu kadar belirli çıkması da büyük ihtimalle saldırı trafiğinin veri setinin hazırlandığı ortamda belli araçlarla üretilmesinden.

**R2'yi neden çıkardık:** R2'nin fikri de medyanlardan geldi (saldırılar kısa, az paketli ve cevapsız). `dur` için iki medyanın arasında yuvarlak bir değer seçtik. Validation'da R2, R1'in üstüne sadece 66 saldırı daha yakaladı ama 573 normal bağlantıya yanlış alarm verdi; FPR 0,062'den 0,113'e çıktı.

R1'in validation sonucu: precision 0,9568, recall 0,6464, F1 0,7716, FPR 0,0621. Kural saldırı dediğinde neredeyse hep haklı ama saldırıların üçte birini kaçırıyor.

## Ön işleme

- `label`, `attack_cat` ve `id`'nin feature'lara girmediğini kontrol ettik.
- Eksik değerler için SimpleImputer (medyan) koyduk. Veride eksik değer yok ama yeni gelen bir kayıtta olursa diye ekledik.
- StandardScaler'ı sadece Logistic Regression'da kullandık. Ağaç modelleri ölçeklemeye ihtiyaç duymuyor.
- Hepsini ColumnTransformer ve Pipeline ile modelle birleştirdik. Böylece ön işleme sadece train verisinden öğreniliyor ve model kaydedilirken birlikte kaydediliyor.
- Bütün feature'lar sayısal olduğu için OneHotEncoder kullanmadık, ama ileride kategorik bir sütun eklenirse diye yerini hazırladık.

## ML modelleri ve model seçimi

| Model | Parametreler |
|---|---|
| Logistic Regression | max_iter=1000, random_state=42 |
| Decision Tree | max_depth=15, random_state=42 |
| Random Forest | n_estimators=100, max_depth=15, random_state=42, n_jobs=-1 |

Üç modeli aynı train verisi ve aynı 6 feature ile eğittik.

**Validation sonuçları:**

| Model | Accuracy | Precision | Recall | F1 | FPR | Kaçan saldırı |
|---|---|---|---|---|---|---|
| Logistic Regression | 0,8563 | 0,9047 | 0,8818 | 0,8931 | 0,1980 | 2822 |
| Decision Tree | 0,9420 | 0,9516 | 0,9638 | 0,9577 | 0,1046 | 863 |
| Random Forest | 0,9442 | 0,9375 | 0,9836 | 0,9600 | 0,1396 | 392 |

Modeli seçerken önce F1'e, eşitse recall'a, o da eşitse düşük FPR'ye baktık. Random Forest validation'da en yüksek F1 ve recall'u aldığı için onu seçtik. Seçimde test sonuçlarını kullanmadık.

Modeller joblib ile kaydediliyor: `best_model.joblib` seçilen model (repoda var), `all_models.joblib` üç model (eğitimde oluşuyor). `predict_ml()` tek bir kaydı kontrol edip modele veriyor ve saldırı olasılığını döndürüyor; olasılık 0,5 ve üstündeyse ATTACK diyor.

## Metrikler

ATTACK pozitif sınıf. TP doğru yakalanan saldırı, TN doğru normal, FP yanlış alarm, FN kaçan saldırı.

- Accuracy = (TP + TN) / (TP + TN + FP + FN)
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 × Precision × Recall / (Precision + Recall)
- FPR = FP / (FP + TN)

Kural, ML ve hibritin hepsini aynı fonksiyonla ölçtük ki karşılaştırma adil olsun. Confusion matrix grafiklerini matplotlib ile çizdik (`output/cm_*.png`).

## Overfitting kontrolü

| Model | Train F1 | Validation F1 | Fark |
|---|---|---|---|
| Logistic Regression | 0,8916 | 0,8931 | -0,0015 |
| Decision Tree | 0,9614 | 0,9577 | 0,0037 |
| Random Forest | 0,9627 | 0,9600 | 0,0027 |

Farklar çok küçük, belirgin bir overfitting görmedik.

Decision Tree'de farklı derinlikleri de denedik:

| max_depth | Train F1 | Validation F1 | Fark |
|---|---|---|---|
| 2 | 0,9445 | 0,9457 | -0,0012 |
| 4 | 0,9473 | 0,9483 | -0,0010 |
| 6 | 0,9526 | 0,9527 | -0,0001 |
| 8 | 0,9553 | 0,9551 | 0,0002 |
| 10 | 0,9568 | 0,9561 | 0,0007 |
| 15 | 0,9614 | 0,9577 | 0,0037 |
| 20 | 0,9703 | 0,9581 | 0,0122 |
| Sınırsız | 0,9920 | 0,9556 | 0,0364 |

Derinlik sınırsız olunca train artıyor ama validation düşüyor, yani model ezberlemeye başlıyor. 15'i başarı ile karmaşıklık arasında dengeli olduğu için seçtik.

## XAI

| Model | Yöntem |
|---|---|
| Random Forest | Feature importance |
| Decision Tree | Karar yolu |
| Logistic Regression | Feature katkıları |

Random Forest feature importance:

| Feature | Önem |
|---|---|
| sttl | 0,4725 |
| dur | 0,1732 |
| sbytes | 0,1330 |
| dbytes | 0,1002 |
| dpkts | 0,0781 |
| spkts | 0,0430 |

En önemli feature sttl çıktı; bu, R1 kuralının da sttl'ye dayanmasıyla uyumlu. Feature importance modelin genelde neye baktığını gösteriyor, tek başına neden-sonuç göstermiyor. Tek tek kayıtlar için Decision Tree'nin karar yoluna ve LR'de feature'ların karara katkısına baktık. Yanlış alarm (FP) ve kaçırılan saldırı (FN) örneklerini de inceledik. Bunların hepsi `metrics.json`'da.

## Hibrit karar

Ödevdeki örnek politikayı kullandık (OR):

| Kural | ML | Hibrit |
|---|---|---|
| ATTACK | ATTACK | ATTACK |
| ATTACK | NORMAL | ATTACK |
| NORMAL | ATTACK | ATTACK |
| NORMAL | NORMAL | NORMAL |

Karşılaştırmak için AND'i de (ikisi de saldırı derse saldırı) ölçtük. Her tahminde kararın nedenini de veriyoruz: kural mı yakaladı, ML mi, ikisi mi.

**Validation:**

| Yöntem | Precision | Recall | F1 | FPR | Kaçan saldırı |
|---|---|---|---|---|---|
| Kural (R1) | 0,9568 | 0,6464 | 0,7716 | 0,0621 | 8439 |
| Random Forest | 0,9375 | 0,9836 | 0,9600 | 0,1396 | 392 |
| Hibrit (OR) | 0,9263 | 0,9884 | 0,9563 | 0,1676 | 277 |
| Hibrit (AND) | 0,9756 | 0,6416 | 0,7741 | 0,0342 | 8554 |

OR kaçan saldırıyı 392'den 277'ye düşürdü ama yanlış alarmı artırdı. F1'e göre tek başına Random Forest biraz daha iyi. AND neredeyse hiç yanlış alarm vermiyor ama saldırıların üçte birini kaçırıyor. Saldırı kaçırmanın daha tehlikeli olduğunu düşündüğümüz için ana yöntem olarak OR'u kullandık.

## Test sonuçları

Kararlar bittikten sonra bütün yöntemleri test setinde (82.332 kayıt) bir kez değerlendirdik.

| Yöntem | Accuracy | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|
| Kural (R1) | 0,7476 | 0,8516 | 0,6559 | 0,7410 | 0,1401 |
| Logistic Regression | 0,7485 | 0,7241 | 0,8776 | 0,7935 | 0,4096 |
| Decision Tree | 0,8784 | 0,8371 | 0,9673 | 0,8975 | 0,2306 |
| Random Forest | 0,8469 | 0,7896 | 0,9843 | 0,8762 | 0,3214 |
| Hibrit (OR) | 0,8183 | 0,7566 | 0,9878 | 0,8569 | 0,3895 |
| Hibrit (AND) | 0,7762 | 0,9173 | 0,6524 | 0,7625 | 0,0721 |

- Hibrit OR testte en çok saldırıyı yakaladı (551 kaçan saldırı) ama yanlış alarmı da en yüksek olanlardan.
- Testte bütün yöntemlerin FPR'si validation'a göre arttı. Test dosyasında normal trafik oranı daha yüksek (%45, train'de %32), dağılım farklı.
- Testte Decision Tree, Random Forest'tan daha iyi çıktı. Modeli validation'a göre seçtiğimiz için test sonucuna bakıp değiştirmedik.

## API

FastAPI ile iki endpoint var. `uvicorn src.api:app --reload` ile açılıyor, http://127.0.0.1:8000/docs adresinden de denenebiliyor.

**POST `/api/predict`**: tek bir bağlantı için karar

```json
{"dur": 0.00001, "sbytes": 200, "dbytes": 0, "spkts": 2, "dpkts": 0, "sttl": 254}
```

Cevap:

```json
{
  "rule_prediction": "ATTACK",
  "ml_prediction": "ATTACK",
  "ml_probability": 0.8,
  "hybrid_decision": "ATTACK",
  "reason": "hem kural (R1) hem ML saldiri dedi"
}
```

**GET `/api/model-stats`**: seçilen model ve bütün yöntemlerin test sonuçları

| Hatalı durum | Kod |
|---|---|
| Eksik alan, yanlış veri tipi, negatif değer, 255'ten büyük sttl | 422 |
| Veride sorun (ML tarafının kontrolü) | 400 |
| `metrics.json` yok | 404 |
| Model dosyası yok | 503 |

Hata mesajlarında bilgisayarın dosya yollarını göstermiyoruz.

## Arayüz

Streamlit ile basit bir sayfa yaptık. Altı değeri girip "Analiz et"e basınca sayfa değerleri API'ye gönderiyor ve sonucu kural, ML ve nedeniyle birlikte gösteriyor. "Sonuclari getir" butonu bütün yöntemlerin test sonuçlarını tablo olarak gösteriyor. Arayüz modele doğrudan ulaşmıyor, her şeyi API'ye soruyor. API kapalıysa uyarı veriyor.

## Testler

`python -m pytest -v` ile 16 test çalışıyor, hepsi geçiyor.

**Kural, hibrit, veri ve API (`tests/test_rules_api.py`):**

| Test | Ne kontrol ediyor | Beklenen | Sonuç |
|---|---|---|---|
| `test_r1_tetiklenir` | Saldırı örneğinde kural tetikleniyor mu | ATTACK, sebep R1 | Geçti |
| `test_normal_kayit_kurala_takilmaz` | Normal örnekte kural yanlış alarm veriyor mu | NORMAL | Geçti |
| `test_or_ve_and` | OR ve AND dört durumda doğru mu | OR [1,1,1,0], AND [1,0,0,0] | Geçti |
| `test_hibrit_sadece_ml_saldiri` | Kural NORMAL, ML ATTACK derse | ATTACK, sebepte "ML" | Geçti |
| `test_api_gecersiz_deger` | sttl = 999 | 422 | Geçti |
| `test_api_eksik_alan` | Eksik alan | 422 | Geçti |
| `test_api_yanlis_veri_tipi` | Sayı yerine yazı | 422 | Geçti |
| `test_veri_okunur_ve_etiket_ayrilir` | Normal ve saldırı kayıtları doğru okunuyor, etiket ayrılıyor mu | y = [0, 1], X'te sadece 6 feature | Geçti |
| `test_api_tahmin` | Geçerli istekte kural, ML ve hibrit birlikte dönüyor mu | 200, üç sonuç da var | Geçti |

**ML (`tests/test_ml.py`):**

| Test | Beklenen | Sonuç |
|---|---|---|
| Veri sızıntısı | `label`, `attack_cat`, `id` feature değil | Geçti |
| Ön işleme | Eksik değer olmayan 6 sütun | Geçti |
| Model eğitimi | Üç model de tahmin yapabiliyor | Geçti |
| Metrik hesaplama | Bilinen bir örnekte doğru metrikler | Geçti |
| FP / FN | Hatalı tahmin örnekleri bulunabiliyor | Geçti |
| Model yükleme | Kaydedilen model aynı tahminleri veriyor | Geçti |
| Geçersiz veri | Kontrollü hata | Geçti |

Ayrıca geliştirirken fonksiyonların çıktısını elle kontrol etmek için `deneme.py` diye bir dosya kullandık. Sadece deneme amaçlı olduğu için repoya eklemedik.

## Kullandığımız kütüphaneler

| Kütüphane | Ne için |
|---|---|
| pandas | CSV okuma, tablo işlemleri |
| NumPy | OR / AND gibi sayısal işlemler |
| scikit-learn | Bölme, ön işleme, modeller, metrikler |
| matplotlib | Grafikler |
| joblib | Modeli kaydetme ve yükleme |
| FastAPI, pydantic, uvicorn | API ve gelen verinin kontrolü |
| Streamlit, requests | Arayüz ve arayüzden API'ye istek |
| pytest, httpx | Testler |

## Bilinen sınırlılıklar

- Sadece 6 sayısal feature kullandık. Feature'ları bütün sütunlarla otomatik bir yöntemle karşılaştırarak seçmedik; `dttl` gibi işe yarayabilecek sütunları almadık.
- Model ve R1 kuralı sttl'ye çok bağlı. sttl değerleri büyük ihtimalle veri setinin hazırlandığı ortamdan geliyor, gerçek bir ağda saldırganlar farklı TTL'lerle gelebilir.
- Train ve test dağılımları farklı, testte yanlış alarm oranı yükseliyor.
- Hibrit OR'un yanlış alarm oranı yüksek.
- Saldırı türlerini ayrı ayrı sınıflandırmadık, sadece saldırı / normal dedik.
- Karar eşiğini (0,5) ve R2'deki `dur` eşiğini optimize etmedik.
- Sistemi sadece bu veri setiyle denedik, gerçek ağ trafiğinde denemedik. API şu an sadece kendi bilgisayarımızda çalışıyor.

## Yapay zeka kullanımı

Projede yapay zeka araçlarından yardım aldık: kod önerileri almak, hataları ayıklamak, kavramları anlamak ve README'yi düzenlemek için. Feature seçimi için de ilk öneriyi buradan aldık.

Çıktıları şu şekilde kontrol ettik:

- Feature'ların gerçekten ayırt edici olup olmadığına EDA'da kendimiz baktık.
- Kuralları ve modelleri validation'da ölçüp karar verdik; işe yaramayan R2'yi bu ölçümle çıkardık.
- 16 otomatik test yazdık, hepsi geçiyor.
- Fonksiyonların çıktılarını elle denedik (`deneme.py`, API'nin `/docs` sayfası ve arayüz).
- Kodun her satırının ne yaptığını kendimiz çalışıp anladık.
- README'yi GitHub'a koyarken tablolar ve başlıklar bozuldu; düzeltmek için de yapay zekadan yardım aldık.