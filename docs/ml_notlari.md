# ML Tarafi Calisma Notlari (Hatice)

Bu belge ML modullerinde ne yapildigini ve neden yapildigini anlatir.
README'nin ML bolumleri buradan hazirlanacaktir.

## 1. Veri Seti Ozeti

| | Training CSV | Testing CSV |
|---|---|---|
| Kayit sayisi | 175.341 | 82.332 |
| Sutun sayisi | 45 | 45 |
| NORMAL (label=0) | 56.000 (%31,9) | 37.000 (%44,9) |
| ATTACK (label=1) | 119.341 (%68,1) | 45.332 (%55,1) |
| Eksik deger | 0 | 0 |

- Training CSV'nin %80'i (140.272 kayit) egitim, %20'si (35.069 kayit) validation icin
  ayrildi. Bolme stratified, `random_state=42`.
- Testing CSV (82.332 kayit) sadece final degerlendirmede bir kez kullanildi.
- Train ve test dagilimlari farkli (test'te normal trafik orani daha yuksek). Bu yuzden
  test skorlarinin validation skorlarindan farkli cikmasi beklenir.

## 2. Ozellik Secimi

6 sayisal ozellik kullanildi. Uc model de ayni ozellik kumesini kullaniyor.

| Ozellik | Anlami | Saldiri tespitine olasi katkisi |
|---|---|---|
| dur | Baglanti suresi (sn) | Cok kisa ardisik baglantilar tarama olabilir |
| sbytes | Kaynaktan hedefe giden veri | Saldirilar genelde kucuk, sabit boyutlu gonderimler yapiyor |
| dbytes | Hedeften donen veri | Hic cevap gelmemesi (0) supheli |
| spkts | Kaynagin gonderdigi paket sayisi | Cok paket DoS denemesi olabilir |
| dpkts | Hedefin gonderdigi paket sayisi | Hedeften paket gelmemesi supheli |
| sttl | Kaynak paketin TTL degeri | Saldiri ve normal trafikte dagilimi cok farkli (254 / 31) |

Train verisindeki medyanlar (EDA):

| | dur | sbytes | dbytes | spkts | dpkts | sttl |
|---|---|---|---|---|---|---|
| NORMAL | 0,0386 | 1470 | 1112 | 12 | 10 | 31 |
| ATTACK | 0,000009 | 200 | 0 | 2 | 0 | 254 |

`proto`, `service` ve `state` kategorik alanlari sadelik icin kullanilmadi.
Eklemek icin `preprocessing.py` icindeki `CATEGORICAL_FEATURES` listesine ve
`config.py` icindeki `FEATURES` listesine yazmak yeterli (One-Hot Encoding hazir).

## 3. Veri On Isleme (`src/preprocessing.py`)

- `label`, `attack_cat` ve `id` hicbir zaman ozellik degil. `check_no_leakage`
  fonksiyonu ve bir test bunu dogruluyor.
- Eksik deger: `SimpleImputer(strategy="median")`. Veride eksik deger yok, ama API'ye
  eksik bir kayit gelmesine karsi guvenlik onlemi.
- Olcekleme: `StandardScaler` sadece Logistic Regression'da kullaniliyor. Agaclar esik
  sorulari sordugu icin olcekten etkilenmez; olceklenmeyince esikler gercek birimlerde
  okunabilir kaliyor.
- Butun adimlar sklearn `Pipeline` + `ColumnTransformer` icinde. Boylece scaler ve
  imputer sadece train verisine fit ediliyor, test verisine sadece transform uygulaniyor.
- `remainder="drop"`: listede olmayan her sutun otomatik atiliyor.

## 4. ML Modelleri (`src/models.py`)

| Model | Ayarlar |
|---|---|
| Logistic Regression | `max_iter=1000`, olcekleme var |
| Decision Tree | `max_depth=15` (validation deneyine gore secildi) |
| Random Forest | `n_estimators=100`, `max_depth=15`, `n_jobs=-1` |

Hepsinde `random_state=42` kullanildi; sonuclar her calistirmada ayni cikiyor.

### Secim olcutu

En iyi model **validation** sonuclarina gore secildi; test verisine bakilmadi.
Ana olcut F1. Esitlik durumunda Recall'u yuksek olan (daha az saldiri kaciran),
o da esitse FPR'si dusuk olan (daha az yanlis alarm veren) secilir.
Accuracy tek basina kullanilmadi: veri dengesiz oldugu icin her seye ATTACK diyen
bir model bile %68 accuracy alir.

### Validation sonuclari (ATTACK = pozitif sinif)

| Model | Accuracy | Precision | Recall | F1 | FPR | FP | FN |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0,8563 | 0,9047 | 0,8818 | 0,8931 | 0,1980 | 2.218 | 2.822 |
| Decision Tree (depth 15) | 0,9420 | 0,9516 | 0,9638 | 0,9577 | 0,1046 | 1.171 | 863 |
| **Random Forest** | **0,9442** | **0,9375** | **0,9836** | **0,9600** | 0,1396 | 1.564 | **392** |

**Secilen model: Random Forest.**

Guvenlik acisindan gerekce:
- En yuksek F1 ve en yuksek Recall Random Forest'ta. En az saldiriyi kaciran model (FN 392).
- Decision Tree daha az yanlis alarm uretiyor (FP 1.171'e karsi 1.564), ama iki kattan
  fazla saldiri kaciriyor (FN 863'e karsi 392). IDS'de kacan saldiri (FN) daha tehlikeli:
  saldiri fark edilmeden gecer. Bu yuzden Random Forest tercih edildi.
- Logistic Regression 2.822 saldiri kaciriyor. Dogrusal bir model oldugu icin
  "sttl 254 ise saldiri" gibi esik tipi iliskileri yakalayamiyor.
- Uc modelde de FPR %10-20 arasinda: normal trafigin onemli bir kismi alarm uretiyor.
  Bu, sadece 6 sayisal ozellik kullanmamizin bir sonucu (bkz. Bilinen Sinirliliklar).

## 5. Overfitting Kontrolu (`src/explain.py`)

### Train F1 ve validation F1 karsilastirmasi

| Model | Train F1 | Validation F1 | Fark |
|---|---|---|---|
| Logistic Regression | 0,8916 | 0,8931 | -0,0015 |
| Decision Tree (depth 15) | 0,9614 | 0,9577 | 0,0037 |
| Random Forest | 0,9627 | 0,9600 | 0,0027 |

Farklarin hepsi 0,004'un altinda; secilen ayarlarla belirgin bir ezberleme yok.

### Decision Tree max_depth deneyi

| max_depth | Train F1 | Validation F1 | Fark |
|---|---|---|---|
| 2 | 0,9445 | 0,9457 | -0,0012 |
| 4 | 0,9473 | 0,9483 | -0,0010 |
| 6 | 0,9526 | 0,9527 | -0,0001 |
| 8 | 0,9553 | 0,9551 | 0,0002 |
| 10 | 0,9568 | 0,9561 | 0,0007 |
| **15** | **0,9614** | **0,9577** | **0,0037** |
| 20 | 0,9703 | 0,9581 | 0,0122 |
| Sinirsiz | 0,9920 | 0,9556 | 0,0364 |

Yorum: Sinirsiz agacta train F1 0,99'a cikiyor ama validation F1 dusuyor; bu klasik
overfitting. 20 ve sonrasinda validation neredeyse artmiyor, fark ise uc kat buyuyor.
`max_depth=15` validation F1'in en yuksek seviyesine yakin ve fark kucuk kaldigi icin
secildi. Karar test verisine bakilmadan verildi.

## 6. Aciklanabilirlik (XAI)

### Genel aciklama: Random Forest feature importance

| Sira | Ozellik | Onem | Olasi yorum |
|---|---|---|---|
| 1 | sttl | 0,4725 | Saldiri kayitlarinin medyan sttl'si 254, normallerin 31 |
| 2 | dur | 0,1732 | Saldirilarin medyan suresi neredeyse 0 (tek paketlik denemeler, taramalar) |
| 3 | sbytes | 0,1330 | Saldirilar kucuk, sabit boyutlu gonderimler yapiyor (medyan 200 bayt) |
| 4 | dbytes | 0,1002 | Saldirilarda karsi taraftan cevap gelmiyor (medyan 0) |
| 5 | dpkts | 0,0781 | dbytes'a benzer bilgi: hedeften paket gelmemesi supheli |
| 6 | spkts | 0,0430 | Tek basina ayirt ediciligi dusuk |

Grafik: `output/feature_importance.png`

**Not:** Feature importance iliski gosterir, neden-sonuc iliskisi gostermez.
Ozellikle sttl'nin bu kadar baskin olmasi, modelin saldirinin kendisinden cok
veri setinin toplandigi ortamin izini ogrenmis olabilecegine isaret ediyor.

### Tekil aciklama (ornek: validation'daki ilk kayit)

- Ozellikler: dur=1,96, sbytes=864, dbytes=1754, spkts=10, dpkts=10, sttl=254
- Gercek etiket: ATTACK. Decision Tree tahmini: ATTACK (dogru).
- Agacin ilk sorusu: `sttl = 254 > 61`; ardindan sbytes, dbytes ve dur ile 9 soru daha.
- Logistic Regression katkilari: sttl +1,16 (ATTACK yonunde), spkts +0,36 (ATTACK),
  sbytes -0,31 (NORMAL).
- Yorum: Baglantinin suresi ve cevap almasi normal trafige benzese de, karari en cok
  etkileyen ozellik saldiri trafiginin tipik degeri olan sttl=254 oldu.

Test setindeki 1 NORMAL + 1 ATTACK kaydin tekil aciklamasi ve her model icin
1 FP + 1 FN ornegi final degerlendirmede `output/metrics.json` dosyasina yazilacak.

## 7. Testler (`tests/test_ml.py`)

Calistirma: `python -m pytest -v`

| Test | Senaryo turu | Beklenen | Gerceklesen |
|---|---|---|---|
| test_leakage_columns_are_not_features | Sizinti kontrolu | label/attack_cat/id ozellik degil; eklenirse ValueError | Gecti |
| test_preprocessing_output_is_numeric_and_has_no_nan | Normal + eksik veri | Cikti 6 sutun, NaN yok | Gecti |
| test_three_models_train_and_predict | Normal durum | 3 model ayni veride tahmin uretiyor | Gecti |
| test_compute_metrics_known_values | Hesap dogrulugu | TN=FP=FN=TP=1, accuracy 0,5, FPR 0,5 | Gecti |
| test_find_false_positive_and_false_negative | FP/FN | Satir 0 FN, son satir FP olarak bulunuyor | Gecti |
| test_saved_model_reloads_and_predicts | Model yukleme + saldiri kaydi | Yuklenen model ayni tahmini veriyor, saldiri kaydina ATTACK diyor | Gecti |
| test_invalid_record_raises_value_error | Hata / bozuk veri | Eksik alan, yazi ve negatif degerde ValueError | Gecti |

Sonuc: 7 passed.

## 8. Calistirma Sirasi

```
python -m src.train              # egit, validation ile sec, kaydet (test'e dokunmaz)
python -m src.final_evaluation   # test setinde TEK SEFER degerlendir -> metrics.json
python -m pytest -v              # testler
```

`final_evaluation` calistiktan sonra max_depth, ozellik listesi veya kural esikleri
degistirilmeyecek.

## 9. Bilinen Sinirliliklar (ML)

- Sadece 6 sayisal ozellik kullanildi; kategorik alanlar (proto, service, state) yok.
  Bu, FPR'nin %10-20 seviyesinde kalmasinin olasi bir nedeni.
- Train ve test dagilimlari farkli; test skorlari validation'dan farkli cikabilir.
- Training CSV'de id haric 67.601 tekrarlanan satir var. Bazi kayitlar hem train'de hem
  validation'da bulunabildigi icin validation skorlari biraz iyimser olabilir.
- Tum ozellikleri ayni olup biri NORMAL, digeri ATTACK etiketli celiskili satirlar var;
  hicbir model bunlari dogru tahmin edemez.
- Binary siniflandirma yapildi; saldiri turu (attack_cat) tahmin edilmiyor.

## 10. Final Test Sonuclari

Rana'nin kural/hibrit tahmin dosyasi geldikten sonra doldurulacak.

| Yaklasim | Accuracy | Precision | Recall | F1 | FPR | FP | FN | Not |
|---|---|---|---|---|---|---|---|---|
| Rule-Based | | | | | | | | Baseline |
| Logistic Regression | | | | | | | | |
| Decision Tree | | | | | | | | |
| Random Forest | | | | | | | | Secilen model |
| Hybrid (OR) | | | | | | | | Ana sistem |
| Hybrid (AND) | | | | | | | | Karsilastirma |

## 11. Yapay Zeka Kullanimi

ML modullerinin kod iskeleti ve aciklamalari Claude (Anthropic) yardimiyla 