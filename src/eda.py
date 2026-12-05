#temel analizler
from src.data_loader import load_train_test
from src.config import FEATURES
    #tablo boyutu,sutun,veri tipi yazdir
def basic_overview(df, name):
    print(f"\n {name} " )
    print("Boyut: ", df.shape)
    print("\nSutunlar ve Veri Tipleri:")
    print(df.dtypes)#altta baslik yanindan baslamamasi icin

#eksik degerleri sayacak fonks
def check_missing(df, name) : 
    missing=df.isnull().sum()#boslari sayar
    print(f"\n {name}: Eksik Degerler")
    print("Toplam Eksik Deger: ", missing.sum())
    print(missing[missing>0])

#normal ve attack sayisi ve orani
def class_distribution(df, name):
    counts=df["label"].value_counts()
    ratios=df["label"].value_counts(normalize=True)#sayi degil oran
    print(f"\n {name}: Sinif Dagilimi (0=NORMAL, 1=ATTACK)demektir")
    print(counts)
    print(ratios)

#saldiri turu ve sayisi
def attack_types(df, name):
    types=df["attack_cat"].value_counts()
    print(f"\n {name}: Saldiri Turleri ve Sayilari")
    print(types)

 #en sik protokolleri karsilastir
def protocol_distribution(df, name):
    normal=df[df["label"]==0]
    attack=df[df["label"]==1]
    print(f"\n{name}: En Cok Kullanilan 5 Protokol (oran) ")
    print("NORMAL Trafik: ")
    print(normal["proto"].value_counts(normalize=True).head(5))
    print("\nATTACK trafik:")
    print(attack["proto"].value_counts(normalize=True).head(5))

#featurlari normal, attack acisindan karsilastir
def feature_comparison(df, name):
    medians=df.groupby("label")[FEATURES].median()
    print(f"\n{name}: Feature Medyanlari (0=NORMAL, 1=ATTACK)")
    print(medians.to_string())
    no_reply=df[df["dbytes"]==0]
    print(f"\n{name}: dbytes=0 olan baglantilarin sayisi: {len(no_reply)}")
    print(no_reply["label"].value_counts(normalize=True))
    normal=df[df["label"]==0]
    attack=df[df["label"]==1]
    print(f"\n{name}: En Cok Kullanilan 5 sttl degeri")
    print("NORMAL Trafik: ")
    print(normal["sttl"].value_counts(normalize=True).head(5))
    print("\nATTACK trafik:")
    print(attack["sttl"].value_counts(normalize=True).head(5))

if __name__=="__main__":
    train_df, test_df= load_train_test()
    basic_overview(train_df, "Train data")
    basic_overview(test_df, "Test data")
    check_missing(train_df, "Train data")
    check_missing(test_df, "Test data")
    class_distribution(train_df, "Train data")#karar ve rapor
    class_distribution(test_df, "Test data")#sadece rapor
    attack_types(train_df, "Train data")
    protocol_distribution(train_df, "Train data")
    feature_comparison(train_df, "Train data")