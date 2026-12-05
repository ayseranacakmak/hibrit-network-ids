#temel analizler
from src.data_loader import load_train_test
def basic_overview(df, name):
    #tablo boyutu,sutun,veri tipi yazdir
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
if __name__=="__main__":
    train_df, test_df= load_train_test()
    basic_overview(train_df, "Train data")
    basic_overview(test_df, "Test datta")
    check_missing(train_df, "Train data")
    check_missing(test_df, "Test data")