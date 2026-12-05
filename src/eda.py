#temel analizler
from src.data_loader import load_train_test
def basic_overview(df, name):
    #tablo boyutu,sutun,veri tipi yazdir
    print(f"\n {name} " )
    print("Boyut: ", df.shape)
    print("\nSutunlar ve veri tipleri:")
    print(df.dtypes)
if __name__=="__main__":
    train_df, test_df= load_train_test()
    basic_overview(train_df, "Train data")
    basic_overview(test_df, "Test data")