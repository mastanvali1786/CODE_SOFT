import pandas as pd

def load_data():
    train_df = pd.read_csv('fraudTrain.csv')
    test_df = pd.read_csv('fraudTest.csv')
    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)
    return train_df, test_df