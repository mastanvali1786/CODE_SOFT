import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split_data():
    data = pd.read_csv("Churn_Modelling.csv")

    target_column = "Exited"
    data = data.drop(columns=['RowNumber', 'CustomerId', 'Surname'])
    X = data.drop(columns=[target_column])
    y = data[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X, X_train, X_test, y_train, y_test