from sklearn.preprocessing import StandardScaler, LabelEncoder

def preprocess_data(train_df, test_df):
    useful_cols = [
        'amt', 'category', 'gender', 'city_pop', 'lat', 'long', 
        'merch_lat', 'merch_long', 'is_fraud'
    ]

  
    train_df = train_df[useful_cols].copy()
    test_df = test_df[useful_cols].copy()
    
  

    cat_cols = ['category', 'gender']
    encoder = LabelEncoder()
    for col in cat_cols:
        if col in train_df.columns:
            train_df[col] = encoder.fit_transform(train_df[col])
            test_df[col] = encoder.transform(test_df[col])

    scaler = StandardScaler()
    num_cols = ['amt', 'city_pop', 'lat', 'long', 'merch_lat', 'merch_long']
    train_df[num_cols] = scaler.fit_transform(train_df[num_cols])
    test_df[num_cols] = scaler.transform(test_df[num_cols])

    X_train = train_df.drop('is_fraud', axis=1)
    y_train = train_df['is_fraud']
    X_test = test_df.drop('is_fraud', axis=1)
    y_test = test_df['is_fraud']
    
    print(f"\nTrain samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Fraud ratio in train: {y_train.mean():.4f}")
    print(f"Fraud ratio in test: {y_test.mean():.4f}")

    return X_train, y_train, X_test, y_test