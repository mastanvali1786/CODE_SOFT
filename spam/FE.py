from sklearn.feature_extraction.text import TfidfVectorizer
from loading import preprocess_text 
def create_features(df):
    df['transformed_message'] = df['message'].apply(preprocess_text)
    print("Data preparation complete.\n")

    tfidf = TfidfVectorizer(max_features=3000)

    X = tfidf.fit_transform(df['transformed_message']).toarray()
    y = df['label'].values
    
    return X, y, tfidf