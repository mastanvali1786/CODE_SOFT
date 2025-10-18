import pickle
from loading import preprocess_text 

try:
    with open('spam_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
except FileNotFoundError:
    print("Error: Model files not found.")
    print("Please run 'python train.py' first to train and save the model.")
    exit()

user_message = input("Please enter a message to classify: ")

processed_message = preprocess_text(user_message)

vectorized_message = tfidf.transform([processed_message])

prediction = model.predict(vectorized_message)[0]

if prediction == 1:
    print("SPAM message. ")
else:
    print("HAM message. ")