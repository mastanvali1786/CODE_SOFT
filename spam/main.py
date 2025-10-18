import loading
import FE
import Model
import Evaluation
from loading import preprocess_text 
def main():
    df = loading.load_data()
    
    X, y, tfidf = FE.create_features(df)
    
    model, X_test, y_test = Model.train_model(X, y)
    
    Evaluation.evaluate_model(model, X_test, y_test)
    
    print("\n--- Live Spam Tester ---")
    while True:
        user_message = input("Please enter a message (or type 'exit' to quit): ")
        
        if user_message.lower() == 'exit':
            break
            
        processed_message = preprocess_text(user_message)

        vectorized_message = tfidf.transform([processed_message])

        prediction = model.predict(vectorized_message)[0]

        if prediction == 1:
            print(">>> Result: SPAM message. ")
        else:
            print(">>> Result: HAM message. ")

if __name__ == "__main__":
    main()