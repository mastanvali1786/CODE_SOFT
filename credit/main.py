
import Loading
import Preprocessing

import Model
import Evaluation

def main():
    train_df, test_df = Loading.load_data()
    
    X_train, y_train, X_test, y_test = Preprocessing.preprocess_data(
        train_df, test_df)
    
    model = Model.train_model(X_train, y_train)
    
    Evaluation.evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    main()