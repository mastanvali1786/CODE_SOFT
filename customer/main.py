# main.py
import Loading
import Preprocessing
import Model
import TrainEvaluate  # <--- RENAMED from T&E

def main():
    # 1. Load and split data
    X, X_train, X_test, y_train, y_test = Loading.load_and_split_data()
    
    # 2. Create the preprocessor
    preprocessor = Preprocessing.create_preprocessor(X)
    
    # 3. Build the pipeline and sample weights
    pipeline, sample_weights = Model.build_pipeline(preprocessor, y_train)
    
    # 4. Train and evaluate the model
    TrainEvaluate.train_and_evaluate(  # <--- UPDATED to use new name
        pipeline, X_train, y_train, X_test, y_test, sample_weights
    )

# This standard Python line ensures main() runs when you execute the script
if __name__ == "__main__":
    main()