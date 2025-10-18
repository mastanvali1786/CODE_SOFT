from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils import compute_sample_weight

def build_pipeline(preprocessor, y_train):
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

    gb_model = GradientBoostingClassifier(
        n_estimators=400,    learning_rate=0.05,
        max_depth=4,    min_samples_split=20,
        min_samples_leaf=10,    subsample=0.8,
        random_state=42
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', gb_model)
    ])
    
    return pipeline, sample_weights