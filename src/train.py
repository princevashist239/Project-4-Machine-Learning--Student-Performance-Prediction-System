import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from pipeline import get_preprocessing_pipeline

def train_model(data_path):
    # Load dataset
    df = pd.read_csv(data_path)
    
    # Define Target and Features
    X = df.drop(columns=["final_score", "final_grade_band", "passed"])
    y = df["passed"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)

    # Build the full ML Pipeline
    model_pipeline = Pipeline([
        ("preprocessor", get_preprocessing_pipeline()),
        ("clf", XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=5))
    ])

    # Fit the model
    model_pipeline.fit(X_train, y_train)

    # Save the model artifact
    joblib.dump(model_pipeline, "models/student_perf_model.joblib")
    print("Model saved successfully in models/ folder.")

if __name__ == "__main__":
    train_model("data/students.csv")