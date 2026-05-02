from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Define feature groups
NUMERIC_FEATURES = [
    "prior_gpa", "attendance_pct", "quiz_avg", "assign_avg", 
    "midterm", "study_hours_wk", "commute_min"
]
CATEGORICAL_FEATURES = ["gender", "school_type", "parent_edu"]

def get_preprocessing_pipeline():
    # Pipeline for numerical data: Impute missing values then scale
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Pipeline for categorical data: Impute then One-Hot Encode
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine into a single preprocessor[cite: 1]
    preprocessor = ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES)
    ])
    
    return preprocessor