import pandas as pd
import numpy as np

def create_synthetic_csv(filename="data/students.csv", n=1000):
    np.random.seed(42)
    data = {
        "prior_gpa": np.random.uniform(2.0, 4.0, n),
        "attendance_pct": np.random.uniform(50, 100, n),
        "quiz_avg": np.random.uniform(40, 100, n),
        "assign_avg": np.random.uniform(40, 100, n),
        "midterm": np.random.uniform(30, 100, n),
        "study_hours_wk": np.random.uniform(1, 30, n),
        "commute_min": np.random.uniform(10, 90, n),
        "gender": np.random.choice(["M", "F"], n),
        "school_type": np.random.choice(["Public", "Private"], n),
        "parent_edu": np.random.choice(["High School", "UG", "PG"], n),
    }
    df = pd.DataFrame(data)
    # Logic: If attendance and quiz are low, they are likely 'At Risk' (1)
    df["passed"] = ((df["attendance_pct"] * 0.4 + df["quiz_avg"] * 0.6) < 60).astype(int)
    
    # Placeholder columns to match schema
    df["final_score"] = 0 
    df["final_grade_band"] = "N/A"
    
    df.to_csv(filename, index=False)
    print(f"Dataset created with {n} rows.")

if __name__ == "__main__":
    create_synthetic_csv()