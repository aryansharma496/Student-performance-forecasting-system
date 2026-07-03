from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_performance.csv"
MODEL_PATH = BASE_DIR / "student_performance_model.pkl"

# Load dataset
df = pd.read_csv(DATA_PATH)

# Features and Target
X = df.drop(columns=["FinalMarks"])
y = df["FinalMarks"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# Model Training
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, MODEL_PATH)

print(f"Model trained successfully and saved to {MODEL_PATH}")
print(f"Model R2 score: {model.score(X_test, y_test):.4f}")
