import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pickle, json, os

# Load dataset
df = pd.read_csv("labeled_rockfall_data.csv")

# Define label (threshold risk)
df["is_fall"] = (df["risk"] >= 0.5).astype(int)

# Features and target
features = ['slope_angle','crack_density','displacement','strain',
            'pore_pressure','rainfall','temperature','vibration']
X = df[features]
y = df["is_fall"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
])

pipeline.fit(X_train, y_train)

# Save artifacts using pickle
os.makedirs("model", exist_ok=True)
with open("model/rf_model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

meta = {
    "features": features,
    "label": "is_fall"
}
with open("model/meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print("✅ Model trained and saved")
