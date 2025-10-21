# train_model.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv("heart.csv")

# Ensure target column exists and is named 'target'
if 'target' not in data.columns:
    raise Exception("No 'target' column found in heart.csv. Rename the label column to 'target'.")

X = data.drop('target', axis=1)
y = data['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"Model trained. Test accuracy: {acc:.4f}")

# Save
joblib.dump(model, "heart_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("Saved: heart_model.pkl and scaler.pkl")
