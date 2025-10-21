# preprocess.py
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Replace with your raw file name
raw_file = "heart_raw.csv"
df = pd.read_csv(raw_file)

# Basic cleaning: fill missing numeric values with mean
df = df.copy()
numeric_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# Example encoding — adjust names to match your dataset
if 'sex' in df.columns:
    df['sex'] = df['sex'].map({'male':1,'female':0}).fillna(df['sex'])

# If there are other categorical columns with strings, encode them here:
# df['thal'] = df['thal'].map({'normal':1,'fixed_defect':2,'reversible_defect':3})

# Optional: scale selected numeric columns (choose according to your data)
scale_cols = ['age','trestbps','chol','thalach','oldpeak']
scale_cols = [c for c in scale_cols if c in df.columns]
if scale_cols:
    scaler = StandardScaler()
    df[scale_cols] = scaler.fit_transform(df[scale_cols])

# Final check: drop rows with any remaining NaNs (optional)
df.dropna(inplace=True)

# Save preprocessed CSV
df.to_csv("heart.csv", index=False)
print("Preprocessed CSV saved as heart.csv")
