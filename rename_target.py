import pandas as pd

df = pd.read_csv("heart.csv")
df.rename(columns={"condition": "target"}, inplace=True)
df.to_csv("heart.csv", index=False)

print("✅ Renamed 'condition' to 'target' and saved successfully!")
