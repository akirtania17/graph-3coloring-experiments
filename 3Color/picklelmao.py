import pandas as pd
import pickle

with open("results.pkl", "rb") as f:
    results = pickle.load(f)

df = pd.DataFrame(results)
df.to_csv("results.csv", index=False)
print("Saved results.csv")