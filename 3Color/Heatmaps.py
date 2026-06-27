import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load results
df = pd.read_csv("results.csv")
print("Columns in CSV:", df.columns.tolist())  # <-- Check what we have

# Try to map columns automatically
rename_map = {}

# Example: detect columns containing certain keywords
for col in df.columns:
    low = col.lower()
    if "component" in low and "size" not in low:
        rename_map[col] = "num_components"
    elif "spectral" in low and "gap" in low:
        rename_map[col] = "spectral_gap"
    elif "largest" in low or ("component" in low and "size" in low):
        rename_map[col] = "largest_component"

df.rename(columns=rename_map, inplace=True)

# Verify
expected_cols = {"n", "p", "trial", "colorable", "num_components", "spectral_gap", "largest_component"}
missing = expected_cols - set(df.columns)
if missing:
    raise ValueError(f"Missing columns after rename: {missing}")

# Filter only colorable graphs
df = df[df["colorable"] == True].copy()

# Fill missing numeric values with 0
numeric_cols = ["num_components", "spectral_gap", "largest_component"]
df[numeric_cols] = df[numeric_cols].fillna(0)

def plot_heatmap(data, value_col, title, cmap="viridis"):
    pivot = data.pivot_table(index="n", columns="p", values=value_col, aggfunc=np.mean)

    plt.figure(figsize=(10, 6))
    im = plt.imshow(pivot.values, aspect="auto", origin="lower", 
                    extent=[pivot.columns.min(), pivot.columns.max(), pivot.index.min(), pivot.index.max()],
                    cmap=cmap)
    plt.colorbar(im, label=value_col)
    plt.title(title)
    plt.xlabel("Edge probability p")
    plt.ylabel("Number of vertices n")
    plt.show()

plot_heatmap(df, "num_components", "Average Connected Components in Solution Space")
plot_heatmap(df, "spectral_gap", "Average Spectral Gap of Solution Space")
plot_heatmap(df, "largest_component", "Average Largest Component Size in Solution Space")
