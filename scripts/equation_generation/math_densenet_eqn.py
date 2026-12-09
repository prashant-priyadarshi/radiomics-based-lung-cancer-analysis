
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
import seaborn as sns
import matplotlib.pyplot as plt

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ================= LOAD DATA =================
file_path = PROJECT_ROOT / "outputs" / "final_features_densenet.csv"

df = pd.read_csv(file_path)

# remove hidden spaces
df.columns = df.columns.str.strip()

print("Dataset shape:", df.shape)
print(df.head())

# ================= FEATURES =================
features_mask = [
    "Mask_Volume",
    "Mask_Fill_Ratio",
    "Mask_BBox_Volume"
]

# ================= CORRELATION =================
print("\n=== Spearman Correlation (DenseNet121) ===")

for f in features_mask:
    r, p = spearmanr(df["densenet121_Mean"], df[f])
    print(f"densenet121_Mean vs {f} : r={r:.3f}, p={p:.4f}")

# ================= REGRESSION =================
X = df[features_mask]
X = sm.add_constant(X)

y = df["densenet121_Mean"]

model = sm.OLS(y, X).fit()

print("\n========== DENSENET121 REGRESSION ==========")
print(model.summary())

# ================= HEATMAP =================
plt.figure(figsize=(7, 5))

sns.heatmap(
    df[["densenet121_Mean"] + features_mask].corr(method="spearman"),
    annot=True,
    cmap="coolwarm"
)

plt.title("DenseNet121 Correlation Heatmap")
plt.show()
