
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
import statsmodels.api as sm

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ================= LOAD DATA =================
file_path = PROJECT_ROOT / "outputs" / "final_features_mobilenet.csv"

df = pd.read_csv(file_path)

# remove hidden column spaces (VERY IMPORTANT)
df.columns = df.columns.str.strip()

print("Dataset shape:", df.shape)
print(df.head())

# ================= FEATURES =================
features_ct = [
    "MobileNet_Mean",
    "MobileNet_Std",
    "MobileNet_Max"
]

features_mask = [
    "Mask_Volume",
    "Mask_Fill_Ratio",
    "Mask_BBox_Volume"
]

# ================= SPEARMAN CORRELATION =================
print("\n=== Spearman Correlation (MobileNetV2) ===")

for ct in features_ct:
    for mask in features_mask:
        r, p = spearmanr(df[ct], df[mask])
        print(f"{ct} vs {mask} : r={r:.3f}, p={p:.4f}")

# ================= REGRESSION =================
X = df[features_mask]
X = sm.add_constant(X)   # β0 (intercept)

y = df["MobileNet_Mean"]

model = sm.OLS(y, X).fit()

print("\n========== MOBILENETV2 REGRESSION ==========")
print(model.summary())
