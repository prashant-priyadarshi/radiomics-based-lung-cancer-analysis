
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr, shapiro
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ================= LOAD DATA =================
file_path = PROJECT_ROOT / "outputs" / "final_features_efficientnet.csv"

df = pd.read_csv(file_path)
df.columns = df.columns.str.strip()

print("Dataset shape:", df.shape)
print(df.head())

# ================= FEATURES =================
features_ct = [
    "efficientnet_b0_Mean",
    "efficientnet_b0_Std",
    "efficientnet_b0_Max"
]

features_mask = [
    "Mask_Volume",
    "Mask_Fill_Ratio",
    "Mask_BBox_Volume"
]

# ================= CORRELATION =================
print("\n=== Spearman Correlation (EfficientNet-B0) ===")

for ct in features_ct:
    for mask in features_mask:
        r, p = spearmanr(df[ct], df[mask])
        print(f"{ct} vs {mask} : r={r:.3f}, p={p:.4f}")

# ================= REGRESSION =================
X = df[features_mask]
X = sm.add_constant(X)

y = df["efficientnet_b0_Mean"]

model = sm.OLS(y, X).fit()

print("\n========== EFFICIENTNET-B0 REGRESSION ==========")
print(model.summary())

# ================= NORMALITY CHECK =================
residuals = model.resid
stat, p = shapiro(residuals)

print("\nShapiro-Wilk p-value:", p)

# ================= MULTICOLLINEARITY =================
vif = pd.DataFrame()
vif["Feature"] = X.columns
vif["VIF"] = [
    variance_inflation_factor(X.values, i)
    for i in range(X.shape[1])
]

print("\nVIF Table:")
print(vif)
