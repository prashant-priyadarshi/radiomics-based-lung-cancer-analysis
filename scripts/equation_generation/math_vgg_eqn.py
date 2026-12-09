
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, shapiro
from statsmodels.stats.outliers_influence import variance_inflation_factor
import seaborn as sns

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ================= LOAD DATA =================
file_path = PROJECT_ROOT / "outputs" / "final_features_vgg.csv"

df = pd.read_csv(file_path)

print("Dataset shape:", df.shape)
print(df.head())

# ================= FEATURES =================
features_mask = [
    "Mask_Volume",
    "Mask_Fill_Ratio",
    "Mask_BBox_Volume"
]

# ================= CORRELATION CHECK =================
print("\n=== Spearman Correlation (VGG16 vs Mask Features) ===")

for mask in features_mask:
    r, p = spearmanr(df["vgg16_Mean"], df[mask])
    print(f"vgg16_Mean vs {mask} : r = {r:.3f}, p = {p:.4f}")

# ================= REGRESSION MODEL =================
X = df[features_mask]
X = sm.add_constant(X)     # adds β0 (intercept)

y = df["vgg16_Mean"]       # TARGET VARIABLE (VGG16)

model_vgg = sm.OLS(y, X).fit()

print("\n========== VGG16 REGRESSION RESULT ==========")
print(model_vgg.summary())

# ================= RESIDUAL CHECK =================
residuals = model_vgg.resid

plt.figure()
plt.scatter(model_vgg.fittedvalues, residuals)
plt.axhline(0, color="red")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Verification Plot (VGG16)")
plt.show()

# ================= NORMALITY TEST =================
stat, p = shapiro(residuals)
print("\nShapiro-Wilk p-value:", p)

# ================= VIF CHECK =================
vif = pd.DataFrame()
vif["Feature"] = X.columns
vif["VIF"] = [
    variance_inflation_factor(X.values, i)
    for i in range(X.shape[1])
]

print("\nVIF Table:")
print(vif)

# ================= HEATMAP =================
plt.figure(figsize=(7, 5))
sns.heatmap(
    df[["vgg16_Mean"] + features_mask].corr(method="spearman"),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Spearman Correlation Heatmap (VGG16)")
plt.show()
