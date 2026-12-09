
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr, shapiro
import statsmodels.api as sm
import matplotlib.pyplot as plt
from statsmodels.stats.outliers_influence import variance_inflation_factor
import seaborn as sns

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ================= LOAD DATA =================
cnn_file = PROJECT_ROOT / "outputs" / "ct_cnn_multilayer_resnet18.csv"
mask_file = PROJECT_ROOT / "outputs" / "mask_features.csv"

df_cnn = pd.read_csv(cnn_file)
df_mask = pd.read_csv(mask_file)

print("CNN Columns:", df_cnn.columns)
print("Mask Columns:", df_mask.columns)

# ================= MERGE DATA =================
df = pd.merge(df_cnn, df_mask, on="Patient_ID", how="inner")

print("\nMerged Dataset Shape:", df.shape)
print(df.head())

# ================= FEATURES =================
features_ct = [
    "resnet18_Mean",
    "resnet18_Std",
    "resnet18_Max"
]

features_mask = [
    "Mask_Volume",
    "Mask_Fill_Ratio",
    "Mask_BBox_Volume"
]

df_model = df[features_ct + features_mask]

# ================= SPEARMAN CORRELATION =================
print("\n=== Spearman Correlation (Multilayer ResNet) ===")

for ct in features_ct:
    for mask in features_mask:
        r, p = spearmanr(df[ct], df[mask])
        print(f"{ct} vs {mask} : r = {r:.3f}, p = {p:.4f}")

# ================= REGRESSION =================
X = df[features_mask]
X = sm.add_constant(X)

y = df["resnet18_Mean"]

model = sm.OLS(y, X).fit()

print("\n========== MULTILAYER RESNET REGRESSION ==========")
print(model.summary())

# ================= RESIDUAL ANALYSIS =================
residuals = model.resid

plt.scatter(model.fittedvalues, residuals)
plt.axhline(0, color="red")
plt.xlabel("Predicted values")
plt.ylabel("Residuals")
plt.title("Residual Verification Plot")
plt.show()

# ================= NORMALITY TEST =================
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

# ================= SCATTER ANALYSIS =================
plt.figure(figsize=(6, 4))
plt.scatter(df["Mask_Volume"], df["resnet18_Std"])
plt.xlabel("Mask Volume")
plt.ylabel("ResNet Multilayer Std")
plt.title("Tumor Volume vs Feature Heterogeneity")
plt.show()

plt.figure(figsize=(6, 4))
plt.scatter(df["Mask_Fill_Ratio"], df["resnet18_Max"])
plt.xlabel("Mask Fill Ratio")
plt.ylabel("ResNet Multilayer Max")
plt.title("Tumor Compactness vs Max Activation")
plt.show()

# ================= CORRELATION HEATMAP =================
plt.figure(figsize=(7, 5))

sns.heatmap(
    df_model.corr(method="spearman"),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Spearman Correlation Between Multilayer CNN and Mask Features")
plt.show()
