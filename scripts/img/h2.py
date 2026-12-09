
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Input workbook (local/private file; not included in public repository)
INPUT_FILE = PROJECT_ROOT / "outputs" / "calculated" / "MasterSheet.xlsx"

# Output figure
OUTPUT_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "figure_correlation_heatmap.png"


# Load sheets
resnet = pd.read_excel(INPUT_FILE, sheet_name="Resnet", header=1)
vgg = pd.read_excel(INPUT_FILE, sheet_name="VGG", header=1)
densenet = pd.read_excel(INPUT_FILE, sheet_name="Densenet", header=1)
efficient = pd.read_excel(INPUT_FILE, sheet_name="Efficient", header=1)
mobilenet = pd.read_excel(INPUT_FILE, sheet_name="Mobilenet", header=1)


# Clean columns
for df_sheet in [resnet, vgg, densenet, efficient, mobilenet]:
    df_sheet.columns = df_sheet.columns.str.strip()


# Create master dataframe
df = pd.DataFrame({
    "Mask_Volume": resnet["Mask_Volume"],
    "Mask_Fill_Ratio": resnet["Mask_Fill_Ratio"],
    "Mask_BBox_Volume": resnet["Mask_BBox_Volume"],
    "ResNet18_Mean": resnet["resnet18_Mean"],
    "VGG16_Mean": vgg["vgg16_Mean"],
    "DenseNet121_Mean": densenet["densenet121_Mean"],
    "EfficientNet_B0_Mean": efficient["efficientnet_b0_Mean"],
    "MobileNetV2_Mean": mobilenet["MobileNet_Mean"]
})


# Compute Spearman correlation
corr = df.corr(method="spearman")


# Plot
plt.figure(figsize=(8, 6))

sns.set_style("white")

sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    linewidths=0.5,
    square=True,
    cbar_kws={"shrink": 0.8}
)

plt.title(
    "Spearman Correlation between CNN Features and Radiomic Features",
    fontsize=12
)

plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)

plt.tight_layout()

plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")

plt.show()
