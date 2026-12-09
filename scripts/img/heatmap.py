
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Input workbook (private local file)
INPUT_FILE = PROJECT_ROOT / "outputs" / "calculated" / "MasterSheet.xlsx"

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "figure_correlation_heatmap.png"


# Load sheets (skip equation row)
resnet = pd.read_excel(INPUT_FILE, sheet_name="Resnet", header=1)
vgg = pd.read_excel(INPUT_FILE, sheet_name="VGG", header=1)
densenet = pd.read_excel(INPUT_FILE, sheet_name="Densenet", header=1)
efficient = pd.read_excel(INPUT_FILE, sheet_name="Efficient", header=1)
mobilenet = pd.read_excel(INPUT_FILE, sheet_name="Mobilenet", header=1)


# Clean column names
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


# Compute correlation
corr = df.corr(method="spearman")


# Plot
plt.figure(figsize=(10, 8))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

# plt.title("Correlation Between Radiomic Features and CNN Activations")

plt.tight_layout()

plt.savefig(OUTPUT_FILE, dpi=300)

plt.show()
