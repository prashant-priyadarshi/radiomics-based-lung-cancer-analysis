
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Input workbook (private local file)
INPUT_FILE = PROJECT_ROOT / "outputs" / "calculated" / "MasterSheet.xlsx"

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "figure_residual_all_models.png"


models = {
    "ResNet18": ("Resnet", "resnet18_Mean"),
    "VGG16": ("VGG", "vgg16_Mean"),
    "DenseNet121": ("Densenet", "densenet121_Mean"),
    "EfficientNet-B0": ("Efficient", "efficientnet_b0_Mean"),
    "MobileNetV2": ("Mobilenet", "MobileNet_Mean")
}


plt.figure(figsize=(7, 7))

for model, (sheet, actual_col) in models.items():

    df = pd.read_excel(INPUT_FILE, sheet_name=sheet, header=1)
    df.columns = df.columns.str.strip()

    actual = pd.to_numeric(df[actual_col], errors="coerce")
    predicted = pd.to_numeric(df["Calculated_Mean"], errors="coerce")

    residuals = actual - predicted

    plt.scatter(
        predicted,
        residuals,
        label=model,
        alpha=0.6
    )


# Zero error line
plt.axhline(0, color="red", linestyle="--")

plt.xlabel("Predicted Activation Mean")
plt.ylabel("Residual (Actual − Predicted)")

# plt.title("Residual Distribution Across CNN Models")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_FILE, dpi=300)

plt.show()
