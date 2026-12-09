
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ================= INPUT FILE =================
file = PROJECT_ROOT / "outputs" / "calculated" / "MasterSheet.xlsx"

# ================= OUTPUT PATH =================
FIGURE_DIR = PROJECT_ROOT / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

output_file = FIGURE_DIR / "figure_combined_error_distribution.png"

# Load sheets (skip equation row)
resnet = pd.read_excel(file, sheet_name="Resnet", header=1)
vgg = pd.read_excel(file, sheet_name="VGG", header=1)
dense = pd.read_excel(file, sheet_name="Densenet", header=1)
efficient = pd.read_excel(file, sheet_name="Efficient", header=1)
mobile = pd.read_excel(file, sheet_name="Mobilenet", header=1)

# Extract error column
errors = {
    "ResNet18": pd.to_numeric(resnet["Difference"], errors="coerce").dropna(),
    "VGG16": pd.to_numeric(vgg["Difference"], errors="coerce").dropna(),
    "DenseNet121": pd.to_numeric(dense["Difference"], errors="coerce").dropna(),
    "EfficientNet-B0": pd.to_numeric(efficient["Difference"], errors="coerce").dropna(),
    "MobileNetV2": pd.to_numeric(mobile["Difference"], errors="coerce").dropna(),
}

plt.figure(figsize=(8, 5))

for model, err in errors.items():
    plt.hist(err, bins=15, alpha=0.5, label=model)

plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
# plt.title("Prediction Error Distribution Across CNN Models")

plt.legend()

plt.grid(alpha=0.3)
plt.tight_layout()

# Error Histogram
plt.savefig(output_file, dpi=300)

plt.show()

print("Figure saved at:", output_file)
