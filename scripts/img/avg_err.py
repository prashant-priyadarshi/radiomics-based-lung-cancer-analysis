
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

output_file = FIGURE_DIR / "figure_error_boxplot.png"

# Load sheets (skip equation row)
resnet = pd.read_excel(file, sheet_name="Resnet", header=1)
vgg = pd.read_excel(file, sheet_name="VGG", header=1)
densenet = pd.read_excel(file, sheet_name="Densenet", header=1)
efficient = pd.read_excel(file, sheet_name="Efficient", header=1)
mobilenet = pd.read_excel(file, sheet_name="Mobilenet", header=1)

# Clean column names
for df in [resnet, vgg, densenet, efficient, mobilenet]:
    df.columns = df.columns.str.strip()

# Convert Difference column to numeric
resnet_err = pd.to_numeric(resnet["Difference"], errors="coerce").dropna()
vgg_err = pd.to_numeric(vgg["Difference"], errors="coerce").dropna()
dense_err = pd.to_numeric(densenet["Difference"], errors="coerce").dropna()
eff_err = pd.to_numeric(efficient["Difference"], errors="coerce").dropna()
mobile_err = pd.to_numeric(mobilenet["Difference"], errors="coerce").dropna()

data = [resnet_err, vgg_err, dense_err, eff_err, mobile_err]

labels = [
    "ResNet18",
    "VGG16",
    "DenseNet121",
    "EfficientNet-B0",
    "MobileNetV2"
]

plt.figure(figsize=(8, 5))

plt.boxplot(data, labels=labels)

plt.xlabel("CNN Architecture")
plt.ylabel("Prediction Error")
plt.title("Distribution of Prediction Errors Across CNN Models")

plt.tight_layout()
plt.grid(alpha=0.3)
plt.savefig(output_file, dpi=300)

plt.show()

print("Figure saved at:", output_file)
