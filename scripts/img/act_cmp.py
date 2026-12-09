
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ================= FILE PATH =================
file = PROJECT_ROOT / "outputs" / "calculated" / "Master.xlsx"

# ================= OUTPUT PATH =================
FIGURE_DIR = PROJECT_ROOT / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

output_file = FIGURE_DIR / "figure1_cnn_activation_comparison.png"

# Load each sheet
resnet = pd.read_excel(file, sheet_name="Resnet")
vgg = pd.read_excel(file, sheet_name="VGG")
densenet = pd.read_excel(file, sheet_name="Densenet")
efficient = pd.read_excel(file, sheet_name="Efficient")
mobilenet = pd.read_excel(file, sheet_name="Mobilenet")

# Compute mean activation
models = {
    "ResNet18": resnet["resnet18_Mean"].mean(),
    "VGG16": vgg["vgg16_Mean"].mean(),
    "DenseNet121": densenet["densenet121_Mean"].mean(),
    "EfficientNet-B0": efficient["efficientnet_b0_Mean"].mean(),
    "MobileNetV2": mobilenet["MobileNet_Mean"].mean()
}

names = list(models.keys())
values = list(models.values())

plt.figure(figsize=(8, 5))

bars = plt.bar(names, values)

plt.xlabel("CNN Architecture")
plt.ylabel("Average Activation Mean")

# REMOVE background boxes
plt.grid(False)
plt.gca().set_facecolor("white")

# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.3f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(output_file, dpi=300)

plt.show()

print("Figure saved at:", output_file)
