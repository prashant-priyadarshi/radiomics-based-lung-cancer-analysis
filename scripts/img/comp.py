
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ================= OUTPUT PATH =================
FIGURE_DIR = PROJECT_ROOT / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

output_file = FIGURE_DIR / "bar_graph.png"

# ================= DATA =================
models = ["ResNet18", "VGG16", "DenseNet121", "EfficientNet", "MobileNet"]

baseline = [0.045, 0.018, 0.057, 0.041, 0.066]
fc = [0.045, 0.026, 0.273, 0.021, 0.056]
multilayer = [0.137, 0.057, 0.058, 0.019, 0.042]
spp = [0.157, 0.010, 0.021, 0.057, 0.089]
attention = [0.144, 0.018, 0.038, 0.042, 0.065]

x = np.arange(len(models))
width = 0.15

plt.figure(figsize=(10, 6))

plt.bar(x - 2*width, baseline, width, label="Baseline")
plt.bar(x - width, fc, width, label="FC")
plt.bar(x, multilayer, width, label="Multilayer")
plt.bar(x + width, spp, width, label="SPP")
plt.bar(x + 2*width, attention, width, label="Attention")

plt.xticks(x, models, rotation=25)
plt.ylabel("R² Score")
plt.title("CNN Architecture Comparison")

plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig(output_file, dpi=300)
plt.show()

print("Figure saved at:", output_file)
