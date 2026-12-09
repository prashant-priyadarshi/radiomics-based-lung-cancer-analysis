
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Input workbook (private local file)
INPUT_FILE = PROJECT_ROOT / "outputs" / "calculated" / "MasterSheet.xlsx"

# Output directory
OUTPUT_DIR = PROJECT_ROOT / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "figure_regression_fit_all_models.png"


models = {
    "ResNet18": ("Resnet", "resnet18_Mean"),
    "VGG16": ("VGG", "vgg16_Mean"),
    "DenseNet121": ("Densenet", "densenet121_Mean"),
    "EfficientNet-B0": ("Efficient", "efficientnet_b0_Mean"),
    "MobileNetV2": ("Mobilenet", "MobileNet_Mean")
}


plt.figure(figsize=(7, 7))

all_actual = []
all_predicted = []

for model, (sheet, actual_col) in models.items():

    df = pd.read_excel(INPUT_FILE, sheet_name=sheet, header=1)
    df.columns = df.columns.str.strip()

    actual = pd.to_numeric(df[actual_col], errors="coerce")
    predicted = pd.to_numeric(df["Calculated_Mean"], errors="coerce")

    # Remove NaN rows
    valid = actual.notna() & predicted.notna()
    actual = actual[valid]
    predicted = predicted[valid]

    # Compute R²
    r2 = r2_score(actual, predicted)

    plt.scatter(
        actual,
        predicted,
        label=f"{model} (R²={r2:.3f})",
        alpha=0.6
    )

    all_actual.extend(actual)
    all_predicted.extend(predicted)


# Ideal prediction line
min_val = min(min(all_actual), min(all_predicted))
max_val = max(max(all_actual), max(all_predicted))

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    color="red",
    linestyle="--"
)

plt.xlabel("Actual Activation Mean")
plt.ylabel("Predicted Activation Mean")

# plt.title("Regression Fit Across CNN Models")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(OUTPUT_FILE, dpi=300)

plt.show()
