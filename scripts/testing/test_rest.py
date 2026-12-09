
from pathlib import Path

import pandas as pd


# ================= PROJECT CONFIG =================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "outputs" / "testing_mask_features.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "testing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "testing_resnet18_calculated_mean_only.csv"


# ================= LOAD MASK FEATURES =================

df = pd.read_csv(INPUT_FILE)

# Remove hidden spaces if any
df.columns = df.columns.str.strip()

# Remove duplicate rows
df = df.drop_duplicates()

print("Dataset shape:", df.shape)


# ================= RESNET18 EQUATION =================
# resnet18_Mean_pred =
# 0.8914
# + 3.41e-8 * Mask_Volume
# - 4.05 * Mask_Fill_Ratio
# - 1.75e-9 * Mask_BBox_Volume

df["Calculated_Mean"] = (
    0.8914
    + 3.41e-8 * df["Mask_Volume"]
    - 4.05 * df["Mask_Fill_Ratio"]
    - 1.75e-9 * df["Mask_BBox_Volume"]
)


# ================= FINAL OUTPUT =================

result_df = df[[
    "Patient_ID",
    "Mask_Volume",
    "Mask_Fill_Ratio",
    "Mask_BBox_Volume",
    "Calculated_Mean"
]]

print("\nSample Output:")
print(result_df.head())


# ================= SAVE AS CSV =================

result_df.to_csv(OUTPUT_FILE, index=False)

print("\n✅ CSV saved at:", OUTPUT_FILE)
