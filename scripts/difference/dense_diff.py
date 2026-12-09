
from pathlib import Path

import pandas as pd


# ================= PROJECT PATHS =================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "outputs" / "mask_features.csv"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "densenet121_calculated_mean_only.csv"


# ================= LOAD MASK FEATURES =================

df = pd.read_csv(INPUT_FILE)

# Remove hidden spaces if any
df.columns = df.columns.str.strip()

# Remove duplicate rows
df = df.drop_duplicates()

print("Dataset shape:", df.shape)


# ================= DENSENET121 EQUATION =================

# densenet121_Mean_pred =
# 0.4364
# + 1.061e-08 * Mask_Volume
# - 1.2581 * Mask_Fill_Ratio
# - 4.57e-10 * Mask_BBox_Volume

df["Calculated_Mean"] = (
    0.4364
    + 1.061e-08 * df["Mask_Volume"]
    - 1.2581 * df["Mask_Fill_Ratio"]
    - 4.57e-10 * df["Mask_BBox_Volume"]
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

print("\nCSV saved at:", OUTPUT_FILE)
