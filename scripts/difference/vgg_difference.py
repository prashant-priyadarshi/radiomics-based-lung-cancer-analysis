
from pathlib import Path

import pandas as pd


# ================= PROJECT PATHS =================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "outputs" / "mask_features.csv"
OUTPUT_FILE = PROJECT_ROOT / "outputs" / "vgg16_calculated_mean_only.csv"


# ================= LOAD MASK FEATURES =================

df = pd.read_csv(INPUT_FILE)

# Remove hidden spaces if any
df.columns = df.columns.str.strip()

# Remove duplicate rows
df = df.drop_duplicates()

print("Dataset shape:", df.shape)


# ================= CALCULATED MEAN =================

df["Calculated_Mean"] = (
    0.1492
    - 1.724e-9 * df["Mask_Volume"]
    - 0.1299 * df["Mask_Fill_Ratio"]
    + 1.392e-10 * df["Mask_BBox_Volume"]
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
