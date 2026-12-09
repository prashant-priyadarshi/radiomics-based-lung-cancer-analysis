
from pathlib import Path

import pandas as pd


# ================= PROJECT CONFIG =================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "outputs" / "testing_mask_features.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "testing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "testing_efficientnet_calculated_mean_only.csv"


# ================= LOAD MASK FEATURES =================

df = pd.read_csv(INPUT_FILE)

# Remove hidden column spaces
df.columns = df.columns.str.strip()

# Remove duplicate rows
df = df.drop_duplicates()

print("Dataset shape:", df.shape)


# ================= EFFICIENTNET EQUATION =================
# EfficientNet-B0 equation:
# Mean = 0.0868
#        + 4.355e-9 * Mask_Volume
#        - 1.0180 * Mask_Fill_Ratio
#        - 3.442e-10 * Mask_BBox_Volume

df["Calculated_Mean"] = (
    0.0868
    + 4.355e-9 * df["Mask_Volume"]
    - 1.0180 * df["Mask_Fill_Ratio"]
    - 3.442e-10 * df["Mask_BBox_Volume"]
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


# ================= SAVE CSV =================

result_df.to_csv(OUTPUT_FILE, index=False)

print("\n✅ CSV saved at:", OUTPUT_FILE)
