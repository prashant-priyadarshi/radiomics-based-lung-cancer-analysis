
from pathlib import Path

import pandas as pd


# ================= PROJECT CONFIG =================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "outputs" / "testing_mask_features.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "testing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "testing_mobilenet_calculated_mean_only.csv"


# ================= LOAD DATA =================

df = pd.read_csv(INPUT_FILE)

# Remove hidden spaces
df.columns = df.columns.str.strip()

print("Dataset shape:", df.shape)


# ================= MOBILENET EQUATION =================

df["Predicted_MobileNet_Mean"] = (
    0.1080
    - 7.177e-9 * df["Mask_Volume"]
    + 0.3274 * df["Mask_Fill_Ratio"]
    + 3.014e-10 * df["Mask_BBox_Volume"]
)


# ================= FINAL OUTPUT =================

result_df = df[[
    "Patient_ID",
    "Mask_Volume",
    "Mask_Fill_Ratio",
    "Mask_BBox_Volume",
    "Predicted_MobileNet_Mean"
]]

print("\nSample Output:")
print(result_df.head())


# ================= SAVE CSV =================

result_df.to_csv(OUTPUT_FILE, index=False)

print("\n✅ CSV saved at:", OUTPUT_FILE)
