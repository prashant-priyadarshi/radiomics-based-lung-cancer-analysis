
from pathlib import Path

import pandas as pd
import numpy as np

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ================= CONFIG =================
CSV_PATH = PROJECT_ROOT / "data" / "lung_kaggle" / "lung_stats.csv"

# ===== YOUR RESNET EQUATION =====
def predict_ct_mean(mask_volume, fill_ratio, bbox_volume):
    return (
        0.8914
        + 3.41e-8 * mask_volume
        - 4.05 * fill_ratio
        - 1.75e-9 * bbox_volume
    )

# ================= LOAD DATA =================
df = pd.read_csv(CSV_PATH)

# ================= FEATURE CONVERSION =================
df["Mask_Volume"] = df["lung_area_px"]
df["Mask_Fill_Ratio"] = df["lung_volume_fraction"]

# Avoid division by zero
df["Mask_BBox_Volume"] = (
    df["Mask_Volume"] /
    (df["Mask_Fill_Ratio"] + 1e-8)
)

df["Actual_CT_Mean"] = df["lung_mean_hu"]

# ================= PREDICTION =================
df["Predicted_CT_Mean"] = df.apply(
    lambda r: predict_ct_mean(
        r["Mask_Volume"],
        r["Mask_Fill_Ratio"],
        r["Mask_BBox_Volume"]
    ),
    axis=1
)

df["Absolute_Error"] = np.abs(
    df["Actual_CT_Mean"] - df["Predicted_CT_Mean"]
)

# ================= RESULTS =================
print("\n===== EQUATION VALIDATION RESULT =====\n")

print("Total samples:", len(df))
print("Mean Error   :", df["Absolute_Error"].mean())
print("Max Error    :", df["Absolute_Error"].max())
print("Min Error    :", df["Absolute_Error"].min())

# Save results
# out_path = PROJECT_ROOT / "outputs" / "indian_dataset_equation_results.csv"
# df.to_csv(out_path, index=False)

# print("\nResults saved →", out_path)
