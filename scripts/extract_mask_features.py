
import os
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

# ================= CONFIG =================

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Mask dataset directory
MASK_DIR = PROJECT_ROOT / "data" / "masks"

# Output directory
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "mask_features.csv"

# ================= FEATURE EXTRACTION =================

rows = []

for file in sorted(os.listdir(MASK_DIR)):

    if not file.endswith(".nii"):
        continue

    patient_id = file.replace("_MASK.nii", "")
    mask_path = MASK_DIR / file

    mask = nib.load(str(mask_path)).get_fdata()
    mask = mask > 0

    mask_volume = int(np.sum(mask))
    total_voxels = mask.size
    fill_ratio = mask_volume / total_voxels

    coords = np.where(mask)

    if len(coords[0]) > 0:
        bbox_volume = (
            (coords[0].max() - coords[0].min() + 1) *
            (coords[1].max() - coords[1].min() + 1) *
            (coords[2].max() - coords[2].min() + 1)
        )
    else:
        bbox_volume = 0

    rows.append({
        "Patient_ID": patient_id,
        "Mask_Volume": mask_volume,
        "Mask_Fill_Ratio": fill_ratio,
        "Mask_BBox_Volume": bbox_volume
    })

# ================= SAVE RESULTS =================

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)

print("✅ Mask features saved →", OUT_CSV)
print("🎯 Total masks processed:", len(df))
