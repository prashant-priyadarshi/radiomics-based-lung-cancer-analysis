
from pathlib import Path

import numpy as np
import nibabel as nib

# ================= PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MASK_DIR = PROJECT_ROOT / "data" / "masks"

# ================= STAGE FUNCTION =================
def predict_stage(volume):
    if volume < 5000:
        return "Stage I"
    elif volume < 15000:
        return "Stage II"
    elif volume < 30000:
        return "Stage III"
    else:
        return "Stage IV"

# ================= MASK FEATURES =================
def compute_mask_features(mask_path):

    mask = nib.load(str(mask_path)).get_fdata()
    mask = mask > 0

    volume = int(np.sum(mask))
    fill_ratio = volume / mask.size

    coords = np.where(mask)
    bbox_volume = (
        (coords[0].max() - coords[0].min() + 1) *
        (coords[1].max() - coords[1].min() + 1) *
        (coords[2].max() - coords[2].min() + 1)
    )

    return volume, fill_ratio, bbox_volume

# ================= MAIN =================
num = input("Enter patient number (e.g. 001): ").strip()
patient_id = f"LUNG1-{num}"

mask_path = MASK_DIR / f"{patient_id}_MASK.nii"

volume, fill_ratio, bbox = compute_mask_features(mask_path)

stage = predict_stage(volume)

# ================= OUTPUT =================
print("\n===== STAGE PREDICTION =====")
print("Patient ID           :", patient_id)
print("Mask Volume          :", volume)
print("Fill Ratio           :", fill_ratio)
print("BBox Volume          :", bbox)
print("Predicted Stage      :", stage)
