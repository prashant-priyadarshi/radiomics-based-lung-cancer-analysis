
import os
from pathlib import Path

import numpy as np
import nibabel as nib
import pydicom

# ================= PATHS =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MASK_DIR = PROJECT_ROOT / "data" / "masks"
DICOM_DIR = PROJECT_ROOT / "data" / "NSCLC-Radiomics"

# ================= STAGE FUNCTION =================
def predict_stage_cm(d):
    if d <= 3:
        return "Stage I"
    elif d <= 5:
        return "Stage II"
    elif d <= 7:
        return "Stage III"
    else:
        return "Stage IV"

# ================= MAIN =================
num = input("Enter patient number (e.g. 001): ").strip()
patient_id = f"LUNG1-{num}"

# ---------- Load Mask ----------
mask_path = MASK_DIR / f"{patient_id}_MASK.nii"

mask = nib.load(str(mask_path)).get_fdata()
mask = mask > 0

coords = np.where(mask)

# ---------- Find DICOM ----------
patient_path = DICOM_DIR / patient_id
study = os.listdir(patient_path)[0]
study_path = patient_path / study

series_path = None
for s in os.listdir(study_path):
    p = study_path / s
    if p.is_dir():
        series_path = p
        break

# ---------- Read ONE DICOM ----------
for f in os.listdir(series_path):
    if f.endswith(".dcm"):
        dcm = pydicom.dcmread(str(series_path / f))
        break

dx, dy = dcm.PixelSpacing
dz = dcm.SliceThickness

# ---------- Compute Tumor Size ----------
size_x = (coords[0].max() - coords[0].min() + 1) * dx
size_y = (coords[1].max() - coords[1].min() + 1) * dy
size_z = (coords[2].max() - coords[2].min() + 1) * dz

# mm → cm
size_x /= 10
size_y /= 10
size_z /= 10

diameter = max(size_x, size_y, size_z)

# ---------- Stage ----------
stage = predict_stage_cm(diameter)

# ---------- Output ----------
print("\n===== STAGE PREDICTION =====")
print("Patient ID           :", patient_id)
print("Tumor Diameter (cm)  :", round(diameter, 2))
print("Predicted Stage      :", stage)
