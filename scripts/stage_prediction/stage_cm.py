
from pathlib import Path
import os

import numpy as np
import nibabel as nib
import pydicom

# ================= PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MASK_DIR = PROJECT_ROOT / "data" / "masks"
DICOM_DIR = PROJECT_ROOT / "data" / "NSCLC-Radiomics"

# ================= STAGE FUNCTION (CM-BASED) =================
def predict_stage_cm(diameter_cm):
    if diameter_cm <= 3:
        return "Stage I"
    elif diameter_cm <= 5:
        return "Stage II"
    elif diameter_cm <= 7:
        return "Stage III"
    else:
        return "Stage IV"

# ================= MASK FEATURES =================
def compute_mask_features(mask_path):

    mask = nib.load(str(mask_path)).get_fdata()
    mask = mask > 0

    coords = np.where(mask)

    return coords

# ================= GET DICOM FOLDER =================
def get_dicom_folder(patient_id):

    patient_path = DICOM_DIR / patient_id
    study = os.listdir(patient_path)[0]
    study_path = patient_path / study

    for series in os.listdir(study_path):
        series_path = study_path / series
        if series_path.is_dir():
            return series_path

# ================= COMPUTE DIAMETER IN CM =================
def compute_diameter_cm(coords, dicom_folder):

    # read one dicom file
    for f in os.listdir(dicom_folder):
        if f.endswith(".dcm"):
            dcm = pydicom.dcmread(str(dicom_folder / f))
            break

    dx, dy = dcm.PixelSpacing
    dz = dcm.SliceThickness

    size_x = (coords[0].max() - coords[0].min() + 1) * dx
    size_y = (coords[1].max() - coords[1].min() + 1) * dy
    size_z = (coords[2].max() - coords[2].min() + 1) * dz

    # convert mm → cm
    size_x /= 10
    size_y /= 10
    size_z /= 10

    return max(size_x, size_y, size_z)

# ================= MAIN =================
num = input("Enter patient number (e.g. 001): ").strip()
patient_id = f"LUNG1-{num}"

mask_path = MASK_DIR / f"{patient_id}_MASK.nii"

coords = compute_mask_features(mask_path)

dicom_folder = get_dicom_folder(patient_id)

diameter_cm = compute_diameter_cm(coords, dicom_folder)

stage = predict_stage_cm(diameter_cm)

# ================= OUTPUT =================
print("\n===== STAGE PREDICTION (CM-BASED) =====")
print("Patient ID           :", patient_id)
print("Tumor Diameter (cm)  :", round(diameter_cm, 2))
print("Predicted Stage      :", stage)
