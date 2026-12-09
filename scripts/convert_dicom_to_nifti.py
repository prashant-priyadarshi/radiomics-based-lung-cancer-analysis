
import os
from pathlib import Path

import SimpleITK as sitk

# ================= CONFIG =================

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Input DICOM dataset directory
DICOM_ROOT = PROJECT_ROOT / "data" / "NSCLC-Radiomics"

# Output directories
OUT_IMG_DIR = PROJECT_ROOT / "data" / "images"
OUT_MASK_DIR = PROJECT_ROOT / "data" / "masks"

OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
OUT_MASK_DIR.mkdir(parents=True, exist_ok=True)


# ================= FUNCTIONS =================

def load_dicom_series(folder):

    reader = sitk.ImageSeriesReader()

    series_ids = reader.GetGDCMSeriesIDs(str(folder))

    if not series_ids:
        return None

    files = reader.GetGDCMSeriesFileNames(str(folder), series_ids[0])

    reader.SetFileNames(files)

    return reader.Execute()


# ================= MAIN =================

print("🔄 Starting DICOM → NIfTI conversion...\n")

for patient in sorted(os.listdir(DICOM_ROOT)):

    patient_path = DICOM_ROOT / patient

    if not patient_path.is_dir():
        continue

    print(f"👤 Patient: {patient}")

    study = os.listdir(patient_path)[0]
    study_path = patient_path / study

    ct_folder = None
    seg_folder = None

    for f in os.listdir(study_path):

        if f.startswith("0.") and "NA" in f:
            ct_folder = study_path / f

        if "Segmentation" in f:
            seg_folder = study_path / f

    # ---- CT ----

    if ct_folder:

        ct_img = load_dicom_series(ct_folder)

        if ct_img:
            out_ct = OUT_IMG_DIR / f"{patient}_CT.nii.gz"

            sitk.WriteImage(ct_img, str(out_ct))

            print("   ✅ CT saved")

    # ---- MASK ----

    if seg_folder:

        seg_img = load_dicom_series(seg_folder)

        if seg_img:

            if seg_img.GetDimension() == 4:

                print("   ⚠ 4D segmentation detected → extracting 3D mask")

                seg_img = seg_img[:, :, :, 0]

            seg_img = sitk.Cast(seg_img > 0, sitk.sitkUInt8)

            out_mask = OUT_MASK_DIR / f"{patient}_MASK.nii.gz"

            sitk.WriteImage(seg_img, str(out_mask))

            print("   ✅ MASK saved")

    print()

print("🎉 ALL CONVERSIONS COMPLETED")
