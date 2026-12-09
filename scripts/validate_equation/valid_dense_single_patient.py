
# ============================================================
# DENSENET121 SINGLE PATIENT EQUATION VALIDATION
# ============================================================

import os
from pathlib import Path

import numpy as np
import pydicom
import nibabel as nib
import torch
import torch.nn as nn
import torchvision.models as models
import cv2


# ================= PROJECT PATHS =================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = PROJECT_ROOT / "data" / "NSCLC-Radiomics"
MASK_DIR = PROJECT_ROOT / "data" / "masks"

IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ================= DENSENET121 EQUATION =================

def predict_mean(vol, fill, bbox):
    return (
        0.4364
        + 1.061e-8 * vol
        - 1.2581 * fill
        - 4.57e-10 * bbox
    )


# ================= LOAD DENSENET121 =================

model = models.densenet121(
    weights=models.DenseNet121_Weights.DEFAULT
)

# Remove classifier → keep feature extractor
feature_extractor = model.features
feature_extractor.eval().to(DEVICE)


# ================= FUNCTIONS =================

def load_ct_slice(dicom_path):

    dcm = pydicom.dcmread(str(dicom_path))

    if not hasattr(dcm, "Modality") or dcm.Modality != "CT":
        return None

    img = dcm.pixel_array.astype(np.float32)

    # Normalize
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)

    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = np.stack([img, img, img], axis=0)

    return torch.tensor(img).unsqueeze(0).to(DEVICE)


def get_sorted_ct_slices(folder):

    slices = []

    for f in os.listdir(folder):
        if f.endswith(".dcm"):
            try:
                dicom_path = folder / f

                dcm = pydicom.dcmread(
                    str(dicom_path),
                    stop_before_pixels=True
                )

                if dcm.Modality == "CT" and hasattr(dcm, "InstanceNumber"):
                    slices.append((
                        dcm.InstanceNumber,
                        dicom_path
                    ))

            except Exception:
                continue

    slices.sort(key=lambda x: x[0])
    return [s[1] for s in slices]


def compute_ct_mean(patient_id):

    patient_path = BASE_DIR / patient_id

    study_path = patient_path / os.listdir(patient_path)[0]

    for series in os.listdir(study_path):

        series_path = study_path / series

        if not series_path.is_dir():
            continue

        slices = get_sorted_ct_slices(series_path)

        if len(slices) < 5:
            continue

        mid = len(slices) // 2
        selected = slices[mid - 2:mid + 3]

        means = []

        for s in selected:
            img = load_ct_slice(s)

            if img is None:
                continue

            with torch.no_grad():
                fmap = feature_extractor(img)
                fmap = torch.relu(fmap)  # DenseNet uses ReLU
                fmap = fmap.cpu().numpy()

            means.append(np.mean(fmap))

        if means:
            return float(np.mean(means))

    return None


def compute_mask_features(mask_path):

    mask = nib.load(str(mask_path)).get_fdata()
    mask = mask > 0

    mask_volume = int(np.sum(mask))
    fill_ratio = mask_volume / mask.size

    coords = np.where(mask)

    bbox_volume = (
        (coords[0].max() - coords[0].min() + 1) *
        (coords[1].max() - coords[1].min() + 1) *
        (coords[2].max() - coords[2].min() + 1)
    )

    return mask_volume, fill_ratio, bbox_volume


# ================= MAIN =================

num = input("Enter patient number (e.g. 108): ").strip()
patient_id = f"LUNG1-{num}"

print(f"\n🔎 Processing {patient_id} ...")


# ---- CT Mean ----

ct_mean = compute_ct_mean(patient_id)

if ct_mean is None:
    print("❌ CT data not found!")
    exit()


# ---- MASK ----

mask_path = MASK_DIR / f"{patient_id}_MASK.nii"

if not mask_path.exists():
    print("❌ Mask not found!")
    exit()

mask_volume, fill_ratio, bbox_volume = compute_mask_features(mask_path)


# ---- Equation Prediction ----

predicted_mean = predict_mean(
    mask_volume,
    fill_ratio,
    bbox_volume
)

error = abs(ct_mean - predicted_mean)


# ================= RESULT =================

print("\n✅ DENSENET121 VALIDATION RESULT")
print("--------------------------------")
print("Actual DenseNet Mean :", ct_mean)
print("Predicted Mean       :", predicted_mean)
print("Absolute Error       :", error)

print("\nMask Volume          :", mask_volume)
print("Mask Fill Ratio      :", fill_ratio)
print("Mask BBox Volume     :", bbox_volume)
