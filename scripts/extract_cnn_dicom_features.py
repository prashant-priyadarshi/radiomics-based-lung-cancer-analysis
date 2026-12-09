
import os
from pathlib import Path

import pydicom
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import cv2

# ================= CONFIG =================

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset directory
BASE_DIR = PROJECT_ROOT / "data" / "NSCLC-Radiomics"

# Output directory
OUT_DIR = PROJECT_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "ct_cnn_resnet.csv"

IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_PATIENTS = 10          # LIMIT FOR TESTING
patient_count = 0

# ================= MODEL =================

model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

feature_extractor = nn.Sequential(
    *list(model.children())[:-1]
)

feature_extractor.eval().to(DEVICE)

# ================= FUNCTIONS =================

def load_ct_slice(dicom_path):

    dcm = pydicom.dcmread(dicom_path)

    # Ensure CT modality
    if not hasattr(dcm, "Modality") or dcm.Modality != "CT":
        return None

    img = dcm.pixel_array.astype(np.float32)

    # Normalize
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)

    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = np.stack([img, img, img], axis=0)

    img = torch.tensor(img).unsqueeze(0).to(DEVICE)

    return img


def extract_slice_features(dicom_path):

    img = load_ct_slice(dicom_path)

    if img is None:
        return None

    with torch.no_grad():

        fmap = feature_extractor(img).squeeze().cpu().numpy()

    return np.mean(fmap), np.std(fmap), np.max(fmap)


def get_sorted_ct_slices(folder):

    slices = []

    for f in os.listdir(folder):

        if f.endswith(".dcm"):

            try:
                dcm = pydicom.dcmread(
                    os.path.join(folder, f),
                    stop_before_pixels=True
                )

                if hasattr(dcm, "InstanceNumber") and dcm.Modality == "CT":
                    slices.append(
                        (dcm.InstanceNumber, os.path.join(folder, f))
                    )

            except:
                continue

    slices.sort(key=lambda x: x[0])

    return [s[1] for s in slices]


# ================= MAIN LOOP =================

rows = []

for patient in sorted(os.listdir(BASE_DIR)):

    if patient_count >= MAX_PATIENTS:
        break

    patient_path = os.path.join(BASE_DIR, patient)

    if not os.path.isdir(patient_path):
        continue

    study_path = os.path.join(
        patient_path,
        os.listdir(patient_path)[0]
    )

    patient_processed = False

    for series in os.listdir(study_path):

        series_path = os.path.join(study_path, series)

        if not os.path.isdir(series_path):
            continue

        ct_slices = get_sorted_ct_slices(series_path)

        if len(ct_slices) < 5:
            continue

        # Take middle 5 slices
        mid = len(ct_slices) // 2
        selected_slices = ct_slices[mid-2:mid+3]

        feats = []

        for s in selected_slices:

            f = extract_slice_features(s)

            if f is not None:
                feats.append(f)

        if not feats:
            continue

        feats = np.array(feats)

        rows.append({
            "Patient_ID": patient,
            "CT_Series": series,
            "CNN_Mean": float(np.mean(feats[:, 0])),
            "CNN_Std": float(np.mean(feats[:, 1])),
            "CNN_Max": float(np.mean(feats[:, 2]))
        })

        patient_processed = True

        break   # process only ONE CT series per patient (testing)

    if patient_processed:
        patient_count += 1


# ================= SAVE =================

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)

print("✅ CT CNN features saved →", OUT_CSV)
print("🎯 Patients processed (TEST):", patient_count)
