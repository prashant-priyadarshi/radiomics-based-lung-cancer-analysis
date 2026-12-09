
import os
from pathlib import Path

import numpy as np
import pydicom
import nibabel as nib
import torch
import torch.nn as nn
import torchvision.models as models
import cv2
import pandas as pd

# ================= PATHS =================

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset directories
BASE_DIR = PROJECT_ROOT / "data" / "NSCLC-Radiomics"
MASK_DIR = PROJECT_ROOT / "data" / "masks"

IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =====================================================
# ================= EQUATIONS =========================
# =====================================================

def eq_resnet(v, f, b):
    return 0.8914 + 3.41e-8*v - 4.05*f - 1.75e-9*b


def eq_vgg(v, f, b):
    return 0.1492 - 1.724e-9*v - 0.1299*f + 1.392e-10*b


def eq_dense(v, f, b):
    return 0.4364 + 1.061e-8*v - 1.2581*f - 4.57e-10*b


def eq_efficient(v, f, b):
    return 0.0868 + 4.355e-9*v - 1.0180*f - 3.442e-10*b


def eq_mobile(v, f, b):
    return 0.1080 - 7.177e-09*v + 0.3274*f + 3.014e-10*b


# =====================================================
# ================= MODEL LOAD ========================
# =====================================================

models_dict = {

    "ResNet18": list(models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    ).children())[:-1],

    "VGG16": models.vgg16(
        weights=models.VGG16_Weights.DEFAULT
    ).features,

    "DenseNet121": models.densenet121(
        weights=models.DenseNet121_Weights.DEFAULT
    ).features,

    "EfficientNetB0": models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    ).features,

    "MobileNetV2": models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.DEFAULT
    ).features,
}

# Convert ResNet list → sequential
models_dict["ResNet18"] = nn.Sequential(*models_dict["ResNet18"])

for m in models_dict:
    models_dict[m].eval().to(DEVICE)


# =====================================================
# ================= HELPERS ===========================
# =====================================================

def load_ct_slice(path):

    dcm = pydicom.dcmread(path)

    if dcm.Modality != "CT":
        return None

    img = dcm.pixel_array.astype(np.float32)
    img = (img-img.min())/(img.max()-img.min()+1e-6)

    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = np.stack([img, img, img], axis=0)

    return torch.tensor(img).unsqueeze(0).to(DEVICE)


def get_sorted_ct(folder):

    slices = []

    for f in os.listdir(folder):

        if f.endswith(".dcm"):

            try:
                dcm = pydicom.dcmread(
                    os.path.join(folder, f),
                    stop_before_pixels=True
                )

                if hasattr(dcm, "InstanceNumber"):
                    slices.append((
                        dcm.InstanceNumber,
                        os.path.join(folder, f)
                    ))

            except:
                continue

    slices.sort(key=lambda x: x[0])

    return [s[1] for s in slices]


def compute_ct_mean(patient_id, extractor):

    patient = os.path.join(BASE_DIR, patient_id)
    study = os.path.join(patient, os.listdir(patient)[0])

    for series in os.listdir(study):

        spath = os.path.join(study, series)

        if not os.path.isdir(spath):
            continue

        slices = get_sorted_ct(spath)

        if len(slices) < 5:
            continue

        mid = len(slices) // 2
        selected = slices[mid-2:mid+3]

        vals = []

        for s in selected:

            img = load_ct_slice(s)

            if img is None:
                continue

            with torch.no_grad():
                fmap = extractor(img).cpu().numpy()

            vals.append(np.mean(fmap))

        if vals:
            return float(np.mean(vals))

    return None


def compute_mask(mask_path):

    mask = nib.load(str(mask_path)).get_fdata() > 0

    vol = int(np.sum(mask))
    fill = vol / mask.size

    coords = np.where(mask)

    bbox = (
        (coords[0].max()-coords[0].min()+1) *
        (coords[1].max()-coords[1].min()+1) *
        (coords[2].max()-coords[2].min()+1)
    )

    return vol, fill, bbox


# =====================================================
# ================= MAIN ==============================
# =====================================================

num = input("Enter patient number: ").strip()

patient_id = f"LUNG1-{num}"

print(f"\nProcessing {patient_id}...\n")

mask_path = MASK_DIR / f"{patient_id}_MASK.nii"

vol, fill, bbox = compute_mask(mask_path)

equations = {

    "ResNet18": eq_resnet,
    "VGG16": eq_vgg,
    "DenseNet121": eq_dense,
    "EfficientNetB0": eq_efficient,
    "MobileNetV2": eq_mobile
}

results = []

for name, extractor in models_dict.items():

    actual = compute_ct_mean(patient_id, extractor)

    pred = equations[name](vol, fill, bbox)

    error = abs(actual - pred)

    results.append([name, actual, pred, error])


# ================= TABLE =================

df = pd.DataFrame(
    results,
    columns=["Model", "Actual Mean", "Predicted Mean", "Absolute Error"]
)

print("\n================ MODEL COMPARISON ================")
print(df.to_string(index=False))
print("==================================================")
