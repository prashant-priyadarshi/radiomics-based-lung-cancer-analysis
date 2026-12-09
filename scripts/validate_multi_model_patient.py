
import os
from pathlib import Path

import numpy as np
import pydicom
import nibabel as nib
import torch
import torch.nn as nn
import torchvision.models as models
import cv2

# ================= PATHS =================

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset directories
BASE_DIR = PROJECT_ROOT / "data" / "NSCLC-Radiomics"
MASK_DIR = PROJECT_ROOT / "data" / "masks"

IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ================= RESNET18 EQUATION =================

def predict_resnet18(vol, fill, bbox):
    return (
        0.8914
        + 3.41e-8 * vol
        - 4.05 * fill
        - 1.75e-9 * bbox
    )


# ================= LOAD MODELS =================

def load_models():

    models_dict = {}

    r = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )
    models_dict["resnet18"] = nn.Sequential(
        *list(r.children())[:-1]
    )

    v = models.vgg16(
        weights=models.VGG16_Weights.DEFAULT
    )
    models_dict["vgg16"] = nn.Sequential(
        v.features,
        nn.AdaptiveAvgPool2d((1, 1))
    )

    d = models.densenet121(
        weights=models.DenseNet121_Weights.DEFAULT
    )
    models_dict["densenet121"] = nn.Sequential(
        d.features,
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1))
    )

    e = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    )
    models_dict["efficientnet_b0"] = nn.Sequential(
        e.features,
        nn.AdaptiveAvgPool2d((1, 1))
    )

    m = models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.DEFAULT
    )
    models_dict["mobilenet_v2"] = nn.Sequential(
        m.features,
        nn.AdaptiveAvgPool2d((1, 1))
    )

    for k in models_dict:
        models_dict[k].eval().to(DEVICE)

    return models_dict


MODELS = load_models()


# ================= FUNCTIONS =================

def load_ct_slice(path):

    dcm = pydicom.dcmread(path)

    if not hasattr(dcm, "Modality") or dcm.Modality != "CT":
        return None

    img = dcm.pixel_array.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)

    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = np.stack([img, img, img], axis=0)

    return torch.tensor(img).unsqueeze(0).to(DEVICE)


def get_sorted_ct_slices(folder):

    slices = []

    for f in os.listdir(folder):

        if f.endswith(".dcm"):

            try:
                dcm = pydicom.dcmread(
                    os.path.join(folder, f),
                    stop_before_pixels=True
                )

                if dcm.Modality == "CT" and hasattr(dcm, "InstanceNumber"):
                    slices.append((
                        dcm.InstanceNumber,
                        os.path.join(folder, f)
                    ))

            except:
                continue

    slices.sort(key=lambda x: x[0])

    return [s[1] for s in slices]


def compute_model_means(patient_id):

    results = {k: [] for k in MODELS}

    patient_path = BASE_DIR / patient_id

    study_path = os.path.join(
        patient_path,
        os.listdir(patient_path)[0]
    )

    for series in os.listdir(study_path):

        series_path = os.path.join(study_path, series)

        if not os.path.isdir(series_path):
            continue

        slices = get_sorted_ct_slices(series_path)

        if len(slices) < 5:
            continue

        mid = len(slices) // 2
        selected = slices[mid-2:mid+3]

        for s in selected:

            img = load_ct_slice(s)

            if img is None:
                continue

            for name, model in MODELS.items():

                with torch.no_grad():
                    fmap = model(img).squeeze().cpu().numpy()

                results[name].append(np.mean(fmap))

        break

    return {
        k: float(np.mean(v))
        for k, v in results.items()
    }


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

num = input("Enter patient number (e.g. 108): ").strip()

patient_id = f"LUNG1-{num}"

print(f"\nProcessing {patient_id}...\n")

means = compute_model_means(patient_id)

mask_path = MASK_DIR / f"{patient_id}_MASK.nii"

volume, fill_ratio, bbox = compute_mask_features(mask_path)

predicted = predict_resnet18(
    volume,
    fill_ratio,
    bbox
)

error = abs(means["resnet18"] - predicted)


# ================= OUTPUT =================

print("CNN Mean Activations")
print("--------------------------------")

for name, val in means.items():
    print(f"actual {name:<20}: {val}")

print("\nPredicted CT Mean (ResNet18 equation) :", predicted)
print("Absolute Error (ResNet18)             :", error)

print("\nMask Volume           :", volume)
print("Mask Fill Ratio       :", fill_ratio)
print("Mask BBox Volume      :", bbox)
