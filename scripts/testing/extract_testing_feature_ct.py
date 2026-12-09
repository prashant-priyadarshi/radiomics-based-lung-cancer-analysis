
# ============================================================
# CNN FEATURE EXTRACTION FROM NII CT DATA (ALL MODELS)
# ============================================================

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import nibabel as nib
import cv2


# ================= PROJECT CONFIG =================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = PROJECT_ROOT / "data" / "lung_kaggle" / "images"
OUT_DIR = PROJECT_ROOT / "outputs"

IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_PATIENTS = 100

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ================= MODELS =================

MODEL_DICT = {
    "resnet18": models.resnet18(weights=models.ResNet18_Weights.DEFAULT),
    "vgg16": models.vgg16(weights=models.VGG16_Weights.DEFAULT),
    "densenet121": models.densenet121(weights=models.DenseNet121_Weights.DEFAULT),
    "efficientnet_b0": models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT),
    "mobilenet_v2": models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT),
}


# ================= FEATURE EXTRACTOR =================

def get_feature_extractor(model, name):

    if "resnet" in name:
        return nn.Sequential(*list(model.children())[:-1])

    elif "vgg" in name:
        return nn.Sequential(
            *list(model.features),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    elif "densenet" in name:
        return nn.Sequential(
            model.features,
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    elif "efficientnet" in name:
        return nn.Sequential(
            model.features,
            nn.AdaptiveAvgPool2d((1, 1))
        )

    elif "mobilenet" in name:
        return nn.Sequential(
            model.features,
            nn.AdaptiveAvgPool2d((1, 1))
        )


# ================= LOAD NII =================

def load_middle_slices_nii(nii_path):

    nii = nib.load(str(nii_path))
    volume = nii.get_fdata().astype(np.float32)

    volume = (volume - volume.min()) / (
        volume.max() - volume.min() + 1e-6
    )

    z = volume.shape[2]
    mid = z // 2
    slice_ids = [mid - 2, mid - 1, mid, mid + 1, mid + 2]

    images = []

    for i in slice_ids:
        if i < 0 or i >= z:
            continue

        img = volume[:, :, i]
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img = np.stack([img, img, img], axis=0)

        tensor_img = torch.tensor(img).unsqueeze(0).float().to(DEVICE)
        images.append(tensor_img)

    return images


# ================= MAIN LOOP =================

for model_name, base_model in MODEL_DICT.items():

    print(f"\n🔵 Running model: {model_name}")

    extractor = get_feature_extractor(base_model, model_name)
    extractor.eval().to(DEVICE)

    rows = []
    patient_count = 0

    for file in sorted(os.listdir(BASE_DIR)):

        if patient_count >= MAX_PATIENTS:
            break

        if not file.endswith(".nii"):
            continue

        nii_path = BASE_DIR / file

        try:
            imgs = load_middle_slices_nii(nii_path)

        except Exception as e:
            print("⚠️ Skipped:", file, "|", e)
            continue

        feats = []

        for img in imgs:
            with torch.no_grad():
                fmap = extractor(img).squeeze().cpu().numpy()

            feats.append([
                np.mean(fmap),
                np.std(fmap),
                np.max(fmap)
            ])

        if len(feats) == 0:
            continue

        feats = np.array(feats)

        rows.append({
            "Patient_ID": file.replace(".nii", ""),
            "CT_Series": "NII_VOLUME",
            "CNN_Mean": float(np.mean(feats[:, 0])),
            "CNN_Std": float(np.mean(feats[:, 1])),
            "CNN_Max": float(np.mean(feats[:, 2])),
        })

        patient_count += 1
        print(f"✅ Processed: {file}")

    out_csv = OUT_DIR / f"test_ct_features_{model_name}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    print(f"\n✅ Saved → {out_csv}")
    print(f"✅ Patients processed: {patient_count}")

print("\n🎉 ALL MODELS COMPLETED")
