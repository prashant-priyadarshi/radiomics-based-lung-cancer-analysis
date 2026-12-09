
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
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset directory
BASE_DIR = PROJECT_ROOT / "data" / "NSCLC-Radiomics"

# Output directory
OUT_DIR = PROJECT_ROOT / "outputs" / "fc_projection"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_PATIENTS = 100


# =====================================================
# ================= FC PROJECTION MODULE ===============
# =====================================================

class FCProjection(nn.Module):

    def __init__(self, in_features, out_features=64):
        super().__init__()

        self.flatten = nn.Flatten()
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):

        x = self.flatten(x)
        x = self.fc(x)

        return x


# =====================================================
# ================= MODEL ARCHITECTURES ===============
# =====================================================

class ResNetFC(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = nn.Sequential(*list(model.children())[:-2])

        self.fc_proj = FCProjection(512 * 7 * 7)

    def forward(self, x):

        x = self.features(x)

        x = self.fc_proj(x)

        return x


class VGGFC(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features

        self.fc_proj = FCProjection(512 * 7 * 7)

    def forward(self, x):

        x = self.features(x)

        x = self.fc_proj(x)

        return x


class DenseNetFC(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features

        self.fc_proj = FCProjection(1024 * 7 * 7)

    def forward(self, x):

        x = self.features(x)

        x = self.fc_proj(x)

        return x


class EfficientNetFC(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features

        self.fc_proj = FCProjection(1280 * 7 * 7)

    def forward(self, x):

        x = self.features(x)

        x = self.fc_proj(x)

        return x


class MobileNetFC(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features

        self.fc_proj = FCProjection(1280 * 7 * 7)

    def forward(self, x):

        x = self.features(x)

        x = self.fc_proj(x)

        return x


# =====================================================
# ================= MODEL DICTIONARY ==================
# =====================================================

MODEL_DICT = {

    "resnet18": ResNetFC(
        models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    ),

    "vgg16": VGGFC(
        models.vgg16(weights=models.VGG16_Weights.DEFAULT)
    ),

    "densenet121": DenseNetFC(
        models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    ),

    "efficientnet_b0": EfficientNetFC(
        models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    ),

    "mobilenet_v2": MobileNetFC(
        models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    )
}


# =====================================================
# ================= FUNCTIONS =========================
# =====================================================

def load_ct_slice(dicom_path):

    dcm = pydicom.dcmread(dicom_path)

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

                    slices.append(
                        (dcm.InstanceNumber, os.path.join(folder, f))
                    )

            except:
                continue

    slices.sort(key=lambda x: x[0])

    return [s[1] for s in slices]


# =====================================================
# ================= MAIN LOOP =========================
# =====================================================

for model_name, extractor in MODEL_DICT.items():

    print(f"\nRunning model: {model_name}")

    extractor.eval().to(DEVICE)

    rows = []

    patient_count = 0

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

        processed = False

        for series in os.listdir(study_path):

            series_path = os.path.join(study_path, series)

            if not os.path.isdir(series_path):
                continue

            slices = get_sorted_ct_slices(series_path)

            if len(slices) < 5:
                continue

            mid = len(slices) // 2

            selected = slices[mid-2:mid+3]

            feats = []

            for s in selected:

                img = load_ct_slice(s)

                if img is None:
                    continue

                with torch.no_grad():

                    fmap = extractor(img).squeeze().cpu().numpy()

                feats.append([
                    np.mean(fmap),
                    np.std(fmap),
                    np.max(fmap)
                ])

            if feats:

                feats = np.array(feats)

                rows.append({

                    "Patient_ID": patient,
                    "CT_Series": series,

                    f"{model_name}_Mean": np.mean(feats[:, 0]),
                    f"{model_name}_Std": np.mean(feats[:, 1]),
                    f"{model_name}_Max": np.mean(feats[:, 2])

                })

                processed = True
                break

        if processed:
            patient_count += 1

    out_csv = OUT_DIR / f"ct_cnn_fc_{model_name}.csv"

    pd.DataFrame(rows).to_csv(out_csv, index=False)

    print(f"Saved → {out_csv} | Patients: {patient_count}")
