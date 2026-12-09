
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_DIR = PROJECT_ROOT / "data" / "NSCLC-Radiomics"
OUT_DIR = PROJECT_ROOT / "outputs" / "spp"

OUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_PATIENTS = 100


# =====================================================
# =============== SPATIAL PYRAMID POOLING =============
# =====================================================

class SpatialPyramidPooling(nn.Module):

    def __init__(self, levels=[1, 2, 4]):
        super().__init__()
        self.levels = levels

    def forward(self, x):

        outputs = []

        for level in self.levels:

            pooled = nn.functional.adaptive_avg_pool2d(
                x, (level, level)
            )

            outputs.append(pooled.view(x.size(0), -1))

        return torch.cat(outputs, dim=1)


# =====================================================
# ================= MODEL ARCHITECTURES ===============
# =====================================================

class ResNetSPP(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.conv1 = model.conv1
        self.bn1 = model.bn1
        self.relu = model.relu
        self.maxpool = model.maxpool

        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4

        self.spp = SpatialPyramidPooling()

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return self.spp(x)


class VGGSPP(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features
        self.spp = SpatialPyramidPooling()

    def forward(self, x):

        for layer in self.features:
            x = layer(x)

        return self.spp(x)


class DenseNetSPP(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features
        self.spp = SpatialPyramidPooling()

    def forward(self, x):

        x = self.features(x)

        return self.spp(x)


class EfficientNetSPP(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features
        self.spp = SpatialPyramidPooling()

    def forward(self, x):

        x = self.features(x)

        return self.spp(x)


class MobileNetSPP(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features
        self.spp = SpatialPyramidPooling()

    def forward(self, x):

        x = self.features(x)

        return self.spp(x)


# =====================================================
# ================= MODEL DICTIONARY ==================
# =====================================================

MODEL_DICT = {

    "resnet18": ResNetSPP(
        models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    ),

    "vgg16": VGGSPP(
        models.vgg16(weights=models.VGG16_Weights.DEFAULT)
    ),

    "densenet121": DenseNetSPP(
        models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    ),

    "efficientnet_b0": EfficientNetSPP(
        models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    ),

    "mobilenet_v2": MobileNetSPP(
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
            patient_path, os.listdir(patient_path)[0]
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

    out_csv = OUT_DIR / f"ct_cnn_spp_{model_name}.csv"

    pd.DataFrame(rows).to_csv(out_csv, index=False)

    print(f"Saved → {out_csv} | Patients: {patient_count}")
