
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
OUT_DIR = PROJECT_ROOT / "outputs" / "multilayer"

OUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_PATIENTS = 100


# =====================================================
# ================= MULTI-LAYER MODELS =================
# =====================================================

class ResNetMultiLayer(nn.Module):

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

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)

        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        g2 = torch.mean(f2, dim=[2, 3])
        g3 = torch.mean(f3, dim=[2, 3])
        g4 = torch.mean(f4, dim=[2, 3])

        return torch.cat([g2, g3, g4], dim=1)


class VGGMultiLayer(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features

    def forward(self, x):

        outputs = []

        for i, layer in enumerate(self.features):

            x = layer(x)

            if i in [16, 23, 30]:   # conv3, conv4, conv5
                outputs.append(torch.mean(x, dim=[2, 3]))

        return torch.cat(outputs, dim=1)


class DenseNetMultiLayer(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features

    def forward(self, x):

        x = self.features.conv0(x)
        x = self.features.norm0(x)
        x = self.features.relu0(x)
        x = self.features.pool0(x)

        x = self.features.denseblock1(x)
        f1 = torch.mean(x, dim=[2, 3])

        x = self.features.transition1(x)

        x = self.features.denseblock2(x)
        f2 = torch.mean(x, dim=[2, 3])

        x = self.features.transition2(x)

        x = self.features.denseblock3(x)
        f3 = torch.mean(x, dim=[2, 3])

        return torch.cat([f1, f2, f3], dim=1)


class EfficientNetMultiLayer(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features

    def forward(self, x):

        outputs = []

        for i, layer in enumerate(self.features):

            x = layer(x)

            if i in [2, 4, 6]:
                outputs.append(torch.mean(x, dim=[2, 3]))

        return torch.cat(outputs, dim=1)


class MobileNetMultiLayer(nn.Module):

    def __init__(self, model):
        super().__init__()

        self.features = model.features

    def forward(self, x):

        outputs = []

        for i, layer in enumerate(self.features):

            x = layer(x)

            if i in [6, 10, 16]:
                outputs.append(torch.mean(x, dim=[2, 3]))

        return torch.cat(outputs, dim=1)


# =====================================================
# ================= MODEL DICTIONARY ==================
# =====================================================

MODEL_DICT = {

    "resnet18": ResNetMultiLayer(
        models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    ),

    "vgg16": VGGMultiLayer(
        models.vgg16(weights=models.VGG16_Weights.DEFAULT)
    ),

    "densenet121": DenseNetMultiLayer(
        models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    ),

    "efficientnet_b0": EfficientNetMultiLayer(
        models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    ),

    "mobilenet_v2": MobileNetMultiLayer(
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

        study_path = os.path.join(patient_path, os.listdir(patient_path)[0])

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
                    f"{model_name}_Max": np.mean(feats[:, 2]),
                })

                processed = True

                break

        if processed:
            patient_count += 1

    out_csv = OUT_DIR / f"ct_cnn_multilayer_{model_name}.csv"

    pd.DataFrame(rows).to_csv(out_csv, index=False)

    print(f"Saved → {out_csv} | Patients: {patient_count}")
