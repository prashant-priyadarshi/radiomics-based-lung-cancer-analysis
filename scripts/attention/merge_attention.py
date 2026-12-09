
from pathlib import Path

import pandas as pd


# ================= PROJECT PATHS =================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CT_DIR = PROJECT_ROOT / "outputs" / "attention"
MASK_CSV = PROJECT_ROOT / "outputs" / "mask_features.csv"
OUT_DIR = PROJECT_ROOT / "outputs" / "attention"

OUT_DIR.mkdir(parents=True, exist_ok=True)


# ================= FILE PATHS =================

CT_CSVS = {
    "resnet": CT_DIR / "ct_cnn_attention_resnet18.csv",
    "vgg": CT_DIR / "ct_cnn_attention_vgg16.csv",
    "densenet": CT_DIR / "ct_cnn_attention_densenet121.csv",
    "efficientnet": CT_DIR / "ct_cnn_attention_efficientnet_b0.csv",
    "mobilenet": CT_DIR / "ct_cnn_attention_mobilenet_v2.csv"
}


# ================= LOAD MASK =================

mask_df = pd.read_csv(MASK_CSV)

print("Mask patients:", mask_df["Patient_ID"].nunique())


# ================= PROCESS EACH CNN =================

for model_name, ct_csv in CT_CSVS.items():

    print(f"\nProcessing model: {model_name}")

    ct_df = pd.read_csv(ct_csv)

    print("CT patients:", ct_df["Patient_ID"].nunique())

    # ================= MERGE =================

    final_df = pd.merge(
        ct_df,
        mask_df,
        on="Patient_ID",
        how="inner"
    )

    # ================= SAVE =================

    out_csv = OUT_DIR / f"final_features_attention_{model_name}.csv"

    final_df.to_csv(out_csv, index=False)

    print(f"Saved -> {out_csv}")

    print(
        "Patients in final dataset:",
        final_df["Patient_ID"].nunique()
    )
