
from pathlib import Path

import pandas as pd

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ================= FILE PATHS =================
OUTPUT_DIR = PROJECT_ROOT / "outputs"

CT_CSVS = {
    "resnet": OUTPUT_DIR / "ct_cnn_multilayer_resnet18.csv",
    "vgg": OUTPUT_DIR / "ct_cnn_multilayer_vgg16.csv",
    "densenet": OUTPUT_DIR / "ct_cnn_multilayer_densenet121.csv",
    "efficientnet": OUTPUT_DIR / "ct_cnn_multilayer_efficientnet_b0.csv",
    "mobilenet": OUTPUT_DIR / "ct_cnn_multilayer_mobilenet_v2.csv"
}

MASK_CSV = OUTPUT_DIR / "mask_features.csv"
OUT_DIR = OUTPUT_DIR / "multilayer"

# Create output directory
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ================= LOAD MASK =================
mask_df = pd.read_csv(MASK_CSV)
print("Mask patients:", mask_df["Patient_ID"].nunique())

# ================= PROCESS EACH CNN =================
for model_name, ct_csv in CT_CSVS.items():

    print(f"\n🔄 Processing model: {model_name}")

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
    out_csv = OUT_DIR / f"final_features_multilayer_{model_name}.csv"
    final_df.to_csv(out_csv, index=False)

    print(f"✅ Saved → {out_csv}")
    print("🎯 Patients in final dataset:", final_df["Patient_ID"].nunique())
