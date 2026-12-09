
from pathlib import Path

import os
import pandas as pd
from radiomics import featureextractor

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ================= FOLDER PATHS =================
images_dir = PROJECT_ROOT / "data" / "images"
masks_dir = PROJECT_ROOT / "data" / "masks"
output_csv = PROJECT_ROOT / "outputs" / "nsclc_features.csv"

# Create output directory
output_csv.parent.mkdir(parents=True, exist_ok=True)

# Create extractor
extractor = featureextractor.RadiomicsFeatureExtractor()

rows = []

print("📌 Images folder:", os.path.abspath(images_dir))
print("📌 Masks folder :", os.path.abspath(masks_dir))

# Loop through ONLY .nii.gz CT files
for img_file in sorted(os.listdir(images_dir)):

    # Only take CT files like: LUNG1-001_CT.nii.gz
    if not img_file.endswith("_CT.nii.gz"):
        continue

    patient_id = img_file.replace("_CT.nii.gz", "")
    image_path = images_dir / img_file

    mask_file = f"{patient_id}_MASK.nii.gz"
    mask_path = masks_dir / mask_file

    if not mask_path.exists():
        print(f"❌ Mask not found for {patient_id} -> {mask_path}")
        continue

    print(f"\n✅ Processing: {patient_id}")
    print("   CT  :", image_path)
    print("   MASK:", mask_path)

    # Extract radiomics features
    features = extractor.execute(str(image_path), str(mask_path))

    # Add patient id
    features["PatientID"] = patient_id

    rows.append(features)

# Save output
df = pd.DataFrame(rows)
df.to_csv(output_csv, index=False)

print("\n🎉 Feature extraction completed!")
print("✅ Output saved at:", output_csv)
print("✅ Total patients processed:", len(df))
