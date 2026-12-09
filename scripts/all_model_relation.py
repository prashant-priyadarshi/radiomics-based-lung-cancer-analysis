
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ================= FILE PATHS =================
model_files = {
    "ResNet18": OUTPUT_DIR / "final_features_resnet.csv",
    "VGG16": OUTPUT_DIR / "final_features_vgg.csv",
    "DenseNet121": OUTPUT_DIR / "final_features_densenet.csv",
    "EfficientNet_B0": OUTPUT_DIR / "final_features_efficientnet.csv",
    "MobileNet_V2": OUTPUT_DIR / "final_features_mobilenet.csv"
}

# ================= MASK FEATURES =================
mask_features = [
    "Mask_Volume",
    "Mask_Fill_Ratio",
    "Mask_BBox_Volume"
]

# ================= STORAGE =================
rows = []

# ================= LOOP =================
for model, file_path in model_files.items():

    df = pd.read_csv(file_path)

    # detect CNN columns automatically
    mean_col = [c for c in df.columns if "Mean" in c][0]
    std_col = [c for c in df.columns if "Std" in c][0]
    max_col = [c for c in df.columns if "Max" in c][0]

    cnn_features = {
        "Mean": mean_col,
        "Std": std_col,
        "Max": max_col
    }

    for feature_name, cnn_col in cnn_features.items():

        for mask in mask_features:

            r, p = spearmanr(df[cnn_col], df[mask])

            rows.append({
                "Model": model,
                "CNN_Feature": feature_name,
                "Mask_Feature": mask,
                "Correlation": r,
                "p_value": p
            })

# ================= CREATE TABLE =================
results_df = pd.DataFrame(rows)

# ================= PRINT =================
print("\n===== Correlation Results =====")
print(results_df)

# ================= SAVE =================
output_file = OUTPUT_DIR / "correlation_all_models.csv"
results_df.to_csv(output_file, index=False)

print(f"\nResults saved to {output_file}")
