
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ================= LOAD DATA =================
file_path = PROJECT_ROOT / "outputs" / "final_features_resnet.csv"

df = pd.read_csv(file_path)

cnn_features = [
    "resnet18_Mean",
    "resnet18_Std",
    "resnet18_Max"
]

mask_features = [
    "Mask_Volume",
    "Mask_Fill_Ratio",
    "Mask_BBox_Volume"
]

results = []

for cnn in cnn_features:
    for mask in mask_features:

        r, p = spearmanr(df[cnn], df[mask])

        results.append({
            "CNN_Feature": cnn,
            "Mask_Feature": mask,
            "Correlation": r,
            "p_value": p
        })

results_df = pd.DataFrame(results)

print(results_df)
