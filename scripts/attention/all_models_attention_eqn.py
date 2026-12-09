
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
import statsmodels.api as sm


# ================= PROJECT PATH =================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ================= MODEL FILES =================

model_files = {
    "ResNet18": PROJECT_ROOT / "outputs" / "attention" / "final_features_attention_resnet.csv",
    "VGG16": PROJECT_ROOT / "outputs" / "attention" / "final_features_attention_vgg.csv",
    "DenseNet121": PROJECT_ROOT / "outputs" / "attention" / "final_features_attention_densenet.csv",
    "EfficientNet_B0": PROJECT_ROOT / "outputs" / "attention" / "final_features_attention_efficientnet.csv",
    "MobileNet_V2": PROJECT_ROOT / "outputs" / "attention" / "final_features_attention_mobilenet.csv"
}


# ================= MASK FEATURES =================

features_mask = [
    "Mask_Volume",
    "Mask_Fill_Ratio",
    "Mask_BBox_Volume"
]


# ================= PROCESS EACH MODEL =================

for model_name, file_path in model_files.items():

    print("\n\n====================================")
    print("MODEL:", model_name)
    print("====================================")

    # Load dataset
    df = pd.read_csv(file_path)

    print("\nDataset shape:", df.shape)
    print(df.head())

    # Automatically detect mean column
    mean_col = [c for c in df.columns if "Mean" in c][0]

    print("\nUsing Mean Column:", mean_col)

    # ================= SPEARMAN CORRELATION =================

    print("\n--- Spearman Correlation ---")

    for mask in features_mask:

        r, p = spearmanr(df[mean_col], df[mask])

        print(f"{mean_col} vs {mask} : r={r:.3f}, p={p:.4f}")

    # ================= REGRESSION =================

    X = df[features_mask]
    X = sm.add_constant(X)

    y = df[mean_col]

    model = sm.OLS(y, X).fit()

    print("\n--- Regression Summary ---")
    print(model.summary())

    # ================= PRINT EQUATION =================

    coef = model.params

    print("\nR²:", round(model.rsquared, 4))

    print("\nDerived Equation:")

    print(
        f"{mean_col} = "
        f"{coef['const']:.6f} "
        f"+ ({coef['Mask_Volume']:.3e}) * Mask_Volume "
        f"+ ({coef['Mask_Fill_Ratio']:.6f}) * Mask_Fill_Ratio "
        f"+ ({coef['Mask_BBox_Volume']:.3e}) * Mask_BBox_Volume"
    )


print("\n\nALL ATTENTION MODEL EQUATIONS GENERATED")
