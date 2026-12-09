
from pathlib import Path

import pandas as pd
import numpy as np
import statsmodels.api as sm

# ================= PROJECT PATH =================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ================= FILE PATHS =================
files = {
    "Multilayer": {
        "ResNet18": OUTPUT_DIR / "multilayer" / "final_features_multilayer_resnet.csv",
        "VGG16": OUTPUT_DIR / "multilayer" / "final_features_multilayer_vgg.csv",
        "DenseNet121": OUTPUT_DIR / "multilayer" / "final_features_multilayer_densenet.csv",
        "EfficientNet_B0": OUTPUT_DIR / "multilayer" / "final_features_multilayer_efficientnet.csv",
        "MobileNet_V2": OUTPUT_DIR / "multilayer" / "final_features_multilayer_mobilenet.csv"
    },

    "SPP": {
        "ResNet18": OUTPUT_DIR / "spp" / "final_features_spp_resnet.csv",
        "VGG16": OUTPUT_DIR / "spp" / "final_features_spp_vgg.csv",
        "DenseNet121": OUTPUT_DIR / "spp" / "final_features_spp_densenet.csv",
        "EfficientNet_B0": OUTPUT_DIR / "spp" / "final_features_spp_efficientnet.csv",
        "MobileNet_V2": OUTPUT_DIR / "spp" / "final_features_spp_mobilenet.csv"
    },

    "FC": {
        "ResNet18": OUTPUT_DIR / "fc_projection" / "final_features_fc_resnet.csv",
        "VGG16": OUTPUT_DIR / "fc_projection" / "final_features_fc_vgg.csv",
        "DenseNet121": OUTPUT_DIR / "fc_projection" / "final_features_fc_densenet.csv",
        "EfficientNet_B0": OUTPUT_DIR / "fc_projection" / "final_features_fc_efficientnet.csv",
        "MobileNet_V2": OUTPUT_DIR / "fc_projection" / "final_features_fc_mobilenet.csv"
    },

    "Attention": {
        "ResNet18": OUTPUT_DIR / "attention" / "final_features_attention_resnet.csv",
        "VGG16": OUTPUT_DIR / "attention" / "final_features_attention_vgg.csv",
        "DenseNet121": OUTPUT_DIR / "attention" / "final_features_attention_densenet.csv",
        "EfficientNet_B0": OUTPUT_DIR / "attention" / "final_features_attention_efficientnet.csv",
        "MobileNet_V2": OUTPUT_DIR / "attention" / "final_features_attention_mobilenet.csv"
    }
}

# ================= MASK FEATURES =================
mask_features = [
    "Mask_Volume",
    "Mask_Fill_Ratio",
    "Mask_BBox_Volume"
]

# ================= RESULT STORAGE =================
r2_table = {}
error_rows = []

# ================= PROCESS =================
for architecture, models in files.items():

    for model_name, path in models.items():

        df = pd.read_csv(path)
        df = df.dropna()

        mean_col = [c for c in df.columns if "Mean" in c][0]

        # regression
        X = df[mask_features]
        X = sm.add_constant(X)
        y = df[mean_col]

        model = sm.OLS(y, X).fit()

        r2 = model.rsquared

        # store R²
        if model_name not in r2_table:
            r2_table[model_name] = {}

        r2_table[model_name][architecture] = r2

        # predicted values
        y_pred = model.predict(X)

        error = np.abs(y - y_pred)

        error_rows.append({
            "Model": model_name,
            "Architecture": architecture,
            "Min_Error": error.min(),
            "Max_Error": error.max(),
            "Mean_Error": error.mean(),
            "RMSE": np.sqrt(np.mean((y - y_pred)**2))
        })

# ================= TABLE 1: R² COMPARISON =================
r2_df = pd.DataFrame(r2_table).T
r2_df = r2_df[["Multilayer", "SPP", "FC", "Attention"]]

print("\n==============================")
print("TABLE: Architecture Comparison (R²)")
print("==============================")
print(r2_df)

r2_df.to_csv(OUTPUT_DIR / "journal_table_architecture_r2.csv")

# ================= TABLE 2: ERROR ANALYSIS =================
error_df = pd.DataFrame(error_rows)

print("\n==============================")
print("TABLE: Prediction Error Analysis")
print("==============================")
print(error_df)

error_df.to_csv(OUTPUT_DIR / "journal_table_prediction_error.csv", index=False)

# ================= TABLE 3: BEST MODEL =================
best_rows = []

for model in r2_df.index:

    best_arch = r2_df.loc[model].idxmax()
    best_r2 = r2_df.loc[model].max()

    best_rows.append({
        "Model": model,
        "Best_Architecture": best_arch,
        "Best_R2": best_r2
    })

best_df = pd.DataFrame(best_rows)

print("\n==============================")
print("TABLE: Best Architecture Per Model")
print("==============================")
print(best_df)

best_df.to_csv(OUTPUT_DIR / "journal_table_best_model.csv", index=False)

print("\nTables saved successfully.")
