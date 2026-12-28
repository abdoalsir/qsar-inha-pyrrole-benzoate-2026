"""
Project  : 3D-QSAR Analysis of Pyrrole-Benzoate Derivatives as InhA Inhibitors
Script   : Data Cleaning & Merging
Author   : Abdulrahman Sirelkhatim
Date     : June 2026
Input    : 1_data/raw/raw_compounds.csv
           1_data/raw/raw_ligand_predictions.csv
           1_data/raw/raw_model_statistics.csv
Output   : 1_data/cleaned/cleaned_data.xlsx (sheets: compounds, models)
"""

import re

import numpy as np
import pandas as pd

COMPOUNDS_PATH = "1_data/raw/raw_compounds.csv"
PREDICTIONS_PATH = "1_data/raw/raw_ligand_predictions.csv"
MODELS_PATH = "1_data/raw/raw_model_statistics.csv"
OUTPUT_PATH = "1_data/cleaned/cleaned_data.xlsx"

N_COMPOUNDS = 28
SERIES_LABELS = {"4": "4a-4g", "5": "5a-5p", "6": "6a-6e"}
N_FACTORS = 3
PIC50_TOLERANCE = 0.01
ERROR_TOLERANCE = 1e-5


def normalise(header):
    return re.sub(r"[^a-z0-9]", "", str(header).lower())


def find_column(frame, key):
    hits = [col for col in frame.columns if normalise(col) == key]
    assert len(hits) == 1, f"{key}: expected one column, found {hits}"
    return hits[0]


def read_export(path):
    # Phase exports end every row with a comma, which creates an empty last column
    frame = pd.read_csv(path, index_col=False, skipinitialspace=True)
    return frame.loc[:, ~frame.columns.str.startswith("Unnamed")]


def split_factors(series):
    values = series.str.split(expand=True).astype(float)
    assert values.shape[1] == N_FACTORS
    values.columns = [f"f{i}" for i in range(1, N_FACTORS + 1)]
    return values


raw_compounds = pd.read_csv(COMPOUNDS_PATH)
raw_predictions = read_export(PREDICTIONS_PATH)
raw_models = read_export(MODELS_PATH)

compounds = pd.DataFrame(
    {
        "compound": raw_compounds[find_column(raw_compounds, "name")].str.strip(),
        "smiles": raw_compounds[find_column(raw_compounds, "smiles")].str.strip(),
        "ic50_molar": raw_compounds[find_column(raw_compounds, "ic50")],
        "pic50": raw_compounds[find_column(raw_compounds, "pic50")],
    }
)

predictions = pd.DataFrame(
    {
        "compound": raw_predictions[find_column(raw_predictions, "ligandname")],
        "qsar_set": raw_predictions[find_column(raw_predictions, "qsarset")],
        "activity": raw_predictions[find_column(raw_predictions, "activity")],
    }
)
predictions["compound"] = predictions["compound"].str.strip()
predictions["qsar_set"] = predictions["qsar_set"].str.strip().str.lower()

predicted = split_factors(
    raw_predictions[find_column(raw_predictions, "predictedactivity")]
)
errors = split_factors(raw_predictions[find_column(raw_predictions, "predictionerror")])
# The export's error is predicted minus experimental activity
assert np.allclose(
    predicted.to_numpy() - predictions[["activity"]].to_numpy(),
    errors.to_numpy(),
    atol=ERROR_TOLERANCE,
)
predictions = pd.concat(
    [
        predictions,
        predicted.add_prefix("pred_"),
        errors.add_prefix("error_"),
    ],
    axis=1,
)

assert len(compounds) == len(predictions) == N_COMPOUNDS
assert set(compounds["compound"]) == set(predictions["compound"])
assert not compounds["compound"].duplicated().any()
assert set(predictions["qsar_set"]) == {"training", "test"}

merged = predictions.merge(compounds, on="compound", validate="one_to_one")
assert np.allclose(merged["pic50"], merged["activity"])
assert (
    np.abs(-np.log10(merged["ic50_molar"]) - merged["pic50"]) < PIC50_TOLERANCE
).all()

merged["series"] = merged["compound"].str[0].map(SERIES_LABELS)
assert merged["series"].value_counts().to_dict() == {
    "5a-5p": 16,
    "4a-4g": 7,
    "6a-6e": 5,
}

pred_cols = [f"pred_f{i}" for i in range(1, N_FACTORS + 1)]
error_cols = [f"error_f{i}" for i in range(1, N_FACTORS + 1)]
cleaned_compounds = merged[
    ["compound", "series", "qsar_set", "smiles", "ic50_molar", "pic50"]
    + pred_cols
    + error_cols
]

model_keys = {
    "n_factors": "factors",
    "sd": "sd",
    "r2": "r2",
    "r2_cv": "r2cv",
    "r2_scramble": "r2scramble",
    "stability": "stability",
    "f_value": "f",
    "p_value": "p",
    "rmse": "rmse",
    "q2": "q2",
    "pearson_r": "pearsonr",
}
cleaned_models = pd.DataFrame(
    {name: raw_models[find_column(raw_models, key)] for name, key in model_keys.items()}
)
assert cleaned_models["n_factors"].tolist() == [1, 2, 3]

with pd.ExcelWriter(OUTPUT_PATH) as writer:
    cleaned_compounds.to_excel(writer, sheet_name="compounds", index=False)
    cleaned_models.to_excel(writer, sheet_name="models", index=False)

print(f"Compounds sheet: {cleaned_compounds.shape}")
print(f"Models sheet: {cleaned_models.shape}")
print(cleaned_compounds["qsar_set"].value_counts().to_string())
