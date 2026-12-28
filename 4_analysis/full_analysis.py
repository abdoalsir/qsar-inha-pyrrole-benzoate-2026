"""
Project  : 3D-QSAR Analysis of Pyrrole-Benzoate Derivatives as InhA Inhibitors
Script   : Recomputation and verification of the reported QSAR statistics
Author   : Abdulrahman Sirelkhatim
Date     : June 2026
Input    : 1_data/cleaned/cleaned_data.xlsx
Output   : Console output only (no files are written)
"""

import numpy as np
import pandas as pd
from scipy import stats

DATA_PATH = "1_data/cleaned/cleaned_data.xlsx"
FACTORS = [1, 2, 3]
RESIDUAL_LIMIT = 0.2
# Decimal places used for each statistic in the Phase export
REPORTED_DECIMALS = {
    "sd": 4,
    "r2": 4,
    "f_value": 1,
    "rmse": 2,
    "q2": 4,
    "pearson_r": 4,
}

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

compounds = pd.read_excel(DATA_PATH, sheet_name="compounds")
models = pd.read_excel(DATA_PATH, sheet_name="models").set_index("n_factors")
training = compounds[compounds["qsar_set"] == "training"]
test = compounds[compounds["qsar_set"] == "test"]


def matches_report(name, recomputed, reported):
    if name == "p_value":
        return float(f"{recomputed:.3g}") == float(f"{reported:.3g}")
    return round(recomputed, REPORTED_DECIMALS[name]) == reported


print("1. Dataset composition and activity (pIC50)")
print(pd.crosstab(compounds["series"], compounds["qsar_set"], margins=True))
activity = compounds["pic50"]
print(
    f"\nAll compounds: mean {activity.mean():.3f}, SD {activity.std():.3f}, "
    f"median {activity.median():.2f}, "
    f"range {activity.min():.2f}-{activity.max():.2f} "
    f"({activity.max() - activity.min():.2f} log units)"
)
print(compounds.groupby("series")["pic50"].agg(["count", "mean", "std", "min", "max"]))
print(
    compounds.groupby("qsar_set")["pic50"].agg(["count", "mean", "std", "min", "max"])
)
groups = [group["pic50"].to_numpy() for _, group in compounds.groupby("series")]
kruskal = stats.kruskal(*groups)
print(
    f"\nKruskal-Wallis across series: H = {kruskal.statistic:.2f}, "
    f"p = {kruskal.pvalue:.4f}"
)
series_4 = compounds.loc[compounds["series"] == "4a-4g", "pic50"]
others = compounds.loc[compounds["series"] != "4a-4g", "pic50"]
mwu_series = stats.mannwhitneyu(series_4, others)
print(
    "4a-4g vs the other series (Mann-Whitney): "
    f"U = {mwu_series.statistic:.1f}, p = {mwu_series.pvalue:.4f}"
)
mwu_set = stats.mannwhitneyu(training["pic50"], test["pic50"])
print(
    "Training vs test set (Mann-Whitney): "
    f"U = {mwu_set.statistic:.1f}, p = {mwu_set.pvalue:.3f}"
)

print("\n2. Reported model statistics recomputed from the exported predictions")
n_train = len(training)
rows = []
for factor in FACTORS:
    column = f"pred_f{factor}"
    exp_train, pred_train = training["pic50"].to_numpy(), training[column].to_numpy()
    exp_test, pred_test = test["pic50"].to_numpy(), test[column].to_numpy()
    sse = ((exp_train - pred_train) ** 2).sum()
    sst = ((exp_train - exp_train.mean()) ** 2).sum()
    df_resid = n_train - factor - 1
    r2 = 1 - sse / sst
    f_value = (r2 / factor) / ((1 - r2) / df_resid)
    press = ((exp_test - pred_test) ** 2).sum()
    ss_test = ((exp_test - exp_train.mean()) ** 2).sum()
    recomputed = {
        "sd": np.sqrt(sse / df_resid),
        "r2": r2,
        "f_value": f_value,
        "p_value": stats.f.sf(f_value, factor, df_resid),
        "rmse": np.sqrt(press / len(test)),
        "q2": 1 - press / ss_test,
        "pearson_r": stats.pearsonr(exp_test, pred_test)[0],
    }
    for name, value in recomputed.items():
        reported = models.loc[factor, name]
        rows.append(
            {
                "factors": factor,
                "statistic": name,
                "reported": reported,
                "recomputed": value,
                "matches": matches_report(name, value, reported),
            }
        )
comparison = pd.DataFrame(rows)
print(comparison.round(5).to_string(index=False))
print(f"\nAll statistics reproduced: {bool(comparison['matches'].all())}")
print("Computed on the training set (n = 20): R2, SD, F, P")
print("Computed on the test set (n = 8): RMSE, Pearson r, Q2")
print("R2 CV needs the descriptors (leave-some-out refits) and is not recomputed")

print("\n3. Factor comparison on consistent metrics")
print(models[["r2", "r2_cv", "q2", "r2_scramble", "stability"]].round(4))
best = models[["r2", "r2_cv", "q2", "stability"]].idxmax().to_dict()
print("Factor with the highest value per metric:", best)

print("\n4. Factor 2: agreement between experimental and predicted pIC50")
for label, subset in [("training", training), ("test", test), ("all", compounds)]:
    r, p = stats.pearsonr(subset["pic50"], subset["pred_f2"])
    print(f"Pearson r ({label}, n = {len(subset)}): r = {r:.4f}, p = {p:.3g}")
residual = compounds["error_f2"]
within = (residual.abs() <= RESIDUAL_LIMIT).sum()
print(f"\nResiduals within +-{RESIDUAL_LIMIT}: {within} of {len(compounds)}")
mae_train = training["error_f2"].abs().mean()
mae_test = test["error_f2"].abs().mean()
print(f"Mean absolute residual: training {mae_train:.4f}, test {mae_test:.4f}")
worst = compounds.loc[residual.abs().idxmax()]
print(
    f"Largest residual: compound {worst['compound']} ({worst['qsar_set']}), "
    f"{worst['error_f2']:.4f}"
)
large = compounds["error_f2"].abs() > RESIDUAL_LIMIT
columns = ["compound", "qsar_set", "pic50", "pred_f2", "error_f2"]
print(compounds.loc[large, columns].round(4).to_string(index=False))
