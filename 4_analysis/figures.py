"""
Project  : 3D-QSAR Analysis of Pyrrole-Benzoate Derivatives as InhA Inhibitors
Script   : Descriptive Figures
Author   : Abdulrahman Sirelkhatim
Date     : June 2026
Input    : 1_data/cleaned/cleaned_data.xlsx
Output   : 5_figures/fig01_pic50_distribution_by_set.png
           5_figures/fig02_pic50_by_series.png
           5_figures/fig03_experimental_vs_predicted_factor2.png
           5_figures/fig04_factor2_residuals_by_compound.png
"""

import matplotlib.pyplot as plt
import pandas as pd

DATA_PATH = "1_data/cleaned/cleaned_data.xlsx"
OUTPUT_DIR = "5_figures"
DPI = 300
COLORS = {"training": "#1f4e79", "test": "#b5541c"}
SERIES_ORDER = ["4a-4g", "5a-5p", "6a-6e"]

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

compounds = pd.read_excel(DATA_PATH, sheet_name="compounds")

fig, ax = plt.subplots(figsize=(6, 4.5))
bins = [3.75 + 0.1 * i for i in range(11)]
for qsar_set, group in compounds.groupby("qsar_set"):
    ax.hist(
        group["pic50"],
        bins=bins,
        alpha=0.7,
        color=COLORS[qsar_set],
        edgecolor="white",
        label=f"{qsar_set.capitalize()} set (n = {len(group)})",
    )
ax.set_xlabel("Experimental pIC50")
ax.set_ylabel("Number of compounds")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig01_pic50_distribution_by_set.png", dpi=DPI)
plt.close()

fig, ax = plt.subplots(figsize=(6, 4.5))
values = [compounds.loc[compounds["series"] == s, "pic50"] for s in SERIES_ORDER]
ax.boxplot(values, widths=0.5)
for position, series_values in enumerate(values, start=1):
    ax.scatter([position] * len(series_values), series_values, color="#444444", s=16)
ax.set_xticks(range(1, len(SERIES_ORDER) + 1))
ax.set_xticklabels(SERIES_ORDER)
ax.set_xlabel("Sub-series")
ax.set_ylabel("Experimental pIC50")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig02_pic50_by_series.png", dpi=DPI)
plt.close()

fig, ax = plt.subplots(figsize=(5.5, 5))
for qsar_set, group in compounds.groupby("qsar_set"):
    ax.scatter(
        group["pic50"],
        group["pred_f2"],
        color=COLORS[qsar_set],
        marker="o" if qsar_set == "training" else "s",
        s=36,
        label=f"{qsar_set.capitalize()} set",
    )
ax.plot([3.7, 4.8], [3.7, 4.8], linestyle="--", color="grey")
ax.set_xlabel("Experimental pIC50")
ax.set_ylabel("Predicted pIC50 (Factor 2)")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig03_experimental_vs_predicted_factor2.png", dpi=DPI)
plt.close()

fig, ax = plt.subplots(figsize=(10, 4.5))
ordered = compounds.sort_values("pic50").reset_index(drop=True)
ax.bar(
    ordered.index,
    ordered["error_f2"],
    color=[COLORS[qsar_set] for qsar_set in ordered["qsar_set"]],
)
ax.axhline(0, color="black", linewidth=0.8)
for limit in (-0.2, 0.2):
    ax.axhline(limit, color="grey", linewidth=0.8, linestyle="--")
ax.set_xticks(ordered.index)
ax.set_xticklabels(ordered["compound"], rotation=90)
ax.set_xlabel("Compound (ordered by experimental pIC50)")
ax.set_ylabel("Factor 2 residual (predicted - experimental)")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig04_factor2_residuals_by_compound.png", dpi=DPI)
plt.close()

print(f"Saved 4 figures to {OUTPUT_DIR}/")
