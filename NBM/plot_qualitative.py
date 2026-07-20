# -*- coding: utf-8 -*-
"""
plot_qualitative.py
====================
Plots actual vs predicted gear-bearing temperature for one turbine per farm.
Run on DGX:
  cd FL-Wind-NBM/NBM
  python plot_qualitative.py
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

farms = ["Penmanshiel", "Kelmarsh", "HillOfTowie"]

# Load normalization std for denormalization
def get_std(farm_name, turbine_key="WT_04"):
    norm_path = os.path.join(
        "..", "data", "data_normalisation",
        f"std_mean_normalisation_{farm_name}.pkl"
    )
    if os.path.isfile(norm_path):
        with open(norm_path, "rb") as f:
            normal = pickle.load(f)
        if turbine_key in normal and "Gear_bear_temp_avg" in normal[turbine_key]:
            return normal[turbine_key]["Gear_bear_temp_avg"]  # returns [mean, std]
    return [0, 1]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(
    "Fig. 8: Actual vs Predicted Gear-Bearing Temperature\n"
    "(Dec 2016 Start, 3-Week Training, WT_04 per Farm)",
    fontsize=13, fontweight="bold"
)

for ax, farm in zip(axes, farms):
    # Load saved arrays
    y_true   = np.load(f"{farm}_y_true.npy")
    y_global = np.load(f"{farm}_y_pred_global.npy")
    y_ft     = np.load(f"{farm}_y_pred_ft.npy")

    # Denormalize
    norm = get_std(farm)
    mean, std = norm[0], norm[1]
    y_true   = y_true   * std + mean
    y_global = y_global * std + mean
    y_ft     = y_ft     * std + mean

    x = np.arange(len(y_true))

    ax.plot(x, y_true,   color="black",  linewidth=1.2, label="Ground Truth",    zorder=3)
    ax.plot(x, y_global, color="red",    linewidth=0.8, linestyle="--",
            label="HFL No-FT", alpha=0.8, zorder=2)
    ax.plot(x, y_ft,     color="green",  linewidth=1.0,
            label="HFL+FT",    alpha=0.9, zorder=2)

    ax.set_title(f"{farm}  WT_04", fontsize=11, fontweight="bold")
    ax.set_xlabel("Test Timestep (10-min intervals)", fontsize=9)
    ax.set_ylabel("Gear-Bearing Temperature (°C)", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Annotate MAE
    mae_global = np.mean(np.abs(y_true - y_global))
    mae_ft     = np.mean(np.abs(y_true - y_ft))
    ax.annotate(
        f"MAE No-FT: {mae_global:.2f}°C\nMAE FT: {mae_ft:.2f}°C",
        xy=(0.02, 0.97), xycoords="axes fraction",
        fontsize=8, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5)
    )

plt.tight_layout()
plt.savefig("fig8_qualitative_prediction.png", dpi=150, bbox_inches="tight")
print("Saved ? fig8_qualitative_prediction.png")
plt.close()