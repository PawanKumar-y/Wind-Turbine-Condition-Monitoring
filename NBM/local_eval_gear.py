# -*- coding: utf-8 -*-
"""
local_eval_gear.py
==================
Train and evaluate a LOCAL LSTM model per turbine predicting
Gear Bearing Temperature  using the SAME preprocessed .pt files
and normalisation as experiment.ipynb for fair comparison.

Usage:
    python local_eval_gear.py                          # Penmanshiel default
    python local_eval_gear.py --farm Kelmarsh
    python local_eval_gear.py --farm Penmanshiel --epochs 50
"""

import os
import sys
import argparse
import warnings
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ---------------------------------------------
# 0.  PATH SETUP
# ---------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FL_ROOT    = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FL_LIB     = os.path.join(FL_ROOT, "federated_learning")

for p in [FL_LIB, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from Models import LSTM, trainer

# ---------------------------------------------
# 1.  CONFIGURATION
# ---------------------------------------------
DATA_PREP_PATH   = os.path.join(FL_ROOT, "data", "data_prep")
DATA_NORMAL_PATH = os.path.join(FL_ROOT, "data", "data_normalisation")

# Turbines per farm  matches experiment_parameter.py
FARM_TURBINES = {
    "Penmanshiel" : ["WT_11", "WT_12", "WT_13", "WT_14"],
    "Kelmarsh"    : ["WT_03", "WT_04", "WT_05", "WT_06"],
}

# Target column index in y tensor (from Data.py out_cols definition)
# out_cols = ['Power'=0, 'Gear_bear_temp_avg'=1, 'Rotor_speed'=2, ...]
TARGET_COL_IDX = 1   # Gear_bear_temp_avg
TARGET_NAME    = "Gear_bear_temp_avg"

# Model hyperparameters  matches model_parameter.py exactly
SEQ_LEN         = 145
LSTM_LAYERS     = [16, 64]
LSTM_DROPOUTS   = [0.1, 0.1]
LINEAR_LAYERS   = [64, 32]
LINEAR_DROPOUTS = [0.1, 0.1]
N_INPUT_FEATURES = 4   # Wind_speed, Wind_dir_cos, Wind_dir_sin, Amb_temp

EPOCHS     = 50
BATCH_SIZE = 64
LR         = 0.0008
TEST_SIZE  = 0.2

# GPU config
os.environ["CUDA_VISIBLE_DEVICES"] = "4"   # use least busy GPU
FORCE_CPU = False
DEVICE    = torch.device("cpu") if FORCE_CPU else \
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------
# 2.  DATASET
# ---------------------------------------------
class TurbineDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X.float()
        self.y = y.float()
        if len(self.y.shape) == 1:
            self.y = self.y.unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ---------------------------------------------
# 3.  DATA LOADING FROM .pt FILES
# ---------------------------------------------
def load_turbine_pt(farm: str, turbine: str):
    """
    Load preprocessed .pt files directly  same source as experiment.ipynb.
    Returns X (N, 145, 4), y (N,) for gear bearing temp, and std for inverse transform.
    """
    x_path = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_X.pt")
    y_path = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_y.pt")

    if not os.path.isfile(x_path) or not os.path.isfile(y_path):
        raise FileNotFoundError(f"Missing .pt files for {farm} {turbine}\n"
                                f"Expected: {x_path}")

    X = torch.load(x_path)   # (N, 145, 4)
    y_full = torch.load(y_path)  # (N, 7) or (N,)

    # Extract gear bearing temperature column
    if len(y_full.shape) == 1:
        y = y_full
    else:
        if y_full.shape[1] > TARGET_COL_IDX:
            y = y_full[:, TARGET_COL_IDX]
        else:
            y = y_full[:, 0]

    # Load std for inverse transform (data was normalised with mean/std)
    std, mean = 1.0, 0.0
    norm_path = os.path.join(DATA_NORMAL_PATH,
                             f"std_mean_normalisation_{farm}.pkl")
    if os.path.isfile(norm_path):
        with open(norm_path, "rb") as f:
            normal = pickle.load(f)
        if turbine in normal and TARGET_NAME in normal[turbine]:
            mean = normal[turbine][TARGET_NAME][0]
            std  = normal[turbine][TARGET_NAME][1]
    else:
        print(f"  [WARN] Normalisation file not found: {norm_path}")

    print(f"  Loaded {farm} {turbine}: X={X.shape}, y={y.shape}, "
          f"mean={mean:.4f}, std={std:.4f}")
    return X, y, mean, std


# ---------------------------------------------
# 4.  MODEL BUILDER
# ---------------------------------------------
def build_model() -> LSTM:
    return LSTM(
        input_size         = [SEQ_LEN, N_INPUT_FEATURES],
        output_size        = 1,
        LSTM_layers        = LSTM_LAYERS,
        LSTM_dropouts      = LSTM_DROPOUTS,
        LSTM_activations   = [torch.nn.ReLU() for _ in LSTM_LAYERS],
        Linear_layers      = LINEAR_LAYERS,
        Linear_dropouts    = LINEAR_DROPOUTS,
        Linear_activations = [torch.nn.ReLU() for _ in LINEAR_LAYERS],
        lr                 = LR,
        gpu                = torch.cuda.is_available() and not FORCE_CPU,
        verbose            = False,
    )


# ---------------------------------------------
# 5.  METRICS
# ---------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)

    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 \
           if mask.sum() > 0 else np.nan

    target_range = y_true.max() - y_true.min()
    nmae = (mae / target_range * 100) if target_range > 0 else np.nan

    return {
        "MAE (C)"    : round(float(mae),  4),
        "RMSE (C)"   : round(float(rmse), 4),
        "MSE (C^2)"  : round(float(mse),  4),
        "R2"         : round(float(r2),   4),
        "MAPE (%)"   : round(float(mape), 4) if not np.isnan(mape) else None,
        "NMAE (%)"   : round(float(nmae), 4) if not np.isnan(nmae) else None,
    }


# ---------------------------------------------
# 6.  PLOT HELPERS
# ---------------------------------------------
def plot_predictions(y_true, y_pred, turbine_name, save_path):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    n_show = min(500, len(y_true))

    axes[0].plot(y_true[:n_show], label="Actual",    alpha=0.8, linewidth=1)
    axes[0].plot(y_pred[:n_show], label="Predicted", alpha=0.8, linewidth=1)
    axes[0].set_title(f"{turbine_name} - Actual vs Predicted Gear Bearing Temp"
                      f" (first {n_show} test samples)")
    axes[0].set_xlabel("Sample"); axes[0].set_ylabel("Temperature (C)")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_true, y_pred, alpha=0.3, s=5)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[1].plot(lims, lims, "r--", linewidth=1, label="Perfect prediction")
    axes[1].set_title(f"{turbine_name} - Scatter")
    axes[1].set_xlabel("Actual (C)"); axes[1].set_ylabel("Predicted (C)")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


def plot_loss_curve(val_losses, turbine_name, save_path):
    if not val_losses:
        return
    plt.figure(figsize=(10, 4))
    plt.plot(val_losses, label="Val Loss")
    plt.title(f"{turbine_name} - Validation Loss Curve")
    plt.xlabel("Epoch"); plt.ylabel("MSE Loss")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


# ---------------------------------------------
# 7.  TRAIN + EVALUATE ONE TURBINE
# ---------------------------------------------
def run_one_turbine(farm, turbine, results_dir, epochs=EPOCHS):
    turbine_name = f"{farm}_{turbine}"
    print(f"\n{'='*60}\n  {turbine_name}\n{'='*60}")

    turbine_dir = os.path.join(results_dir, turbine_name)
    os.makedirs(turbine_dir, exist_ok=True)

    # -- Load preprocessed data --
    try:
        X, y, mean, std = load_turbine_pt(farm, turbine)
    except FileNotFoundError as e:
        print(f"  [SKIP] {e}")
        return None

    N = len(X)
    print(f"  Total sequences: {N:,}")

    # -- Chronological train/test split --
    split     = int(N * (1 - TEST_SIZE))
    X_train_full, X_test = X[:split], X[split:]
    y_train_full, y_test = y[:split], y[split:]

    # -- Further split train ? train / val --
    val_split = int(len(X_train_full) * 0.1)
    X_val,   y_val   = X_train_full[-val_split:], y_train_full[-val_split:]
    X_train, y_train = X_train_full[:-val_split], y_train_full[:-val_split]

    train_ds = TurbineDataset(X_train, y_train)
    val_ds   = TurbineDataset(X_val,   y_val)
    print(f"  Train: {len(train_ds):,}  Val: {len(val_ds):,}  Test: {len(X_test):,}")

    # -- Build & train --
    model = build_model()
    model.to(DEVICE)

    tr = trainer(
        model,
        epochs                   = epochs,
        batch_size               = BATCH_SIZE,
        device                   = DEVICE,
        progress_bar             = False,
        evaluation_on_epoch      = True,
        evaluation_batch_every_n = max(len(train_ds) // (BATCH_SIZE * 100), 1),
    )

    tr.train(
        train_ds,
        validation_dataset = val_ds,
        verbose            = True,
        gpu                = torch.cuda.is_available() and not FORCE_CPU,
        log_args           = {
            "validation_loss": {
                "on_epochs"            : True,
                "evaluation"           : True,
                "on_batch"             : False,
                "metric"               : F.mse_loss,
                "show_on_progress_bar" : True,
                "log"                  : True,
            }
        },
    )

    val_losses = [float(v) for v in tr.logs.get("validation_loss", [])]

    # -- Batched test inference (avoids OOM) --
    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), BATCH_SIZE):
            batch = X_test[i:i+BATCH_SIZE].float().to(DEVICE)
            all_preds.append(model(batch).cpu().numpy())
            del batch
    torch.cuda.empty_cache()

    y_pred_norm = np.concatenate(all_preds, axis=0).flatten()
    y_true_norm = y_test.numpy().flatten()

    # -- Inverse transform ? real degrees C --
    y_pred_c = y_pred_norm * std + mean
    y_true_c = y_true_norm * std + mean

    metrics = compute_metrics(y_true_c, y_pred_c)
    metrics["turbine"] = turbine_name
    metrics["n_train"] = len(train_ds)
    metrics["n_test"]  = len(X_test)

    print(f"\n  -- Test Metrics (Gear Bearing Temp) --")
    for k, v in metrics.items():
        if k not in ("turbine", "n_train", "n_test"):
            print(f"     {k:<15}: {v}")

    # -- Save --
    pd.DataFrame([metrics]).to_csv(
        os.path.join(turbine_dir, "metrics.csv"), index=False)
    pd.DataFrame({"actual_C": y_true_c, "predicted_C": y_pred_c}) \
      .to_csv(os.path.join(turbine_dir, "predictions.csv"), index=False)
    torch.save(model.state_dict(),
               os.path.join(turbine_dir, "model_weights.pth"))

    plot_predictions(y_true_c, y_pred_c, turbine_name,
                     os.path.join(turbine_dir, "predictions_plot.png"))
    plot_loss_curve(val_losses, turbine_name,
                    os.path.join(turbine_dir, "loss_curve.png"))

    print(f"  Saved -> {turbine_dir}")

    del model
    torch.cuda.empty_cache()
    return metrics


# ---------------------------------------------
# 8.  RESULTS.TXT WRITER
# ---------------------------------------------
def write_results_txt(all_metrics, results_dir, farm_name):
    txt_path = os.path.join(results_dir, "results.txt")
    sep  = "=" * 50
    sep2 = "-" * 50

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"{sep}\n")
        f.write(f"  LOCAL MODEL RESULTS - {farm_name.upper()}\n")
        f.write(f"  Target: Gear Bearing Temperature\n")
        f.write(f"  Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{sep}\n\n")

        for m in all_metrics:
            f.write(f"{m['turbine']}\n")
            f.write(f"{sep2}\n")
            f.write(f"  MAE        : {m['MAE (C)']:.4f} C\n")
            f.write(f"  RMSE       : {m['RMSE (C)']:.4f} C\n")
            f.write(f"  MSE        : {m['MSE (C^2)']:.4f} C^2\n")
            f.write(f"  R2         : {m['R2']:.4f}\n")
            f.write(f"  MAPE       : {m['MAPE (%)']:.4f} %\n"
                    if m['MAPE (%)'] is not None else "  MAPE       : N/A\n")
            f.write(f"  NMAE       : {m['NMAE (%)']:.4f} %\n"
                    if m['NMAE (%)'] is not None else "  NMAE       : N/A\n")
            f.write(f"  Train size : {m['n_train']:,}\n")
            f.write(f"  Test size  : {m['n_test']:,}\n\n")

        f.write(f"{sep}\n  FARM AVERAGES\n{sep}\n")
        for k in ["MAE (C)", "RMSE (C)", "MSE (C^2)", "R2", "MAPE (%)", "NMAE (%)"]:
            vals = [m[k] for m in all_metrics if m.get(k) is not None]
            avg  = sum(vals) / len(vals) if vals else float("nan")
            f.write(f"  {k:<12} : {avg:.4f}\n")
        f.write(f"{sep}\n")

    print(f"  results.txt saved -> {txt_path}")


# ---------------------------------------------
# 9.  MAIN LOOP
# ---------------------------------------------
def run_farm(farm, results_dir, epochs=EPOCHS):
    os.makedirs(results_dir, exist_ok=True)

    turbines = FARM_TURBINES.get(farm)
    if turbines is None:
        print(f"Unknown farm: {farm}. Choose from {list(FARM_TURBINES.keys())}")
        return

    print(f"\nFarm     : {farm}")
    print(f"Turbines : {turbines}")
    print(f"Target   : Gear Bearing Temperature")
    print(f"Device   : {DEVICE}")
    print(f"Results  : {results_dir}\n")

    all_metrics = []
    for turbine in turbines:
        metrics = run_one_turbine(farm, turbine, results_dir, epochs)
        if metrics:
            all_metrics.append(metrics)
            write_results_txt(all_metrics, results_dir, farm)

    if not all_metrics:
        return

    # Farm summary CSV
    summary_df = pd.DataFrame(all_metrics)
    cols = ["turbine", "MAE (C)", "RMSE (C)", "MSE (C^2)", "R2",
            "MAPE (%)", "NMAE (%)", "n_train", "n_test"]
    summary_df = summary_df[[c for c in cols if c in summary_df.columns]]
    summary_df.to_csv(os.path.join(results_dir, "farm_summary.csv"), index=False)

    print(f"\n{'='*60}\n  FARM SUMMARY  {farm}\n{'='*60}")
    print(summary_df.to_string(index=False))

    # Bar chart comparison
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric in zip(axes, ["MAE (C)", "RMSE (C)", "R2"]):
        if metric in summary_df.columns:
            ax.bar(summary_df["turbine"], summary_df[metric],
                   color="steelblue", edgecolor="white")
            ax.set_title(metric)
            ax.set_xlabel("Turbine"); ax.set_ylabel(metric)
            ax.tick_params(axis="x", rotation=45)
            ax.grid(axis="y", alpha=0.3)
    plt.suptitle(f"Local Model - Gear Bearing Temp - {farm}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "farm_comparison.png"), dpi=130)
    plt.close()
    print(f"\nDone! Results -> {results_dir}")


# ---------------------------------------------
# 10.  CLI
# ---------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Local LSTM - Gear Bearing Temp per turbine")
    parser.add_argument("--farm",        default="Penmanshiel",
                        choices=list(FARM_TURBINES.keys()))
    parser.add_argument("--results_dir", default=None)
    parser.add_argument("--epochs",      default=EPOCHS, type=int)
    args = parser.parse_args()

    results_dir = args.results_dir or os.path.join(
        SCRIPT_DIR, f"gear_temp_results_{args.farm.lower()}")

    run_farm(
        farm        = args.farm,
        results_dir = results_dir,
        epochs      = args.epochs,
    )