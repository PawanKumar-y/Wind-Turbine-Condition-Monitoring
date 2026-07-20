# -*- coding: utf-8 -*-
"""
run_local_turbine_eval_kelmarsh.py  —  KELMARSH
================================================
Train and evaluate a LOCAL LSTM model for each turbine CSV in data_prep/.
Results (MAE, RMSE, MSE, R², MAPE, NMAE) are saved per-turbine and as a summary CSV.

Usage:
    python local_evalKL.py

    # Or customise via CLI:
    python local_evalKL.py \
        --data_dir /nfsshare/users/P127003185/FL-Wind-NBM/data/data_prep \
        --results_dir ./turbine_results_kelmarsh \
        --epochs 50 \
        --seq_len 145
"""

import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0.  PATH SETUP
# ─────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FL_ROOT    = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FL_LIB     = os.path.join(FL_ROOT, "federated_learning")
NBM_DIR    = os.path.join(FL_ROOT, "NBM")

for p in [FL_LIB, NBM_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from Models import LSTM

# ─────────────────────────────────────────────
# 1.  CONFIGURATION  — KELMARSH
# ─────────────────────────────────────────────
DEFAULT_DATA_DIR    = "/nfsshare/users/P127003185/FL-Wind-NBM/data/data_prep"
DEFAULT_RESULTS_DIR = os.path.join(SCRIPT_DIR, "turbine_results_kelmarsh")
RESULTS_TXT_NAME    = "results_kelmarsh.txt"

FARM_PREFIX  = "Kelmarsh"

FEATURE_COLS = ["Wind_speed", "Wind_dir_cos", "Wind_dir_sin", "Amb_temp"]
TARGET_COL   = "Power"

SEQ_LEN         = 145
LSTM_LAYERS     = [16, 64]
LSTM_DROPOUTS   = [0.1, 0.1]
LINEAR_LAYERS   = [64, 32]
LINEAR_DROPOUTS = [0.1, 0.1]
EPOCHS          = 50
BATCH_SIZE      = 64
LR              = 0.0008
TEST_SIZE       = 0.2

FORCE_CPU = False
DEVICE    = torch.device("cpu") if FORCE_CPU else \
            torch.device("cuda:7" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
# 2.  DATASET
# ─────────────────────────────────────────────
class WindSequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────
# 3.  DATA LOADING & SEQUENCE BUILDING
# ─────────────────────────────────────────────
def load_turbine_csv(csv_path: str, seq_len: int):
    df = pd.read_csv(csv_path, low_memory=False)

    needed = FEATURE_COLS + [TARGET_COL]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")

    df = df[needed].copy()
    df = df.dropna(subset=needed)
    df = df[df[TARGET_COL] >= 0]
    df = df.reset_index(drop=True)

    if len(df) < seq_len + 1:
        raise ValueError(f"Not enough rows ({len(df)}) after cleaning in {csv_path}")

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_scaled = scaler_X.fit_transform(df[FEATURE_COLS].values)
    y_scaled = scaler_y.fit_transform(df[[TARGET_COL]].values)

    Xs, ys = [], []
    for i in range(len(df) - seq_len):
        Xs.append(X_scaled[i : i + seq_len])
        ys.append(y_scaled[i + seq_len])

    X_arr = np.array(Xs, dtype=np.float32)
    y_arr = np.array(ys, dtype=np.float32)

    return X_arr, y_arr, scaler_y


# ─────────────────────────────────────────────
# 4.  MODEL BUILDER
# ─────────────────────────────────────────────
def build_model(seq_len: int) -> LSTM:
    model = LSTM(
        input_size         = [seq_len, len(FEATURE_COLS)],
        output_size        = 1,
        LSTM_layers        = LSTM_LAYERS,
        LSTM_dropouts      = LSTM_DROPOUTS,
        LSTM_activations   = [nn.ReLU() for _ in LSTM_LAYERS],
        Linear_layers      = LINEAR_LAYERS,
        Linear_dropouts    = LINEAR_DROPOUTS,
        Linear_activations = [nn.ReLU() for _ in LINEAR_LAYERS],
        lr                 = LR,
        gpu                = False,   # device handled manually
        verbose            = False,
    )
    return model


# ─────────────────────────────────────────────
# 5.  METRICS
# ─────────────────────────────────────────────
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)

    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.sum() > 0 else np.nan

    target_range = y_true.max() - y_true.min()
    nmae = (mae / target_range * 100) if target_range > 0 else np.nan

    return {
        "MAE (kW)"   : round(float(mae),  4),
        "RMSE (kW)"  : round(float(rmse), 4),
        "MSE (kW^2)" : round(float(mse),  4),
        "R²"         : round(float(r2),   4),
        "MAPE (%)"   : round(float(mape), 4) if not np.isnan(mape) else None,
        "NMAE (%)"   : round(float(nmae), 4) if not np.isnan(nmae) else None,
    }


# ─────────────────────────────────────────────
# 6.  PLOT HELPERS
# ─────────────────────────────────────────────
def plot_predictions(y_true, y_pred, turbine_name, save_path):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    n_show = min(500, len(y_true))

    axes[0].plot(y_true[:n_show], label="Actual", alpha=0.8, linewidth=1)
    axes[0].plot(y_pred[:n_show], label="Predicted", alpha=0.8, linewidth=1)
    axes[0].set_title(f"{turbine_name} — Actual vs Predicted Power (first {n_show} test samples)")
    axes[0].set_xlabel("Sample index")
    axes[0].set_ylabel("Power (kW)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(y_true, y_pred, alpha=0.3, s=5)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[1].plot(lims, lims, "r--", linewidth=1, label="Perfect prediction")
    axes[1].set_title(f"{turbine_name} — Scatter: Actual vs Predicted")
    axes[1].set_xlabel("Actual Power (kW)")
    axes[1].set_ylabel("Predicted Power (kW)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


def plot_loss_curve(train_losses, val_losses, turbine_name, save_path):
    plt.figure(figsize=(10, 4))
    if train_losses:
        plt.plot(train_losses, label="Train Loss")
    if val_losses:
        plt.plot(val_losses, label="Val Loss")
    plt.title(f"{turbine_name} — Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()


# ─────────────────────────────────────────────
# 7.  TRAIN + EVALUATE ONE TURBINE
# ─────────────────────────────────────────────
def run_one_turbine(csv_path: str, turbine_name: str, results_dir: str, seq_len: int, epochs: int):
    print(f"\n{'='*60}")
    print(f"  Turbine: {turbine_name}")
    print(f"{'='*60}")

    turbine_dir = os.path.join(results_dir, turbine_name)
    os.makedirs(turbine_dir, exist_ok=True)

    try:
        X, y, scaler_y = load_turbine_csv(csv_path, seq_len)
    except ValueError as e:
        print(f"  [SKIP] {e}")
        return None

    print(f"  Sequences: {len(X):,}  |  Features: {X.shape[2]}  |  Seq len: {seq_len}")

    split = int(len(X) * (1 - TEST_SIZE))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    val_split = int(len(X_train) * 0.1)
    X_val, y_val     = X_train[-val_split:], y_train[-val_split:]
    X_train, y_train = X_train[:-val_split], y_train[:-val_split]

    train_ds = WindSequenceDataset(X_train, y_train)
    val_ds   = WindSequenceDataset(X_val,   y_val)

    print(f"  Train: {len(train_ds):,}  |  Val: {len(val_ds):,}  |  Test: {len(X_test):,}")
    print(f"  Device: {DEVICE}")

    # ── Build model — move to DEVICE explicitly ──
    model = build_model(seq_len)
    model.to(DEVICE)

    optimizer    = optim.Adam(model.parameters(), lr=LR)
    criterion    = nn.MSELoss()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    train_losses, val_losses = [], []

    # ── Manual training loop — full device control ──
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_train = epoch_loss / len(train_loader)
        train_losses.append(avg_train)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(DEVICE)
                y_batch = y_batch.to(DEVICE)
                val_loss += criterion(model(X_batch), y_batch).item()
        avg_val = val_loss / len(val_loader)
        val_losses.append(avg_val)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  train={avg_train:.6f}  val={avg_val:.6f}")

    # ── Evaluate on test set ──
    model.eval()
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), BATCH_SIZE):
            batch = torch.FloatTensor(X_test[i:i+BATCH_SIZE]).to(DEVICE)
            preds = model(batch).cpu().numpy()
            all_preds.append(preds)
            del batch
    torch.cuda.empty_cache()

    y_pred_scaled = np.concatenate(all_preds, axis=0)
    y_pred_kw     = scaler_y.inverse_transform(y_pred_scaled)
    y_true_kw     = scaler_y.inverse_transform(y_test)

    metrics = compute_metrics(y_true_kw.flatten(), y_pred_kw.flatten())
    metrics["turbine"] = turbine_name
    metrics["n_train"] = len(train_ds)
    metrics["n_test"]  = len(X_test)

    print(f"\n  ── Test Metrics ──")
    for k, v in metrics.items():
        if k not in ("turbine", "n_train", "n_test"):
            print(f"     {k:15s}: {v}")

    # ── Save ──
    pd.DataFrame([metrics]).to_csv(os.path.join(turbine_dir, "metrics.csv"), index=False)
    pd.DataFrame({"actual_kW": y_true_kw.flatten(), "predicted_kW": y_pred_kw.flatten()}).to_csv(
        os.path.join(turbine_dir, "predictions.csv"), index=False)
    torch.save(model.state_dict(), os.path.join(turbine_dir, "model_weights.pth"))

    plot_predictions(y_true_kw.flatten(), y_pred_kw.flatten(), turbine_name,
                     os.path.join(turbine_dir, "predictions_plot.png"))
    plot_loss_curve(train_losses, val_losses, turbine_name,
                    os.path.join(turbine_dir, "loss_curve.png"))

    print(f"  Results saved → {turbine_dir}")

    del model
    torch.cuda.empty_cache()

    return metrics


# ─────────────────────────────────────────────
# 8.  RESULTS TXT WRITER
# ─────────────────────────────────────────────
def write_results_txt(all_metrics: list, results_dir: str, farm_name: str):
    txt_path = os.path.join(results_dir, RESULTS_TXT_NAME)
    sep  = "=" * 55
    sep2 = "-" * 55

    with open(txt_path, "w") as f:
        f.write(f"{sep}\n")
        f.write(f"  LOCAL MODEL RESULTS — {farm_name.upper()}\n")
        f.write(f"  Generated : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"  Turbines  : {len(all_metrics)}\n")
        f.write(f"{sep}\n\n")

        for m in all_metrics:
            f.write(f"Turbine : {m['turbine']}\n")
            f.write(f"{sep2}\n")
            f.write(f"  MAE       : {m['MAE (kW)']:.4f} kW\n")
            f.write(f"  RMSE      : {m['RMSE (kW)']:.4f} kW\n")
            f.write(f"  MSE       : {m['MSE (kW^2)']:.4f} kW^2\n")
            f.write(f"  R²        : {m['R²']:.4f}\n")
            f.write(f"  MAPE      : {m['MAPE (%)']:.4f} %\n" if m['MAPE (%)'] is not None else "  MAPE      : N/A\n")
            f.write(f"  NMAE      : {m['NMAE (%)']:.4f} %\n" if m['NMAE (%)'] is not None else "  NMAE      : N/A\n")
            f.write(f"  Train size: {m['n_train']:,}\n")
            f.write(f"  Test size : {m['n_test']:,}\n")
            f.write(f"\n")

        f.write(f"{sep}\n")
        f.write(f"  FARM AVERAGES — {farm_name.upper()}\n")
        f.write(f"{sep}\n")
        metric_keys = ["MAE (kW)", "RMSE (kW)", "MSE (kW^2)", "R²", "MAPE (%)", "NMAE (%)"]
        for k in metric_keys:
            vals = [m[k] for m in all_metrics if m[k] is not None]
            avg  = sum(vals) / len(vals) if vals else float("nan")
            f.write(f"  {k:<14}: {avg:.4f}\n")
        f.write(f"{sep}\n")

    print(f"  {RESULTS_TXT_NAME} saved → {txt_path}")
    return txt_path


# ─────────────────────────────────────────────
# 9.  MAIN LOOP
# ─────────────────────────────────────────────
def run_farm(data_dir: str, results_dir: str, seq_len: int, epochs: int):
    os.makedirs(results_dir, exist_ok=True)

    csv_files = sorted([
        f for f in os.listdir(data_dir)
        if f.endswith(".csv") and f.startswith(FARM_PREFIX)
    ])

    if not csv_files:
        print(f"No CSV files found for {FARM_PREFIX} in {data_dir}")
        return

    print(f"\nFound {len(csv_files)} Kelmarsh CSVs in: {data_dir}")
    print(f"Results will be saved to: {results_dir}")
    print(f"Device: {DEVICE}\n")

    all_metrics = []

    for csv_file in csv_files:
        turbine_name = os.path.splitext(csv_file)[0].replace(f"{FARM_PREFIX}_", "")
        csv_path     = os.path.join(data_dir, csv_file)

        metrics = run_one_turbine(csv_path, turbine_name, results_dir, seq_len, epochs)
        if metrics:
            all_metrics.append(metrics)
            write_results_txt(all_metrics, results_dir, FARM_PREFIX)

    if all_metrics:
        summary_df = pd.DataFrame(all_metrics)
        cols = ["turbine", "MAE (kW)", "RMSE (kW)", "MSE (kW^2)", "R²", "MAPE (%)", "NMAE (%)", "n_train", "n_test"]
        summary_df = summary_df[[c for c in cols if c in summary_df.columns]]
        summary_path = os.path.join(results_dir, "farm_summary_kelmarsh.csv")
        summary_df.to_csv(summary_path, index=False)

        print(f"\n{'='*60}")
        print("  FARM SUMMARY — KELMARSH")
        print(f"{'='*60}")
        print(summary_df.to_string(index=False))
        print(f"\nFarm summary saved → {summary_path}")

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        turbines = summary_df["turbine"]

        for ax, metric in zip(axes, ["MAE (kW)", "RMSE (kW)", "R²"]):
            if metric in summary_df.columns:
                ax.bar(turbines, summary_df[metric], color="steelblue", edgecolor="white")
                ax.set_title(metric)
                ax.set_xlabel("Turbine")
                ax.set_ylabel(metric)
                ax.tick_params(axis="x", rotation=45)
                ax.grid(axis="y", alpha=0.3)

        plt.suptitle(f"Per-Turbine Local Model Performance — {FARM_PREFIX}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        chart_path = os.path.join(results_dir, "farm_comparison_kelmarsh.png")
        plt.savefig(chart_path, dpi=130)
        plt.close()
        print(f"Farm comparison chart saved → {chart_path}")


# ─────────────────────────────────────────────
# 10.  CLI ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local LSTM evaluation per turbine — Kelmarsh")
    parser.add_argument("--data_dir",    default=DEFAULT_DATA_DIR,    help="Folder with processed CSVs (data_prep)")
    parser.add_argument("--results_dir", default=DEFAULT_RESULTS_DIR, help="Where to save results")
    parser.add_argument("--epochs",      default=EPOCHS,  type=int,   help="Training epochs per turbine")
    parser.add_argument("--seq_len",     default=SEQ_LEN, type=int,   help="Sequence (lookback) length")
    args = parser.parse_args()

    run_farm(
        data_dir    = args.data_dir,
        results_dir = args.results_dir,
        seq_len     = args.seq_len,
        epochs      = args.epochs,
    )