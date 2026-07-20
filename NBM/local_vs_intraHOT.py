# -*- coding: utf-8 -*-
"""
local_vs_intrafarm_weekly_HOT.py
================================
Compares LOCAL training vs INTRA-FARM FedAvg week by week
for the HillOfTowie (HOT) dataset - mirrors the setup in
local_vs_intrafarm_weekly.py used for Penmanshiel / Kelmarsh.

Usage:
    python local_vs_intrafarm_weekly_HOT.py
    python local_vs_intrafarm_weekly_HOT.py --max_weeks 5
    python local_vs_intrafarm_weekly_HOT.py --start_dates 2018-01-01 2018-06-01
"""

import os, sys, argparse, warnings, pickle, copy
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# 0.  PATH SETUP
# -----------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FL_ROOT    = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))  # FL-Wind-NBM/
FL_LIB     = os.path.join(FL_ROOT, "federated_learning")
for p in [FL_LIB, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)
from Models import LSTM

# -----------------------------------------------------------------------------
# 1.  CONFIGURATION
# -----------------------------------------------------------------------------
DATA_PREP_PATH   = os.path.join(FL_ROOT, "data", "data_prep")
DATA_NORMAL_PATH = os.path.join(FL_ROOT, "data", "data_normalisation")

FARM_NAME = "HillOfTowie"
TURBINES  = ["WT_01", "WT_02", "WT_03", "WT_04"]

# The y tensor produced by Data.py for HillOfTowie has columns:
#   0=Power, 1=Gear_bear_temp_avg, 2=Rotor_speed, 3=Gen_speed,
#   4=Gen_bear_temp_avg, 5=Nacelle_position_cos, 6=Nacelle_position_sin
TARGET_COL_IDX = 1
TARGET_NAME    = "Gear_bear_temp_avg"

# Model - matches model_parameter.py
SEQ_LEN          = 145   # in_shift=144 + 1
LSTM_LAYERS      = [16, 64]
LSTM_DROPOUTS    = [0.1, 0.1]
LINEAR_LAYERS    = [64, 32]
LINEAR_DROPOUTS  = [0.1, 0.1]
N_INPUT_FEATURES = 4     # Wind_speed, Wind_dir_cos, Wind_dir_sin, Amb_temp

# Training hyperparameters
EPOCHS_LOCAL    = 350
EPOCHS_FL       = 250
EPOCHS_FINETUNE = 50
PATIENCE        = 30
BATCH_SIZE      = 256
LR              = 0.0008
VAL_FRACTION    = 0.2

# Windowing (paper setup)
SAMPLES_PER_DAY  = 144        # 10-min data: 6/hr x 24
SAMPLES_PER_WEEK = SAMPLES_PER_DAY * 7   # 1008
GAP_SAMPLES      = SAMPLES_PER_DAY       # 1-day gap between train and test
TEST_WEEKS       = 4
TEST_SAMPLES     = SAMPLES_PER_WEEK * TEST_WEEKS   # 4032
MIN_THRESHOLD    = 144                             # min train samples

MAX_WEEKS = 5   # override via --max_weeks

# GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
FORCE_CPU = False
DEVICE    = torch.device("cpu") if FORCE_CPU else \
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Plot colours
FARM_COLOR = "#8B2FC9"   # purple to distinguish HOT from other farms
WT_STYLES  = {
    "WT_01": "-", "WT_02": "--", "WT_03": "-.", "WT_04": ":",
}


# -----------------------------------------------------------------------------
# 2.  DATASET
# -----------------------------------------------------------------------------
class TurbineDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.float()
        self.y = y.float().unsqueeze(1) if len(y.shape) == 1 else y.float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


# -----------------------------------------------------------------------------
# 3.  DATA LOADING
# -----------------------------------------------------------------------------
def load_turbine(turbine):
    """
    Load X, y tensors + normalisation stats for one HillOfTowie turbine.
    Timestamp file is a .pkl (written by Data.py make_window_data).
    Falls back to index-based Q1-Q4 windowing if no timestamp file found.
    """
    x_path = os.path.join(DATA_PREP_PATH, f"{FARM_NAME}_{turbine}_X.pt")
    y_path = os.path.join(DATA_PREP_PATH, f"{FARM_NAME}_{turbine}_y.pt")

    if not os.path.isfile(x_path):
        raise FileNotFoundError(
            f"Tensor not found: {x_path}\n"
            f"  -> Run processingHillOfTowie.py first to generate tensors.")

    X      = torch.load(x_path)
    y_full = torch.load(y_path)
    y      = y_full[:, TARGET_COL_IDX] if len(y_full.shape) > 1 else y_full

    # Normalisation stats
    mean, std = 0.0, 1.0
    norm_path = os.path.join(DATA_NORMAL_PATH,
                             f"std_mean_normalisation_{FARM_NAME}.pkl")
    if os.path.isfile(norm_path):
        with open(norm_path, "rb") as f:
            norm = pickle.load(f)
        if turbine in norm and TARGET_NAME in norm[turbine]:
            mean = float(norm[turbine][TARGET_NAME][0])
            std  = float(norm[turbine][TARGET_NAME][1])
    else:
        print(f"  [WARN] Normalisation file not found: {norm_path}")

    # Timestamps - Data.py saves them as .pkl
    timestamps = None
    ts_pkl = os.path.join(DATA_PREP_PATH, f"{FARM_NAME}_{turbine}_timestamp.pkl")
    ts_pt  = os.path.join(DATA_PREP_PATH, f"{FARM_NAME}_{turbine}_timestamps.pt")
    ts_csv = os.path.join(DATA_PREP_PATH, f"{FARM_NAME}_{turbine}_timestamps.csv")

    if os.path.isfile(ts_pkl):
        with open(ts_pkl, "rb") as f:
            raw = pickle.load(f)
        timestamps = pd.to_datetime(raw).tz_localize(None)
        print(f"    Loaded timestamps (.pkl) for {turbine}: "
              f"{timestamps[0]} -> {timestamps[-1]}")
    elif os.path.isfile(ts_pt):
        raw = torch.load(ts_pt)
        timestamps = pd.to_datetime(raw).tz_localize(None)
        print(f"    Loaded timestamps (.pt) for {turbine}: "
              f"{timestamps[0]} -> {timestamps[-1]}")
    elif os.path.isfile(ts_csv):
        df_ts = pd.read_csv(ts_csv, header=None, names=["ts"])
        timestamps = pd.to_datetime(df_ts["ts"]).tz_localize(None)
        print(f"    Loaded timestamps (.csv) for {turbine}: "
              f"{timestamps[0]} -> {timestamps[-1]}")
    else:
        print(f"    No timestamp file found for {turbine} "
              f"- will use index-based (Q1-Q4) fallback.")

    return X, y, mean, std, timestamps


# -----------------------------------------------------------------------------
# 4.  INDEX WINDOWING
# -----------------------------------------------------------------------------
def get_indices(timestamps, start_str, n_weeks):
    """
    Return (train_indices, test_indices).
    Date-based if timestamps available, Q1-Q4 index fallback otherwise.
    """
    start_dt = pd.Timestamp(start_str).tz_localize(None)
    ts       = pd.to_datetime(timestamps).tz_localize(None)
    diffs    = np.abs((ts - start_dt).total_seconds())
    s        = int(np.argmin(diffs))

    train_end = s + n_weeks * SAMPLES_PER_WEEK
    test_s    = train_end + GAP_SAMPLES
    test_e    = test_s + TEST_SAMPLES

    total_n = len(timestamps)
    if test_e > total_n:
        print(f"    [SKIP] Window start={start_str}, weeks={n_weeks} "
              f"exceeds data length {total_n}.")
        return None, None

    return np.arange(s, train_end), np.arange(test_s, test_e)


# -----------------------------------------------------------------------------
# 5.  MODEL
# -----------------------------------------------------------------------------
def build_model():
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
    ).to(DEVICE)


# -----------------------------------------------------------------------------
# 6.  EARLY STOPPING
# -----------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience=PATIENCE):
        self.patience = patience
        self.best     = float("inf")
        self.count    = 0
        self.best_wts = None

    def step(self, loss, model):
        if loss < self.best:
            self.best     = loss
            self.count    = 0
            self.best_wts = copy.deepcopy(model.state_dict())
            return False
        self.count += 1
        return self.count >= self.patience

    def restore(self, model):
        if self.best_wts:
            model.load_state_dict(self.best_wts)


# -----------------------------------------------------------------------------
# 7.  TRAIN HELPERS
# -----------------------------------------------------------------------------
def _val_loss(model, X_val, y_val):
    model.eval()
    with torch.no_grad():
        xv = X_val.float().to(DEVICE)
        yv = (y_val.float().unsqueeze(1).to(DEVICE)
              if len(y_val.shape) == 1 else y_val.float().to(DEVICE))
        return F.mse_loss(model(xv), yv).item()


def train_local(X_tr, y_tr, X_val, y_val, max_epochs=EPOCHS_LOCAL):
    model  = build_model()
    optim  = torch.optim.Adam(model.parameters(), lr=LR)
    es     = EarlyStopping(PATIENCE)
    loader = DataLoader(TurbineDataset(X_tr, y_tr),
                        batch_size=BATCH_SIZE, shuffle=False)
    for ep in range(max_epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optim.zero_grad()
            F.mse_loss(model(xb), yb).backward()
            optim.step()
        if es.step(_val_loss(model, X_val, y_val), model):
            break
    es.restore(model)
    return model


def fedavg_aggregate(global_model, local_models, weights):
    global_state = global_model.state_dict()
    for key in global_state:
        global_state[key] = sum(
            w * lm.state_dict()[key].float()
            for w, lm in zip(weights, local_models)
        )
    global_model.load_state_dict(global_state)
    return global_model


def train_intrafarm_fedavg(turbine_data, max_rounds=EPOCHS_FL):
    n_totals = [len(td["X_tr"]) for td in turbine_data]
    n_sum    = sum(n_totals)
    weights  = [n / n_sum for n in n_totals]

    global_model = build_model()
    es           = EarlyStopping(PATIENCE)

    for rnd in range(max_rounds):
        local_models = []
        for td in turbine_data:
            local_m = build_model()
            local_m.load_state_dict(copy.deepcopy(global_model.state_dict()))
            optim  = torch.optim.Adam(local_m.parameters(), lr=LR)
            loader = DataLoader(TurbineDataset(td["X_tr"], td["y_tr"]),
                                batch_size=BATCH_SIZE, shuffle=False)
            local_m.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optim.zero_grad()
                F.mse_loss(local_m(xb), yb).backward()
                optim.step()
            local_models.append(local_m)

        global_model = fedavg_aggregate(global_model, local_models, weights)

        fed_val = sum(
            w * _val_loss(global_model, td["X_val"], td["y_val"])
            for w, td in zip(weights, turbine_data)
        )

        if rnd % 20 == 0:
            print(f"      FL round {rnd+1:3d}  fed_val={fed_val:.6f}")

        if es.step(fed_val, global_model):
            print(f"      FL early stop at round {rnd+1}  best={es.best:.6f}")
            break

    es.restore(global_model)
    return global_model


def finetune(global_model, X_tr, y_tr, X_val, y_val,
             max_epochs=EPOCHS_FINETUNE):
    model = build_model()
    model.load_state_dict(copy.deepcopy(global_model.state_dict()))
    optim  = torch.optim.Adam(model.parameters(), lr=LR)
    es     = EarlyStopping(patience=10)
    loader = DataLoader(TurbineDataset(X_tr, y_tr),
                        batch_size=BATCH_SIZE, shuffle=False)
    for ep in range(max_epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optim.zero_grad()
            F.mse_loss(model(xb), yb).backward()
            optim.step()
        if es.step(_val_loss(model, X_val, y_val), model):
            break
    es.restore(model)
    return model


# -----------------------------------------------------------------------------
# 8.  EVALUATE
# -----------------------------------------------------------------------------
def predict_mae(model, X_test, y_test_norm, mean, std):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), BATCH_SIZE):
            b = X_test[i:i+BATCH_SIZE].float().to(DEVICE)
            preds.append(model(b).cpu().numpy())
    y_pred = np.concatenate(preds).flatten() * std + mean
    y_true = y_test_norm.numpy().flatten()   * std + mean
    return float(mean_absolute_error(y_true, y_pred))


# -----------------------------------------------------------------------------
# 9.  MAIN EXPERIMENT LOOP
# -----------------------------------------------------------------------------
def run_experiment(results_dir, max_weeks=MAX_WEEKS, start_dates=None):
    os.makedirs(results_dir, exist_ok=True)
    weeks = list(range(1, max_weeks + 1))

    print(f"\n{'='*65}")
    print(f"  LOCAL vs INTRA-FARM FL - {FARM_NAME}")
    print(f"  Weeks: {weeks}   Turbines: {TURBINES}")
    print(f"{'='*65}\n")

    # Pre-load all turbine data
    all_data = {}
    for t in TURBINES:
        try:
            X, y, mean, std, timestamps = load_turbine(t)
            all_data[t] = {"X": X, "y": y,
                           "mean": mean, "std": std,
                           "timestamps": timestamps}
            print(f"  Loaded {FARM_NAME} {t}: {len(X):,} sequences")
        except FileNotFoundError as e:
            print(f"  [SKIP] {e}")

    if not all_data:
        print("No data found - exiting.")
        return None, None

    # Decide start dates
    has_timestamps = any(
        td["timestamps"] is not None for td in all_data.values())

    if start_dates is None:
        if has_timestamps:
            ref_ts = next(
                td["timestamps"] for td in all_data.values()
                if td["timestamps"] is not None)
            ref_ts     = pd.to_datetime(ref_ts).tz_localize(None)
            total_days = (ref_ts[-1] - ref_ts[0]).days
            if total_days <= 0:
                total_days = len(ref_ts) * 10 // 1440  # fallback: samples to days
            step_days  = total_days // 4
            start_dates = [
                (ref_ts[0] + pd.Timedelta(days=i * step_days)
                 ).strftime("%Y-%m-%d")
                for i in range(4)
            ]
            print(f"\n  Auto-inferred start dates: {start_dates}")
        else:
            start_dates = ["Q1", "Q2", "Q3", "Q4"]
            print(f"\n  No timestamps - using index-based fallback: "
                  f"{start_dates}")

    records = []

    for start_date in start_dates:
        print(f"\n{'-'*55}")
        print(f"  Start date: {start_date}")
        print(f"{'-'*55}")

        for n_weeks in weeks:
            print(f"\n  -- Week {n_weeks} ({n_weeks*7} days) --")

            turbine_windows = {}
            skip = False
            for t, td in all_data.items():
                tr_idx, te_idx = get_indices(
                    td["timestamps"], start_date, n_weeks)

                if tr_idx is None or len(tr_idx) < MIN_THRESHOLD:
                    print(f"    {t}: not enough data - skipping window")
                    skip = True
                    break

                X_tr_full = td["X"][tr_idx]
                y_tr_full = td["y"][tr_idx]
                X_te      = td["X"][te_idx]
                y_te      = td["y"][te_idx]

                val_n = max(1, int(len(X_tr_full) * VAL_FRACTION))
                X_val = X_tr_full[-val_n:]
                y_val = y_tr_full[-val_n:]
                X_tr  = X_tr_full[:-val_n]
                y_tr  = y_tr_full[:-val_n]

                turbine_windows[t] = {
                    "X_tr": X_tr, "y_tr": y_tr,
                    "X_val": X_val, "y_val": y_val,
                    "X_te": X_te,  "y_te": y_te,
                }
                print(f"    {t}: train={len(X_tr)} val={len(X_val)}"
                      f" test={len(X_te)}")

            if skip:
                continue

            # 1. LOCAL
            print(f"\n    [LOCAL]")
            local_maes = {}
            for t, tw in turbine_windows.items():
                model = train_local(tw["X_tr"], tw["y_tr"],
                                    tw["X_val"], tw["y_val"])
                mae = predict_mae(model, tw["X_te"], tw["y_te"],
                                  all_data[t]["mean"], all_data[t]["std"])
                local_maes[t] = mae
                print(f"      {t} local MAE = {mae:.4f} CC")
                del model
                torch.cuda.empty_cache()

            # 2. INTRA-FARM FedAvg
            print(f"\n    [INTRA-FARM FedAvg]")
            td_list = [turbine_windows[t] for t in TURBINES
                       if t in turbine_windows]
            global_model = train_intrafarm_fedavg(td_list)

            fl_maes    = {}
            fl_ft_maes = {}
            for t, tw in turbine_windows.items():
                mae_fl = predict_mae(global_model, tw["X_te"], tw["y_te"],
                                     all_data[t]["mean"], all_data[t]["std"])
                fl_maes[t] = mae_fl

                ft_model = finetune(global_model,
                                    tw["X_tr"], tw["y_tr"],
                                    tw["X_val"], tw["y_val"])
                mae_ft = predict_mae(ft_model, tw["X_te"], tw["y_te"],
                                     all_data[t]["mean"], all_data[t]["std"])
                fl_ft_maes[t] = mae_ft
                print(f"      {t}  FL={mae_fl:.4f} CC  FL+FT={mae_ft:.4f} CC")
                del ft_model
                torch.cuda.empty_cache()

            del global_model
            torch.cuda.empty_cache()

            for t in turbine_windows:
                records.append({
                    "farm":       FARM_NAME,
                    "turbine":    t,
                    "start_date": start_date,
                    "weeks":      n_weeks,
                    "days":       n_weeks * 7,
                    "MAE_local":  local_maes[t],
                    "MAE_fl":     fl_maes[t],
                    "MAE_fl_ft":  fl_ft_maes[t],
                })

    df = pd.DataFrame(records)
    csv_path = os.path.join(results_dir, f"{FARM_NAME}_local_vs_fl.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved raw results: {csv_path}")

    summary = df.groupby(["turbine", "weeks", "days"])[
        ["MAE_local", "MAE_fl", "MAE_fl_ft"]].mean().reset_index()
    summary.to_csv(
        os.path.join(results_dir, f"{FARM_NAME}_summary.csv"), index=False)

    farm_avg = df.groupby(["weeks", "days"])[
        ["MAE_local", "MAE_fl", "MAE_fl_ft"]].mean().reset_index()

    print(f"\n{'='*65}")
    print(f"  FARM AVERAGE MAE (CC) - {FARM_NAME}")
    print(f"{'='*65}")
    print(f"  {'Days':>6}  {'Local':>8}  {'FL':>8}  {'FL+FT':>8}"
          f"  {'FL saves':>10}  {'FL+FT saves':>12}")
    print(f"  {'-'*60}")
    for _, row in farm_avg.iterrows():
        save_fl = (row.MAE_local - row.MAE_fl)    / row.MAE_local * 100
        save_ft = (row.MAE_local - row.MAE_fl_ft) / row.MAE_local * 100
        print(f"  {int(row.days):>6}d  "
              f"{row.MAE_local:>8.4f}  "
              f"{row.MAE_fl:>8.4f}  "
              f"{row.MAE_fl_ft:>8.4f}  "
              f"{save_fl:>+9.1f}%  "
              f"{save_ft:>+11.1f}%")

    _plot_farm_comparison(farm_avg, summary, weeks, results_dir, start_dates)
    _plot_per_turbine(summary, weeks, results_dir)

    print(f"\nAll done - results in: {results_dir}")
    return df, summary


# -----------------------------------------------------------------------------
# 10.  PLOTS
# -----------------------------------------------------------------------------
def _plot_farm_comparison(farm_avg, summary, weeks, out_dir, start_dates):
    days  = farm_avg["days"].values
    color = FARM_COLOR

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("white")

    # Faint per-turbine lines
    for t in summary["turbine"].unique():
        sub = summary[summary["turbine"] == t].sort_values("days")
        ls  = WT_STYLES.get(t, "-")
        ax.plot(sub["days"], sub["MAE_local"],
                linestyle=ls, color=color, alpha=0.18, linewidth=1)
        ax.plot(sub["days"], sub["MAE_fl_ft"],
                linestyle=ls, color="#E24B4A", alpha=0.18, linewidth=1)

    # Farm averages (bold)
    ax.plot(days, farm_avg["MAE_local"],
            color=color, linewidth=2.8, marker="o", markersize=7,
            markerfacecolor="white", markeredgewidth=2,
            label="Local (farm avg)", zorder=5)
    ax.plot(days, farm_avg["MAE_fl"],
            color="#BA7517", linewidth=2, marker="s", markersize=6,
            markerfacecolor="white", markeredgewidth=2,
            linestyle="--", label="Intra-FL global (farm avg)", zorder=5)
    ax.plot(days, farm_avg["MAE_fl_ft"],
            color="#E24B4A", linewidth=2.8, marker="D", markersize=7,
            markerfacecolor="white", markeredgewidth=2,
            linestyle="-.", label="Intra-FL + Fine-tune (farm avg)", zorder=5)

    # Value labels
    for _, row in farm_avg.iterrows():
        ax.annotate(f"{row.MAE_local:.3f}",
                    (row.days, row.MAE_local),
                    textcoords="offset points", xytext=(0, 8),
                    fontsize=8, ha="center", color=color)
        ax.annotate(f"{row.MAE_fl_ft:.3f}",
                    (row.days, row.MAE_fl_ft),
                    textcoords="offset points", xytext=(0, -14),
                    fontsize=8, ha="center", color="#E24B4A")

    ax.fill_between(days,
                    farm_avg["MAE_local"].values,
                    farm_avg["MAE_fl_ft"].values,
                    alpha=0.08, color="#E24B4A",
                    label="FL improvement region")

    date_str = ", ".join(str(sd) for sd in start_dates)
    ax.set_xlabel("Training data (days)", fontsize=12)
    ax.set_ylabel("MAE (CC)", fontsize=12)
    ax.set_title(
        f"{FARM_NAME}  -  Local vs Intra-Farm FL: MAE vs Training Days\n"
        f"(averaged across start dates: {date_str})",
        fontsize=11, fontweight="bold")
    ax.set_xticks(days)
    ax.set_xticklabels([f"{d}d\n(Wk {d//7})" for d in days])
    ax.legend(fontsize=9, framealpha=0.7, loc="upper right")
    ax.grid(True, alpha=0.2, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = os.path.join(out_dir, f"{FARM_NAME}_local_vs_fl_main.png")
    plt.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {path}")


def _plot_per_turbine(summary, weeks, out_dir):
    turbines = sorted(summary["turbine"].unique())
    n        = len(turbines)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 5), sharey=False)
    fig.patch.set_facecolor("white")
    if n == 1:
        axes = [axes]

    color = FARM_COLOR
    for ax, t in zip(axes, turbines):
        sub  = summary[summary["turbine"] == t].sort_values("days")
        days = sub["days"].values
        ls   = WT_STYLES.get(t, "-")

        ax.plot(days, sub["MAE_local"],
                color=color, linewidth=2, marker="o", markersize=6,
                markerfacecolor="white", markeredgewidth=1.8, label="Local")
        ax.plot(days, sub["MAE_fl"],
                color="#BA7517", linewidth=1.5, marker="s", markersize=5,
                markerfacecolor="white", markeredgewidth=1.5,
                linestyle="--", label="FL global")
        ax.plot(days, sub["MAE_fl_ft"],
                color="#E24B4A", linewidth=2, marker="D", markersize=6,
                markerfacecolor="white", markeredgewidth=1.8,
                linestyle="-.", label="FL+FT")

        ax.fill_between(days,
                        sub["MAE_local"].values,
                        sub["MAE_fl_ft"].values,
                        alpha=0.1, color="#E24B4A")

        if len(days) > 0:
            last = sub.iloc[-1]
            imp  = (last.MAE_local - last.MAE_fl_ft) / last.MAE_local * 100
            sign = "v" if imp > 0 else "^"
            col  = "#0F6E56" if imp > 0 else "#E24B4A"
            ax.text(0.97, 0.95, f"FL+FT {sign}{abs(imp):.0f}%\nvs Local",
                    transform=ax.transAxes, fontsize=8, ha="right", va="top",
                    color=col,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              alpha=0.8, edgecolor=col, linewidth=0.8))

        ax.set_title(t, fontsize=10, fontweight="bold", color=color)
        ax.set_xlabel("Days", fontsize=9)
        ax.set_ylabel("MAE (CC)", fontsize=9)
        ax.set_xticks(days)
        ax.set_xticklabels([f"{d}d" for d in days], fontsize=8)
        ax.grid(True, alpha=0.2, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        if t == turbines[0]:
            ax.legend(fontsize=8, framealpha=0.6)

    fig.suptitle(
        f"{FARM_NAME} - Per-Turbine: Local vs Intra-FL+FT MAE vs Days",
        fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(out_dir, f"{FARM_NAME}_per_turbine.png")
    plt.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {path}")


# -----------------------------------------------------------------------------
# 11.  CLI
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Local vs Intra-Farm FL - HillOfTowie weekly cold start")
    parser.add_argument("--results_dir", default=None)
    parser.add_argument("--max_weeks",   default=MAX_WEEKS, type=int,
                        help="Max training weeks (default=5)")
    parser.add_argument(
        "--start_dates", nargs="+", default=None,
        help=(
            "Start dates as YYYY-MM-DD, e.g. "
            "--start_dates 2018-01-01 2018-06-01 . "
            "If omitted, 4 dates are auto-inferred from the data range."
        )
    )
    args = parser.parse_args()

    results_dir = args.results_dir or os.path.join(
        SCRIPT_DIR, f"local_vs_fl_{FARM_NAME.lower()}")

    run_experiment(
        results_dir = results_dir,
        max_weeks   = args.max_weeks,
        start_dates = args.start_dates,
    )