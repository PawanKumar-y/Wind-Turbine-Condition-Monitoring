# -*- coding: utf-8 -*-
"""
local_vs_intrafarm_weekly.py
============================
Compares LOCAL training vs INTRA-FARM FedAvg week by week,
reproducing the base paper's experimental setup (Fig. 5 / Table 3).

For each combination of (start_date x n_weeks):
  1. Trains one LOCAL model per turbine independently
  2. Trains one INTRA-FARM FedAvg model across all turbines in the farm
  3. Fine-tunes the global FL model on each turbine's local data
  4. Records MAE in real  CC for local, FL-global, and FL-finetuned

Final plot: MAE vs training days - Local vs Intra-FL vs Intra-FL+FT
(matches paper Fig. 5 / Fig. 7)

Usage:
    python local_vs_intrafarm_weekly.py --farm Penmanshiel
    python local_vs_intrafarm_weekly.py --farm Kelmarsh
    python local_vs_intrafarm_weekly.py --farm Penmanshiel --max_weeks 3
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
FL_ROOT    = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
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

FARM_TURBINES = {
    "Penmanshiel": ["WT_11", "WT_12", "WT_13", "WT_14"],
    "Kelmarsh":    ["WT_03", "WT_04", "WT_05", "WT_06"],
}

TARGET_COL_IDX   = 1
TARGET_NAME      = "Gear_bear_temp_avg"

# Model - matches model_parameter.py
SEQ_LEN          = 145
LSTM_LAYERS      = [16, 64]
LSTM_DROPOUTS    = [0.1, 0.1]
LINEAR_LAYERS    = [64, 32]
LINEAR_DROPOUTS  = [0.1, 0.1]
N_INPUT_FEATURES = 4

# Training hyperparameters - matches paper
EPOCHS_LOCAL     = 350
EPOCHS_FL        = 250   # FL rounds (paper uses up to 250 with patience=30)
EPOCHS_FINETUNE  = 50    # fine-tuning epochs after FL
PATIENCE         = 30
BATCH_SIZE       = 256
LR               = 0.0008
VAL_FRACTION     = 0.2

# Paper experimental setup
SAMPLES_PER_DAY  = 144   # 6 per hour x 24
SAMPLES_PER_WEEK = SAMPLES_PER_DAY * 7   # 1008
GAP_SAMPLES      = SAMPLES_PER_DAY       # 1-day gap (paper Fig. 4)
TEST_WEEKS       = 4
TEST_SAMPLES     = SAMPLES_PER_WEEK * TEST_WEEKS  # 4032
MIN_THRESHOLD    = 144

# 4 seasonal start dates (paper Fig. 6)
START_DATES = [
    "2016-12-01",
    "2017-03-01",
    "2017-06-01",
    "2017-09-01",
]

MAX_WEEKS = 3   # override via --max_weeks (paper uses 12)

# GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
FORCE_CPU = False
DEVICE    = torch.device("cpu") if FORCE_CPU else \
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Plot colours
FARM_COLOR = {"Penmanshiel": "#185FA5", "Kelmarsh": "#0F6E56"}
WT_STYLES  = {
    "WT_03": "-",  "WT_04": "--", "WT_05": "-.", "WT_06": ":",
    "WT_11": "-",  "WT_12": "--", "WT_13": "-.", "WT_14": ":",
}
# Paper reference MAEs (Table 3)
PAPER_LOCAL   = {"Penmanshiel": 1.00, "Kelmarsh": 1.23}
PAPER_INTRA   = {"Penmanshiel": 1.31, "Kelmarsh": 1.18}   # non-FT
PAPER_INTRA_FT= {"Penmanshiel": 0.40, "Kelmarsh": 0.65}   # FT


# -----------------------------------------------------------------------------
# 2.  DATASET
# -----------------------------------------------------------------------------
class TurbineDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.float()
        self.y = y.float().unsqueeze(1) if len(y.shape)==1 else y.float()
    def __len__(self):         return len(self.X)
    def __getitem__(self, i):  return self.X[i], self.y[i]


# -----------------------------------------------------------------------------
# 3.  DATA LOADING
# -----------------------------------------------------------------------------
def load_turbine(farm, turbine):
    x_path = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_X.pt")
    y_path = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_y.pt")
    if not os.path.isfile(x_path):
        raise FileNotFoundError(x_path)
    X      = torch.load(x_path)
    y_full = torch.load(y_path)
    y      = y_full[:, TARGET_COL_IDX] if len(y_full.shape)>1 else y_full

    mean, std = 0.0, 1.0
    norm_path = os.path.join(DATA_NORMAL_PATH,
                             f"std_mean_normalisation_{farm}.pkl")
    if os.path.isfile(norm_path):
        with open(norm_path, "rb") as f:
            norm = pickle.load(f)
        if turbine in norm and TARGET_NAME in norm[turbine]:
            mean = norm[turbine][TARGET_NAME][0]
            std  = norm[turbine][TARGET_NAME][1]
    return X, y, float(mean), float(std)


def load_timestamps(farm, turbine, n):
    ts_path = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_timestamps.pt")
    if os.path.isfile(ts_path):
        return pd.to_datetime(torch.load(ts_path))
    return pd.date_range("2016-01-01", periods=n, freq="10min")


def get_indices(timestamps, start_str, n_weeks):
    start     = pd.Timestamp(start_str)
    diffs     = np.abs((timestamps - start).total_seconds())
    s         = int(np.argmin(diffs))
    train_end = s + n_weeks * SAMPLES_PER_WEEK
    test_s    = train_end + GAP_SAMPLES
    test_e    = test_s + TEST_SAMPLES
    if test_e > len(timestamps):
        return None, None
    return np.arange(s, train_end), np.arange(test_s, test_e)


# -----------------------------------------------------------------------------
# 4.  MODEL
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
# 5.  EARLY STOPPING
# -----------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience=PATIENCE):
        self.patience  = patience
        self.best      = float("inf")
        self.count     = 0
        self.best_wts  = None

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
# 6.  TRAIN HELPERS
# -----------------------------------------------------------------------------
def _val_loss(model, X_val, y_val):
    model.eval()
    with torch.no_grad():
        xv = X_val.float().to(DEVICE)
        yv = y_val.float().unsqueeze(1).to(DEVICE) \
             if len(y_val.shape)==1 else y_val.float().to(DEVICE)
        return F.mse_loss(model(xv), yv).item()


def train_local(X_tr, y_tr, X_val, y_val, max_epochs=EPOCHS_LOCAL):
    """Train a single local LSTM with early stopping."""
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
    """
    FedAvg aggregation - weighted average of local model parameters.
    weights[i] = n_i / sum(n) (fraction of data from client i).
    """
    global_state = global_model.state_dict()
    for key in global_state:
        global_state[key] = sum(
            w * lm.state_dict()[key].float()
            for w, lm in zip(weights, local_models)
        )
    global_model.load_state_dict(global_state)
    return global_model


def train_intrafarm_fedavg(turbine_data, max_rounds=EPOCHS_FL):
    """
    Intra-farm FedAvg.
    turbine_data: list of dicts with keys X_tr, y_tr, X_val, y_val
    Returns global model after convergence.
    """
    n_clients = len(turbine_data)
    n_totals  = [len(td["X_tr"]) for td in turbine_data]
    n_sum     = sum(n_totals)
    weights   = [n / n_sum for n in n_totals]

    global_model = build_model()
    es           = EarlyStopping(PATIENCE)

    for rnd in range(max_rounds):
        local_models = []

        # Each client trains locally from global model
        for td in turbine_data:
            local_m = build_model()
            local_m.load_state_dict(
                copy.deepcopy(global_model.state_dict()))
            optim  = torch.optim.Adam(local_m.parameters(), lr=LR)
            loader = DataLoader(
                TurbineDataset(td["X_tr"], td["y_tr"]),
                batch_size=BATCH_SIZE, shuffle=False)

            local_m.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optim.zero_grad()
                F.mse_loss(local_m(xb), yb).backward()
                optim.step()
            local_models.append(local_m)

        # Aggregate
        global_model = fedavg_aggregate(global_model, local_models, weights)

        # Federated validation loss = weighted average across clients
        fed_val = sum(
            w * _val_loss(global_model, td["X_val"], td["y_val"])
            for w, td in zip(weights, turbine_data)
        )

        if rnd % 20 == 0:
            print(f"      FL round {rnd+1:3d}  fed_val={fed_val:.6f}")

        if es.step(fed_val, global_model):
            print(f"      FL early stop at round {rnd+1}"
                  f"  best={es.best:.6f}")
            break

    es.restore(global_model)
    return global_model


def finetune(global_model, X_tr, y_tr, X_val, y_val,
             max_epochs=EPOCHS_FINETUNE):
    """Fine-tune global FL model on a single turbine's local data."""
    model = build_model()
    model.load_state_dict(copy.deepcopy(global_model.state_dict()))
    optim  = torch.optim.Adam(model.parameters(), lr=LR)
    es     = EarlyStopping(patience=10)  # shorter patience for FT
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
# 7.  EVALUATE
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
# 8.  MAIN EXPERIMENT LOOP
# -----------------------------------------------------------------------------
def run_experiment(farm, results_dir, max_weeks=MAX_WEEKS):
    os.makedirs(results_dir, exist_ok=True)
    turbines = FARM_TURBINES[farm]
    weeks    = list(range(1, max_weeks + 1))

    print(f"\n{'='*65}")
    print(f"  LOCAL vs INTRA-FARM FL - {farm}")
    print(f"  Weeks: {weeks}   Turbines: {turbines}")
    print(f"  Start dates: {START_DATES}")
    print(f"{'='*65}\n")

    # Storage: results[turbine][start_date][week] = {local, fl, fl_ft}
    records = []

    # Pre-load all turbine data
    all_data = {}
    for t in turbines:
        try:
            X, y, mean, std = load_turbine(farm, t)
            ts = load_timestamps(farm, t, len(X))
            all_data[t] = {"X": X, "y": y, "mean": mean,
                           "std": std, "ts": ts}
            print(f"  Loaded {farm} {t}: {len(X):,} sequences")
        except FileNotFoundError as e:
            print(f"  [SKIP] {e}")

    if not all_data:
        print("No data found - exiting.")
        return None, None

    for start_date in START_DATES:
        print(f"\n{'-'*55}")
        print(f"  Start date: {start_date}")
        print(f"{'-'*55}")

        for n_weeks in weeks:
            print(f"\n  -- Week {n_weeks} ({n_weeks*7} days) --")

            # -- Build per-turbine windows -----------------------------
            turbine_windows = {}
            skip = False
            for t, td in all_data.items():
                tr_idx, te_idx = get_indices(td["ts"], start_date, n_weeks)
                if tr_idx is None or len(tr_idx) < MIN_THRESHOLD:
                    print(f"    {t}: not enough data - skipping window")
                    skip = True
                    break

                X_tr_full = td["X"][tr_idx]
                y_tr_full = td["y"][tr_idx]
                X_te      = td["X"][te_idx]
                y_te      = td["y"][te_idx]

                val_n  = max(1, int(len(X_tr_full) * VAL_FRACTION))
                X_val  = X_tr_full[-val_n:]
                y_val  = y_tr_full[-val_n:]
                X_tr   = X_tr_full[:-val_n]
                y_tr   = y_tr_full[:-val_n]

                turbine_windows[t] = {
                    "X_tr": X_tr, "y_tr": y_tr,
                    "X_val": X_val, "y_val": y_val,
                    "X_te": X_te,  "y_te": y_te,
                }
                print(f"    {t}: train={len(X_tr)} val={len(X_val)}"
                      f" test={len(X_te)}")

            if skip:
                continue

            # -- 1. LOCAL training (one model per turbine) -------------
            print(f"\n    [LOCAL]")
            local_maes = {}
            for t, tw in turbine_windows.items():
                model = train_local(
                    tw["X_tr"], tw["y_tr"],
                    tw["X_val"], tw["y_val"])
                mae = predict_mae(model, tw["X_te"], tw["y_te"],
                                  all_data[t]["mean"], all_data[t]["std"])
                local_maes[t] = mae
                print(f"      {t} local MAE = {mae:.4f}  CC")
                del model
                torch.cuda.empty_cache()

            # -- 2. INTRA-FARM FedAvg ----------------------------------
            print(f"\n    [INTRA-FARM FedAvg]")
            td_list = [turbine_windows[t] for t in turbines
                       if t in turbine_windows]
            global_model = train_intrafarm_fedavg(td_list)

            fl_maes    = {}
            fl_ft_maes = {}
            for t, tw in turbine_windows.items():
                # Global model (no fine-tuning)
                mae_fl = predict_mae(global_model, tw["X_te"], tw["y_te"],
                                     all_data[t]["mean"], all_data[t]["std"])
                fl_maes[t] = mae_fl

                # Fine-tuned per turbine
                ft_model = finetune(
                    global_model,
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

            # -- Record results ----------------------------------------
            for t in turbine_windows:
                records.append({
                    "farm":       farm,
                    "turbine":    t,
                    "start_date": start_date,
                    "weeks":      n_weeks,
                    "days":       n_weeks * 7,
                    "MAE_local":  local_maes[t],
                    "MAE_fl":     fl_maes[t],
                    "MAE_fl_ft":  fl_ft_maes[t],
                })

    # -- Save raw results ------------------------------------------------------
    df = pd.DataFrame(records)
    csv_path = os.path.join(results_dir, f"{farm}_local_vs_fl.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved raw results: {csv_path}")

    # -- Summary - avg across start dates -------------------------------------
    summary = df.groupby(["turbine", "weeks", "days"])[
        ["MAE_local", "MAE_fl", "MAE_fl_ft"]].mean().reset_index()
    summary_path = os.path.join(results_dir, f"{farm}_summary.csv")
    summary.to_csv(summary_path, index=False)

    # -- Print table -----------------------------------------------------------
    farm_avg = df.groupby(["weeks", "days"])[
        ["MAE_local", "MAE_fl", "MAE_fl_ft"]].mean().reset_index()

    print(f"\n{'='*65}")
    print(f"  FARM AVERAGE MAE ( CC) - {farm}")
    print(f"{'='*65}")
    print(f"  {'Days':>6}  {'Local':>8}  {'FL':>8}  {'FL+FT':>8}"
          f"  {'FL saves':>10}  {'FL+FT saves':>12}")
    print(f"  {'-'*60}")
    for _, row in farm_avg.iterrows():
        save_fl   = (row.MAE_local - row.MAE_fl)   / row.MAE_local * 100
        save_ft   = (row.MAE_local - row.MAE_fl_ft)/ row.MAE_local * 100
        print(f"  {int(row.days):>6}d  "
              f"{row.MAE_local:>8.4f}  "
              f"{row.MAE_fl:>8.4f}  "
              f"{row.MAE_fl_ft:>8.4f}  "
              f"{save_fl:>+9.1f}%  "
              f"{save_ft:>+11.1f}%")

    # -- Plots -----------------------------------------------------------------
    _plot_farm_comparison(farm_avg, summary, farm, weeks, results_dir)
    _plot_per_turbine(summary, farm, weeks, results_dir)

    print(f"\nAll done - results in: {results_dir}")
    return df, summary


# -----------------------------------------------------------------------------
# 9.  PLOTS
# -----------------------------------------------------------------------------
def _plot_farm_comparison(farm_avg, summary, farm, weeks, out_dir):
    """
    Main comparison plot - farm-average MAE vs days.
    Local / FL / FL+FT on one axes with paper reference lines.
    Matches paper Fig. 5 / Fig. 7 style.
    """
    color = FARM_COLOR.get(farm, "#333")
    days  = farm_avg["days"].values

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("white")

    # -- Individual turbine lines (faint) ------------------------------
    for t in summary["turbine"].unique():
        sub = summary[summary["turbine"] == t].sort_values("days")
        ls  = WT_STYLES.get(t, "-")
        ax.plot(sub["days"], sub["MAE_local"],
                linestyle=ls, color=color, alpha=0.18, linewidth=1)
        ax.plot(sub["days"], sub["MAE_fl_ft"],
                linestyle=ls, color="#E24B4A", alpha=0.18, linewidth=1)

    # -- Farm averages (bold) ------------------------------------------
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

    # Value labels on farm avg points
    for _, row in farm_avg.iterrows():
        ax.annotate(f"{row.MAE_local:.3f}",
                    (row.days, row.MAE_local),
                    textcoords="offset points", xytext=(0, 8),
                    fontsize=8, ha="center", color=color)
        ax.annotate(f"{row.MAE_fl_ft:.3f}",
                    (row.days, row.MAE_fl_ft),
                    textcoords="offset points", xytext=(0, -14),
                    fontsize=8, ha="center", color="#E24B4A")

    # Paper reference lines
    ax.axhline(PAPER_LOCAL[farm], color=color, linestyle=":",
               linewidth=1.2, alpha=0.6,
               label=f"Paper local ({PAPER_LOCAL[farm]} CC)")
    ax.axhline(PAPER_INTRA_FT[farm], color="#E24B4A", linestyle=":",
               linewidth=1.2, alpha=0.6,
               label=f"Paper FL+FT ({PAPER_INTRA_FT[farm]} CC)")

    # Shaded improvement region between Local and FL+FT
    ax.fill_between(days,
                    farm_avg["MAE_local"].values,
                    farm_avg["MAE_fl_ft"].values,
                    alpha=0.08, color="#E24B4A",
                    label="FL improvement region")

    # Cold-start speed-up annotation (between last local and FL+FT)
    if len(days) >= 2:
        best_ft    = farm_avg["MAE_fl_ft"].min()
        local_at_w = farm_avg["MAE_local"].values
        fl_at_w    = farm_avg["MAE_fl_ft"].values
        # Find where local first reaches the FL+FT best
        for i, (d, v) in enumerate(zip(days, local_at_w)):
            if v <= best_ft:
                ax.annotate(
                    f"Local reaches FL+FT\nbest at day {d}",
                    (d, v), fontsize=7.5, color=color,
                    xytext=(d+2, v+0.2),
                    arrowprops=dict(arrowstyle="->", color=color, lw=0.8))
                break

    ax.set_xlabel("Training data (days)", fontsize=12)
    ax.set_ylabel("MAE ( CC)", fontsize=12)
    ax.set_title(
        f"{farm}  -  Local vs Intra-Farm FL: MAE vs Training Days\n"
        f"(averaged across {len(START_DATES)} start dates & "
        f"{len(FARM_TURBINES[farm])} turbines)",
        fontsize=12, fontweight="bold")
    ax.set_xticks(days)
    ax.set_xticklabels([f"{d}d\n(Wk {d//7})" for d in days])
    ax.legend(fontsize=9, framealpha=0.7, loc="upper right")
    ax.grid(True, alpha=0.2, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    path = os.path.join(out_dir, f"{farm}_local_vs_fl_main.png")
    plt.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {path}")


def _plot_per_turbine(summary, farm, weeks, out_dir):
    """
    One panel per turbine showing Local vs FL+FT MAE vs days.
    """
    turbines = sorted(summary["turbine"].unique())
    n        = len(turbines)
    fig, axes = plt.subplots(1, n, figsize=(4.5*n, 5), sharey=False)
    fig.patch.set_facecolor("white")
    if n == 1:
        axes = [axes]

    color = FARM_COLOR.get(farm, "#333")

    for ax, t in zip(axes, turbines):
        sub  = summary[summary["turbine"]==t].sort_values("days")
        days = sub["days"].values
        ls   = WT_STYLES.get(t, "-")

        ax.plot(days, sub["MAE_local"],
                color=color, linewidth=2, marker="o", markersize=6,
                markerfacecolor="white", markeredgewidth=1.8,
                label="Local")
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

        # Improvement % annotation at last week
        if len(days) > 0:
            last = sub.iloc[-1]
            imp  = (last.MAE_local - last.MAE_fl_ft) / last.MAE_local * 100
            sign = "v" if imp > 0 else "^"
            col  = "#0F6E56" if imp > 0 else "#E24B4A"
            ax.text(0.97, 0.95, f"FL+FT {sign}{abs(imp):.0f}%\nvs Local",
                    transform=ax.transAxes, fontsize=8, ha="right",
                    va="top", color=col,
                    bbox=dict(boxstyle="round,pad=0.3",
                              facecolor="white", alpha=0.8,
                              edgecolor=col, linewidth=0.8))

        ax.set_title(t, fontsize=10, fontweight="bold", color=color)
        ax.set_xlabel("Days", fontsize=9)
        ax.set_ylabel("MAE ( CC)", fontsize=9)
        ax.set_xticks(days)
        ax.set_xticklabels([f"{d}d" for d in days], fontsize=8)
        ax.grid(True, alpha=0.2, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        if t == turbines[0]:
            ax.legend(fontsize=8, framealpha=0.6)

    fig.suptitle(
        f"{farm} - Per-Turbine: Local vs Intra-FL+FT MAE vs Days",
        fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(out_dir, f"{farm}_per_turbine.png")
    plt.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {path}")


# -----------------------------------------------------------------------------
# 10.  CLI
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Local vs Intra-Farm FL - weekly cold start study")
    parser.add_argument("--farm",        default="Penmanshiel",
                        choices=list(FARM_TURBINES.keys()))
    parser.add_argument("--results_dir", default=None)
    parser.add_argument("--max_weeks",   default=MAX_WEEKS, type=int,
                        help="Max training weeks (paper=12, default=3)")
    args = parser.parse_args()

    results_dir = args.results_dir or os.path.join(
        SCRIPT_DIR, f"local_vs_fl_{args.farm.lower()}")

    run_experiment(
        farm        = args.farm,
        results_dir = results_dir,
        max_weeks   = args.max_weeks,
    )