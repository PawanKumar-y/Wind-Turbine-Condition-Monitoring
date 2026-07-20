# -*- coding: utf-8 -*-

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

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FL_ROOT    = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FL_LIB     = os.path.join(FL_ROOT, "federated_learning")
for p in [FL_LIB, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)
from Models import LSTM

DATA_PREP_PATH   = os.path.join(FL_ROOT, "data", "data_prep")
DATA_NORMAL_PATH = os.path.join(FL_ROOT, "data", "data_normalisation")

FARM_TURBINES = {
    "Penmanshiel": ["WT_11", "WT_12", "WT_13", "WT_14"],
    "Kelmarsh":    ["WT_03", "WT_04", "WT_05", "WT_06"],
}

TARGET_COL_IDX   = 1
TARGET_NAME      = "Gear_bear_temp_avg"

SEQ_LEN          = 145
LSTM_LAYERS      = [16, 64]
LSTM_DROPOUTS    = [0.1, 0.1]
LINEAR_LAYERS    = [64, 32]
LINEAR_DROPOUTS  = [0.1, 0.1]
N_INPUT_FEATURES = 4

EPOCHS_LOCAL     = 350
EPOCHS_FL        = 250
EPOCHS_FINETUNE  = 50
PATIENCE         = 30
BATCH_SIZE       = 256
LR               = 0.0008
VAL_FRACTION     = 0.2

SAMPLES_PER_DAY  = 144
SAMPLES_PER_WEEK = SAMPLES_PER_DAY * 7
GAP_SAMPLES      = SAMPLES_PER_DAY
TEST_WEEKS       = 4
TEST_SAMPLES     = SAMPLES_PER_WEEK * TEST_WEEKS
MIN_THRESHOLD    = 144

DEFAULT_START_DATES = ["2016-01-01", "2016-04-01", "2016-07-01", "2016-10-01"]
MAX_WEEKS = 5

os.environ["CUDA_VISIBLE_DEVICES"] = "4"
FORCE_CPU = False
DEVICE    = torch.device("cpu") if FORCE_CPU else \
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

FARM_COLOR = {"Penmanshiel": "#185FA5", "Kelmarsh": "#0F6E56"}
WT_STYLES  = {
    "WT_03": "-",  "WT_04": "--", "WT_05": "-.", "WT_06": ":",
    "WT_11": "-",  "WT_12": "--", "WT_13": "-.", "WT_14": ":",
}

PAPER_LOCAL   = {"Penmanshiel": 1.00, "Kelmarsh": 1.23}
PAPER_INTRA   = {"Penmanshiel": 1.31, "Kelmarsh": 1.18}
PAPER_INTRA_FT= {"Penmanshiel": 0.40, "Kelmarsh": 0.65}


class TurbineDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.float()
        self.y = y.float().unsqueeze(1) if len(y.shape)==1 else y.float()
    def __len__(self):         
        return len(self.X)
    def __getitem__(self, i):  
        return self.X[i], self.y[i]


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

    timestamps = None

    ts_pt  = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_timestamps.pt")
    ts_csv = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_timestamps.csv")

    if os.path.isfile(ts_pt):
        raw = torch.load(ts_pt)
        timestamps = pd.to_datetime(raw)

    elif os.path.isfile(ts_csv):
        df_ts = pd.read_csv(ts_csv, header=None, names=["ts"])
        timestamps = pd.to_datetime(df_ts["ts"])
        timestamps = timestamps.reset_index(drop=True)

    return X, y, float(mean), float(std), timestamps


def get_indices(timestamps, start_str, n_weeks, total_n):

    if timestamps is not None:
        start_dt = pd.Timestamp(start_str)
        ts = pd.to_datetime(timestamps)

        if start_dt < ts.iloc[0] or start_dt > ts.iloc[-1]:
            return None, None

        diffs = (ts - start_dt).abs()
        s     = int(diffs.argmin())

    else:
        quarter_map = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3}
        if start_str not in quarter_map:
            raise ValueError()

        q = quarter_map[start_str]
        s = (total_n * q) // 4

    train_end = s + n_weeks * SAMPLES_PER_WEEK
    test_s    = train_end + GAP_SAMPLES
    test_e    = test_s + TEST_SAMPLES

    if test_e > total_n:
        return None, None

    return np.arange(s, train_end), np.arange(test_s, test_e)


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


def _val_loss(model, X_val, y_val):
    model.eval()
    with torch.no_grad():
        xv = X_val.float().to(DEVICE)
        yv = y_val.float().unsqueeze(1).to(DEVICE) \
             if len(y_val.shape)==1 else y_val.float().to(DEVICE)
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
    n_clients = len(turbine_data)
    n_totals  = [len(td["X_tr"]) for td in turbine_data]
    n_sum     = sum(n_totals)
    weights   = [n / n_sum for n in n_totals]

    global_model = build_model()
    es           = EarlyStopping(PATIENCE)

    for rnd in range(max_rounds):
        local_models = []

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

        global_model = fedavg_aggregate(global_model, local_models, weights)

        fed_val = sum(
            w * _val_loss(global_model, td["X_val"], td["y_val"])
            for w, td in zip(weights, turbine_data)
        )

        if es.step(fed_val, global_model):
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