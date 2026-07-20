# -*- coding: utf-8 -*-
"""
FTLBaseModel.py
---------------
Phase 1 of Federated Transfer Learning.

Pre-trains the shared LSTM encoder on 2 turbines from EACH of the three farms
(Penmanshiel, Kelmarsh, HillOfTowie). Using a mix of all three farms ensures
the encoder learns general cross-farm turbine physics rather than being biased
toward any single farm's conditions.

Clean split  pre-train turbines never appear as FL clients:
    Farm            Pre-train       FL Clients
    Penmanshiel     WT_01, WT_02    WT_04, WT_05, WT_06, WT_07
    Kelmarsh        WT_01, WT_02    WT_03, WT_04, WT_05, WT_06
    HillOfTowie     WT_01, WT_02    WT_03, WT_04, WT_05, WT_06

Output: pretrained_encoder.pt  (shared LSTM weights only)

Usage
-----
    python FTLBaseModel.py --device cuda --out pretrained_encoder.pt
"""

import os, sys, copy, warnings, argparse, pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# PATH SETUP
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FL_ROOT    = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FL_LIB     = os.path.join(FL_ROOT, "federated_learning")
for p in [FL_LIB, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)
from Models import LSTM

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
DATA_PREP_PATH   = os.path.join(FL_ROOT, "data", "data_prep")
DATA_NORMAL_PATH = os.path.join(FL_ROOT, "data", "data_normalisation")

TARGET_COL_IDX   = 1
TARGET_NAME      = "Gear_bear_temp_avg"

SEQ_LEN          = 145
LSTM_LAYERS      = [16, 64]
LSTM_DROPOUTS    = [0.1, 0.1]
LINEAR_LAYERS    = [64, 32]
LINEAR_DROPOUTS  = [0.1, 0.1]
N_INPUT_FEATURES = 4
LR               = 0.0008

EPOCHS           = 100
PATIENCE         = 15
BATCH_SIZE       = 128
VAL_FRACTION     = 0.2

# 2 turbines per farm used ONLY for pre-training
# These must NOT appear in VALID_FARMS in the client files
PRETRAIN_TURBINES = {
    "Penmanshiel": ["WT_01", "WT_02"],
    "Kelmarsh":    ["WT_01", "WT_02"],
    "HillOfTowie": ["WT_01", "WT_02"],
}


SHARED_LAYER_PREFIXES = ("LSTM_layer",)

# LSTM layer keys are the shared encoder
# Linear layer keys are the local head
# Run: print(list(model.state_dict().keys())) once to confirm prefix


# ---------------------------------------------------------------------------
# DEVICE
# ---------------------------------------------------------------------------
def setup_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        print("[WARN] CUDA not available  falling back to CPU.")
        return torch.device("cpu")
    dev = torch.device(device_arg if ":" in device_arg else "cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"[DEVICE] {props.name}  ({props.total_memory // 1024**2} MB)")
    return dev


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------
class TurbineDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.float()
        self.y = y.float().unsqueeze(1) if len(y.shape) == 1 else y.float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
def load_turbine(farm: str, turbine: str):
    x_path = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_X.pt")
    y_path = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_y.pt")
    if not os.path.isfile(x_path):
        raise FileNotFoundError(f"Missing: {x_path}")
    X      = torch.load(x_path, map_location="cpu")
    y_full = torch.load(y_path, map_location="cpu")
    y      = y_full[:, TARGET_COL_IDX] if len(y_full.shape) > 1 else y_full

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


def load_pretrain_data(pretrain_turbines: dict):
    """Concatenate data from all pre-training turbines across all farms."""
    all_X, all_y = [], []
    for farm, turbines in pretrain_turbines.items():
        for t in turbines:
            try:
                X, y, _, _ = load_turbine(farm, t)
                all_X.append(X)
                all_y.append(y)
                print(f"  [{farm}/{t}] {len(X):,} sequences")
            except FileNotFoundError as e:
                print(f"  [{farm}/{t}] SKIP  {e}")
    if not all_X:
        raise RuntimeError("No pre-training data found.")
    return torch.cat(all_X, dim=0), torch.cat(all_y, dim=0)


# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------
def build_model(device: torch.device, state_dict=None) -> LSTM:
    m = LSTM(
        input_size         = [SEQ_LEN, N_INPUT_FEATURES],
        output_size        = 1,
        LSTM_layers        = LSTM_LAYERS,
        LSTM_dropouts      = LSTM_DROPOUTS,
        LSTM_activations   = [nn.ReLU() for _ in LSTM_LAYERS],
        Linear_layers      = LINEAR_LAYERS,
        Linear_dropouts    = LINEAR_DROPOUTS,
        Linear_activations = [nn.ReLU() for _ in LINEAR_LAYERS],
        lr                 = LR,
        gpu                = False,
        verbose            = False,
    ).to(device)
    if state_dict is not None:
        m.load_state_dict({k: v.to(device) for k, v in state_dict.items()})
    return m


def extract_shared(state: dict) -> dict:
    """LSTM layers only  these get federated."""
    return {k: v for k, v in state.items()
            if any(k.startswith(p) for p in SHARED_LAYER_PREFIXES)}


def extract_local(state: dict) -> dict:
    """Linear layers only  these stay private per turbine."""
    return {k: v for k, v in state.items()
            if not any(k.startswith(p) for p in SHARED_LAYER_PREFIXES)}


# ---------------------------------------------------------------------------
# EARLY STOPPING
# ---------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience: int):
        self.patience = patience
        self.best     = float("inf")
        self.count    = 0
        self.best_wts = None

    def step(self, loss: float, model) -> bool:
        if loss < self.best:
            self.best     = loss
            self.count    = 0
            self.best_wts = {k: v.cpu()
                             for k, v in copy.deepcopy(model.state_dict()).items()}
            return False
        self.count += 1
        return self.count >= self.patience

    def restore(self, model):
        if self.best_wts:
            model.load_state_dict(
                {k: v.to(next(model.parameters()).device)
                 for k, v in self.best_wts.items()})


# ---------------------------------------------------------------------------
# VALIDATION LOSS
# ---------------------------------------------------------------------------
def compute_val_loss(model, X_val, y_val, device) -> float:
    model.eval()
    total_loss, n_batches = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(X_val), BATCH_SIZE):
            xv = X_val[i:i+BATCH_SIZE].float().to(device)
            yv = y_val[i:i+BATCH_SIZE].float().to(device)
            if len(yv.shape) == 1:
                yv = yv.unsqueeze(1)
            total_loss += F.mse_loss(model(xv), yv).item()
            n_batches += 1
    return total_loss / n_batches


# ---------------------------------------------------------------------------
# PRE-TRAINING
# ---------------------------------------------------------------------------
def pretrain(pretrain_turbines: dict, device: torch.device,
             epochs: int, out_path: str):
    """
    Pre-train full model on mixed cross-farm data.
    Save ONLY the shared encoder (LSTM) weights.

    Why discard FC head?
    Each FL client turbine will learn its own FC head from scratch.
    The FC head captures farm-specific temperature ranges (e.g.
    Penmanshiel 25-35C vs Kelmarsh 40-60C). These must NOT be shared.
    Only the LSTM encoder  which captures general temporal wind-turbine
    dynamics  transfers meaningfully across farms.
    """
    print(f"\n{'='*60}")
    print(f" FTL Pre-training  Cross-Farm Shared Encoder")
    print(f"{'='*60}")
    for farm, turbines in pretrain_turbines.items():
        print(f"  {farm}: {turbines}")
    print(f"  Device : {device}\n")

    # 1. Load data
    print("[1/4] Loading pre-training data ...")
    X_all, y_all = load_pretrain_data(pretrain_turbines)
    print(f"      Total: {len(X_all):,} sequences")

    val_n  = max(1, int(len(X_all) * VAL_FRACTION))
    X_tr   = X_all[:-val_n]
    y_tr   = y_all[:-val_n]
    X_val  = X_all[-val_n:]
    y_val  = y_all[-val_n:]
    print(f"      Train: {len(X_tr):,}   Val: {len(X_val):,}")

    loader = DataLoader(TurbineDataset(X_tr, y_tr),
                        batch_size=BATCH_SIZE, shuffle=True,
                        pin_memory=(device.type == "cuda"), num_workers=0)

    # 2. Build model
    print("\n[2/4] Building model (random init) ...")
    model = build_model(device)
    opt   = torch.optim.Adam(model.parameters(), lr=LR)
    es    = EarlyStopping(PATIENCE)

    # Print layer split
    sd = model.state_dict()
    print(f"\n      Shared encoder keys (will be saved):")
    for k in extract_shared(sd):
        print(f"        {k}")
    print(f"\n      Local head keys (discarded after pre-training):")
    for k in extract_local(sd):
        print(f"        {k}")

    # 3. Training loop
    print(f"\n[3/4] Training up to {epochs} epochs ...")
    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xb), yb)
            loss.backward()
            opt.step()
            ep_loss += loss.item()

        vl = compute_val_loss(model, X_val, y_val, device)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  Epoch {ep+1:4d}/{epochs}  "
                  f"train={ep_loss/len(loader):.6f}  val={vl:.6f}")
        if es.step(vl, model):
            print(f"  Early stop at epoch {ep+1}  best={es.best:.6f}")
            break

    es.restore(model)

    # 4. Save shared encoder only
    print(f"\n[4/4] Saving shared encoder ? {out_path}")
    shared_state = extract_shared(model.state_dict())
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save({
        "shared_state_dict":   shared_state,
        "shared_key_prefixes": SHARED_LAYER_PREFIXES,
        "pretrain_turbines":   pretrain_turbines,
        "lstm_layers":         LSTM_LAYERS,
        "linear_layers":       LINEAR_LAYERS,
        "n_input_features":    N_INPUT_FEATURES,
        "seq_len":             SEQ_LEN,
        "best_val_loss":       es.best,
    }, out_path)

    print(f"\n  Done.  Best val loss={es.best:.6f}  "
          f"Shared keys={len(shared_state)}  Saved={out_path}")
    return shared_state


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="FTL Phase 1  Pre-train shared encoder on cross-farm data")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out",    default="pretrained_encoder.pt")
    args = parser.parse_args()

    pretrain(
        pretrain_turbines = PRETRAIN_TURBINES,
        device            = setup_device(args.device),
        epochs            = args.epochs,
        out_path          = args.out,
    )