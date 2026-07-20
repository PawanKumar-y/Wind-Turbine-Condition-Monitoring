# -*- coding: utf-8 -*-
"""
FTLLocalClient.py
-----------------
FTL baseline — local training only, no federation.

Each turbine trains independently on its own data.
Still uses the pretrained encoder as warm start (unlike plain FL local
which starts from random weights). This isolates the contribution of
transfer learning alone, separate from federation.

Comparison this enables:
    FL  local          = random init  + no federation
    FTL local          = pretrained   + no federation   ? this file
    FTL intra          = pretrained   + intra-farm federation
    FTL inter          = pretrained   + inter-farm federation

Valid farms and turbines (must NOT overlap with PRETRAIN_TURBINES):
    Penmanshiel : WT_04, WT_05, WT_06, WT_07
    Kelmarsh    : WT_03, WT_04, WT_05, WT_06
    HillOfTowie : WT_03, WT_04, WT_05, WT_06

Usage
-----
    python FTLLocalClient.py --farm Penmanshiel --turbine WT_04 \
                             --encoder pretrained_encoder.pt --device cuda
"""

import os, sys, copy, warnings, pickle, struct, argparse
import threading
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error
import socket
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
PORT             = 9997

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

EPOCHS_LOCAL     = 50
PATIENCE_LOCAL   = 10
BATCH_SIZE       = 128
VAL_FRACTION     = 0.2

SAMPLES_PER_DAY  = 144
SAMPLES_PER_WEEK = SAMPLES_PER_DAY * 7
GAP_SAMPLES      = SAMPLES_PER_DAY
TEST_WEEKS       = 4
TEST_SAMPLES     = SAMPLES_PER_WEEK * TEST_WEEKS
MIN_THRESHOLD    = 144

VALID_FARMS = {
    "Penmanshiel": ["WT_04", "WT_05", "WT_06", "WT_07"],
    "Kelmarsh":    ["WT_03", "WT_04", "WT_05", "WT_06"],
    "HillOfTowie": ["WT_03", "WT_04", "WT_05", "WT_06"],
}

SHARED_LAYER_PREFIXES = ("lstm",)

# ---------------------------------------------------------------------------
# GLOBALS
# ---------------------------------------------------------------------------
DEVICE: torch.device           = None
GPU_SEMAPHORE: threading.Semaphore = None


# ---------------------------------------------------------------------------
# DEVICE
# ---------------------------------------------------------------------------
def setup_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        print("[WARN] CUDA not available — falling back to CPU.")
        return torch.device("cpu")
    dev = torch.device(device_arg if ":" in device_arg else "cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"[DEVICE] {props.name}  ({props.total_memory // 1024**2} MB)")
    return dev

def _warmup_cuda():
    if DEVICE.type == "cuda":
        dummy = torch.zeros(1, 1, 1).to(DEVICE)
        del dummy
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------
class TurbineDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.float()
        self.y = y.float().unsqueeze(1) if len(y.shape) == 1 else y.float()
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]


# ---------------------------------------------------------------------------
# SOCKET HELPERS
# ---------------------------------------------------------------------------
def send_msg(sock, payload):
    data = pickle.dumps(payload)
    sock.sendall(struct.pack(">I", len(data)) + data)

def recv_msg(sock):
    raw = _recv_exact(sock, 4)
    return pickle.loads(_recv_exact(sock, struct.unpack(">I", raw)[0]))

def _recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed")
        buf += chunk
    return buf


# ---------------------------------------------------------------------------
# MODEL HELPERS
# ---------------------------------------------------------------------------
def build_model(state_dict=None) -> LSTM:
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
    ).to(DEVICE)
    if state_dict:
        m.load_state_dict({k: v.to(DEVICE) for k, v in state_dict.items()})
    return m


def load_pretrained_encoder(encoder_path: str) -> dict:
    """Load shared encoder weights from FTLBaseModel output."""
    if encoder_path and os.path.isfile(encoder_path):
        ckpt = torch.load(encoder_path, map_location="cpu")
        print(f"  Loaded pretrained encoder  "
              f"val_loss={ckpt.get('best_val_loss', '?'):.4f}")
        return ckpt["shared_state_dict"]
    print("  No pretrained encoder found — using random init.")
    return None


def make_full_state(shared: dict, local: dict) -> dict:
    s = {}
    s.update(shared)
    s.update(local)
    return s


# ---------------------------------------------------------------------------
# EARLY STOPPING
# ---------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience):
        self.patience = patience
        self.best     = float("inf")
        self.count    = 0
        self.best_wts = None

    def step(self, loss, model):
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
            model.load_state_dict({k: v.to(DEVICE)
                                   for k, v in self.best_wts.items()})


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
def load_turbine(farm, turbine):
    x_path = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_X.pt")
    y_path = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_y.pt")
    if not os.path.isfile(x_path):
        raise FileNotFoundError(x_path)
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

def load_timestamps(farm, turbine, n):
    ts_path = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_timestamps.pt")
    if os.path.isfile(ts_path):
        return pd.to_datetime(torch.load(ts_path, map_location="cpu"))
    return pd.date_range("2016-01-01", periods=n, freq="10min")

def get_window(timestamps, start_str, n_weeks):
    start = pd.Timestamp(start_str)
    s     = int(np.argmin(np.abs((timestamps - start).total_seconds())))
    te    = s + n_weeks * SAMPLES_PER_WEEK
    ts    = te + GAP_SAMPLES
    te2   = ts + TEST_SAMPLES
    if te2 > len(timestamps):
        return None, None
    return np.arange(s, te), np.arange(ts, te2)

def slice_data(X, y, tr_idx):
    val_n = max(1, int(len(tr_idx) * VAL_FRACTION))
    return X[tr_idx[:-val_n]], y[tr_idx[:-val_n]], \
           X[tr_idx[-val_n:]], y[tr_idx[-val_n:]]


# ---------------------------------------------------------------------------
# TRAINING HELPERS
# ---------------------------------------------------------------------------
def _val_loss(model, X_val, y_val):
    model.eval()
    with torch.no_grad():
        xv = X_val.float().to(DEVICE)
        yv = y_val.float().unsqueeze(1).to(DEVICE) \
             if len(y_val.shape) == 1 else y_val.float().to(DEVICE)
        return F.mse_loss(model(xv), yv).item()

def _release_gpu():
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    if GPU_SEMAPHORE:
        GPU_SEMAPHORE.release()


def local_train(init_state, X_tr, y_tr, X_val, y_val):
    """
    Train full model (shared encoder + local head) on local data only.
    No weights are sent anywhere — pure local training.
    init_state contains pretrained encoder + random local head merged.
    """
    if GPU_SEMAPHORE:
        GPU_SEMAPHORE.acquire()
    try:
        model  = build_model(init_state)
        opt    = torch.optim.Adam(model.parameters(), lr=LR)
        es     = EarlyStopping(PATIENCE_LOCAL)
        loader = DataLoader(TurbineDataset(X_tr, y_tr),
                            batch_size=BATCH_SIZE, shuffle=False,
                            pin_memory=(DEVICE.type == "cuda"),
                            num_workers=0)
        for ep in range(EPOCHS_LOCAL):
            model.train()
            for xb, yb in loader:
                xb = xb.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                F.mse_loss(model(xb), yb).backward()
                opt.step()
            if es.step(_val_loss(model, X_val, y_val), model):
                print(f"    Early stop at epoch {ep+1}")
                break
        es.restore(model)
        return model
    finally:
        _release_gpu()


def predict_mae(model, X_test, y_test_norm, mean, std):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), BATCH_SIZE):
            b = X_test[i:i+BATCH_SIZE].float().to(DEVICE)
            preds.append(model(b).cpu().numpy())
    import numpy as np
    y_pred = np.concatenate(preds).flatten() * std + mean
    y_true = y_test_norm.numpy().flatten()   * std + mean
    return float(mean_absolute_error(y_true, y_pred))


# ---------------------------------------------------------------------------
# LOCAL CLIENT
# ---------------------------------------------------------------------------
class FTLLocalClient:
    """
    Trains independently — no federation.
    Warm-starts from pretrained encoder instead of random weights.
    """
    def __init__(self, farm, turbine, encoder_path,
                 server_host="127.0.0.1", server_port=PORT):
        assert farm in VALID_FARMS, f"Unknown farm '{farm}'"
        assert turbine in VALID_FARMS[farm], f"'{turbine}' not in {farm}"

        self.farm    = farm
        self.turbine = turbine

        print(f"[{farm}/{turbine}] Loading data ...")
        self.X, self.y, self.mean, self.std = load_turbine(farm, turbine)
        self.timestamps = load_timestamps(farm, turbine, len(self.X))
        print(f"[{farm}/{turbine}] {len(self.X):,} sequences  "
              f"mean={self.mean:.3f}  std={self.std:.3f}")

        # Build warm-start state: pretrained encoder + random local head
        random_model    = build_model()
        random_state    = {k: v.cpu()
                           for k, v in random_model.state_dict().items()}
        del random_model

        pretrained      = load_pretrained_encoder(encoder_path)
        if pretrained:
            # Replace LSTM keys with pretrained weights, keep random FC head
            random_state.update(pretrained)
        self.init_state = random_state   # used as starting point each window

        self.sock        = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_host = server_host
        self.server_port = server_port

    def connect(self):
        self.sock.connect((self.server_host, self.server_port))
        send_msg(self.sock, {
            "kind":    "HELLO",
            "turbine": self.turbine,
            "farm":    self.farm,
            "mode":    "local",
        })
        print(f"[{self.farm}/{self.turbine}] Connected  mode=FTL-LOCAL")

    def run(self):
        self.connect()
        while True:
            msg  = recv_msg(self.sock)
            kind = msg.get("kind")

            if kind == "LOCAL_TRAIN":
                start_date = msg["start_date"]
                n_weeks    = msg["n_weeks"]

                tr_idx, te_idx = get_window(self.timestamps, start_date, n_weeks)
                if tr_idx is None or len(tr_idx) < MIN_THRESHOLD:
                    send_msg(self.sock, {
                        "kind":      "RESULT",
                        "turbine":   self.turbine,
                        "farm":      self.farm,
                        "mae_local": None,
                        "skipped":   True,
                    })
                    continue

                X_tr, y_tr, X_val, y_val = slice_data(self.X, self.y, tr_idx)
                X_te  = self.X[te_idx]
                y_te  = self.y[te_idx]

                print(f"[{self.turbine}] Local train  "
                      f"start={start_date}  weeks={n_weeks}  "
                      f"train={len(X_tr)}  test={len(te_idx)}")

                model = local_train(self.init_state,
                                    X_tr, y_tr, X_val, y_val)
                mae   = predict_mae(model, X_te, y_te, self.mean, self.std)
                del model
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()

                print(f"[{self.turbine}] mae_local={mae:.4f} C")
                send_msg(self.sock, {
                    "kind":      "RESULT",
                    "turbine":   self.turbine,
                    "farm":      self.farm,
                    "mae_local": mae,
                    "skipped":   False,
                })

            elif kind == "DONE":
                print(f"[{self.farm}/{self.turbine}] Done.")
                break
            else:
                print(f"[{self.turbine}] Unknown: {kind!r}")

        self.sock.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FTL Local client")
    parser.add_argument("--farm",        required=True,
                        choices=list(VALID_FARMS.keys()))
    parser.add_argument("--turbine",     required=True)
    parser.add_argument("--encoder",     default="pretrained_encoder.pt")
    parser.add_argument("--server_host", default="127.0.0.1")
    parser.add_argument("--server_port", type=int, default=PORT)
    parser.add_argument("--device",      default="cuda")
    parser.add_argument("--gpu_slots",   type=int, default=1)
    args = parser.parse_args()

    DEVICE        = setup_device(args.device)
    _warmup_cuda()
    GPU_SEMAPHORE = threading.Semaphore(args.gpu_slots)

    FTLLocalClient(
        farm        = args.farm,
        turbine     = args.turbine,
        encoder_path= args.encoder,
        server_host = args.server_host,
        server_port = args.server_port,
    ).run()