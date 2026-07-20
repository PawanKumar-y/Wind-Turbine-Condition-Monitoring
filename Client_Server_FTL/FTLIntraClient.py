# -*- coding: utf-8 -*-
"""
FTLIntraClient.py
-----------------
FTL intra-farm client.

Federation happens within a single farm only (e.g. all Penmanshiel turbines
collaborate together). The shared encoder is aggregated across turbines of
the SAME farm. Each turbine keeps its own private FC head.

Key FTL mechanics:
  - Receives shared encoder from server (LSTM layers only)
  - Merges with private local FC head
  - Trains both layers locally
  - Sends back ONLY shared encoder
  - During personalisation: freezes encoder, trains FC head only

Valid farms and turbines (must NOT overlap with PRETRAIN_TURBINES):
    Penmanshiel : WT_04, WT_05, WT_06, WT_07
    Kelmarsh    : WT_03, WT_04, WT_05, WT_06
    HillOfTowie : WT_03, WT_04, WT_05, WT_06

Usage
-----
    python FTLIntraClient.py --farm Penmanshiel --turbine WT_04 \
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
PORT             = 9998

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

EPOCHS_PERS      = 30
PATIENCE_PERS    = 8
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
def setup_device(device_arg):
    if device_arg == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        print("[WARN] CUDA not available — CPU.")
        return torch.device("cpu")
    dev = torch.device(device_arg if ":" in device_arg else "cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"[DEVICE] {props.name}  ({props.total_memory // 1024**2} MB)")
    return dev

def _warmup_cuda():
    if DEVICE.type == "cuda":
        dummy = torch.zeros(1).to(DEVICE); del dummy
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
        if not chunk: raise ConnectionError("Socket closed")
        buf += chunk
    return buf


# ---------------------------------------------------------------------------
# MODEL HELPERS
# ---------------------------------------------------------------------------
def build_model(state_dict=None):
    m = LSTM(
        input_size         = [SEQ_LEN, N_INPUT_FEATURES],
        output_size        = 1,
        LSTM_layers        = LSTM_LAYERS,
        LSTM_dropouts      = LSTM_DROPOUTS,
        LSTM_activations   = [nn.ReLU() for _ in LSTM_LAYERS],
        Linear_layers      = LINEAR_LAYERS,
        Linear_dropouts    = LINEAR_DROPOUTS,
        Linear_activations = [nn.ReLU() for _ in LINEAR_LAYERS],
        lr                 = LR, gpu=False, verbose=False,
    ).to(DEVICE)
    if state_dict:
        m.load_state_dict({k: v.to(DEVICE) for k, v in state_dict.items()})
    return m

def is_shared(key): return any(key.startswith(p) for p in SHARED_LAYER_PREFIXES)
def extract_shared(state): return {k: v for k, v in state.items() if is_shared(k)}
def extract_local(state):  return {k: v for k, v in state.items() if not is_shared(k)}
def merge(shared, local):  return {**shared, **local}
def strip_prefix(state):   return {k.replace("_orig_mod.", ""): v for k, v in state.items()}

def load_pretrained_encoder(encoder_path):
    if encoder_path and os.path.isfile(encoder_path):
        ckpt = torch.load(encoder_path, map_location="cpu")
        print(f"  Pretrained encoder loaded  "
              f"val_loss={ckpt.get('best_val_loss', '?'):.4f}")
        return ckpt["shared_state_dict"]
    print("  No pretrained encoder — server will supply random init.")
    return None


# ---------------------------------------------------------------------------
# EARLY STOPPING
# ---------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience):
        self.patience = patience; self.best = float("inf")
        self.count = 0; self.best_wts = None

    def step(self, loss, model):
        if loss < self.best:
            self.best  = loss; self.count = 0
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
    if not os.path.isfile(x_path): raise FileNotFoundError(x_path)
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
    if te2 > len(timestamps): return None, None
    return np.arange(s, te), np.arange(ts, te2)

def slice_data(X, y, tr_idx):
    val_n = max(1, int(len(tr_idx) * VAL_FRACTION))
    return X[tr_idx[:-val_n]], y[tr_idx[:-val_n]], \
           X[tr_idx[-val_n:]], y[tr_idx[-val_n:]]


# ---------------------------------------------------------------------------
# TRAIN HELPERS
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
        torch.cuda.empty_cache(); torch.cuda.synchronize()
    if GPU_SEMAPHORE: GPU_SEMAPHORE.release()


def ftl_round_update(shared_state, local_state, X_tr, y_tr):
    """
    One FL round:
      - Merge server's shared encoder with client's private local head
      - Train both together on local data
      - Return updated shared encoder (to server) + updated local head (kept private)
    """
    if GPU_SEMAPHORE: GPU_SEMAPHORE.acquire()
    try:
        model = build_model(merge(shared_state, local_state))
        opt   = torch.optim.Adam(model.parameters(), lr=LR)
        loader = DataLoader(TurbineDataset(X_tr, y_tr),
                            batch_size=BATCH_SIZE, shuffle=False,
                            pin_memory=(DEVICE.type == "cuda"), num_workers=0)
        model.train()
        for xb, yb in loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            F.mse_loss(model(xb), yb).backward()
            opt.step()

        cpu_state  = strip_prefix({k: v.cpu() for k, v in model.state_dict().items()})
        new_shared = extract_shared(cpu_state)   # goes to server
        new_local  = extract_local(cpu_state)    # stays on client
        return new_shared, new_local, model
    finally:
        _release_gpu()


def personalise(shared_state, local_state, X_tr, y_tr, X_val, y_val):
    """
    Personalisation phase:
      - Freeze shared encoder (LSTM) — protect global knowledge
      - Train only local head (FC layers) — adapt to this turbine
    This handles per-turbine heterogeneity (e.g. different temperature ranges).
    """
    if GPU_SEMAPHORE: GPU_SEMAPHORE.acquire()
    try:
        model = build_model(merge(shared_state, local_state))

        # Freeze shared encoder
        for name, param in model.named_parameters():
            param.requires_grad = not is_shared(name)

        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(trainable, lr=LR)
        es  = EarlyStopping(PATIENCE_PERS)
        loader = DataLoader(TurbineDataset(X_tr, y_tr),
                            batch_size=BATCH_SIZE, shuffle=False,
                            pin_memory=(DEVICE.type == "cuda"), num_workers=0)
        for ep in range(EPOCHS_PERS):
            model.train()
            for xb, yb in loader:
                xb = xb.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                F.mse_loss(model(xb), yb).backward()
                opt.step()
            if es.step(_val_loss(model, X_val, y_val), model):
                print(f"    Personalisation early stop ep={ep+1}")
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
# INTRA-FARM CLIENT
# ---------------------------------------------------------------------------
class FTLIntraClient:
    def __init__(self, farm, turbine, encoder_path,
                 server_host="127.0.0.1", server_port=PORT):
        assert farm in VALID_FARMS
        assert turbine in VALID_FARMS[farm]

        self.farm    = farm
        self.turbine = turbine

        print(f"[{farm}/{turbine}] Loading data ...")
        self.X, self.y, self.mean, self.std = load_turbine(farm, turbine)
        self.timestamps = load_timestamps(farm, turbine, len(self.X))
        print(f"[{farm}/{turbine}] {len(self.X):,} sequences")

        # Private local head — random init, never sent to server
        rnd_model        = build_model()
        rnd_state        = {k: v.cpu() for k, v in rnd_model.state_dict().items()}
        self.local_state = extract_local(rnd_state)
        del rnd_model

        # Pretrained shared encoder — warm start
        self.pretrained_shared = load_pretrained_encoder(encoder_path)

        self.X_tr = self.X_val = self.X_te = None
        self.y_tr = self.y_val = self.y_te = None
        self._window_ok = False

        self.sock        = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_host = server_host
        self.server_port = server_port

    def connect(self):
        self.sock.connect((self.server_host, self.server_port))
        send_msg(self.sock, {
            "kind":    "HELLO",
            "turbine": self.turbine,
            "farm":    self.farm,
            "mode":    "intra",
        })
        print(f"[{self.farm}/{self.turbine}] Connected  mode=FTL-INTRA")

    def _set_window(self, start_date, n_weeks):
        tr_idx, te_idx = get_window(self.timestamps, start_date, n_weeks)
        if tr_idx is None or len(tr_idx) < MIN_THRESHOLD:
            self._window_ok = False
            return False
        X_tr, y_tr, X_val, y_val = slice_data(self.X, self.y, tr_idx)
        self.X_tr, self.y_tr   = X_tr, y_tr
        self.X_val, self.y_val = X_val, y_val
        self.X_te, self.y_te   = self.X[te_idx], self.y[te_idx]
        self._window_ok = True
        print(f"[{self.turbine}] Window start={start_date} weeks={n_weeks} "
              f"train={len(X_tr)} test={len(te_idx)}")
        return True

    def run(self):
        self.connect()
        while True:
            msg  = recv_msg(self.sock)
            kind = msg.get("kind")

            # -- Window config -----------------------------------------
            if kind == "WINDOW_CONFIG":
                ok = self._set_window(msg["start_date"], msg["n_weeks"])
                # Reset local head for each new window
                rnd_model        = build_model()
                rnd_state        = {k: v.cpu()
                                    for k, v in rnd_model.state_dict().items()}
                self.local_state = extract_local(rnd_state)
                del rnd_model
                send_msg(self.sock, {
                    "kind":    "WINDOW_ACK",
                    "turbine": self.turbine,
                    "farm":    self.farm,
                    "n_data":  len(self.X_tr) if ok else 0,
                    "ready":   ok,
                })

            # -- FTL training round ------------------------------------
            elif kind == "FTL_TRAIN":
                rnd          = msg["round"]
                shared_state = msg["shared_state"]

                if not self._window_ok:
                    send_msg(self.sock, {
                        "kind":         "UPDATE",
                        "turbine":      self.turbine,
                        "farm":         self.farm,
                        "n_data":       0,
                        "shared_state": shared_state,
                        "val_loss":     float("inf"),
                    })
                    continue

                new_shared, new_local, model = ftl_round_update(
                    shared_state, self.local_state,
                    self.X_tr, self.y_tr)
                self.local_state = new_local   # update private head
                vl = _val_loss(model, self.X_val, self.y_val)

                if rnd % 20 == 0:
                    print(f"[{self.turbine}] round {rnd+1:3d}  val={vl:.6f}")

                # Only shared encoder goes back — local head stays here
                send_msg(self.sock, {
                    "kind":         "UPDATE",
                    "turbine":      self.turbine,
                    "farm":         self.farm,
                    "n_data":       len(self.X_tr),
                    "shared_state": new_shared,
                    "val_loss":     vl,
                })
                del model
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache(); torch.cuda.synchronize()

            # -- Personalisation ---------------------------------------
            elif kind == "PERSONALISE":
                shared_state = msg["shared_state"]

                if not self._window_ok:
                    send_msg(self.sock, {
                        "kind":      "RESULT",
                        "turbine":   self.turbine,
                        "farm":      self.farm,
                        "mae_ftl":   None,
                        "mae_ftl_p": None,
                        "skipped":   True,
                    })
                    continue

                # Evaluate global shared encoder (no personalisation)
                global_model = build_model(merge(shared_state, self.local_state))
                mae_ftl = predict_mae(global_model, self.X_te, self.y_te,
                                      self.mean, self.std)
                del global_model
                if DEVICE.type == "cuda": torch.cuda.empty_cache()

                # Personalise — freeze encoder, train FC head only
                print(f"[{self.turbine}] Personalising ...")
                pers_model = personalise(shared_state, self.local_state,
                                         self.X_tr, self.y_tr,
                                         self.X_val, self.y_val)
                mae_ftl_p = predict_mae(pers_model, self.X_te, self.y_te,
                                        self.mean, self.std)
                del pers_model
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache(); torch.cuda.synchronize()

                print(f"[{self.turbine}] FTL={mae_ftl:.4f}  "
                      f"FTL+P={mae_ftl_p:.4f} C")
                send_msg(self.sock, {
                    "kind":      "RESULT",
                    "turbine":   self.turbine,
                    "farm":      self.farm,
                    "mae_ftl":   mae_ftl,
                    "mae_ftl_p": mae_ftl_p,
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
    parser = argparse.ArgumentParser(description="FTL Intra-farm client")
    parser.add_argument("--farm",        required=True, choices=list(VALID_FARMS))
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

    FTLIntraClient(
        farm         = args.farm,
        turbine      = args.turbine,
        encoder_path = args.encoder,
        server_host  = args.server_host,
        server_port  = args.server_port,
    ).run()