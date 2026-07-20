# -*- coding: utf-8 -*-

import os, sys, copy, warnings, pickle, struct, argparse
import threading
import numpy as np
import pandas as pd
import torch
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
PORT             = 9999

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

EPOCHS_FINETUNE  = 30
PATIENCE_FT      = 8
BATCH_SIZE       = 256
VAL_FRACTION     = 0.2

SAMPLES_PER_DAY  = 120
SAMPLES_PER_WEEK = SAMPLES_PER_DAY * 7
GAP_SAMPLES      = 0
TEST_WEEKS       = 2
TEST_SAMPLES     = SAMPLES_PER_WEEK * TEST_WEEKS
MIN_THRESHOLD    = 100

VALID_FARMS = {
    "Penmanshiel": ["WT_04", "WT_05"],
    "Kelmarsh":    ["WT_04", "WT_05"],
    "HillOfTowie": ["WT_04", "WT_05"],
}

# ---------------------------------------------------------------------------
# GLOBALS -- set after argparse
# ---------------------------------------------------------------------------
DEVICE        = None
GPU_SEMAPHORE: threading.Semaphore = None


# ---------------------------------------------------------------------------
# DEVICE SETUP
# ---------------------------------------------------------------------------
def _get_gpu_free_memory_mb(device_idx: int) -> int:
    """Return free memory in MB for a CUDA device index."""
    try:
        props = torch.cuda.get_device_properties(device_idx)
        reserved   = torch.cuda.memory_reserved(device_idx)
        allocated  = torch.cuda.memory_allocated(device_idx)
        total      = props.total_memory
        free       = total - reserved
        return free // (1024 ** 2)
    except Exception:
        return 0


def _pick_best_gpu() -> int:
    n = torch.cuda.device_count()
    if n == 0:
        return 0

    best_idx  = 0
    best_free = -1
    for i in range(n):
        free = _get_gpu_free_memory_mb(i)
        props = torch.cuda.get_device_properties(i)
        print(f"[DEVICE] GPU {i}: {props.name}  "
              f"free~{free} MB / {props.total_memory // 1024**2} MB total")
        if free > best_free:
            best_free = free
            best_idx  = i

    print(f"[DEVICE] Selected GPU {best_idx} "
          f"({torch.cuda.get_device_properties(best_idx).name}) "
          f"with ~{best_free} MB free.")
    return best_idx


def setup_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return torch.device("cpu")

    if not torch.cuda.is_available():
        print("[WARN] CUDA not available, falling back to CPU.")
        return torch.device("cpu")

    if ":" in device_arg:
        _, idx_str = device_arg.split(":", 1)
        idx = int(idx_str)
        n   = torch.cuda.device_count()
        if idx >= n:
            print(f"[WARN] GPU {idx} not found ({n} GPUs visible). "
                  f"Falling back to CPU.")
            return torch.device("cpu")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
        dev = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(dev)
        free  = _get_gpu_free_memory_mb(0)
        print(f"[DEVICE] Using GPU {idx}: {props.name}  "
              f"free~{free} MB / {props.total_memory // 1024**2} MB total")
        return dev

    best = _pick_best_gpu()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(best)
    dev = torch.device("cuda:0")
    return dev


def _warmup_cuda():
    """Force cuDNN to fully initialise before any model is built."""
    if DEVICE is None or DEVICE.type != "cuda":
        return
    torch.backends.cudnn.benchmark = True
    dummy = torch.zeros(1, 1, 1, device=DEVICE)
    _ = dummy + dummy
    torch.cuda.synchronize()
    print("[DEVICE] cuDNN warm-up complete.")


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
# SOCKET HELPERS
# ---------------------------------------------------------------------------
def send_msg(sock: socket.socket, payload: dict) -> None:
    data = pickle.dumps(payload)
    sock.sendall(struct.pack(">I", len(data)) + data)

def recv_msg(sock: socket.socket) -> dict:
    raw_len = _recv_exact(sock, 4)
    msg_len = struct.unpack(">I", raw_len)[0]
    return pickle.loads(_recv_exact(sock, msg_len))

def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed unexpectedly")
        buf += chunk
    return buf


# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------
def build_model(state_dict=None) -> LSTM:
    m = LSTM(
        input_size         = [SEQ_LEN, N_INPUT_FEATURES],
        output_size        = 1,
        LSTM_layers        = LSTM_LAYERS,
        LSTM_dropouts      = LSTM_DROPOUTS,
        LSTM_activations   = [torch.nn.ReLU() for _ in LSTM_LAYERS],
        Linear_layers      = LINEAR_LAYERS,
        Linear_dropouts    = LINEAR_DROPOUTS,
        Linear_activations = [torch.nn.ReLU() for _ in LINEAR_LAYERS],
        lr                 = LR,
        gpu                = False,
        verbose            = False,
    ).to(DEVICE)
    if state_dict is not None:
        state_dict = {k: v.to(DEVICE) for k, v in state_dict.items()}
        m.load_state_dict(state_dict)
    try:
        m = torch.compile(m)
    except Exception:
        pass
    return m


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
            self.best_wts = {k: v.cpu() for k, v in
                             copy.deepcopy(model.state_dict()).items()}
            return False
        self.count += 1
        return self.count >= self.patience

    def restore(self, model):
        if self.best_wts:
            state = {k: v.to(DEVICE) for k, v in self.best_wts.items()}
            model.load_state_dict(state)


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------
def load_turbine(farm: str, turbine: str):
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


def load_timestamps(farm: str, turbine: str, n: int):
    ts_path = os.path.join(DATA_PREP_PATH, f"{farm}_{turbine}_timestamps.pt")
    if os.path.isfile(ts_path):
        return pd.to_datetime(torch.load(ts_path, map_location="cpu"))
    return pd.date_range("2016-01-01", periods=n, freq="10min")


def get_window(timestamps, start_str: str, n_weeks: int):
    start     = pd.Timestamp(start_str)
    diffs     = np.abs((timestamps - start).total_seconds())
    s         = int(np.argmin(diffs))
    train_end = s + n_weeks * SAMPLES_PER_WEEK
    test_s    = train_end + GAP_SAMPLES
    test_e    = test_s + TEST_SAMPLES
    if test_e > len(timestamps):
        return None, None
    return np.arange(s, train_end), np.arange(test_s, test_e)


def slice_data(X, y, tr_idx, val_frac=VAL_FRACTION):
    val_n = max(1, int(len(tr_idx) * val_frac))
    tr    = tr_idx[:-val_n]
    vl    = tr_idx[-val_n:]
    return X[tr], y[tr], X[vl], y[vl]


# ---------------------------------------------------------------------------
# TRAIN HELPERS
# ---------------------------------------------------------------------------
def _val_loss(model, X_val, y_val) -> float:
    model.eval()
    with torch.no_grad():
        xv = X_val.float().to(DEVICE)
        yv = (y_val.float().unsqueeze(1).to(DEVICE)
              if len(y_val.shape) == 1 else y_val.float().to(DEVICE))
        loss = F.mse_loss(model(xv), yv).item()
    return loss


def _release_gpu():
    if DEVICE is not None and DEVICE.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    if GPU_SEMAPHORE is not None:
        GPU_SEMAPHORE.release()


# ---------------------------------------------------------------------------
# FIX (Bug 5 & 6): val_loss computed inside semaphore, model deleted before
# semaphore release, returns (cpu_state, val_loss) instead of (cpu_state, model)
# ---------------------------------------------------------------------------
def one_epoch_update(global_state: dict, X_tr, y_tr,
                     X_val, y_val) -> tuple:
    if GPU_SEMAPHORE is not None:
        GPU_SEMAPHORE.acquire()

    try:
        model  = build_model(global_state)
        opt    = torch.optim.Adam(model.parameters(), lr=LR)
        loader = DataLoader(
            TurbineDataset(X_tr, y_tr),
            batch_size=BATCH_SIZE, shuffle=False,
            pin_memory=(DEVICE.type == "cuda"),
            num_workers=2,
            persistent_workers=True,
        )
        model.train()
        for xb, yb in loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            F.mse_loss(model(xb), yb).backward()
            opt.step()

        # --- compute val_loss while still inside the semaphore ---
        val_loss  = _val_loss(model, X_val, y_val)
        cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}

        # --- free GPU memory before semaphore releases ---
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        return cpu_state, val_loss   # returns float, NOT the model object

    finally:
        _release_gpu()


def finetune_model(global_state: dict,
                   X_tr, y_tr, X_val, y_val):
    if GPU_SEMAPHORE is not None:
        GPU_SEMAPHORE.acquire()

    try:
        model  = build_model(global_state)
        opt    = torch.optim.Adam(model.parameters(), lr=LR)
        es     = EarlyStopping(PATIENCE_FT)
        loader = DataLoader(
            TurbineDataset(X_tr, y_tr),
            batch_size=BATCH_SIZE, shuffle=False,
            pin_memory=(DEVICE.type == "cuda"),
            num_workers=2,
            persistent_workers=True,
        )
        for ep in range(EPOCHS_FINETUNE):
            model.train()
            for xb, yb in loader:
                xb = xb.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                F.mse_loss(model(xb), yb).backward()
                opt.step()
            if es.step(_val_loss(model, X_val, y_val), model):
                print(f"    [ep {ep+1}] Fine-tune early stop")
                break
        es.restore(model)
        return model

    finally:
        _release_gpu()


# ---------------------------------------------------------------------------
# EVALUATE
# ---------------------------------------------------------------------------
def predict_mae(model, X_test, y_test_norm, mean, std) -> float:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_test), BATCH_SIZE):
            b = X_test[i:i+BATCH_SIZE].float().to(DEVICE)
            preds.append(model(b).cpu().numpy())
    y_pred = np.concatenate(preds).flatten() * std + mean
    y_true = y_test_norm.numpy().flatten()   * std + mean
    return float(mean_absolute_error(y_true, y_pred))


# ---------------------------------------------------------------------------
# INTER-FARM CLIENT
# ---------------------------------------------------------------------------
class InterFarmTurbineClient:
    """
    Inter-farm FL client.  Registers with mode='inter' so the server routes
    it into the shared inter-farm FedAvg pool that spans all farms.

    Works for all three farms:
        Penmanshiel / Kelmarsh / HillOfTowie
    """
    def __init__(self, farm: str, turbine: str,
                 server_host: str = "127.0.0.1",
                 server_port: int = PORT):
        assert farm in VALID_FARMS, \
            f"Unknown farm '{farm}'. Choose from {list(VALID_FARMS)}"
        assert turbine in VALID_FARMS[farm], \
            f"'{turbine}' not in {farm}. Options: {VALID_FARMS[farm]}"

        self.farm        = farm
        self.turbine     = turbine
        self.server_host = server_host
        self.server_port = server_port

        print(f"[{farm}/{turbine}] Loading data ...")
        self.X, self.y, self.mean, self.std = load_turbine(farm, turbine)
        self.timestamps = load_timestamps(farm, turbine, len(self.X))
        print(f"[{farm}/{turbine}] Loaded {len(self.X):,} sequences  "
              f"mean={self.mean:.3f}  std={self.std:.3f}  "
              f"device={DEVICE}")

        self.X_tr = self.X_val = self.X_te = None
        self.y_tr = self.y_val = self.y_te = None
        self._window_ok = False
        self.sock = None

    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((self.server_host, self.server_port))
        send_msg(self.sock, {
            "kind":    "HELLO",
            "turbine": self.turbine,
            "farm":    self.farm,
            "mode":    "inter",
        })
        print(f"[{self.farm}/{self.turbine}] Connected  mode=INTER-FARM")

    def _set_window(self, start_date: str, n_weeks: int) -> bool:
        tr_idx, te_idx = get_window(self.timestamps, start_date, n_weeks)
        if tr_idx is None or len(tr_idx) < MIN_THRESHOLD:
            print(f"[{self.turbine}] Not enough data - will skip this window")
            self._window_ok = False
            return False
        X_tr, y_tr, X_val, y_val = slice_data(self.X, self.y, tr_idx)
        self.X_tr,  self.y_tr  = X_tr,  y_tr
        self.X_val, self.y_val = X_val, y_val
        self.X_te,  self.y_te  = self.X[te_idx], self.y[te_idx]
        self._window_ok = True
        print(f"[{self.turbine}] Window  start={start_date}  weeks={n_weeks}  "
              f"train={len(X_tr)}  val={len(X_val)}  test={len(te_idx)}")
        return True

    def run(self):
        self.connect()

        while True:
            msg  = recv_msg(self.sock)
            kind = msg.get("kind")

            # ---- WINDOW CONFIG ---------------------------------------
            if kind == "WINDOW_CONFIG":
                ok = self._set_window(msg["start_date"], msg["n_weeks"])
                send_msg(self.sock, {
                    "kind":    "WINDOW_ACK",
                    "turbine": self.turbine,
                    "farm":    self.farm,
                    "n_data":  len(self.X_tr) if ok else 0,
                    "ready":   ok,
                })

            # ---- FL ROUND -------------------------------------------
            elif kind == "FL_TRAIN":
                rnd          = msg["round"]
            
                if not self._window_ok:
                    continue  # send nothing — server is not waiting for us anymore
                
                global_state = msg["state_dict"] 

                # FIX (Bug 5 & 6): one_epoch_update now returns (cpu_sd, val_loss)
                # val_loss is computed inside the semaphore, model is deleted
                # before the semaphore releases — no concurrent GPU access risk
                cpu_sd, val_loss = one_epoch_update(
                    global_state,
                    self.X_tr, self.y_tr,
                    self.X_val, self.y_val,     # pass val data in
                )

                if rnd % 20 == 0:
                    print(f"[{self.turbine}] INTER FL round {rnd+1:3d}  "
                          f"val_loss={val_loss:.6f}")

                send_msg(self.sock, {
                    "kind":       "UPDATE",
                    "turbine":    self.turbine,
                    "farm":       self.farm,
                    "n_data":     len(self.X_tr),
                    "state_dict": cpu_sd,
                    "val_loss":   val_loss,
                })
                # no del model or empty_cache needed here —
                # already handled inside one_epoch_update

            # ---- FINE-TUNING ----------------------------------------
            elif kind == "FINETUNE":
                global_state = msg["state_dict"]

                if not self._window_ok:
                    send_msg(self.sock, {
                        "kind":      "RESULT",
                        "turbine":   self.turbine,
                        "farm":      self.farm,
                        "mae_fl":    None,
                        "mae_fl_ft": None,
                        "skipped":   True,
                    })
                    continue

                print(f"[{self.turbine}] Evaluating inter global model (no FT) ...")
                global_model = build_model(global_state)
                mae_fl = predict_mae(global_model, self.X_te, self.y_te,
                                     self.mean, self.std)
                del global_model
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()

                print(f"[{self.turbine}] Fine-tuning inter global model ...")
                ft_model  = finetune_model(global_state,
                                           self.X_tr, self.y_tr,
                                           self.X_val, self.y_val)
                mae_fl_ft = predict_mae(ft_model, self.X_te, self.y_te,
                                        self.mean, self.std)
                del ft_model
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()

                print(f"[{self.turbine}] INTER  FL={mae_fl:.4f}  "
                      f"FL+FT={mae_fl_ft:.4f}  C")

                send_msg(self.sock, {
                    "kind":      "RESULT",
                    "turbine":   self.turbine,
                    "farm":      self.farm,
                    "mae_fl":    mae_fl,
                    "mae_fl_ft": mae_fl_ft,
                    "skipped":   False,
                })

            # ---- DONE -----------------------------------------------
            elif kind == "DONE":
                print(f"[{self.farm}/{self.turbine}] Received DONE - bye.")
                break

            else:
                print(f"[{self.turbine}] Unknown message kind: {kind!r}")

        self.sock.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inter-farm FL client (one per turbine, across all farms)")
    parser.add_argument("--farm",        required=True,
                        choices=list(VALID_FARMS.keys()))
    parser.add_argument("--turbine",     required=True,
                        help="Turbine ID, e.g. WT_03, WT_04, WT_05, WT_06")
    parser.add_argument("--server_host", default="127.0.0.1")
    parser.add_argument("--server_port", type=int, default=PORT)
    parser.add_argument("--device",      default="auto",
                        help=(
                            "Device to use for training.\n"
                            "  'auto'   -- pick GPU with most free memory (default)\n"
                            "  'cpu'    -- force CPU\n"
                            "  'cuda'   -- any CUDA GPU (auto-selects best)\n"
                            "  'cuda:0' -- force specific GPU index"
                        ))
    parser.add_argument("--gpu_slots",   type=int, default=1,
                        help="Max concurrent GPU users (semaphore slots). "
                             "Lower if you hit OOM. Default: 1")
    args = parser.parse_args()

    DEVICE        = setup_device(args.device)
    _warmup_cuda()

    GPU_SEMAPHORE = threading.Semaphore(args.gpu_slots)

    client = InterFarmTurbineClient(
        farm        = args.farm,
        turbine     = args.turbine,
        server_host = args.server_host,
        server_port = args.server_port,
    )
    client.run()