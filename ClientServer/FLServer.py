# -*- coding: utf-8 -*-

import os, sys, copy, warnings, pickle, struct, argparse
import threading, socket
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
HOST  = "0.0.0.0"
PORT  = 9999

FARM_TURBINES = {
    "Penmanshiel": ["WT_11", "WT_12", "WT_13", "WT_14"],
    "Kelmarsh":    ["WT_03", "WT_04"],
}

SEQ_LEN          = 145
LSTM_LAYERS      = [16, 64]
LSTM_DROPOUTS    = [0.1, 0.1]
LINEAR_LAYERS    = [64, 32]
LINEAR_DROPOUTS  = [0.1, 0.1]
N_INPUT_FEATURES = 4
LR               = 0.0008

EPOCHS_FL = 250
PATIENCE  = 30

FARM_COLOR = {"Penmanshiel": "#185FA5", "Kelmarsh": "#0F6E56"}
PAPER_LOCAL    = {"Penmanshiel": 1.00, "Kelmarsh": 1.23}
PAPER_INTRA_FT = {"Penmanshiel": 0.40, "Kelmarsh": 0.65}

START_DATES = [
    "2016-12-01", "2017-03-01",
    "2017-06-01", "2017-09-01",
]

# DEVICE is set after CLI parsing — server itself is lightweight (no training)
DEVICE = torch.device("cpu")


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
# MODEL  (server builds models only for FedAvg aggregation — always on CPU)
# ---------------------------------------------------------------------------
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
        gpu                = False,   # Server aggregates on CPU only
        verbose            = False,
    ).to(DEVICE)


#def fedavg_aggregate(global_model: LSTM, updates: list) -> LSTM:
#    """Weighted FedAvg - weights proportional to each client's n_data."""
#    total_n      = sum(u["n_data"] for u in updates)
#    weights      = [u["n_data"] / total_n for u in updates]
#    global_state = global_model.state_dict()
#    for key in global_state:
#        global_state[key] = sum(
#            w * u["state_dict"][key].cpu().float()
#            for w, u in zip(weights, updates)
#        )
#    global_model.load_state_dict(global_state)
#    return global_model

def _strip_compiled_prefix(state_dict: dict) -> dict:
    return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}


def fedavg_aggregate(global_model: LSTM, updates: list) -> LSTM:
    total_n  = sum(u["n_data"] for u in updates)
    weights  = [u["n_data"] / total_n for u in updates]
    global_state = global_model.state_dict()
    cleaned_updates = [
        {**u, "state_dict": _strip_compiled_prefix(u["state_dict"])}
        for u in updates
    ]
    for key in global_state:
        global_state[key] = sum(
            w * u["state_dict"][key].cpu().float()
            for w, u in zip(weights, cleaned_updates)
        )
    global_model.load_state_dict(global_state)
    return global_model


# ---------------------------------------------------------------------------
# EARLY STOPPING
# ---------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience: int = PATIENCE):
        self.patience = patience
        self.best     = float("inf")
        self.count    = 0
        self.best_wts = None

    def step(self, loss: float, model: LSTM) -> bool:
        if loss < self.best:
            self.best     = loss
            self.count    = 0
            self.best_wts = copy.deepcopy(model.state_dict())
            return False
        self.count += 1
        return self.count >= self.patience

    def restore(self, model: LSTM):
        if self.best_wts:
            model.load_state_dict(self.best_wts)


# ---------------------------------------------------------------------------
# CLIENT REGISTRY
# ---------------------------------------------------------------------------
class ClientRegistry:
    def __init__(self):
        self._lock    = threading.Lock()
        self._clients: dict[tuple, socket.socket] = {}

    def register(self, farm: str, turbine: str,
                 mode: str, sock: socket.socket):
        with self._lock:
            self._clients[(farm, turbine, mode)] = sock

    def count(self) -> int:
        with self._lock:
            return len(self._clients)

    def get_socks(self, farm: str = None,
                  mode: str = None) -> dict[str, socket.socket]:
        with self._lock:
            return {
                turbine: sock
                for (f, turbine, m), sock in self._clients.items()
                if (farm is None or f == farm)
                and (mode is None or m == mode)
            }

    def broadcast_farm_mode(self, farm: str, mode: str, payload: dict):
        for sock in self.get_socks(farm=farm, mode=mode).values():
            send_msg(sock, payload)

    def broadcast_all(self, payload: dict):
        with self._lock:
            for sock in self._clients.values():
                send_msg(sock, payload)


# ---------------------------------------------------------------------------
# LISTENER THREAD
# ---------------------------------------------------------------------------
class ClientListener(threading.Thread):
    def __init__(self, sock, farm, turbine, mode, server):
        super().__init__(daemon=True)
        self.sock    = sock
        self.farm    = farm
        self.turbine = turbine
        self.mode    = mode
        self.server  = server

    def run(self):
        try:
            while True:
                msg  = recv_msg(self.sock)
                kind = msg.get("kind")
                if kind in ("UPDATE", "WINDOW_ACK"):
                    self.server._put_update(self.farm, msg)
                elif kind == "RESULT":
                    self.server._put_result(self.farm, msg)
                elif kind == "DONE":
                    break
        except Exception as e:
            print(f"[SERVER] Listener {self.farm}/{self.turbine}: {e}")


# ---------------------------------------------------------------------------
# FL SERVER
# ---------------------------------------------------------------------------
class FLServer:
    def __init__(self, farms: list, results_dir: str,
                 max_weeks: int = 3, modes: list = None,
                 host: str = HOST, port: int = PORT):
        self.farms       = farms
        self.results_dir = results_dir
        self.max_weeks   = max_weeks
        self.modes       = modes or ["local", "intra"]
        self.host        = host
        self.port        = port

        self.n_expected = sum(
            len(FARM_TURBINES[f]) for f in farms
        ) * len(self.modes)

        self.registry = ClientRegistry()

        self._u_lock   = threading.Lock()
        self._r_lock   = threading.Lock()
        self._updates  = {f: [] for f in farms}
        self._results  = {f: [] for f in farms}
        self._u_events = {f: threading.Event() for f in farms}
        self._r_events = {f: threading.Event() for f in farms}

        self.records: list = []

    # ------------------------------------------------------------------
    def _put_update(self, farm: str, msg: dict):
        with self._u_lock:
            self._updates[farm].append(msg)
        self._u_events[farm].set()

    def _put_result(self, farm: str, msg: dict):
        with self._r_lock:
            self._results[farm].append(msg)
        self._r_events[farm].set()

    def _wait_updates(self, farm: str, n: int) -> list:
        while True:
            self._u_events[farm].wait()
            self._u_events[farm].clear()
            with self._u_lock:
                if len(self._updates[farm]) >= n:
                    msgs = list(self._updates[farm])
                    self._updates[farm].clear()
                    return msgs

    def _wait_results(self, farm: str, n: int,
                      key: str = "mae_fl") -> list:
        while True:
            self._r_events[farm].wait()
            self._r_events[farm].clear()
            with self._r_lock:
                matching = [r for r in self._results[farm] if key in r]
                if len(matching) >= n:
                    self._results[farm].clear()
                    return matching

    # ------------------------------------------------------------------
    def _accept_clients(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(self.n_expected + 4)
        print(f"[SERVER] Listening on {self.host}:{self.port}  "
              f"(expecting {self.n_expected} clients)\n"
              f"         Farms: {self.farms}   Modes: {self.modes}")

        while self.registry.count() < self.n_expected:
            conn, addr = srv.accept()
            hello      = recv_msg(conn)
            farm, turbine, mode = hello["farm"], hello["turbine"], hello["mode"]
            self.registry.register(farm, turbine, mode, conn)
            ClientListener(conn, farm, turbine, mode, self).start()
            print(f"[SERVER] ({self.registry.count()}/{self.n_expected}) "
                  f"{farm}/{turbine}  mode={mode}  from {addr}")

        srv.close()
        print("\n[SERVER] All clients ready - experiment starting.\n")

    # ------------------------------------------------------------------
    def run(self):
        os.makedirs(self.results_dir, exist_ok=True)
        self._accept_clients()

        for start_date in START_DATES:
            for n_weeks in range(1, self.max_weeks + 1):
                print(f"\n[SERVER] ={'='*58}")
                print(f"[SERVER]  start={start_date}  "
                      f"weeks={n_weeks}  ({n_weeks*7}d)")
                print(f"[SERVER] ={'='*58}")
                for farm in self.farms:
                    self._run_window(farm, start_date, n_weeks)

        self.registry.broadcast_all({"kind": "DONE"})
        self._save_and_plot()

    # ------------------------------------------------------------------
    def _run_window(self, farm: str, start_date: str, n_weeks: int):
        n_local = len(self.registry.get_socks(farm=farm, mode="local"))
        n_intra = len(self.registry.get_socks(farm=farm, mode="intra"))

        # ---- LOCAL training ------------------------------------------
        local_mae_map = {}
        if "local" in self.modes and n_local > 0:
            print(f"\n[{farm}] LOCAL training ...")
            self.registry.broadcast_farm_mode(farm, "local", {
                "kind":       "LOCAL_TRAIN",
                "start_date": start_date,
                "n_weeks":    n_weeks,
                "state_dict": build_model().state_dict(),
            })
            results = self._wait_results(farm, n_local, key="mae_local")
            for r in results:
                if not r.get("skipped"):
                    local_mae_map[r["turbine"]] = r["mae_local"]
                    print(f"  [{farm}/{r['turbine']}] "
                          f"mae_local = {r['mae_local']:.4f} C")

        # ---- INTRA-FARM FL -------------------------------------------
        if "intra" not in self.modes or n_intra == 0:
            return

        print(f"\n[{farm}] INTRA-FARM FL ...")

        self.registry.broadcast_farm_mode(farm, "intra", {
            "kind":       "WINDOW_CONFIG",
            "start_date": start_date,
            "n_weeks":    n_weeks,
        })
        acks       = self._wait_updates(farm, n_intra)
        active_wts = {a["turbine"]: a["n_data"]
                      for a in acks if a.get("ready") and a["n_data"] > 0}
        n_active   = len(active_wts)

        if n_active == 0:
            print(f"[{farm}] No active intra clients - skipping.")
            return

        global_model = build_model()
        es           = EarlyStopping(PATIENCE)

        for rnd in range(EPOCHS_FL):
            self.registry.broadcast_farm_mode(farm, "intra", {
                "kind":       "FL_TRAIN",
                "round":      rnd,
                "state_dict": copy.deepcopy(global_model.state_dict()),
            })

            updates = self._wait_updates(farm, n_intra)
            valid   = [u for u in updates
                       if u.get("kind") == "UPDATE" and u.get("n_data", 0) > 0]
            if not valid:
                continue

            global_model = fedavg_aggregate(global_model, valid)

            total_n = sum(u["n_data"] for u in valid)
            fed_val = sum(u["val_loss"] * u["n_data"] / total_n
                          for u in valid)

            if rnd % 20 == 0:
                print(f"  [{farm}] round {rnd+1:3d}  fed_val={fed_val:.6f}")

            if es.step(fed_val, global_model):
                print(f"  [{farm}] Early stop at round {rnd+1}  "
                      f"best={es.best:.6f}")
                break

        es.restore(global_model)

        print(f"\n[{farm}] FINE-TUNING ...")
        self.registry.broadcast_farm_mode(farm, "intra", {
            "kind":       "FINETUNE",
            "state_dict": copy.deepcopy(global_model.state_dict()),
        })
        ft_results = self._wait_results(farm, n_active, key="mae_fl")

        del global_model

        for r in ft_results:
            if r.get("skipped"):
                continue
            t = r["turbine"]
            self.records.append({
                "farm":       farm,
                "turbine":    t,
                "start_date": start_date,
                "weeks":      n_weeks,
                "days":       n_weeks * 7,
                "MAE_local":  local_mae_map.get(t),
                "MAE_fl":     r["mae_fl"],
                "MAE_fl_ft":  r["mae_fl_ft"],
            })
            print(f"  [{farm}/{t}]  "
                  f"local={local_mae_map.get(t, 'N/A')}  "
                  f"fl={r['mae_fl']:.4f}  fl+ft={r['mae_fl_ft']:.4f}  C")

    # ------------------------------------------------------------------
    def _save_and_plot(self):
        df = pd.DataFrame(self.records)
        if df.empty:
            print("[SERVER] No results to save.")
            return

        df.to_csv(os.path.join(self.results_dir, "all_results.csv"),
                  index=False)

        for farm in self.farms:
            sub = df[df["farm"] == farm]
            if sub.empty:
                continue
            sub.to_csv(
                os.path.join(self.results_dir, f"{farm}_results.csv"),
                index=False)
            farm_avg = sub.groupby(["weeks", "days"])[
                ["MAE_local", "MAE_fl", "MAE_fl_ft"]
            ].mean().reset_index()

            print(f"\n[SERVER] {farm} avg MAE:")
            print(f"  {'Days':>6}  {'Local':>8}  {'FL':>8}  {'FL+FT':>8}")
            for _, row in farm_avg.iterrows():
                print(f"  {int(row.days):>6}d  "
                      f"{row.MAE_local:>8.4f}  "
                      f"{row.MAE_fl:>8.4f}  "
                      f"{row.MAE_fl_ft:>8.4f}")

            color = FARM_COLOR.get(farm, "#333")
            days  = farm_avg["days"].values
            fig, ax = plt.subplots(figsize=(10, 6))
            fig.patch.set_facecolor("white")
            ax.plot(days, farm_avg["MAE_local"],
                    color=color, linewidth=2.8, marker="o", markersize=7,
                    markerfacecolor="white", markeredgewidth=2,
                    label="Local")
            ax.plot(days, farm_avg["MAE_fl"],
                    color="#BA7517", linewidth=2, marker="s", markersize=6,
                    markerfacecolor="white", markeredgewidth=2,
                    linestyle="--", label="Intra-FL global")
            ax.plot(days, farm_avg["MAE_fl_ft"],
                    color="#E24B4A", linewidth=2.8, marker="D", markersize=7,
                    markerfacecolor="white", markeredgewidth=2,
                    linestyle="-.", label="Intra-FL + FT")
            ax.axhline(PAPER_LOCAL.get(farm, 0), color=color,
                       linestyle=":", linewidth=1.2, alpha=0.5,
                       label="Paper local ref")
            ax.axhline(PAPER_INTRA_FT.get(farm, 0), color="#E24B4A",
                       linestyle=":", linewidth=1.2, alpha=0.5,
                       label="Paper FL+FT ref")
            ax.set_xlabel("Training data (days)", fontsize=12)
            ax.set_ylabel("MAE (C)", fontsize=12)
            ax.set_title(f"{farm} - Gear Bearing Temp: Local vs Intra-Farm FL",
                         fontsize=13, fontweight="bold")
            ax.set_xticks(days)
            ax.set_xticklabels([f"{d}d\n(Wk {d//7})" for d in days])
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            plt.tight_layout()
            path = os.path.join(self.results_dir, f"{farm}_results.png")
            plt.savefig(path, dpi=170, bbox_inches="tight",
                        facecolor="white")
            plt.close()
            print(f"[SERVER] Plot saved: {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FL Server")
    parser.add_argument("--farms", nargs="+",
                        required=True,
                        choices=list(FARM_TURBINES.keys()),
                        help="Farm(s) to run, e.g. --farms Kelmarsh")
    parser.add_argument("--modes", nargs="+",
                        default=["local", "intra"],
                        choices=["local", "intra"])
    parser.add_argument("--max_weeks",   type=int, default=3)
    parser.add_argument("--results_dir", default=None)
    parser.add_argument("--host",        default=HOST)
    parser.add_argument("--port",        type=int, default=PORT)
    args = parser.parse_args()

    results_dir = args.results_dir or os.path.join(
        SCRIPT_DIR, "fl_results")

    FLServer(
        farms       = args.farms,
        results_dir = results_dir,
        max_weeks   = args.max_weeks,
        modes       = args.modes,
        host        = args.host,
        port        = args.port,
    ).run()