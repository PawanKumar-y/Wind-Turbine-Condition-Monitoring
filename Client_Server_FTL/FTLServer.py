# -*- coding: utf-8 -*-
"""
FTLServer.py
------------
Federated Transfer Learning server.

Handles three scenarios in one run:
    local  : collects local MAE from FTLLocalClient turbines
    intra  : aggregates shared encoder within each farm separately
    inter  : aggregates shared encoder across ALL farms in one pool

Key differences from FLServer.py:
    1. Loads pretrained encoder from FTLBaseModel.py as warm start
    2. Broadcasts and aggregates ONLY shared encoder weights
    3. Local FC head never reaches the server
    4. Inter-farm: one aggregation pool for all farms together
       Intra-farm: separate aggregation pool per farm
    5. Sends PERSONALISE instead of FINETUNE

Port assignments (each mode runs on a separate server instance or port):
    local  clients -> PORT 9997
    intra  clients -> PORT 9998
    inter  clients -> PORT 9999

Run one server per mode:
    python FTLServer.py --mode local  --port 9997 --encoder pretrained_encoder.pt
    python FTLServer.py --mode intra  --port 9998 --encoder pretrained_encoder.pt
    python FTLServer.py --mode inter  --port 9999 --encoder pretrained_encoder.pt

Then start the matching clients for each mode.
"""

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
HOST = "0.0.0.0"

FARM_TURBINES = {
    "Penmanshiel": ["WT_04", "WT_05", "WT_06"],
    "Kelmarsh":    ["WT_03", "WT_04", "WT_05"],
    "HillOfTowie": ["WT_03", "WT_04", "WT_05"],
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

SHARED_LAYER_PREFIXES = ("lstm",)

START_DATES = [
    "2016-12-01", "2017-03-01",
    "2017-06-01", "2017-09-01",
]

FARM_COLOR = {
    "Penmanshiel": "#185FA5",
    "Kelmarsh":    "#0F6E56",
    "HillOfTowie": "#854F0B",
}

DEVICE = torch.device("cpu")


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
# MODEL / ENCODER HELPERS  (server only touches shared encoder)
# ---------------------------------------------------------------------------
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
        lr                 = LR, gpu=False, verbose=False,
    ).to(DEVICE)

def is_shared(key): return any(key.startswith(p) for p in SHARED_LAYER_PREFIXES)
def extract_shared(state): return {k: v for k, v in state.items() if is_shared(k)}
def strip_prefix(state): return {k.replace("_orig_mod.", ""): v for k, v in state.items()}


def load_pretrained_encoder(encoder_path: str) -> dict:
    """
    Load pretrained shared encoder from FTLBaseModel.py output.
    This is the warm start - replaces random init used in plain FL.
    """
    if encoder_path and os.path.isfile(encoder_path):
        ckpt = torch.load(encoder_path, map_location="cpu")
        print(f"[SERVER] Pretrained encoder loaded from {encoder_path}")
        print(f"         Pretrain farms   : {ckpt.get('pretrain_turbines', {})}")
        print(f"         Best val loss    : {ckpt.get('best_val_loss', '?'):.4f}")
        return ckpt["shared_state_dict"]
    print("[SERVER] No pretrained encoder found - using random init.")
    model = build_model()
    return extract_shared(model.state_dict())


# ---------------------------------------------------------------------------
# FEDAVG ON SHARED ENCODER ONLY
# ---------------------------------------------------------------------------
def fedavg_shared(current_shared: dict, updates: list) -> dict:
    """
    Weighted FedAvg on shared encoder (LSTM) weights only.

    This is the core FTL aggregation difference vs FL:
    - FL  : FedAvg on full model  -> FC layers of small farms get overwritten
    - FTL : FedAvg on encoder only -> FC layers stay private, no overwriting
    """
    total_n = sum(u["n_data"] for u in updates)
    weights = [u["n_data"] / total_n for u in updates]
    new_shared = {}
    for key in current_shared:
        new_shared[key] = sum(
            w * strip_prefix(u["shared_state"])[key].cpu().float()
            for w, u in zip(weights, updates)
            if key in strip_prefix(u["shared_state"])
        )
    return new_shared


# ---------------------------------------------------------------------------
# EARLY STOPPING  (on federated val loss)
# ---------------------------------------------------------------------------
class EarlyStopping:
    def __init__(self, patience=PATIENCE):
        self.patience = patience; self.best = float("inf")
        self.count = 0; self.best_wts = None

    def step(self, loss, shared_state):
        if loss < self.best:
            self.best  = loss; self.count = 0
            self.best_wts = copy.deepcopy(shared_state)
            return False
        self.count += 1
        return self.count >= self.patience

    def restore(self):
        return copy.deepcopy(self.best_wts) if self.best_wts else None


# ---------------------------------------------------------------------------
# CLIENT REGISTRY
# ---------------------------------------------------------------------------
class ClientRegistry:
    def __init__(self):
        self._lock    = threading.Lock()
        self._clients = {}   # (farm, turbine) -> socket

    def register(self, farm, turbine, sock):
        with self._lock:
            self._clients[(farm, turbine)] = sock
        print(f"[SERVER] Registered {farm}/{turbine}  "
              f"total={len(self._clients)}")

    def count(self):
        with self._lock: return len(self._clients)

    def get_farm_socks(self, farm):
        with self._lock:
            return {t: s for (f, t), s in self._clients.items() if f == farm}

    def get_all_socks(self):
        with self._lock:
            return dict(self._clients)

    def broadcast_farm(self, farm, payload):
        for sock in self.get_farm_socks(farm).values():
            send_msg(sock, payload)

    def broadcast_all(self, payload):
        with self._lock:
            for sock in self._clients.values():
                send_msg(sock, payload)


# ---------------------------------------------------------------------------
# LISTENER THREAD
# ---------------------------------------------------------------------------
class ClientListener(threading.Thread):
    def __init__(self, sock, farm, turbine, server):
        super().__init__(daemon=True)
        self.sock = sock; self.farm = farm
        self.turbine = turbine; self.server = server

    def run(self):
        try:
            while True:
                msg  = recv_msg(self.sock)
                kind = msg.get("kind")
                if kind in ("WINDOW_ACK", "UPDATE", "RESULT"):
                    with self.server._cv:
                        # Use (farm,turbine) key - prevents collision when
                        # multiple farms share turbine IDs like WT_04
                        self.server._pending[(self.farm, self.turbine)] = msg
                        self.server._cv.notify_all()
                elif kind == "DONE":
                    break
        except Exception as e:
            print(f"[SERVER] Listener error {self.farm}/{self.turbine}: {e}")
            # Wake waiting threads so server never hangs on crashed client
            with self.server._cv:
                self.server._cv.notify_all()


# ---------------------------------------------------------------------------
# FTL SERVER
# ---------------------------------------------------------------------------
class FTLServer:
    def __init__(self, farms, mode, encoder_path,
                 results_dir, max_weeks=12,
                 host=HOST, port=9999):
        self.farms       = farms
        self.mode        = mode          # "local" | "intra" | "inter"
        self.results_dir = results_dir
        self.max_weeks   = max_weeks
        self.host        = host
        self.port        = port
        self.records     = []

        os.makedirs(results_dir, exist_ok=True)

        self.registry = ClientRegistry()
        self._pending = {}
        self._lock    = threading.Lock()
        self._cv      = threading.Condition(self._lock)

        # Warm-start from pretrained encoder
        self.pretrained_shared = load_pretrained_encoder(encoder_path)

        # Expected number of clients
        self._n_expected = sum(len(FARM_TURBINES.get(f, [])) for f in farms)
        print(f"[SERVER] Mode={mode.upper()}  "
              f"Farms={farms}  Expecting {self._n_expected} clients")

    # ------------------------------------------------------------------
    def _wait(self, farm_turbine_pairs, timeout=600):
        """
        Wait for all (farm, turbine) pairs to respond.
        Uses tuple keys to prevent collision when farms share turbine IDs.
        Breaks on timeout so server never hangs on a crashed client.
        """
        results = []
        # Work on a copy so we can pop without modifying the original list
        remaining = set(farm_turbine_pairs)
        with self._cv:
            while True:
                found = [k for k in remaining if k in self._pending]
                for k in found:
                    results.append(self._pending.pop(k))
                    remaining.discard(k)
                if not remaining:
                    return results
                notified = self._cv.wait(timeout=timeout)
                if not notified:
                    missing = len(remaining)
                    print(f"[SERVER] WARNING: timeout - {missing} clients did not respond: {remaining}")
                    return results

    def _wait_farm(self, farm, timeout=600):
        # Snapshot pairs at call time to avoid race with fast-responding clients
        pairs = [(farm, t) for t in self.registry.get_farm_socks(farm).keys()]
        return self._wait(pairs, timeout)

    def _wait_all(self, timeout=600):
        # Snapshot all (farm, turbine) pairs at call time
        pairs = list(self.registry.get_all_socks().keys())
        return self._wait(pairs, timeout)

    # ------------------------------------------------------------------
    def _accept_clients(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(64)
        print(f"[SERVER] Listening on {self.host}:{self.port}")

        connected = 0
        while connected < self._n_expected:
            conn, addr = srv.accept()
            hello = recv_msg(conn)
            farm, turbine = hello["farm"], hello["turbine"]
            self.registry.register(farm, turbine, conn)
            ClientListener(conn, farm, turbine, self).start()
            connected += 1

        srv.close()
        print(f"[SERVER] All {connected} clients connected.")

    # ------------------------------------------------------------------
    def run(self):
        self._accept_clients()

        for start_date in START_DATES:
            for n_weeks in range(1, self.max_weeks + 1):
                print(f"\n[SERVER] {'='*55}")
                print(f"[SERVER] mode={self.mode.upper()}  "
                      f"start={start_date}  weeks={n_weeks} ({n_weeks*7}d)")
                print(f"[SERVER] {'='*55}")

                if self.mode == "local":
                    self._run_local(start_date, n_weeks)
                elif self.mode == "intra":
                    for farm in self.farms:
                        self._run_intra(farm, start_date, n_weeks)
                elif self.mode == "inter":
                    self._run_inter(start_date, n_weeks)

        self.registry.broadcast_all({"kind": "DONE"})
        self._save_and_plot()

    # ------------------------------------------------------------------
    # LOCAL MODE
    # ------------------------------------------------------------------
    def _run_local(self, start_date, n_weeks):
        """
        Tell all local clients to train independently.
        No federation - just collect MAE as baseline.
        """
        # FIX: broadcast first, then snapshot pairs for waiting.
        # Previously passed turbine strings instead of (farm, turbine) tuples,
        # causing _wait() to never match keys and always timeout.
        self.registry.broadcast_all({
            "kind":       "LOCAL_TRAIN",
            "start_date": start_date,
            "n_weeks":    n_weeks,
        })

        # Snapshot (farm, turbine) pairs AFTER broadcast - correct tuple keys
        all_pairs = list(self.registry.get_all_socks().keys())
        results   = self._wait(all_pairs)

        for r in results:
            if r.get("skipped"):
                continue
            # Guard against missing keys from a non-conforming client
            farm    = r.get("farm",    "unknown")
            turbine = r.get("turbine", "unknown")
            mae     = r.get("mae_local")
            if mae is None:
                print(f"  [{farm}/{turbine}] no mae_local in response - skipping")
                continue
            self.records.append({
                "farm":       farm,
                "turbine":    turbine,
                "start_date": start_date,
                "weeks":      n_weeks,
                "days":       n_weeks * 7,
                "mode":       "local",
                "MAE":        mae,
                "MAE_p":      None,
            })
            print(f"  [{farm}/{turbine}] mae_local={mae:.4f} C")

    # ------------------------------------------------------------------
    # INTRA-FARM MODE
    # ------------------------------------------------------------------
    def _run_intra(self, farm, start_date, n_weeks):
        """
        Aggregate shared encoder within one farm only.
        Each farm has its own independent aggregation pool.
        """
        farm_turbines = list(self.registry.get_farm_socks(farm).keys())
        n = len(farm_turbines)
        if n == 0:
            return

        print(f"\n[{farm}] INTRA-FARM FTL  ({n} turbines)")

        # Configure window - snapshot pairs before broadcast to avoid race
        farm_pairs = [(farm, t) for t in farm_turbines]
        self.registry.broadcast_farm(farm, {
            "kind":       "WINDOW_CONFIG",
            "start_date": start_date,
            "n_weeks":    n_weeks,
        })
        acks    = self._wait(farm_pairs)
        active  = {a["turbine"]: a["n_data"]
                   for a in acks if a.get("ready") and a["n_data"] > 0}
        n_act   = len(active)
        if n_act == 0:
            print(f"[{farm}] No active turbines - skip.")
            return

        # Warm-start from pretrained encoder
        shared_state = copy.deepcopy(self.pretrained_shared)
        es           = EarlyStopping(PATIENCE)
        print(f"[{farm}] Warm-starting from pretrained encoder")

        # FL rounds - aggregate shared encoder within farm
        for rnd in range(EPOCHS_FL):
            self.registry.broadcast_farm(farm, {
                "kind":         "FTL_TRAIN",
                "round":        rnd,
                "shared_state": copy.deepcopy(shared_state),
            })
            updates = self._wait(farm_pairs)
            valid   = [u for u in updates
                       if u.get("kind") == "UPDATE" and u.get("n_data", 0) > 0]
            if not valid:
                continue

            # FedAvg on shared encoder only
            shared_state = fedavg_shared(shared_state, valid)
            total_n      = sum(u["n_data"] for u in valid)
            fed_val      = sum(u["val_loss"] * u["n_data"] / total_n
                               for u in valid)

            if rnd % 20 == 0:
                print(f"  [{farm}] intra round {rnd+1:3d}  "
                      f"fed_val={fed_val:.6f}")

            if es.step(fed_val, shared_state):
                print(f"  [{farm}] Early stop round {rnd+1}  "
                      f"best={es.best:.6f}")
                break

        best = es.restore()
        if best: shared_state = best

        # Personalise: freeze encoder, train FC head only
        print(f"\n[{farm}] Sending PERSONALISE ...")
        self.registry.broadcast_farm(farm, {
            "kind":         "PERSONALISE",
            "shared_state": copy.deepcopy(shared_state),
        })
        results = self._wait(farm_pairs)

        for r in results:
            if r.get("skipped"):
                continue
            self.records.append({
                "farm":       farm,
                "turbine":    r["turbine"],
                "start_date": start_date,
                "weeks":      n_weeks,
                "days":       n_weeks * 7,
                "mode":       "intra",
                "MAE":        r["mae_ftl"],
                "MAE_p":      r["mae_ftl_p"],
            })
            print(f"  [{farm}/{r['turbine']}]  "
                  f"FTL-intra={r['mae_ftl']:.4f}  "
                  f"FTL-intra+P={r['mae_ftl_p']:.4f} C")

    # ------------------------------------------------------------------
    # INTER-FARM MODE
    # ------------------------------------------------------------------
    def _run_inter(self, start_date, n_weeks):
        """
        Aggregate shared encoder across ALL farms in ONE pool.

        This is what the original FL inter-farm could not do well:
        - FL inter: full model averaged -> small farms' FC layers overwritten
        - FTL inter: only encoder averaged -> FC layers stay private per turbine

        All turbines across all farms contribute to and receive
        the same global shared encoder each round.
        """
        # Snapshot all pairs before broadcast to avoid race with fast clients
        all_pairs = list(self.registry.get_all_socks().keys())
        n = len(all_pairs)
        if n == 0:
            return

        print(f"\n[INTER-FARM] FTL across all farms  ({n} turbines total)")
        for farm in self.farms:
            n_f = len(self.registry.get_farm_socks(farm))
            print(f"  {farm}: {n_f} turbines")

        # Configure window for ALL turbines
        self.registry.broadcast_all({
            "kind":       "WINDOW_CONFIG",
            "start_date": start_date,
            "n_weeks":    n_weeks,
        })
        acks   = self._wait(all_pairs)
        active = {a["turbine"]: a["n_data"]
                  for a in acks if a.get("ready") and a["n_data"] > 0}
        n_act  = len(active)
        if n_act == 0:
            print("[INTER] No active turbines - skip.")
            return

        print(f"[INTER] Active turbines: {n_act}/{n}")

        # Warm-start from pretrained encoder
        shared_state = copy.deepcopy(self.pretrained_shared)
        es           = EarlyStopping(PATIENCE)
        print(f"[INTER] Warm-starting from pretrained encoder")

        # FL rounds - aggregate shared encoder across ALL farms together
        for rnd in range(EPOCHS_FL):
            # Broadcast same shared encoder to every turbine in every farm
            self.registry.broadcast_all({
                "kind":         "FTL_TRAIN",
                "round":        rnd,
                "shared_state": copy.deepcopy(shared_state),
            })
            updates = self._wait(all_pairs)
            valid   = [u for u in updates
                       if u.get("kind") == "UPDATE" and u.get("n_data", 0) > 0]
            if not valid:
                continue

            # FedAvg across all farms - encoder only, no FC layers
            shared_state = fedavg_shared(shared_state, valid)
            total_n      = sum(u["n_data"] for u in valid)
            fed_val      = sum(u["val_loss"] * u["n_data"] / total_n
                               for u in valid)

            if rnd % 20 == 0:
                print(f"  [INTER] round {rnd+1:3d}  "
                      f"fed_val={fed_val:.6f}  "
                      f"active_farms="
                      f"{set(u['farm'] for u in valid)}")

            if es.step(fed_val, shared_state):
                print(f"  [INTER] Early stop round {rnd+1}  "
                      f"best={es.best:.6f}")
                break

        best = es.restore()
        if best: shared_state = best

        # Personalise all turbines - freeze encoder, train FC head only
        print(f"\n[INTER] Sending PERSONALISE to all turbines ...")
        self.registry.broadcast_all({
            "kind":         "PERSONALISE",
            "shared_state": copy.deepcopy(shared_state),
        })
        results = self._wait(all_pairs)

        for r in results:
            if r.get("skipped"):
                continue
            self.records.append({
                "farm":       r["farm"],
                "turbine":    r["turbine"],
                "start_date": start_date,
                "weeks":      n_weeks,
                "days":       n_weeks * 7,
                "mode":       "inter",
                "MAE":        r["mae_ftl"],
                "MAE_p":      r["mae_ftl_p"],
            })
            print(f"  [{r['farm']}/{r['turbine']}]  "
                  f"FTL-inter={r['mae_ftl']:.4f}  "
                  f"FTL-inter+P={r['mae_ftl_p']:.4f} C")

    # ------------------------------------------------------------------
    # SAVE AND PLOT
    # ------------------------------------------------------------------
    def _save_and_plot(self):
        df = pd.DataFrame(self.records)
        if df.empty:
            print("[SERVER] No results.")
            return

        out_csv = os.path.join(self.results_dir,
                               f"ftl_{self.mode}_results.csv")
        df.to_csv(out_csv, index=False)
        print(f"[SERVER] Results -> {out_csv}")

        for farm in self.farms:
            sub = df[df["farm"] == farm]
            if sub.empty:
                continue

            avg = sub.groupby(["weeks", "days"])[
                ["MAE", "MAE_p"]].mean().reset_index()

            print(f"\n[SERVER] {farm} avg MAE ({self.mode}):")
            print(f"  {'Days':>6}  {'MAE':>8}  {'MAE+P':>8}")
            for _, row in avg.iterrows():
                mae_p = f"{row.MAE_p:.4f}" if row.MAE_p is not None else "  N/A"
                print(f"  {int(row.days):>6}d  {row.MAE:>8.4f}  {mae_p:>8}")

            color = FARM_COLOR.get(farm, "#333")
            days  = avg["days"].values
            fig, ax = plt.subplots(figsize=(10, 6))
            fig.patch.set_facecolor("white")

            ax.plot(days, avg["MAE"],
                    color=color, linewidth=2, marker="s", markersize=6,
                    markerfacecolor="white", markeredgewidth=2,
                    linestyle="--",
                    label=f"FTL-{self.mode} (shared encoder only)")

            if avg["MAE_p"].notna().any():
                ax.plot(days, avg["MAE_p"],
                        color="#E24B4A", linewidth=2.8, marker="D",
                        markersize=7, markerfacecolor="white",
                        markeredgewidth=2, linestyle="-.",
                        label=f"FTL-{self.mode} + Personalised")

            ax.set_xlabel("Training data (days)", fontsize=12)
            ax.set_ylabel("MAE (°C)", fontsize=12)
            ax.set_title(
                f"{farm}  Gear Bearing Temp FTL-{self.mode.upper()}",
                fontsize=13, fontweight="bold")
            ax.set_xticks(days)
            ax.set_xticklabels([f"{d}d\n(Wk {d//7})" for d in days])
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            plt.tight_layout()

            path = os.path.join(self.results_dir,
                                f"{farm}_ftl_{self.mode}_results.png")
            plt.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
            plt.close()
            print(f"[SERVER] Plot -> {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FTL Server")
    parser.add_argument("--farms", nargs="+",
                        default=list(FARM_TURBINES.keys()),
                        choices=list(FARM_TURBINES.keys()))
    parser.add_argument("--mode", required=True,
                        choices=["local", "intra", "inter"],
                        help="local | intra | inter")
    parser.add_argument("--encoder",     default="pretrained_encoder.pt")
    parser.add_argument("--max_weeks",   type=int, default=12)
    parser.add_argument("--results_dir", default=None)
    parser.add_argument("--host",        default=HOST)
    parser.add_argument("--port",        type=int, default=None,
                        help="Default: 9997=local 9998=intra 9999=inter")
    args = parser.parse_args()

    # Default port by mode
    default_ports = {"local": 9997, "intra": 9998, "inter": 9999}
    port = args.port or default_ports[args.mode]

    results_dir = args.results_dir or os.path.join(
        SCRIPT_DIR, f"ftl_{args.mode}_results")

    FTLServer(
        farms        = args.farms,
        mode         = args.mode,
        encoder_path = args.encoder,
        results_dir  = results_dir,
        max_weeks    = args.max_weeks,
        host         = args.host,
        port         = port,
    ).run()