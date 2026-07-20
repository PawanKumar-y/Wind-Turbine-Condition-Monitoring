# -*- coding: utf-8 -*-
"""
fl_server.py  –  Central Federated Learning Server
=====================================================
Coordinates inter-farm FedAvg across all farm-clients, then triggers
per-turbine fine-tuning on each farm after convergence.

Architecture
------------
  fl_server.py          ? THIS FILE   (run first)
  fl_farm_client.py     ? run once per farm (3 processes)
  run_experiment.py     ? convenience launcher for all 4 processes

Protocol (per time-range)
--------------------------
  Phase 1 – FedAvg rounds
    Server  ? GLOBAL_MODEL(weights, round)  ? all farm-clients
    Clients ? LOCAL_UPDATE(weights, n_data)  ? server
    Server aggregates (weighted FedAvg), checks early-stopping, repeats

  Phase 2 – Fine-tuning  (after convergence)
    Server  ? FINETUNE(final_weights)        ? all farm-clients
    Clients ? FT_DONE(mae_global, mae_ft per turbine) ? server

  Phase 3 – Next time-range or DONE

Ports
-----
  Server listens on  localhost:9000
  Farm clients connect to server on 9000
"""

import os
import sys
import copy
import socket
import pickle
import struct
import threading
import warnings
import numpy as np
import pandas as pd
import torch
from datetime import datetime

warnings.filterwarnings("ignore")

# -- path wiring ---------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FL_LIB     = os.path.join(SCRIPT_DIR, "..", "federated_learning")
for p in [FL_LIB, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from Models               import LSTM
from utils                import logs
from experiment_parameter import exp_param, BASE_PATH
from model_parameter      import model_param

# -- config --------------------------------------------------------------------
SERVER_HOST    = "localhost"
SERVER_PORT    = 9000
NUM_FARMS      = 3                     # Penmanshiel, Kelmarsh, HillOfTowie
BUFFER_SIZE    = 4096
#DEVICE         = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DEVICE = torch.device("cpu") 


# ------------------------------------------------------------------------------
# Helpers – framed send / recv so large tensors don't get split
# ------------------------------------------------------------------------------

def send_msg(sock: socket.socket, obj) -> None:
    """Pickle obj, prefix with 4-byte length, send."""
    data = pickle.dumps(obj)
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_msg(sock: socket.socket):
    """Receive a length-prefixed message and unpickle it."""
    raw_len = _recv_exactly(sock, 4)
    if raw_len is None:
        return None
    msg_len = struct.unpack(">I", raw_len)[0]
    data    = _recv_exactly(sock, msg_len)
    if data is None:
        return None
    return pickle.loads(data)


def _recv_exactly(sock: socket.socket, n: int):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf

def state_dict_to_cpu(state_dict):
    """Move all tensors in a state_dict to CPU before sending over socket."""
    return {k: v.cpu() for k, v in state_dict.items()}
# ------------------------------------------------------------------------------
# FedAvg aggregation (pure numpy / torch, no Client objects needed server-side)
# ------------------------------------------------------------------------------

def fedavg_aggregate(updates):
    """
    Weighted FedAvg.

    Parameters
    ----------
    updates : list of dict  {"state_dict": OrderedDict, "n_data": int}

    Returns
    -------
    aggregated state_dict
    """
    total_n    = sum(u["n_data"] for u in updates)
    agg        = {}
    for key in updates[0]["state_dict"].keys():
        agg[key] = torch.sum(
            torch.stack(
                [u["n_data"] / total_n * u["state_dict"][key].float()
                 for u in updates],
                dim=0,
            ),
            dim=0,
        )
    return agg


# ------------------------------------------------------------------------------
# Per-client connection handler (runs in a thread)
# ------------------------------------------------------------------------------

class ClientHandler(threading.Thread):
    """Handles one persistent connection to a farm-client."""

    def __init__(self, conn, addr, farm_id: int,
                 inbox: dict, inbox_lock: threading.Lock,
                 ready_event: threading.Event):
        super().__init__(daemon=True)
        self.conn        = conn
        self.addr        = addr
        self.farm_id     = farm_id
        self.inbox       = inbox          # shared dict: farm_id ? message
        self.inbox_lock  = inbox_lock
        self.ready_event = ready_event    # set when this farm has replied

    def run(self):
        try:
            while True:
                msg = recv_msg(self.conn)
                if msg is None:
                    print(f"[server] Farm {self.farm_id} disconnected.")
                    break
                with self.inbox_lock:
                    self.inbox[self.farm_id] = msg
                self.ready_event.set()
        except Exception as e:
            print(f"[server] Handler for farm {self.farm_id} error: {e}")
        finally:
            self.conn.close()


# ------------------------------------------------------------------------------
# Main Server
# ------------------------------------------------------------------------------

class FLServer:
    """
    Central FL server.

    Lifecycle per time-range:
      1. broadcast_global()   ? send current global model to all farms
      2. collect_updates()    ? wait for LOCAL_UPDATE from each farm
      3. aggregate()          ? FedAvg
      4. check_early_stop()   ? monitor federated validation loss
      5. After convergence: broadcast_finetune() ? wait for FT_DONE
      6. Save results, move to next time-range
    """

    def __init__(self, exp=None, model=None):
        self.exp   = exp   or exp_param()
        self.model = model or model_param()

        # Sockets & threading primitives
        self.connections   = {}          # farm_id ? socket
        self.farm_names    = {}          # farm_id ? str
        self.handlers      = {}          # farm_id ? ClientHandler
        self.inbox         = {}          # farm_id ? latest message
        self.inbox_lock    = threading.Lock()
        self.reply_events  = {i: threading.Event() for i in range(NUM_FARMS)}

        # Global model
        self.global_model  = self.model.model_class(**self.model.model_args)
        #self.global_model.to(DEVICE)

        # Results accumulator
        self.results       = []

        # Early-stopping state (reset each time-range)
        self._es_best      = None
        self._es_count     = 0
        self._es_best_sd   = None

    # -- socket setup ---------------------------------------------------------

    def start(self):
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((SERVER_HOST, SERVER_PORT))
        self._server_sock.listen(NUM_FARMS)
        print(f"[server] Listening on {SERVER_HOST}:{SERVER_PORT} – "
              f"waiting for {NUM_FARMS} farm-clients …")

        for farm_id in range(NUM_FARMS):
            conn, addr = self._server_sock.accept()
            # First message from client is a HELLO with farm name
            hello = recv_msg(conn)
            assert hello["type"] == "HELLO"
            self.connections[farm_id]  = conn
            self.farm_names[farm_id]   = hello["farm_name"]
            self.handlers[farm_id]     = ClientHandler(
                conn, addr, farm_id,
                self.inbox, self.inbox_lock,
                self.reply_events[farm_id],
            )
            self.handlers[farm_id].start()
            print(f"[server] Connected: farm_id={farm_id}  "
                  f"name={hello['farm_name']}  addr={addr}")

        print("[server] All farm-clients connected. Starting experiment.\n")

    # -- messaging helpers -----------------------------------------------------

    def _broadcast(self, msg):
        for farm_id, conn in self.connections.items():
            send_msg(conn, msg)

    def _wait_all_replies(self, expected_type: str):
        """Block until all farms have sent a message of expected_type."""
        replies = {}
        for farm_id in range(NUM_FARMS):
            while True:
                self.reply_events[farm_id].wait()
                self.reply_events[farm_id].clear()
                with self.inbox_lock:
                    msg = self.inbox.get(farm_id)
                if msg is not None and msg["type"] == expected_type:
                    replies[farm_id] = msg
                    break
        return replies

    # -- core FL logic ---------------------------------------------------------

    def _reset_early_stopping(self):
        self._es_best    = None
        self._es_count   = 0
        self._es_best_sd = None

    def _check_early_stopping(self, val_losses: dict, round_num: int) -> bool:
        """
        Mirrors Server.training() early-stopping logic.
        Returns True if training should stop.
        """
        patience    = self.model.patience
        min_epoch   = self.model.min_epoch
        min_delta   = self.model.earlystopping.get("min_delta", 0)

        # Weighted average validation loss across farms
        total_n = sum(v["n_data"] for v in val_losses.values())
        new_val = sum(
            v["val_loss"] * v["n_data"] / total_n
            for v in val_losses.values()
        )

        if self._es_best is None:
            self._es_best    = new_val
            self._es_best_sd = copy.deepcopy(self.global_model.state_dict())
            print(f"  [ES] round {round_num:3d}  val={new_val:.6f}  "
                  f"patience={self._es_count}/{patience}  (init)")
            return False

        if new_val < self._es_best:
            self._es_best    = new_val
            self._es_count   = 0
            self._es_best_sd = copy.deepcopy(self.global_model.state_dict())
        else:
            if round_num >= min_epoch:
                if self._es_best - new_val <= min_delta:
                    self._es_count += 1

        print(f"  [ES] round {round_num:3d}  val={new_val:.6f}  "
              f"best={self._es_best:.6f}  patience={self._es_count}/{patience}")

        return (self._es_count >= patience and round_num >= min_epoch)

    def run_time_range(self, time_range):
        """Run the full FL pipeline for one (start_date, end_date) window."""
        start_str, end_str = time_range[0].split(" ")[0], time_range[1].split(" ")[0]
        print(f"\n{'='*70}")
        print(f"[server] Time range  {start_str}  ?  {end_str}")
        print(f"{'='*70}")

        # -- reset model to fresh weights --------------------------------------
        self.model.reset_model()
        self.global_model.load_state_dict(
            copy.deepcopy(self.model.model.state_dict())
        )
        self._reset_early_stopping()

        # -- tell all clients which time-range to prepare ----------------------
        self._broadcast({
            "type"      : "NEW_RANGE",
            "time_range": time_range,
        })
        # Wait for READY from all farms (data loaded)
        ready_replies = self._wait_all_replies("READY")
        for fid, r in ready_replies.items():
            print(f"  [server] {self.farm_names[fid]} ready – "
                  f"{r['n_turbines']} turbines, {r['n_data']} samples")

        # -- FedAvg rounds -----------------------------------------------------
        n_rounds = self.model.n_round
        for rnd in range(1, n_rounds + 1):

            # Send global model
            self._broadcast({
                "type"       : "GLOBAL_MODEL",
                "state_dict" : state_dict_to_cpu(self.global_model.state_dict()),
                "round"      : rnd,
            })

            # Collect local updates
            updates_msgs = self._wait_all_replies("LOCAL_UPDATE")

            updates = [
                {
                    "state_dict": m["state_dict"],
                    "n_data"    : m["n_data"],
                    "val_loss"  : m["val_loss"],
                }
                for m in updates_msgs.values()
            ]

            # Aggregate
            new_state = fedavg_aggregate(updates)
            self.global_model.load_state_dict(new_state)

            # Early stopping check
            val_by_farm = {
                fid: {"val_loss": m["val_loss"], "n_data": m["n_data"]}
                for fid, m in updates_msgs.items()
            }
            if self._check_early_stopping(val_by_farm, rnd):
                print(f"[server] Early stopping at round {rnd}.")
                break

        # Restore best weights
        if self._es_best_sd is not None:
            self.global_model.load_state_dict(self._es_best_sd)
            print("[server] Restored best global model weights.")

        # Save global model checkpoint
        save_dir = os.path.join(
            BASE_PATH, self.exp.name,
            f"{start_str} to {end_str}", "FedAvg_cross_farm"
        )
        os.makedirs(save_dir, exist_ok=True)
        global_ckpt = os.path.join(save_dir, "FedAvg_global_model.pth")
        torch.save(self.global_model.state_dict(), global_ckpt)
        print(f"[server] Global model saved ? {global_ckpt}")

        # -- Fine-tuning phase -------------------------------------------------
        print("[server] Sending final weights for per-turbine fine-tuning …")
        self._broadcast({
            "type"       : "FINETUNE",
            "state_dict" : state_dict_to_cpu(self.global_model.state_dict()),
            "save_dir"   : save_dir,
        })

        ft_replies = self._wait_all_replies("FT_DONE")
        for fid, msg in ft_replies.items():
            for row in msg["results"]:
                row["time_range_start"] = time_range[0]
                row["time_range_end"]   = time_range[1]
                self.results.append(row)
                print(f"  {row['client']:30s}  "
                      f"MAE_global={row['mae_global']:.4f}°C  "
                      f"MAE_ft={row['mae_finetuned']:.4f}°C")

    # Add this helper function after the fedavg_aggregate() function:
    
        
    def run(self):
        """Main loop over all time-ranges."""
        self.start()

        for time_range in self.exp.all_dates_range:
            self.run_time_range(time_range)

        # Signal all clients to shut down
        self._broadcast({"type": "DONE"})

        # Save aggregated results
        results_df = pd.DataFrame(self.results)
        out_path   = os.path.join(BASE_PATH, self.exp.name,
                                  "inter_farm_results.pkl")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        results_df.to_pickle(out_path)
        print(f"\n[server] All results saved ? {out_path}")
        print(results_df.to_string(index=False))

        self._server_sock.close()
        return results_df

        
# ------------------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    server = FLServer(exp=exp_param(), model=model_param())
    server.run()

# -*- coding: utf-8 -*-
#"""
#fl_server.py  –  Central Federated Learning Server  (intra-farm mode)
#======================================================================
#Coordinates intra-farm FedAvg per farm independently — no cross-farm
#aggregation. Each farm converges to its own model, then fine-tunes
#per turbine.
#
#Architecture
#------------
#  fl_server.py          → THIS FILE   (run first)
#  fl_farm_client.py     → run once per farm (3 processes, unchanged)
#  run_experiment.py     → convenience launcher for all 4 processes (unchanged)
#
#Protocol (per time-range)
#--------------------------
#  Phase 1 – FedAvg rounds  (per farm, independently)
#    Server  → GLOBAL_MODEL(farm_weights, round)  → each farm-client
#    Clients → LOCAL_UPDATE(weights, n_data)       → server
#    Server echoes each farm's own weights back (NO cross-farm FedAvg),
#    checks per-farm early-stopping, repeats until all farms converge
#
#  Phase 2 – Fine-tuning  (after all farms converge)
#    Server  → FINETUNE(farm_final_weights)        → each farm-client
#    Clients → FT_DONE(mae_global, mae_ft)         → server
#
#  Phase 3 – Next time-range or DONE
#
#Ports
#-----
#  Server listens on  localhost:9000
#  Farm clients connect to server on 9000
#"""
#
#import os
#import sys
#import copy
#import socket
#import pickle
#import struct
#import threading
#import warnings
#import numpy as np
#import pandas as pd
#import torch
#from datetime import datetime
#
#warnings.filterwarnings("ignore")
#
## -- path wiring ---------------------------------------------------------------
#SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
#FL_LIB     = os.path.join(SCRIPT_DIR, "..", "federated_learning")
#for p in [FL_LIB, SCRIPT_DIR]:
#    if p not in sys.path:
#        sys.path.insert(0, p)
#
#from Models               import LSTM
#from utils                import logs
#from experiment_parameter import exp_param, BASE_PATH
#from model_parameter      import model_param
#
## -- config --------------------------------------------------------------------
#SERVER_HOST    = "localhost"
#SERVER_PORT    = 9005
#NUM_FARMS      = 3                     # Penmanshiel, Kelmarsh, HillOfTowie
#BUFFER_SIZE    = 4096
#DEVICE         = torch.device("cpu")
#
#
## ------------------------------------------------------------------------------
## Helpers – framed send / recv
## ------------------------------------------------------------------------------
#
#def send_msg(sock: socket.socket, obj) -> None:
#    data = pickle.dumps(obj)
#    sock.sendall(struct.pack(">I", len(data)) + data)
#
#
#def recv_msg(sock: socket.socket):
#    raw_len = _recv_exactly(sock, 4)
#    if raw_len is None:
#        return None
#    msg_len = struct.unpack(">I", raw_len)[0]
#    data    = _recv_exactly(sock, msg_len)
#    if data is None:
#        return None
#    return pickle.loads(data)
#
#
#def _recv_exactly(sock: socket.socket, n: int):
#    buf = b""
#    while len(buf) < n:
#        chunk = sock.recv(n - len(buf))
#        if not chunk:
#            return None
#        buf += chunk
#    return buf
#
#
#def state_dict_to_cpu(state_dict):
#    return {k: v.cpu() for k, v in state_dict.items()}
#
#
## ------------------------------------------------------------------------------
## Per-client connection handler (runs in a thread)
## ------------------------------------------------------------------------------
#
#class ClientHandler(threading.Thread):
#    """Handles one persistent connection to a farm-client."""
#
#    def __init__(self, conn, addr, farm_id: int,
#                 inbox: dict, inbox_lock: threading.Lock,
#                 ready_event: threading.Event):
#        super().__init__(daemon=True)
#        self.conn        = conn
#        self.addr        = addr
#        self.farm_id     = farm_id
#        self.inbox       = inbox
#        self.inbox_lock  = inbox_lock
#        self.ready_event = ready_event
#
#    def run(self):
#        try:
#            while True:
#                msg = recv_msg(self.conn)
#                if msg is None:
#                    print(f"[server] Farm {self.farm_id} disconnected.")
#                    break
#                with self.inbox_lock:
#                    self.inbox[self.farm_id] = msg
#                self.ready_event.set()
#        except Exception as e:
#            print(f"[server] Handler for farm {self.farm_id} error: {e}")
#        finally:
#            self.conn.close()
#
#
## ------------------------------------------------------------------------------
## Main Server
## ------------------------------------------------------------------------------
#
#class FLServer:
#    """
#    Intra-farm FL server.
#
#    Each farm runs FedAvg independently across its own turbines.
#    The server echoes each farm's intra-aggregated weights straight back —
#    no cross-farm FedAvg is performed.
#
#    Lifecycle per time-range:
#      1. broadcast NEW_RANGE → wait READY from all farms
#      2. For each round:
#           a. Send each farm its own current farm_model (not a shared global)
#           b. Collect LOCAL_UPDATE from each farm
#           c. Update each farm's model with its own update (no cross-farm mix)
#           d. Check per-farm early stopping independently
#           e. Stop a farm once it converges; continue others until all done
#      3. Send FINETUNE to each farm with its own converged weights
#      4. Collect FT_DONE, save per-farm results
#    """
#
#    def __init__(self, exp=None, model=None):
#        self.exp   = exp   or exp_param()
#        self.model = model or model_param()
#
#        # Sockets & threading
#        self.connections  = {}
#        self.farm_names   = {}
#        self.handlers     = {}
#        self.inbox        = {}
#        self.inbox_lock   = threading.Lock()
#        self.reply_events = {i: threading.Event() for i in range(NUM_FARMS)}
#
#        # Per-farm models (intra-farm mode: each farm has its own model)
#        self.farm_models  = {}   # farm_id → nn.Module
#
#        # Results accumulator
#        self.results = []
#
#        # Per-farm early-stopping state (reset each time-range)
#        # farm_id → {"best": float, "count": int, "best_sd": state_dict}
#        self._es = {}
#
#    # -- socket setup ----------------------------------------------------------
#
#    def start(self):
#        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
#        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
#        self._server_sock.bind((SERVER_HOST, SERVER_PORT))
#        self._server_sock.listen(NUM_FARMS)
#        print(f"[server] Listening on {SERVER_HOST}:{SERVER_PORT} – "
#              f"waiting for {NUM_FARMS} farm-clients …")
#
#        for farm_id in range(NUM_FARMS):
#            conn, addr = self._server_sock.accept()
#            hello = recv_msg(conn)
#            assert hello["type"] == "HELLO"
#            self.connections[farm_id] = conn
#            self.farm_names[farm_id]  = hello["farm_name"]
#            self.handlers[farm_id]    = ClientHandler(
#                conn, addr, farm_id,
#                self.inbox, self.inbox_lock,
#                self.reply_events[farm_id],
#            )
#            self.handlers[farm_id].start()
#            print(f"[server] Connected: farm_id={farm_id}  "
#                  f"name={hello['farm_name']}  addr={addr}")
#
#        print("[server] All farm-clients connected. Starting experiment.\n")
#
#    # -- messaging helpers -----------------------------------------------------
#
#    def _send_to(self, farm_id: int, msg):
#        send_msg(self.connections[farm_id], msg)
#
#    def _broadcast(self, msg):
#        for farm_id in self.connections:
#            send_msg(self.connections[farm_id], msg)
#
#    def _wait_reply(self, farm_id: int, expected_type: str):
#        """Block until farm_id sends a message of expected_type."""
#        while True:
#            self.reply_events[farm_id].wait()
#            self.reply_events[farm_id].clear()
#            with self.inbox_lock:
#                msg = self.inbox.get(farm_id)
#            if msg is not None and msg["type"] == expected_type:
#                return msg
#
#    def _wait_all_replies(self, expected_type: str, farm_ids=None):
#        """Block until all (or specified) farms reply with expected_type."""
#        if farm_ids is None:
#            farm_ids = list(range(NUM_FARMS))
#        return {fid: self._wait_reply(fid, expected_type) for fid in farm_ids}
#
#    # -- per-farm early stopping -----------------------------------------------
#
#    def _reset_early_stopping(self):
#        """Reset ES state for all farms."""
#        self._es = {
#            fid: {"best": None, "count": 0, "best_sd": None}
#            for fid in range(NUM_FARMS)
#        }
#
#    def _check_early_stopping_farm(self, farm_id: int, val_loss: float,
#                                   round_num: int) -> bool:
#        """
#        Per-farm early stopping. Returns True if this farm should stop.
#        """
#        patience  = self.model.patience
#        min_epoch = self.model.min_epoch
#        min_delta = self.model.earlystopping.get("min_delta", 0)
#        es        = self._es[farm_id]
#        fname     = self.farm_names[farm_id]
#
#        if es["best"] is None:
#            es["best"]    = val_loss
#            es["best_sd"] = copy.deepcopy(
#                self.farm_models[farm_id].state_dict()
#            )
#            print(f"  [ES][{fname}] round {round_num:3d}  "
#                  f"val={val_loss:.6f}  patience=0/{patience}  (init)")
#            return False
#
#        if val_loss < es["best"]:
#            es["best"]    = val_loss
#            es["count"]   = 0
#            es["best_sd"] = copy.deepcopy(
#                self.farm_models[farm_id].state_dict()
#            )
#        else:
#            if round_num >= min_epoch:
#                if es["best"] - val_loss <= min_delta:
#                    es["count"] += 1
#
#        print(f"  [ES][{fname}] round {round_num:3d}  "
#              f"val={val_loss:.6f}  best={es['best']:.6f}  "
#              f"patience={es['count']}/{patience}")
#
#        return (es["count"] >= patience and round_num >= min_epoch)
#
#    # -- core FL logic ---------------------------------------------------------
#
#    def run_time_range(self, time_range):
#        """Run the full intra-farm FL pipeline for one time window."""
#        start_str = time_range[0].split(" ")[0]
#        end_str   = time_range[1].split(" ")[0]
#        print(f"\n{'='*70}")
#        print(f"[server] Time range  {start_str}  →  {end_str}")
#        print(f"{'='*70}")
#
#        # -- reset per-farm models to fresh weights ----------------------------
#        self.farm_models = {}
#        for farm_id in range(NUM_FARMS):
#            self.model.reset_model()
#            m = self.model.model_class(**self.model.model_args)
#            m.load_state_dict(copy.deepcopy(self.model.model.state_dict()))
#            self.farm_models[farm_id] = m
#
#        self._reset_early_stopping()
#
#        # -- tell all clients which time-range to prepare ----------------------
#        self._broadcast({"type": "NEW_RANGE", "time_range": time_range})
#        ready_replies = self._wait_all_replies("READY")
#        for fid, r in ready_replies.items():
#            print(f"  [server] {self.farm_names[fid]} ready – "
#                  f"{r['n_turbines']} turbines, {r['n_data']} samples")
#
#        # -- per-farm FedAvg rounds --------------------------------------------
#        n_rounds       = self.model.n_round
#        converged      = {fid: False for fid in range(NUM_FARMS)}
#        active_farms   = list(range(NUM_FARMS))
#
#        for rnd in range(1, n_rounds + 1):
#            if not active_farms:
#                print("[server] All farms converged early.")
#                break
#
#            # Send each farm its own current model weights
#            for fid in active_farms:
#                self._send_to(fid, {
#                    "type"      : "GLOBAL_MODEL",
#                    "state_dict": state_dict_to_cpu(
#                        self.farm_models[fid].state_dict()
#                    ),
#                    "round"     : rnd,
#                })
#
#            # Collect LOCAL_UPDATE from still-active farms
#            updates = self._wait_all_replies("LOCAL_UPDATE", farm_ids=active_farms)
#
#            # Update each farm's model with its own intra-aggregated weights
#            # (no cross-farm mixing — just load what the farm sent back)
#            newly_converged = []
#            for fid, msg in updates.items():
#                self.farm_models[fid].load_state_dict(msg["state_dict"])
#
#                # Per-farm early stopping
#                if self._check_early_stopping_farm(fid, msg["val_loss"], rnd):
#                    fname = self.farm_names[fid]
#                    print(f"[server] [{fname}] Early stopping at round {rnd}.")
#                    converged[fid]    = True
#                    newly_converged.append(fid)
#
#            # Remove converged farms from active set
#            for fid in newly_converged:
#                active_farms.remove(fid)
#
#        # Restore best weights for each farm
#        for fid in range(NUM_FARMS):
#            best_sd = self._es[fid]["best_sd"]
#            if best_sd is not None:
#                self.farm_models[fid].load_state_dict(best_sd)
#                print(f"[server] [{self.farm_names[fid]}] "
#                      f"Restored best weights.")
#
#        # -- save per-farm checkpoints -----------------------------------------
#        farm_save_dirs = {}
#        for fid in range(NUM_FARMS):
#            fname    = self.farm_names[fid]
#            save_dir = os.path.join(
#                BASE_PATH, self.exp.name,
#                f"{start_str} to {end_str}",
#                f"FedAvg_intra_{fname}",
#            )
#            os.makedirs(save_dir, exist_ok=True)
#            ckpt_path = os.path.join(save_dir, f"intra_farm_model_{fname}.pth")
#            torch.save(self.farm_models[fid].state_dict(), ckpt_path)
#            farm_save_dirs[fid] = save_dir
#            print(f"[server] [{fname}] Intra-farm model saved → {ckpt_path}")
#
#        # -- Fine-tuning phase -------------------------------------------------
#        print("[server] Sending per-farm weights for per-turbine fine-tuning …")
#        for fid in range(NUM_FARMS):
#            self._send_to(fid, {
#                "type"      : "FINETUNE",
#                "state_dict": state_dict_to_cpu(
#                    self.farm_models[fid].state_dict()
#                ),
#                "save_dir"  : farm_save_dirs[fid],
#            })
#
#        ft_replies = self._wait_all_replies("FT_DONE")
#        for fid, msg in ft_replies.items():
#            for row in msg["results"]:
#                row["time_range_start"] = time_range[0]
#                row["time_range_end"]   = time_range[1]
#                self.results.append(row)
#                print(f"  {row['client']:30s}  "
#                      f"MAE_global={row['mae_global']:.4f}°C  "
#                      f"MAE_ft={row['mae_finetuned']:.4f}°C")
#
#    # -- main loop -------------------------------------------------------------
#
#    def run(self):
#        self.start()
#
#        for time_range in self.exp.all_dates_range:
#            self.run_time_range(time_range)
#
#        self._broadcast({"type": "DONE"})
#
#        results_df = pd.DataFrame(self.results)
#        out_path   = os.path.join(
#            BASE_PATH, self.exp.name, "intra_farm_results.pkl"
#        )
#        os.makedirs(os.path.dirname(out_path), exist_ok=True)
#        results_df.to_pickle(out_path)
#        print(f"\n[server] All results saved → {out_path}")
#        print(results_df.to_string(index=False))
#
#        self._server_sock.close()
#        return results_df
#
#
## ------------------------------------------------------------------------------
## Entry point
## ------------------------------------------------------------------------------
#
#if __name__ == "__main__":
#    server = FLServer(exp=exp_param(), model=model_param())
#    server.run()