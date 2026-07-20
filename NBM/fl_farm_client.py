# -*- coding: utf-8 -*-
"""
fl_farm_client.py  –  Farm-level FL Client
============================================
One process of this runs per farm.  It connects to fl_server.py,
loads its turbine data, participates in FedAvg rounds, and performs
per-turbine fine-tuning after convergence.

Usage
-----
  # Terminal 1 (server first):
  python fl_server.py

  # Terminal 2 – Penmanshiel:
  python fl_farm_client.py --farm Penmanshiel

  # Terminal 3 – Kelmarsh:
  python fl_farm_client.py --farm Kelmarsh

  # Terminal 4 – HillOfTowie:
  python fl_farm_client.py --farm HillOfTowie

Or use run_experiment.py to launch all four at once.

Protocol handled here
---------------------
  HELLO        → sent once on connect
  NEW_RANGE    → load data, reply READY
  GLOBAL_MODEL → local FedAvg training round, reply LOCAL_UPDATE
  FINETUNE     → per-turbine fine-tuning, reply FT_DONE
  DONE         → clean shutdown
"""

import os
import sys
import copy
import socket
import pickle
import struct
import argparse
import warnings
import numpy as np
import pickle as pkl
import torch
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")

# ── path wiring ───────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FL_LIB     = os.path.join(SCRIPT_DIR, "..", "federated_learning")
for p in [FL_LIB, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from Models               import LSTM
from exp_utils            import make_clients, PATHClass
from experiment_parameter import exp_param, BASE_PATH
from model_parameter      import model_param

# ── config ────────────────────────────────────────────────────────────────────
SERVER_HOST = "localhost"
SERVER_PORT = 9000
DEVICE      = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Farm name → experiment turbine attribute
FARM_TURBINE_ATTR = {
    "Penmanshiel" : "penmanshiel_turbine",
    "Kelmarsh"    : "kelmarsh_turbine",
    "HillOfTowie" : "hiloftowie_turbine",
}


# ══════════════════════════════════════════════════════════════════════════════
# Framed send / recv  (must match fl_server.py exactly)
# ══════════════════════════════════════════════════════════════════════════════

def send_msg(sock, obj):
    data = pickle.dumps(obj)
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_msg(sock):
    raw_len = _recv_exactly(sock, 4)
    if raw_len is None:
        return None
    msg_len = struct.unpack(">I", raw_len)[0]
    data    = _recv_exactly(sock, msg_len)
    return pickle.loads(data) if data else None


def _recv_exactly(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


# ══════════════════════════════════════════════════════════════════════════════
# MAE evaluation helper
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_mae(model_obj, client, state_dict, farm_name):
    """
    Compute denormalised MAE (°C) on client's held-out test set.
    Returns np.nan if test data is missing.
    """
    if client._X_test is None or len(client._X_test) == 0:
        return np.nan

    model_obj.model.load_state_dict(state_dict)
    model_obj.model.to(DEVICE)
    model_obj.model.eval()

    X = client._X_test.to(DEVICE)
    with torch.no_grad():
        y_pred = model_obj.model(X).cpu().numpy().flatten()
    y_true = client._y_test.numpy().flatten()

    # Denormalise
    turbine_key = "_".join(client.name.split("_")[1:])
    norm_path   = os.path.join(
        SCRIPT_DIR, "..", "data", "data_normalisation",
        f"std_mean_normalisation_{farm_name}.pkl",
    )
    std = 1.0
    if os.path.isfile(norm_path):
        with open(norm_path, "rb") as f:
            normal = pkl.load(f)
        target_col = "Gear_bear_temp_avg"
        if turbine_key in normal and target_col in normal[turbine_key]:
            std = normal[turbine_key][target_col][1]

    return float(mean_absolute_error(y_true * std, y_pred * std))


# ══════════════════════════════════════════════════════════════════════════════
# Farm Client
# ══════════════════════════════════════════════════════════════════════════════

class FarmClient:
    """
    Represents one wind farm in the federated learning system.
    Manages all turbine clients within that farm.
    """

    def __init__(self, farm_name: str, exp=None, model=None):
        assert farm_name in FARM_TURBINE_ATTR, \
            f"Unknown farm '{farm_name}'. Choose from {list(FARM_TURBINE_ATTR)}"

        self.farm_name  = farm_name
        self.exp        = exp   or exp_param()
        self.model      = model or model_param()
        self.clients    = []     # list of Client objects for this farm
        self.sock       = None

    # ── socket ────────────────────────────────────────────────────────────────

    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((SERVER_HOST, SERVER_PORT))
        print(f"[{self.farm_name}] Connected to server {SERVER_HOST}:{SERVER_PORT}")

        # Identify ourselves
        send_msg(self.sock, {"type": "HELLO", "farm_name": self.farm_name})

    # ── data preparation ──────────────────────────────────────────────────────

    def _load_clients(self, time_range):
        """Call make_clients and extract only this farm's clients."""
        all_clients, clients_p, clients_k, clients_h = make_clients(
            self.exp, time_range=time_range
        )

        farm_map = {
            "Penmanshiel" : clients_p,
            "Kelmarsh"    : clients_k,
            "HillOfTowie" : clients_h,
        }
        self.clients = farm_map[self.farm_name]
        print(f"[{self.farm_name}] Loaded {len(self.clients)} turbine clients.")

    # ── FedAvg local training round ───────────────────────────────────────────

    def _local_train_round(self, global_state_dict):
        """
        Load global weights into every turbine model, train locally,
        return aggregated local update (weighted FedAvg across turbines)
        and total data count + validation loss.
        """
        total_n   = 0
        val_losses = []

        for client in self.clients:
            # Load global weights
            client.model.load_state_dict(copy.deepcopy(global_state_dict))
            client.global_model.load_state_dict(copy.deepcopy(global_state_dict))

            # Local training
            client.train(
                verbose  = False,
                log_args = self.model.log_arg_client(client, self.model.metric),
            )
            total_n += client.n_data_train

            # Validation loss (MSE on validation set)
            client.model.eval()
            device = next(client.model.parameters()).device
            with torch.no_grad():
                val_pred = client.model(client._X_valid.to(device)).cpu()
                val_loss = float(
                    torch.nn.functional.mse_loss(
                        val_pred, client._y_valid
                    ).item()
                )
            val_losses.append((val_loss, client.n_data_train))

        # Intra-farm weighted average of validation losses
        weighted_val = sum(v * n for v, n in val_losses) / max(total_n, 1)

        # Intra-farm FedAvg: aggregate turbine weights before sending to server
        intra_state = {}
        for key in self.clients[0].model.state_dict():
            intra_state[key] = torch.sum(
                torch.stack(
                    [c.n_data_train / max(total_n, 1) *
                     c.model.state_dict()[key].float()
                     for c in self.clients],
                    dim=0,
                ),
                dim=0,
            )

        return intra_state, total_n, weighted_val

    # ── per-turbine fine-tuning ───────────────────────────────────────────────

    def _finetune_all(self, global_state_dict, save_dir):
        """
        Fine-tune the global model on each turbine's local data independently.
        Evaluates MAE before and after fine-tuning.
        Returns list of result dicts.
        """
        results = []
        os.makedirs(save_dir, exist_ok=True)

        for client in self.clients:
            # ── evaluate global model (no fine-tuning) ────────────────────────
            mae_global = evaluate_mae(
                self.model, client, global_state_dict, self.farm_name
            )

            # ── fine-tune ─────────────────────────────────────────────────────
            ft_path = os.path.join(
                save_dir,
                f"FedAvg_model_{client.name}_finetuned.pth"
            )

            if os.path.isfile(ft_path):
                print(f"[{self.farm_name}] Fine-tuned model exists → {ft_path} (skip)")
                ft_state = torch.load(ft_path, map_location=DEVICE)
            else:
                print(f"[{self.farm_name}] Fine-tuning {client.name} …")

                client.prepare_model(
                    self.model.model_class,
                    state_dict = copy.deepcopy(global_state_dict),
                    verbose    = False,
                    **self.model.model_args_ft,
                )

                client.train(
                    epochs     = self.model.epochs_ft,
                    batch_size = self.model.batch_size_ft,
                    lr         = self.model.lr_ft,
                    device     = self.model.device,
                    log_args   = self.model.log_arg_client(
                        client, self.model.metric_ft
                    ),
                )

                ft_state = client.model.state_dict()
                torch.save(ft_state, ft_path)
                print(f"[{self.farm_name}] Fine-tuned model saved → {ft_path}")

            # ── evaluate fine-tuned model ─────────────────────────────────────
            mae_ft = evaluate_mae(
                self.model, client, ft_state, self.farm_name
            )

            n_train = len(client._X_train) if client._X_train is not None else 0
            n_test  = len(client._X_test)  if client._X_test  is not None else 0

            print(f"  {client.name:30s}  "
                  f"MAE_global={mae_global:.4f}°C  "
                  f"MAE_finetuned={mae_ft:.4f}°C  "
                  f"n_train={n_train}  n_test={n_test}")

            results.append({
                "client"       : client.name,
                "farm"         : self.farm_name,
                "mae_global"   : mae_global,
                "mae_finetuned": mae_ft,
                "n_train"      : n_train,
                "n_test"       : n_test,
            })

        torch.cuda.empty_cache()
        return results

    # ── main loop ─────────────────────────────────────────────────────────────

    def run(self):
        self.connect()

        while True:
            msg = recv_msg(self.sock)
            if msg is None:
                print(f"[{self.farm_name}] Server closed connection.")
                break

            mtype = msg["type"]

            # ── NEW_RANGE: prepare data ───────────────────────────────────────
            if mtype == "NEW_RANGE":
                time_range = msg["time_range"]
                print(f"\n[{self.farm_name}] NEW_RANGE  "
                      f"{time_range[0].split()[0]} → {time_range[1].split()[0]}")

                self._load_clients(time_range)

                # Initialise model for all clients (FedAvg initialize_clients)
                self.model.reset_model()
                init_sd = copy.deepcopy(self.model.model.state_dict())
                for client in self.clients:
                    client.prepare_model(
                        self.model.model_class,
                        state_dict = copy.deepcopy(init_sd),
                        verbose    = False,
                        **self.model.model_args,
                    )
                    client.prepare_data(time_series=True)

                total_n = sum(c.n_data_train for c in self.clients)
                send_msg(self.sock, {
                    "type"      : "READY",
                    "farm_name" : self.farm_name,
                    "n_turbines": len(self.clients),
                    "n_data"    : total_n,
                })

            # ── GLOBAL_MODEL: one training round ─────────────────────────────
            elif mtype == "GLOBAL_MODEL":
                rnd         = msg["round"]
                global_sd   = msg["state_dict"]

                print(f"[{self.farm_name}] Round {rnd} – local training …",
                      end="\r")

                local_sd, n_data, val_loss = self._local_train_round(global_sd)

                send_msg(self.sock, {
                    "type"      : "LOCAL_UPDATE",
                    "state_dict": local_sd,
                    "n_data"    : n_data,
                    "val_loss"  : val_loss,
                    "farm_name" : self.farm_name,
                    "round"     : rnd,
                })

            # ── FINETUNE: per-turbine fine-tuning ─────────────────────────────
            elif mtype == "FINETUNE":
                global_sd = msg["state_dict"]
                save_dir  = msg["save_dir"]

                print(f"\n[{self.farm_name}] Starting fine-tuning phase …")
                results = self._finetune_all(global_sd, save_dir)

                send_msg(self.sock, {
                    "type"     : "FT_DONE",
                    "farm_name": self.farm_name,
                    "results"  : results,
                })

            # ── DONE: shutdown ────────────────────────────────────────────────
            elif mtype == "DONE":
                print(f"[{self.farm_name}] Received DONE. Shutting down.")
                break

            else:
                print(f"[{self.farm_name}] Unknown message type: {mtype}")

        self.sock.close()


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FL Farm Client")
    parser.add_argument(
        "--farm",
        type    = str,
        required= True,
        choices = list(FARM_TURBINE_ATTR.keys()),
        help    = "Farm name: Penmanshiel | Kelmarsh | HillOfTowie",
    )
    args = parser.parse_args()

    client = FarmClient(
        farm_name = args.farm,
        exp       = exp_param(),
        model     = model_param(),
    )
    client.run()
## -*- coding: utf-8 -*-
#"""
#fl_farm_client.py  â€“  Farm-level FL Client
#============================================
#One process of this runs per farm.  It connects to fl_server.py,
#loads its turbine data, participates in FedAvg rounds, and performs
#per-turbine fine-tuning after convergence.
#
#Usage
#-----
#  # Terminal 1 (server first):
#  python fl_server.py
#
#  # Terminal 2 â€“ Penmanshiel:
#  python fl_farm_client.py --farm Penmanshiel
#
#  # Terminal 3 â€“ Kelmarsh:
#  python fl_farm_client.py --farm Kelmarsh
#
#  # Terminal 4 â€“ HillOfTowie:
#  python fl_farm_client.py --farm HillOfTowie
#
#Or use run_experiment.py to launch all four at once.
#
#Protocol handled here
#---------------------
#  HELLO        ? sent once on connect
#  NEW_RANGE    ? load data, reply READY
#  GLOBAL_MODEL ? local FedAvg training round, reply LOCAL_UPDATE
#  FINETUNE     ? per-turbine fine-tuning, reply FT_DONE
#  DONE         ? clean shutdown
#"""
#
#import os
#import sys
#import copy
#import socket
#import pickle
#import struct
#import argparse
#import warnings
#import numpy as np
#import pickle as pkl
#import torch
#from sklearn.metrics import mean_absolute_error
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
#from exp_utils            import make_clients, PATHClass
#from experiment_parameter import exp_param, BASE_PATH
#from model_parameter      import model_param
#
## -- config --------------------------------------------------------------------
#SERVER_HOST = "localhost"
#SERVER_PORT = 9005
#DEVICE      = torch.device(f"cuda:0" if torch.cuda.is_available() else "cpu")
#
## Farm name ? experiment turbine attribute
#FARM_TURBINE_ATTR = {
#    "Penmanshiel" : "penmanshiel_turbine",
#    "Kelmarsh"    : "kelmarsh_turbine",
#    "HillOfTowie" : "hiloftowie_turbine",
#}
#
#
## ------------------------------------------------------------------------------
## Framed send / recv  (must match fl_server.py exactly)
## ------------------------------------------------------------------------------
#
#def send_msg(sock, obj):
#    data = pickle.dumps(obj)
#    sock.sendall(struct.pack(">I", len(data)) + data)
#
#
#def recv_msg(sock):
#    raw_len = _recv_exactly(sock, 4)
#    if raw_len is None:
#        return None
#    msg_len = struct.unpack(">I", raw_len)[0]
#    data    = _recv_exactly(sock, msg_len)
#    return pickle.loads(data) if data else None
#
#
#def _recv_exactly(sock, n):
#    buf = b""
#    while len(buf) < n:
#        chunk = sock.recv(n - len(buf))
#        if not chunk:
#            return None
#        buf += chunk
#    return buf
#
#def state_dict_to_cpu(state_dict):
#    return {k: v.cpu() for k, v in state_dict.items()}
## ------------------------------------------------------------------------------
## MAE evaluation helper
## ------------------------------------------------------------------------------
#
#def evaluate_mae(model_obj, client, state_dict, farm_name):
#    """
#    Compute denormalised MAE (Â°C) on client's held-out test set.
#    Returns np.nan if test data is missing.
#    """
#    if client._X_test is None or len(client._X_test) == 0:
#        return np.nan
#
#    model_obj.model.load_state_dict(state_dict)
#    model_obj.model.to(DEVICE)
#    model_obj.model.eval()
#
#    X = client._X_test.to(DEVICE)
#    with torch.no_grad():
#        y_pred = model_obj.model(X).cpu().numpy().flatten()
#    y_true = client._y_test.numpy().flatten()
#
#    # Denormalise
#    turbine_key = "_".join(client.name.split("_")[1:])
#    norm_path   = os.path.join(
#        SCRIPT_DIR, "..", "data", "data_normalisation",
#        f"std_mean_normalisation_{farm_name}.pkl",
#    )
#    std = 1.0
#    if os.path.isfile(norm_path):
#        with open(norm_path, "rb") as f:
#            normal = pkl.load(f)
#        target_col = "Gear_bear_temp_avg"
#        if turbine_key in normal and target_col in normal[turbine_key]:
#            std = normal[turbine_key][target_col][1]
#
#    return float(mean_absolute_error(y_true * std, y_pred * std))
#
#
## ------------------------------------------------------------------------------
## Farm Client
## ------------------------------------------------------------------------------
#
#class FarmClient:
#    """
#    Represents one wind farm in the federated learning system.
#    Manages all turbine clients within that farm.
#    """
#
#    def __init__(self, farm_name: str, exp=None, model=None):
#        assert farm_name in FARM_TURBINE_ATTR, \
#            f"Unknown farm '{farm_name}'. Choose from {list(FARM_TURBINE_ATTR)}"
#
#        self.farm_name  = farm_name
#        self.exp        = exp   or exp_param()
#        self.model      = model or model_param()
#        self.clients    = []     # list of Client objects for this farm
#        self.sock       = None
#
#    # -- socket ----------------------------------------------------------------
#
#    def connect(self):
#        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
#        self.sock.connect((SERVER_HOST, SERVER_PORT))
#        print(f"[{self.farm_name}] Connected to server {SERVER_HOST}:{SERVER_PORT}")
#
#        # Identify ourselves
#        send_msg(self.sock, {"type": "HELLO", "farm_name": self.farm_name})
#
#    # -- data preparation ------------------------------------------------------
#
#    def _load_clients(self, time_range):
#        """Call make_clients and extract only this farm's clients."""
#        all_clients, clients_p, clients_k, clients_h = make_clients(
#            self.exp, time_range=time_range
#        )
#
#        farm_map = {
#            "Penmanshiel" : clients_p,
#            "Kelmarsh"    : clients_k,
#            "HillOfTowie" : clients_h,
#        }
#        self.clients = farm_map[self.farm_name]
#        print(f"[{self.farm_name}] Loaded {len(self.clients)} turbine clients.")
#
#    # -- FedAvg local training round -------------------------------------------
#
#    def _local_train_round(self, global_state_dict):
#        """
#        Load global weights into every turbine model, train locally,
#        return aggregated local update (weighted FedAvg across turbines)
#        and total data count + validation loss.
#        """
#        total_n   = 0
#        val_losses = []
#
#        for client in self.clients:
#            # Load global weights
#            client.model.load_state_dict(copy.deepcopy(global_state_dict))
#            client.global_model.load_state_dict(copy.deepcopy(global_state_dict))
#
#            # Local training
#            client.train(
#                verbose  = False,
#                log_args = self.model.log_arg_client(client, self.model.metric),
#            )
#            total_n += client.n_data_train
#
#            # Validation loss (MSE on validation set)
#            client.model.eval()
#            device = next(client.model.parameters()).device
#            with torch.no_grad():
#                val_pred = client.model(client._X_valid.to(device)).cpu()
#                val_loss = float(
#                    torch.nn.functional.mse_loss(
#                        val_pred, client._y_valid
#                    ).item()
#                )
#            val_losses.append((val_loss, client.n_data_train))
#
#        # Intra-farm weighted average of validation losses
#        weighted_val = sum(v * n for v, n in val_losses) / max(total_n, 1)
#
#        # Intra-farm FedAvg: aggregate turbine weights before sending to server
#        intra_state = {}
#        for key in self.clients[0].model.state_dict():
#            intra_state[key] = torch.sum(
#                torch.stack(
#                    [c.n_data_train / max(total_n, 1) *
#                     c.model.state_dict()[key].float()
#                     for c in self.clients],
#                    dim=0,
#                ),
#                dim=0,
#            )
#
#        return state_dict_to_cpu(intra_state), total_n, weighted_val
#
#    # -- per-turbine fine-tuning -----------------------------------------------
#
#    def _finetune_all(self, global_state_dict, save_dir):
#        """
#        Fine-tune the global model on each turbine's local data independently.
#        Evaluates MAE before and after fine-tuning.
#        Returns list of result dicts.
#        """
#        results = []
#        os.makedirs(save_dir, exist_ok=True)
#
#        for client in self.clients:
#            # -- evaluate global model (no fine-tuning) ------------------------
#            mae_global = evaluate_mae(
#                self.model, client, global_state_dict, self.farm_name
#            )
#
#            # -- fine-tune -----------------------------------------------------
#            ft_path = os.path.join(
#                save_dir,
#                f"FedAvg_model_{client.name}_finetuned.pth"
#            )
#
#            if os.path.isfile(ft_path):
#                print(f"[{self.farm_name}] Fine-tuned model exists ? {ft_path} (skip)")
#                ft_state = torch.load(ft_path, map_location=DEVICE)
#            else:
#                print(f"[{self.farm_name}] Fine-tuning {client.name} â€¦")
#
#                client.prepare_model(
#                    self.model.model_class,
#                    state_dict = copy.deepcopy(global_state_dict),
#                    verbose    = False,
#                    **self.model.model_args_ft,
#                )
#
#                client.train(
#                    epochs     = self.model.epochs_ft,
#                    batch_size = self.model.batch_size_ft,
#                    lr         = self.model.lr_ft,
#                    device     = self.model.device,
#                    log_args   = self.model.log_arg_client(
#                        client, self.model.metric_ft
#                    ),
#                )
#
#                ft_state = client.model.state_dict()
#                torch.save(ft_state, ft_path)
#                print(f"[{self.farm_name}] Fine-tuned model saved ? {ft_path}")
#
#            # -- evaluate fine-tuned model -------------------------------------
#            mae_ft = evaluate_mae(
#                self.model, client, ft_state, self.farm_name
#            )
#
#            n_train = len(client._X_train) if client._X_train is not None else 0
#            n_test  = len(client._X_test)  if client._X_test  is not None else 0
#
#            print(f"  {client.name:30s}  "
#                  f"MAE_global={mae_global:.4f}Â°C  "
#                  f"MAE_finetuned={mae_ft:.4f}Â°C  "
#                  f"n_train={n_train}  n_test={n_test}")
#
#            results.append({
#                "client"       : client.name,
#                "farm"         : self.farm_name,
#                "mae_global"   : mae_global,
#                "mae_finetuned": mae_ft,
#                "n_train"      : n_train,
#                "n_test"       : n_test,
#            })
#
#        torch.cuda.empty_cache()
#        return results
#
#    # -- main loop -------------------------------------------------------------
#
#    def run(self):
#        self.connect()
#
#        while True:
#            msg = recv_msg(self.sock)
#            if msg is None:
#                print(f"[{self.farm_name}] Server closed connection.")
#                break
#
#            mtype = msg["type"]
#
#            # -- NEW_RANGE: prepare data ---------------------------------------
#            if mtype == "NEW_RANGE":
#                time_range = msg["time_range"]
#                print(f"\n[{self.farm_name}] NEW_RANGE  "
#                      f"{time_range[0].split()[0]} ? {time_range[1].split()[0]}")
#
#                self._load_clients(time_range)
#
#                # Initialise model for all clients (FedAvg initialize_clients)
#                self.model.reset_model()
#                init_sd = copy.deepcopy(self.model.model.state_dict())
#                for client in self.clients:
#                    client.prepare_model(
#                        self.model.model_class,
#                        state_dict = copy.deepcopy(init_sd),
#                        verbose    = False,
#                        **self.model.model_args,
#                    )
#                    client.prepare_data(time_series=True)
#
#                total_n = sum(c.n_data_train for c in self.clients)
#                send_msg(self.sock, {
#                    "type"      : "READY",
#                    "farm_name" : self.farm_name,
#                    "n_turbines": len(self.clients),
#                    "n_data"    : total_n,
#                })
#
#            # -- GLOBAL_MODEL: one training round -----------------------------
#            elif mtype == "GLOBAL_MODEL":
#                rnd         = msg["round"]
#                global_sd   = msg["state_dict"]
#
#                print(f"[{self.farm_name}] Round {rnd} â€“ local training â€¦",
#                      end="\r")
#
#                local_sd, n_data, val_loss = self._local_train_round(global_sd)
#
#                send_msg(self.sock, {
#                    "type"      : "LOCAL_UPDATE",
#                    "state_dict": local_sd,
#                    "n_data"    : n_data,
#                    "val_loss"  : val_loss,
#                    "farm_name" : self.farm_name,
#                    "round"     : rnd,
#                })
#
#            # -- FINETUNE: per-turbine fine-tuning -----------------------------
#            elif mtype == "FINETUNE":
#                global_sd = msg["state_dict"]
#                save_dir  = msg["save_dir"]
#
#                print(f"\n[{self.farm_name}] Starting fine-tuning phase â€¦")
#                results = self._finetune_all(global_sd, save_dir)
#
#                send_msg(self.sock, {
#                    "type"     : "FT_DONE",
#                    "farm_name": self.farm_name,
#                    "results"  : results,
#                })
#
#            # -- DONE: shutdown ------------------------------------------------
#            elif mtype == "DONE":
#                print(f"[{self.farm_name}] Received DONE. Shutting down.")
#                break
#
#            else:
#                print(f"[{self.farm_name}] Unknown message type: {mtype}")
#
#        self.sock.close()
#
#
## ------------------------------------------------------------------------------
## Entry point
## ------------------------------------------------------------------------------
#
#if __name__ == "__main__":
#    parser = argparse.ArgumentParser(description="FL Farm Client")
#    parser.add_argument(
#        "--farm",
#        type    = str,
#        required= True,
#        choices = list(FARM_TURBINE_ATTR.keys()),
#        help    = "Farm name: Penmanshiel | Kelmarsh | HillOfTowie",
#    )
#    args = parser.parse_args()
#
#    client = FarmClient(
#        farm_name = args.farm,
#        exp       = exp_param(),
#        model     = model_param(),
#    )
#    client.run()