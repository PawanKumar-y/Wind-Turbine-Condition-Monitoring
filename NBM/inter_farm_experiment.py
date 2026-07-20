# -*- coding: utf-8 -*-
"""
Inter-Farm Federated Learning Extension
========================================
Extends the existing local + intra-farm pipeline with inter-farm FedAvg
(cross_farm=True) and per-turbine fine-tuning, exactly as described in:

  Grataloup et al., "Wind Turbine Condition Monitoring Based on
  Intra- and Inter-Farm Federated Learning", IEEE Access 2025.

How this file fits into the existing repo
------------------------------------------
  FL-Wind-NBM/
    federated_learning/   <- unchanged (FedAvg already supports cross-farm)
    NBM/
      exp_utils.py        <- unchanged
      experiment_parameter.py  <- unchanged
      model_parameter.py  <- unchanged
      inter_farm_experiment.py  <- THIS FILE  (drop it here and run)

Run
----
  cd FL-Wind-NBM/NBM
  python inter_farm_experiment.py

What it adds on top of the original code
------------------------------------------
1. train_interfarm_fedavg()   - one global FedAvg over ALL turbines of BOTH farms
2. finetune_client()          - per-turbine fine-tuning starting from the global model
3. evaluate_mae()             - MAE on the held-out test window (denormalised, °C)
4. run_interfarm_experiment() - end-to-end loop over all (start_date, n_weeks) combos
5. Results are saved per time-range, mirroring what start_exp() does in exp_utils.py
"""

import os
import sys
import copy
import pickle
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datetime import timedelta
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")

# -- path wiring (same as exp_utils.py) ----------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FL_LIB     = os.path.join(SCRIPT_DIR, "..", "federated_learning")
for p in [FL_LIB, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from FederatedAlgorithms import FedAvg          # already handles cross-farm
from Models               import LSTM
from utils                import logs
from exp_utils            import (make_clients, PATHClass,
                                  finetuning as original_finetuning)
from experiment_parameter import exp_param, BASE_PATH
from model_parameter      import model_param

# -- device --------------------------------------------------------------------
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"[inter-farm] using device: {DEVICE}")


# ------------------------------------------------------------------------------
# 1.  CORE TRAINING FUNCTIONS
# ------------------------------------------------------------------------------

def train_interfarm_fedavg(model_obj, all_clients, Path, RESET=False, **kwargs):
    """
    Train a SINGLE global FedAvg model over all turbines from ALL farms.

    Parameters
    ----------
    model_obj  : model_param instance  (carries model_class, model_args, etc.)
    all_clients: flat list of Client objects from make_clients() – all three farms
    Path       : PATHClass instance    (cross_farm=True, algo="FedAvg", finetuned=False)
    RESET      : bool  – overwrite existing checkpoint if True
    **kwargs   : forwarded to FedAvg (e.g. n_round, earlystopping override)

    Returns
    -------
    server : trained FedAvg server  (server.global_model holds the global weights)
    """
    Path.cross_farm = True
    Path.algo       = "FedAvg"
    Path.finetuned  = False

    model_path = Path.create_full_path(is_model=True,  log=False)
    log_path   = Path.create_full_path(is_model=False, log=False)

    if os.path.isfile(model_path) and os.path.isfile(log_path) and not RESET:
        print(f"[inter-farm] Found existing global model ? {model_path}")
        server = FedAvg(
            model_class    = model_obj.model_class,
            client_list    = copy.deepcopy(all_clients),
            init_state_dict= torch.load(model_path, map_location=DEVICE),
            **model_obj.model_args,
            **kwargs,
        )
        return server

    print(f"[inter-farm] Training global inter-farm FedAvg with "
          f"{len(all_clients)} turbines …")

    server = FedAvg(
        model_class    = model_obj.model_class,
        client_list    = copy.deepcopy(all_clients),
        init_state_dict= copy.deepcopy(model_obj.model.state_dict()),
        **model_obj.model_args,
        **kwargs,
    )

    # Use the same earlystopping / evaluation_args as the original pipeline
    server.training(
        evaluation_args = model_obj.evaluation_args,
        earlystopping   = model_obj.earlystopping,
    )

    # -- persist --------------------------------------------------------------
    Path.create_full_path(is_model=False)          # creates directories
    server.logs.save(
        file_dir  = Path.path,
        file_name = Path.file_name.split(".")[0],
    )
    torch.save(server.global_model.state_dict(), model_path)
    print(f"[inter-farm] Global model saved ? {model_path}")
    torch.cuda.empty_cache()

    return server


def finetune_client_interfarm(model_obj, client, global_state_dict,
                               Path, RESET=False):
    """
    Fine-tune the global inter-farm model on a single turbine's local data.

    Parameters
    ----------
    model_obj         : model_param instance
    client            : Client object for the target turbine
    global_state_dict : OrderedDict – weights from the global inter-farm model
    Path              : PATHClass (cross_farm=True, algo="FedAvg", finetuned=True)
    RESET             : bool

    Returns
    -------
    Nothing – saves the fine-tuned model + logs to disk (mirrors finetuning() in
    exp_utils.py but always uses the inter-farm global model as starting point).
    """
    Path.cross_farm   = True
    Path.algo         = "FedAvg"
    Path.finetuned    = True
    Path.client_name  = client.name
    farm = client.name.split("_")[0]
    Path.farm = farm

    ft_model_path = Path.create_full_path(is_model=True,  log=False)
    ft_log_path   = Path.create_full_path(is_model=False, log=False)

    if os.path.isfile(ft_model_path) and os.path.isfile(ft_log_path) and not RESET:
        print(f"[inter-farm] Fine-tuned model exists ? {ft_model_path}  (skip)")
        return

    print(f"[inter-farm] Fine-tuning {client.name} from inter-farm global model …")

    # Load global weights into the client model
    client.prepare_model(
        model_obj.model_class,
        state_dict = copy.deepcopy(global_state_dict),
        verbose    = False,
        **model_obj.model_args_ft,
    )

    # Train on local data (same hyper-params as the original finetuning step)
    client.train(
        epochs     = model_obj.epochs_ft,
        batch_size = model_obj.batch_size_ft,
        lr         = model_obj.lr_ft,
        device     = model_obj.device,
        log_args   = model_obj.log_arg_client(client, model_obj.metric_ft),
    )

    # -- persist --------------------------------------------------------------
    Path.create_full_path(is_model=False)          # creates directories
    client.logs.save(
        file_dir  = Path.path,
        file_name = Path.file_name.split(".")[0],
    )
    torch.save(client.model.state_dict(), ft_model_path)
    print(f"[inter-farm] Fine-tuned model saved ? {ft_model_path}")
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------
# 2.  EVALUATION HELPER
# ------------------------------------------------------------------------------

def evaluate_mae_interfarm(model_obj, client, state_dict, farm_name):
    """
    Compute denormalised MAE (°C) on the client's held-out test set.

    Parameters
    ----------
    model_obj  : model_param
    client     : Client with _X_test / _y_test populated by make_clients()
    state_dict : OrderedDict of model weights to evaluate
    farm_name  : str  e.g. "Penmanshiel"

    Returns
    -------
    mae : float  in °C  (or np.nan if test data missing)
    """
    if client._X_test is None or len(client._X_test) == 0:
        return np.nan

    # Load weights
    model_obj.model.load_state_dict(state_dict)
    model_obj.model.to(DEVICE)
    model_obj.model.eval()

    X = client._X_test.to(DEVICE)
    with torch.no_grad():
        y_pred = model_obj.model(X).cpu().numpy().flatten()
    y_true = client._y_test.numpy().flatten()

    # Denormalise  (std × pred + 0 – only std matters for MAE)
    turbine_key = "_".join(client.name.split("_")[1:])
    norm_path   = os.path.join(
        SCRIPT_DIR, "..", "data", "data_normalisation",
        f"std_mean_normalisation_{farm_name}.pkl",
    )
    std = 1.0
    if os.path.isfile(norm_path):
        with open(norm_path, "rb") as f:
            normal = pickle.load(f)
        target_col = "Gear_bear_temp_avg"
        if turbine_key in normal and target_col in normal[turbine_key]:
            std = normal[turbine_key][target_col][1]

    mae = float(mean_absolute_error(y_true * std, y_pred * std))
    return mae


# ------------------------------------------------------------------------------
# 3.  END-TO-END EXPERIMENT LOOP
# ------------------------------------------------------------------------------

def run_interfarm_experiment(
    exp   = None,
    model = None,
    RESET = False,
):
    """
    Full inter-farm experiment loop.

    Mirrors start_exp() from exp_utils.py but adds the inter-farm FedAvg
    step (cross_farm=True) and its per-turbine fine-tuning.

    For every (start_date, n_weeks) combination the function:
      1. Loads client data via make_clients()
      2. Trains the global inter-farm FedAvg model
      3. Fine-tunes each turbine from the global model
      4. Evaluates both the global model and the fine-tuned model on the test set
      5. Appends results to a DataFrame saved as results/inter_farm_results.pkl

    Parameters
    ----------
    exp   : exp_param instance  (default: exp_param())
    model : model_param instance (default: model_param())
    RESET : bool – re-train even if checkpoints exist

    Returns
    -------
    results_df : pd.DataFrame  with columns
        [start, end, client, farm, mae_global, mae_finetuned, n_train, n_test]
    """
    if exp   is None: exp   = exp_param()
    if model is None: model = model_param()

    # -- output directory -----------------------------------------------------
    Path = PATHClass(BASE_PATH=BASE_PATH)
    exp_name = getattr(exp, "name", "Exp_InterFarm")
    Path.create_base_path(exp_name=exp_name)

    results = []

    for time_range in exp.all_dates_range:
        start_date = time_range[0].split(" ")[0]
        end_date   = time_range[1].split(" ")[0]
        print(f"\n{'='*70}")
        print(f"[inter-farm] Time range  {start_date}  ?  {end_date}")
        print(f"{'='*70}")

        # -- 1. prepare clients -----------------------------------------------
        all_clients, clients_p, clients_k, clients_e = make_clients(
            exp, time_range=time_range
        )

        # Only keep Penmanshiel + Kelmarsh  (same subset as your script)
        interfarm_clients = clients_p + clients_k + clients_e
        print(f"[inter-farm] Clients: "
              f"{len(clients_p)} Penmanshiel + {len(clients_k)} Kelmarsh "
              f"+ {len(clients_e)} HillOfTowie "
              f"= {len(interfarm_clients)} total")

        # -- 2. reset model to fresh weights ----------------------------------
        model.reset_model()

        # -- 3. set up path for this time range -------------------------------
        Path.time_range = time_range
        Path.cross_farm = True
        Path.algo       = "FedAvg"
        Path.finetuned  = False

        # -- 4. train global inter-farm model ---------------------------------
        server = train_interfarm_fedavg(
            model_obj   = model,
            all_clients = interfarm_clients,
            Path        = Path,
            RESET       = RESET,
        )
        global_state = copy.deepcopy(server.global_model.state_dict())

        # -- 5. fine-tune + evaluate each turbine -----------------------------
        for client in interfarm_clients:
            farm_name = client.name.split("_")[0]

            # -- 5a. evaluate the RAW global model (no fine-tuning) -----------
            mae_global = evaluate_mae_interfarm(
                model_obj  = model,
                client     = client,
                state_dict = global_state,
                farm_name  = farm_name,
            )

            # -- 5b. fine-tune ------------------------------------------------
            finetune_client_interfarm(
                model_obj        = model,
                client           = client,
                global_state_dict= global_state,
                Path             = Path,
                RESET            = RESET,
            )

            # -- 5c. evaluate the fine-tuned model ----------------------------
            # reload the saved fine-tuned weights
            Path.cross_farm  = True
            Path.algo        = "FedAvg"
            Path.finetuned   = True
            Path.client_name = client.name
            Path.farm        = farm_name
            ft_path = Path.create_full_path(is_model=True, log=False)

            mae_ft = np.nan
            if os.path.isfile(ft_path):
                ft_state = torch.load(ft_path, map_location=DEVICE)
                mae_ft   = evaluate_mae_interfarm(
                    model_obj  = model,
                    client     = client,
                    state_dict = ft_state,
                    farm_name  = farm_name,
                )

            n_train = len(client._X_train) if client._X_train is not None else 0
            n_test  = len(client._X_test)  if client._X_test  is not None else 0

            print(f"  {client.name:30s}  "
                  f"MAE_global={mae_global:.4f}°C   "
                  f"MAE_finetuned={mae_ft:.4f}°C   "
                  f"n_train={n_train}  n_test={n_test}")

            results.append({
                "start"        : time_range[0],
                "end"          : time_range[1],
                "client"       : client.name,
                "farm"         : farm_name,
                "cross_farm"   : True,
                "algo"         : "FedAvg",
                "mae_global"   : mae_global,
                "mae_finetuned": mae_ft,
                "n_train"      : n_train,
                "n_test"       : n_test,
            })

        torch.cuda.empty_cache()

    # -- 6. save and return results --------------------------------------------
    results_df   = pd.DataFrame(results)
    save_path    = os.path.join(BASE_PATH, exp_name, "inter_farm_results.pkl")
    results_df.to_pickle(save_path)
    print(f"\n[inter-farm] Results saved ? {save_path}")
    print(results_df.to_string(index=False))

    return results_df


# ------------------------------------------------------------------------------
# 4.  SUMMARY TABLE  (local / intra / inter comparison)
# ------------------------------------------------------------------------------

def build_comparison_table(inter_farm_results_pkl, local_intra_results_pkl=None):
    """
    Merge the inter-farm results with the existing local/intra-farm results
    (produced by create_results_dataframe() in exp_utils.py) into a single
    comparison table – like Table 2 / Table 3 in the paper.

    Parameters
    ----------
    inter_farm_results_pkl  : path to the .pkl saved by run_interfarm_experiment()
    local_intra_results_pkl : path to the .pkl saved by create_results_dataframe()
                              (optional – only inter-farm table shown if None)

    Returns
    -------
    table : pd.DataFrame
    """
    df_inter = pd.read_pickle(inter_farm_results_pkl)

    rows = []
    for farm in df_inter["farm"].unique():
        sub = df_inter[df_inter["farm"] == farm]
        rows.append({
            "Farm"                     : farm,
            "Inter-farm (global) MAE"  : sub["mae_global"].mean().round(2),
            "Inter-farm (fine-tuned) MAE": sub["mae_finetuned"].mean().round(2),
        })

    table = pd.DataFrame(rows)

    if local_intra_results_pkl is not None and os.path.isfile(local_intra_results_pkl):
        df_li = pd.read_pickle(local_intra_results_pkl)

        for idx, farm in enumerate(table["Farm"]):
            # Local
            local_mae = df_li[
                (df_li["farm"] == farm) &
                (df_li["algo"] == "Local") &
                (df_li["finetuned"] == True)
            ]["res"].mean()
            table.loc[idx, "Local MAE"] = round(local_mae, 2)

            # Intra-farm fine-tuned
            intra_mae = df_li[
                (df_li["farm"]       == farm) &
                (df_li["algo"]       == "FedAvg") &
                (df_li["cross_farm"] == False) &
                (df_li["finetuned"]  == True)
            ]["res"].mean()
            table.loc[idx, "Intra-farm (fine-tuned) MAE"] = round(intra_mae, 2)

    print("\n" + "="*60)
    print("  Learning Strategy Comparison (MAE in °C)")
    print("="*60)
    print(table.to_string(index=False))
    return table


# ------------------------------------------------------------------------------
# 5.  ENTRY POINT
# ------------------------------------------------------------------------------

if __name__ == "__main__":

    # Use the same experiment / model parameters as the original pipeline
    exp   = exp_param()
    model = model_param()

    # Run inter-farm training + fine-tuning + evaluation
    results = run_interfarm_experiment(
        exp   = exp,
        model = model,
        RESET = True,          # set True to re-train from scratch
    )

    # Optional: merge with existing local / intra-farm results for comparison
    exp_name = getattr(exp, "name", "Exp_InterFarm")
    inter_pkl = os.path.join(BASE_PATH, exp_name, "inter_farm_results.pkl")
    local_intra_pkl = os.path.join(BASE_PATH, exp_name, "results.pkl")  # adjust if different name

    build_comparison_table(
        inter_farm_results_pkl  = inter_pkl,
        local_intra_results_pkl = local_intra_pkl if os.path.isfile(local_intra_pkl) else None,
    )