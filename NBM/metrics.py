# -*- coding: utf-8 -*-
"""
compute_metrics.py
==================
Loads saved fine-tuned + global model checkpoints and computes
exact MAE, RMSE, R² across all turbines, time ranges, start dates.

Run on DGX:
  cd FL-Wind-NBM/NBM
  python compute_metrics.py
"""

import os
import sys
import pickle
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error

# -- path wiring ---------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FL_LIB     = os.path.join(SCRIPT_DIR, "..", "federated_learning")
for p in [FL_LIB, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_utils            import make_clients
from experiment_parameter import exp_param, BASE_PATH
from model_parameter      import model_param

DEVICE = torch.device("cpu")  # CPU is fine for inference only

# -- helpers -------------------------------------------------------------------

def get_std(farm_name, turbine_key):
    norm_path = os.path.join(
        SCRIPT_DIR, "..", "data", "data_normalisation",
        f"std_mean_normalisation_{farm_name}.pkl",
    )
    if os.path.isfile(norm_path):
        with open(norm_path, "rb") as f:
            normal = pickle.load(f)
        if turbine_key in normal and "Gear_bear_temp_avg" in normal[turbine_key]:
            return normal[turbine_key]["Gear_bear_temp_avg"][1]
    return 1.0


def run_inference(model_obj, client, state_dict, farm_name):
    """Returns y_pred, y_true (denormalized) or None if no test data."""
    if client._X_test is None or len(client._X_test) == 0:
        return None, None

    model_obj.model.load_state_dict(state_dict)
    model_obj.model.to(DEVICE)
    model_obj.model.eval()

    with torch.no_grad():
        y_pred = model_obj.model(
            client._X_test.to(DEVICE)
        ).cpu().numpy().flatten()
    y_true = client._y_test.numpy().flatten()

    turbine_key = "_".join(client.name.split("_")[1:])
    std = get_std(farm_name, turbine_key)

    return y_pred * std, y_true * std


def compute_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------

def main():
    exp   = exp_param()
    model = model_param()

    # Accumulators for global and fine-tuned
    all_global = {"mae": [], "rmse": [], "r2": []}
    all_ft     = {"mae": [], "rmse": [], "r2": []}

    for time_range in exp.all_dates_range:
        start_str = time_range[0].split(" ")[0]
        end_str   = time_range[1].split(" ")[0]

        save_dir = os.path.join(
            BASE_PATH, exp.name,
            f"{start_str} to {end_str}",
            "FedAvg_cross_farm"
        )

        global_ckpt = os.path.join(save_dir, "FedAvg_global_model.pth")
        if not os.path.isfile(global_ckpt):
            print(f"[skip] No checkpoint for {start_str} to {end_str}")
            continue

        print(f"\n{start_str} ? {end_str}")

        # Load clients (data only, no training)
        all_clients, clients_p, clients_k, clients_h = make_clients(
            exp, time_range=time_range
        )
        interfarm_clients = clients_p + clients_k + clients_h

        global_sd = torch.load(global_ckpt, map_location=DEVICE)
        model.reset_model()

        for client in interfarm_clients:
            farm_name = client.name.split("_")[0]

            # -- Global model metrics ------------------------------------------
            y_pred_g, y_true_g = run_inference(
                model, client, global_sd, farm_name
            )
            if y_pred_g is not None:
                mae  = mean_absolute_error(y_true_g, y_pred_g)
                rmse = np.sqrt(np.mean((y_true_g - y_pred_g) ** 2))
                r2   = compute_r2(y_true_g, y_pred_g)
                all_global["mae"].append(mae)
                all_global["rmse"].append(rmse)
                all_global["r2"].append(r2)

            # -- Fine-tuned model metrics --------------------------------------
            ft_path = os.path.join(
                save_dir,
                f"FedAvg_model_{client.name}_finetuned.pth"
            )
            if os.path.isfile(ft_path):
                ft_sd = torch.load(ft_path, map_location=DEVICE)
                y_pred_ft, y_true_ft = run_inference(
                    model, client, ft_sd, farm_name
                )
                if y_pred_ft is not None:
                    mae  = mean_absolute_error(y_true_ft, y_pred_ft)
                    rmse = np.sqrt(np.mean((y_true_ft - y_pred_ft) ** 2))
                    r2   = compute_r2(y_true_ft, y_pred_ft)
                    all_ft["mae"].append(mae)
                    all_ft["rmse"].append(rmse)
                    all_ft["r2"].append(r2)
                    print(f"  {client.name:30s}  "
                          f"MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")

    # -- Final averaged results ------------------------------------------------
    print("\n" + "="*60)
    print("  FINAL RESULTS (averaged across all turbines/ranges)")
    print("="*60)
    print(f"  {'Strategy':<25} {'MAE':>8} {'RMSE':>8} {'R²':>8}")
    print(f"  {'-'*49}")

    if all_global["mae"]:
        print(f"  {'HFL  No FT':<25} "
              f"{np.mean(all_global['mae']):>8.4f} "
              f"{np.mean(all_global['rmse']):>8.4f} "
              f"{np.mean(all_global['r2']):>8.4f}")

    if all_ft["mae"]:
        local_mae = 1.44  # from paper Table 2
        delta = (local_mae - np.mean(all_ft["mae"])) / local_mae * 100
        print(f"  {'HFL + FT':<25} "
              f"{np.mean(all_ft['mae']):>8.4f} "
              f"{np.mean(all_ft['rmse']):>8.4f} "
              f"{np.mean(all_ft['r2']):>8.4f}")
        print(f"\n  ? MAE vs Local: {delta:.1f}%")
    print("="*60)


if __name__ == "__main__":
    main()