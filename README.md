## Overview

This repository implements the methodology proposed in the IEEE Access paper **"Wind Turbine Condition Monitoring Based on Intra- and Inter-Farm Federated Learning"**. The project develops LSTM-based Normal Behavior Models (NBMs) for wind turbine condition monitoring using SCADA data and evaluates both local and federated learning approaches.

# Federated Learning for Wind Turbine Condition Monitoring

A hierarchical federated learning (HFL) framework for wind turbine condition monitoring, using LSTM-based Normal Behaviour Models (NBMs) to predict gear-bearing temperatures from SCADA data across multiple wind farms — without centralizing raw operational data.

## Overview

Wind turbine components degrade under highly site-specific conditions (climate, terrain, turbine model), making it hard for any single farm to train a robust condition-monitoring model on its own data. This project uses **federated learning** to let multiple wind farms collaboratively train shared Normal Behaviour Models, exchanging only model updates — never raw SCADA data — then compares this against fully local (per-farm) training.

An NBM learns to predict a healthy turbine's expected gear-bearing temperature from operating conditions. Large deviations between the predicted and actual temperature signal potential anomalies or incipient faults.

## Data

SCADA data from three wind farms:

| Farm | Turbines |
|---|---|
| Penmanshiel | multiple WTs |
| Kelmarsh | multiple WTs |
| Hill of Towie | multiple WTs |

(12 turbines total across all three sites.) Penmanshiel and Kelmarsh data are publicly available; the Hill of Towie dataset was sourced directly from the wind farm operator.

**Preprocessing pipeline** (`data/`):
- Curtailment period removal
- Missing value interpolation
- Cyclic encoding of wind direction
- Z-score normalization
- Sliding windows of 144 timesteps

## Model

LSTM architecture: `16 → 64 → 64 → 32 → 1`

Input: operating condition features (wind speed, ambient temperature, power output, etc.)
Output: predicted gear-bearing temperature

## Federated Setup

- **Aggregation:** FedAvg (client updates averaged at a central server)
- **Architecture:** Socket-based client-server (`FLServer.py`, `FLInterClient.py`) run on a shared GPU node
- **Training regimes compared:**
  - **Local** — each turbine/farm trains independently
  - **FedAvg (intra-farm)** — federated averaging across turbines within a single farm
  - **FedAvg (cross-farm)** — federated averaging across all three farms, with optional per-farm fine-tuning
- **Current extension:** federated transfer learning (FTL) to handle feature heterogeneity across sites with differing sensor sets

## Repository Structure

```
FL-Wind-NBM/
├── federated_learning/     # Core FL algorithms
│   ├── Client.py
│   ├── FederatedAlgorithms.py
│   ├── Models.py
│   └── utils.py
├── NBM/                     # Normal Behaviour Model experiments
│   ├── exp_utils.py
│   ├── experiment.ipynb
│   ├── experiment_data.ipynb
│   ├── experiment_parameter.py
│   ├── experiment_result_analysis.ipynb
│   ├── fl_server.py
│   ├── fl_farm_client.py
│   └── inter_farm_experiment.py
├── data/                    # Data loading & preprocessing
│   ├── load_data.py
│   ├── process.py
│   └── Data.py
├── img/                     # Result figures (cold-start curves, seasonality, etc.)
├── .gitignore
├── requirements.txt
└── README.md
```

> Raw/processed farm data, experiment result checkpoints (`.pth`), and training logs (`.pkl`) are excluded via `.gitignore` — see below to reproduce them.

## Key Results

- Federated (cross-farm) models show faster cold-start convergence than local models when adapting to a new turbine
- Seasonal patterns significantly affect NBM prediction accuracy across farms
- Ablation studies quantify the contribution of cross-farm vs. intra-farm aggregation

See `img/` for figures including cold-start speedup curves, farm seasonality plots, and cross-farm comparison charts.

## Setup

```bash
git clone <repo-url>
cd FL-Wind-NBM
pip install -r requirements.txt
```

Data is not included in this repository. Download instructions are in `data/WGET_Kelmarsh.txt` and `data/WGET_Penmanshiel.txt`; Hill of Towie data must be requested directly.

## Running Experiments

```bash
# Start the FL server
python NBM/fl_server.py

# Start farm clients (one per farm)
python NBM/fl_farm_client.py --farm kelmarsh
python NBM/fl_farm_client.py --farm penmanshiel
python NBM/fl_farm_client.py --farm hilloftowie
```

See `NBM/experiment.ipynb` for end-to-end experiment configuration and `NBM/experiment_result_analysis.ipynb` for result visualization.

## Status

Actively being extended into federated transfer learning (FTL) to address feature heterogeneity across wind farm sites with differing sensor configurations.

## Author

Pawan Kumar Y, Shubham Singh, Nikhilesh - SASTRA University

## References

1. Grataloup, A., Jonas, S., & Meyer, A. (2025). *Wind Turbine Condition Monitoring Based on Intra- and Inter-Farm Federated Learning*. IEEE Access. https://doi.org/10.1109/ACCESS.2025.3599360