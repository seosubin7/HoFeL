# HoFeL: Holiday-Aware Residual Personalized Federated Learning

**Passenger demand forecasting for Korean regional airports**

---

## Overview

HoFeL forecasts daily passenger demand at 11 regional airports in South Korea. It uses the previous 14 days of observations to predict the next 7 days. Airports learn seasonal patterns together while each airport learns how its own demand changes around public holidays.

---

## Main Contributions

- **Shared demand forecasting** — A shared LSTM and prediction head capture patterns common to multiple airports.
- **Airport-specific personalization** — Each airport learns a local residual to account for differences in holiday travel.
- **Holiday-aware gating** — A fixed calendar weight determines when and how strongly the local residual affects the forecast.
- **Weighted training** — A weighted Huber loss emphasizes holiday periods and reduces the influence of pandemic disruptions.

---

## Framework

Each airport trains a shared model and a local residual head. After each round, the server aggregates the LSTM and shared head using FedAvg. The residual head stays at the airport.

```mermaid
flowchart TD
    X["14 days of observations"] --> L["Shared LSTM"]
    L --> S["Shared prediction head"]
    L --> R["Local residual head"]
    R --> M["Weighted residual"]
    H["Holiday gate"] --> M
    S --> A((+))
    M --> A
    A --> Y["7-day forecast"]
```

---

## Method

### Model Architecture

| Module | Function | Sharing scope |
|---|---|---|
| LSTM backbone | Encodes recent demand patterns | Shared via FedAvg |
| Shared head | Predicts baseline passenger demand | Shared via FedAvg |
| Holiday residual head | Estimates the adjustment for each airport | Local only |
| Holiday gate | Scales the adjustment by day type | Fixed by calendar |

### Prediction Formula

For airport $i$ on day $t$, the forecast is

$$\hat{y}_{t}^{(i)} = f_{\mathrm{global}}(x_t) + h_t \cdot g_i(x_t)$$

- $f_{\mathrm{global}}(x_t)$ — baseline forecast from the shared LSTM and prediction head
- $g_i(x_t)$ — holiday adjustment learned by airport $i$
- $h_t$ — calendar weight applied to the local adjustment

### Holiday Gate

| Day type | Regular | Pre-holiday | Holiday | Post-holiday |
|:---|:---:|:---:|:---:|:---:|
| Gate $h_t$ | 0 | 0.5 | 1.0 | 0.5 |

On a regular day, the model uses the shared forecast alone. On a holiday, it adds the full local adjustment. On pre- and post-holiday days, it adds half.

### Training Objective

Each airport minimizes a weighted Huber loss. Training gives more weight to pre-holiday, holiday and post-holiday samples. Observations from 2020–2021 receive a weight factor of 0.3 to reduce the influence of pandemic disruptions.

---

## Repository Structure

| Path | Contents |
|:---|:---|
| [`hofel/config.py`](hofel/config.py) | Forecast horizon, training settings and holiday weights |
| [`hofel/data/`](hofel/data/) | Dataset loading and sliding windows |
| [`hofel/models/`](hofel/models/) | LSTM backbone, shared head and local residual head |
| [`hofel/loss/`](hofel/loss/) | Weighted Huber loss and holiday gate |
| [`hofel/runners/`](hofel/runners/) | Training routines for HoFeL and the five baselines |
| [`hofel/utils/`](hofel/utils/) | RMSE, wMAPE and MAE |
| [`data/`](data/) | Airportal crawler, preprocessing scripts and holiday calendar |
| [`scripts/`](scripts/) | Experiment and plotting scripts |
| [`results/`](results/) | Evaluation tables in CSV format |

---

## Requirements

- Python 3.10+
- PyTorch 2.4.0
- CUDA 11.8 (optional)

```bash
git clone https://github.com/seosubin7/HoFeL.git
cd HoFeL
python -m pip install -r requirements.txt
```

---

## Dataset Preparation

Daily passenger arrivals and departures come from [Airportal](https://www.airportal.go.kr) and span **January 1, 2017 through December 31, 2025**. The [holiday calendar](data/calendar.csv) covers the same nine years.

### Data Collection and Preprocessing

From the repository root, run the following commands to prepare the data.

```bash
cd data
python crawler_airports.py
python preprocess.py
cd ..
```

---

## Experimental Setup

### Airports

| ICAO | Airport | Size |
|------|---------|------|
| RKTN | Daegu | Medium |
| RKTU | Cheongju | Medium |
| RKJB | Muan | Medium |
| RKNY | Yangyang | Medium |
| RKJY | Yeosu | Small |
| RKJJ | Gwangju | Small |
| RKJK | Gunsan | Small |
| RKPU | Ulsan | Small |
| RKPS | Sacheon | Small |
| RKTH | Pohang | Small |
| RKNW | Wonju | Small |

### Hyperparameters

Key hyperparameters in `hofel/config.py`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `seq_len` | 14 | input sequence length (days) |
| `pred_len` | 7 | forecast horizon (days) |
| `hidden_dim` | 32 | LSTM hidden size |
| `num_layers` | 1 | LSTM layers |
| `num_rounds` | 100 | FL communication rounds |
| `lr` | 1e-3 | learning rate |
| `h_holiday` | 1.0 | gate weight on holidays |
| `h_pre` | 0.5 | gate weight pre-holiday |
| `h_post` | 0.5 | gate weight post-holiday |
| `covid_weight` | 0.3 | loss weight for COVID period |

---

## Usage

Run all commands from the repository root.

**Train HoFeL**

```bash
python hofel/main.py
```

**Compare HoFeL with the baselines and run ablations**

```bash
python hofel/run_all.py
```

**Run individual experiments**

```bash
python scripts/run_holicluster.py
python scripts/run_ditto_hol.py
```

**Generate figures**

```bash
python scripts/plot_fig5_all.py
python scripts/plot_fig6_ablation.py
```

---

## Main Results

HoFeL achieved the lowest mean wMAPE across all days (**15.00%**) and on holidays (**15.46%**). On holidays, its wMAPE was **0.81 percentage points lower** than FedAvg’s.

| Method | All days · wMAPE (%) | All days · RMSE | Holiday · wMAPE (%) | Holiday · RMSE |
|:---|---:|---:|---:|---:|
| **HoFeL** | **15.00 ± 0.38** | **199.0 ± 0.5** | **15.46 ± 0.36** | 193.9 ± 0.8 |
| Ditto | 15.17 ± 0.16 | 202.5 ± 0.6 | 15.71 ± 0.17 | 198.2 ± 1.3 |
| FedPer | 15.25 ± 0.36 | 199.6 ± 0.3 | 15.76 ± 0.26 | **193.8 ± 0.3** |
| FedAvg | 15.75 ± 0.25 | 210.7 ± 3.2 | 16.27 ± 0.19 | 205.9 ± 3.4 |
| Centralized | 15.59 ± 0.16 | 208.3 ± 1.3 | 16.56 ± 0.46 | 207.7 ± 0.9 |
| Local Only | 17.75 ± 0.23 | 208.2 ± 1.6 | 17.99 ± 0.52 | 204.0 ± 2.1 |

*Mean ± standard deviation over 3 runs on 11 airports. Lower is better. Bold values mark the lowest mean in each column.*

[Main results](results/final_results.csv) · [Baseline comparison](results/baseline_comparison_results.csv) · [Ablation results](results/ablation_results.csv)

---

*This project is for academic research purposes.*
