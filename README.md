# HoFeL

**Air Passenger Demand Forecasting via Federated Learning with Holiday-Aware Attention Gate**

Su Bin Seo, Hyun Sung Yang, Se Hoon Jung, Chun Bo Shim  
*Smart Media Journal*, 15(6), 142–155, 2026 · [Paper](https://doi.org/10.30693/SMJ.2026.15.6.142)

[Framework](#framework) · [Method](#method) · [Main Results](#main-results) · [Usage](#usage) · [Citation](#citation)

## Overview

HoFeL forecasts passenger demand for the next **7 days** from **14 days** of observations at 11 regional airports in South Korea. Across these airports, passenger demand rose by an average of **15.9%** on public holidays relative to the regular-day baseline. The size and timing of the increase varied by airport.

| Days from holiday | −2 | −1 | Holiday | +1 | +2 |
|:---|---:|---:|---:|---:|---:|
| Demand change | +5.1% | +8.3% | **+15.9%** | +5.3% | −0.4% |

[Full 15-day demand profile · Figure 1, p. 143](https://doi.org/10.30693/SMJ.2026.15.6.142)

## Main Contributions

- **Shared forecasting** — Airports learn recurring travel patterns through a federated LSTM.
- **Local adaptation** — Each airport adjusts the shared forecast to reflect its own holiday demand.
- **Holiday-aware attention** — Calendar context determines which features contribute to the adjustment.

## Framework

The server aggregates shared model updates using FedAvg. At each airport, the LSTM encodes the observation window. A local head uses holiday context to adjust the baseline forecast.

```mermaid
flowchart TD
    X["14 days of observations"] --> L["Shared LSTM"]
    L --> B["Baseline forecast"]
    L --> R["Gated local head"]
    C["Holiday context"] --> G["Attention gate"]
    G --> R
    R --> A((+))
    B --> A
    A --> F["7-day forecast"]
```

## Method

### Holiday-Aware Attention Gate

The model averages the daily holiday context vectors over the input window. A learned gate then assigns a weight to each dimension of the LSTM representation.

```math
\bar{c} = \frac{1}{T}\sum_{t=1}^{T} c_t, \quad g = \sigma(W_{\mathrm{gate}}\bar{c})
```

### Prediction Formula

```math
\hat{y} = Wz + V(z \odot g)
```

- $z$ is the 32-dimensional representation produced by the shared LSTM.
- $Wz$ gives the baseline forecast.
- $V(z \odot g)$ gives the airport-specific adjustment. The operator $\odot$ denotes element-wise multiplication.

The paper trains the model by minimizing mean squared error (MSE). The [repository notes](#repository-notes) document a separate fixed-gate configuration.

## Main Results

HoFeL achieved the lowest mean wMAPE overall (**14.94%**) and on holidays (**15.51%**). On holidays, its wMAPE was 0.76 percentage points lower than FedAvg’s. FedPer achieved the lowest holiday RMSE.

| Method | All days · wMAPE (%) | All days · RMSE | Holiday · wMAPE (%) | Holiday · RMSE |
|:---|---:|---:|---:|---:|
| **HoFeL** | **14.94 ± 0.32** | **199.0 ± 0.5** | **15.51 ± 0.26** | 193.9 ± 0.9 |
| Ditto | 15.17 ± 0.16 | 202.5 ± 0.6 | 15.71 ± 0.17 | 198.2 ± 1.3 |
| FedPer | 15.25 ± 0.36 | 199.5 ± 0.3 | 15.76 ± 0.26 | **193.8 ± 0.3** |
| FedAvg | 15.75 ± 0.25 | 210.7 ± 3.2 | 16.27 ± 0.19 | 205.9 ± 3.4 |
| Centralized | 15.59 ± 0.16 | 208.3 ± 1.3 | 16.56 ± 0.46 | 207.7 ± 0.9 |
| Local Only | 17.75 ± 0.23 | 208.2 ± 1.6 | 17.99 ± 0.52 | 204.0 ± 2.1 |

*Tables 5 and 7 of the paper. Values are means ± standard deviations over three runs. Lower is better. Bold values mark the lowest mean in each column.*

### Airport-Level Forecasts

[Figure 6, p. 152](https://doi.org/10.30693/SMJ.2026.15.6.142) compares observed departures with forecasts for Cheongju, Daegu and Muan in September 2024. The shaded interval marks the holiday period.

### Holiday Window Sensitivity

The study compared holiday windows of 1, 2, 3, 5 and 7 days. The selected two-day window controls how far the holiday context extends. The input history remains 14 days.

[Figure 7, p. 153](https://doi.org/10.30693/SMJ.2026.15.6.142) compares wMAPE and RMSE across all five window sizes.

## Requirements

- Python 3.10+
- PyTorch 2.4.0
- CUDA 11.8 (optional)

```bash
git clone https://github.com/seosubin7/HoFeL.git
cd HoFeL
python -m pip install -r requirements.txt
```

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

<details>
<summary><strong>Airports and ICAO codes</strong></summary>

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

</details>

## Experimental Setup

The paper reports the following training settings in Table 4.

| Parameter | Value |
|---|---|
| Airports | 11 |
| Communication rounds | 100 |
| Local epochs per round | 1 |
| Batch size | 16 |
| Input / forecast horizon | 14 / 7 days |
| LSTM hidden dimension | 32 |
| Holiday window | 2 days |
| Optimizer | Adam |
| Learning rate | 0.001 |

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

[Main results](results/final_results.csv) · [Baseline comparison](results/baseline_comparison_results.csv) · [Ablation results](results/ablation_results.csv)

## Repository Notes

The original repository README describes a fixed calendar gate and weighted Huber loss. Its reported metrics differ from the published results above. Check the configuration before comparing runs with the paper.

<details>
<summary><strong>Original repository configuration and results</strong></summary>

The original README defines the airport forecast as

```math
\hat{y}_{t}^{(i)} = f_{\mathrm{global}}(x_t) + h_t \cdot g_i(x_t)
```

The shared model supplies the baseline, and the calendar weight scales the local residual.

### Holiday Gate

| Day type | Regular | Pre-holiday | Holiday | Post-holiday |
|:---|:---:|:---:|:---:|:---:|
| Gate $h_t$ | 0 | 0.5 | 1.0 | 0.5 |

On a regular day, the model uses the shared forecast alone. On a holiday, it adds the full local adjustment. On pre- and post-holiday days, it adds half.

### Training Objective

Each airport minimizes a weighted Huber loss. Training gives more weight to pre-holiday, holiday and post-holiday samples. Observations from 2020–2021 receive a weight factor of 0.3 to reduce the influence of pandemic disruptions.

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

### Original README results

| Method | All days · wMAPE (%) | All days · RMSE | Holiday · wMAPE (%) | Holiday · RMSE |
|:---|---:|---:|---:|---:|
| **HoFeL** | **15.00 ± 0.38** | **199.0 ± 0.5** | **15.46 ± 0.36** | 193.9 ± 0.8 |
| Ditto | 15.17 ± 0.16 | 202.5 ± 0.6 | 15.71 ± 0.17 | 198.2 ± 1.3 |
| FedPer | 15.25 ± 0.36 | 199.6 ± 0.3 | 15.76 ± 0.26 | **193.8 ± 0.3** |
| FedAvg | 15.75 ± 0.25 | 210.7 ± 3.2 | 16.27 ± 0.19 | 205.9 ± 3.4 |
| Centralized | 15.59 ± 0.16 | 208.3 ± 1.3 | 16.56 ± 0.46 | 207.7 ± 0.9 |
| Local Only | 17.75 ± 0.23 | 208.2 ± 1.6 | 17.99 ± 0.52 | 204.0 ± 2.1 |

</details>

<details>
<summary><strong>Repository structure</strong></summary>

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

</details>

## Citation

```bibtex
@article{seo2026hofel,
  title   = {Air Passenger Demand Forecasting via Federated Learning with Holiday-Aware Attention Gate},
  author  = {Seo, Su Bin and Yang, Hyun Sung and Jung, Se Hoon and Sim, Chun Bo},
  journal = {Smart Media Journal},
  year    = {2026},
  volume  = {15},
  number  = {6},
  pages   = {142--155},
  doi     = {10.30693/SMJ.2026.15.6.142}
}
```

*This project is for academic research purposes.*
