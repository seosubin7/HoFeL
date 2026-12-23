# HoFeL: Holiday-Aware Residual Personalized Federated Learning for Korean Regional Airport Demand Forecasting

HoFeL is a personalized federated learning framework for passenger demand forecasting at Korean regional airports. It explicitly models holiday-induced demand spikes through a residual prediction structure and holiday-aware gating mechanism.

## Prediction Formula

```
y_hat_t^(i) = f_global(x_t) + h_t * g_i(x_t)
```

- `f_global`: shared LSTM backbone + shared head (aggregated via FedAvg)
- `g_i`: airport-specific holiday residual head (kept local, never aggregated)
- `h_t`: fixed soft gate based on proximity to holidays (normal=0, pre=0.5, holiday=1.0, post=0.5)

## Key Features

- **Holiday-aware residual head**: each airport learns its own holiday response pattern
- **Weighted Huber loss**: up-weights pre/on/post holiday samples
- **COVID-19 down-weighting**: reduces influence of anomalous 2020-2021 data
- **Non-IID friendly**: global model captures shared seasonality; local head captures airport-specific spikes

## Project Structure

```
HoFeL/
├── hofel/                   # main package
│   ├── config.py              # all hyperparameters
│   ├── main.py                # HoFeL training entry point
│   ├── run_all.py             # run all experiments
│   ├── data/
│   │   └── dataset.py         # data loading and windowing
│   ├── models/
│   │   ├── lstm.py            # LSTM backbone
│   │   └── heads.py           # SharedHead, HolidayResidualHead
│   ├── loss/
│   │   └── losses.py          # weighted Huber loss, holiday gate
│   ├── runners/               # per-method runner scripts
│   │   ├── run_fedavg.py
│   │   ├── run_fedper.py
│   │   ├── run_ditto.py
│   │   ├── run_local.py
│   │   ├── run_centralized.py
│   │   └── run_proposed.py
│   └── utils/
│       └── metrics.py         # RMSE, wMAPE, MAE
├── data/
│   ├── calendar.csv           # Korean public holiday calendar (2017-2025)
│   ├── crawler_airports.py    # Airportal data crawler
│   ├── preprocess.py          # raw CSV -> processed CSV
│   └── archive/               # legacy crawler scripts
├── scripts/
│   ├── run_*.py               # experiment runner scripts
│   └── plot_fig*.py           # figure generation scripts
├── results/
│   ├── final_results.csv
│   ├── baseline_comparison_results.csv
│   └── ablation_results.csv
├── requirements.txt
└── README.md
```

## Airports (11 Korean domestic airports)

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

## Data

Data is sourced from [Airportal](https://www.airportal.go.kr) (Korean Airport Corporation).
Daily passenger departure/arrival counts from **2017-01-01 to 2025-12-31**.

To collect data:
```bash
cd data/
python crawler_airports.py
python preprocess.py
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**Run HoFeL (proposed method):**
```bash
python hofel/main.py
```

**Run all baselines + ablation:**
```bash
python hofel/run_all.py
```

**Run specific experiments (from project root):**
```bash
python scripts/run_holicluster.py
python scripts/run_ditto_hol.py
```

**Generate figures:**
```bash
python scripts/plot_fig5_all.py
python scripts/plot_fig6_ablation.py
```

## Model Configuration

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

## Results

Comparison on 11 Korean regional airports (3 runs, mean ± std):

| Method | wMAPE All (%) | RMSE All | wMAPE Holiday (%) | RMSE Holiday |
|--------|--------------|----------|-------------------|--------------|
| Local Only | 17.75 ± 0.23 | 208.2 ± 1.6 | 17.99 ± 0.52 | 204.0 ± 2.1 |
| Centralized | 15.59 ± 0.16 | 208.3 ± 1.3 | 16.56 ± 0.46 | 207.7 ± 0.9 |
| FedAvg | 15.75 ± 0.25 | 210.7 ± 3.2 | 16.27 ± 0.19 | 205.9 ± 3.4 |
| FedPer | 15.25 ± 0.36 | 199.6 ± 0.3 | 15.76 ± 0.26 | 193.8 ± 0.3 |
| Ditto | 15.17 ± 0.16 | 202.5 ± 0.6 | 15.71 ± 0.17 | 198.2 ± 1.3 |
| **HoFeL (ours)** | **15.00 ± 0.38** | **199.0 ± 0.5** | **15.46 ± 0.36** | **193.9 ± 0.8** |

## Requirements

- Python 3.10+
- PyTorch 2.4.0
- CUDA 11.8 (optional)
- See `requirements.txt` for full list

## License

This project is for academic research purposes.
