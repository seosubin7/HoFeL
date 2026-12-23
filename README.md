HoFeL
Air Passenger Demand Forecasting via Federated Learning with Holiday-Aware Attention Gate

Su Bin Seo, Hyun Sung Yang, Se Hoon Jung, Chun Bo Shim
Smart Media Journal, 15(6), 142–155, 2026 · Paper

Framework · Method · Main Results · Usage · Citation
Overview
HoFeL forecasts passenger demand for the next 7 days from 14 days of observations at 11 regional airports in South Korea. Across these airports, passenger demand rose by an average of 15.9% on public holidays relative to the regular-day baseline. The size and timing of the increase varied by airport.
<p align="center">
  <img src="assets/hofel/holiday-demand.png" width="555" alt="Average demand change from seven days before to seven days after a public holiday. Demand peaks at +15.9% on the holiday.">
  <br>
  <em>Figure 1 from the paper · Passenger demand relative to the holiday date.</em>
</p>Main Contributions
- Shared forecasting — Airports learn recurring travel patterns through a federated LSTM.
- Local adaptation — Each airport adjusts the shared forecast to reflect its own holiday demand.
- Holiday-aware attention — Calendar context determines which features contribute to the adjustment.
Framework
The server aggregates shared model updates using FedAvg. At each airport, the LSTM encodes the observation window. A local head uses holiday context to adjust the baseline forecast.
<p align="center">
  <img src="assets/hofel/framework.png" width="930" alt="The shared LSTM feeds a baseline forecast and a local branch. The local branch gates the representation using holiday context and adds its output to the baseline.">
  <br>
  <em>HoFeL architecture · Illustration based on Equations 2–5 of the paper.</em>
</p>Method
Holiday-Aware Attention Gate
The model averages the daily holiday context vectors over the input window. A learned gate then assigns a weight to each dimension of the LSTM representation.

\(\bar{c} = \frac{1}{T}\sum_{t=1}^{T} c_t, \qquad g = \sigma(W_{\mathrm{gate}}\bar{c})\)
Prediction Formula
\(\hat{y} = Wz + V(z \odot g)\)
- $z$ is the 32-dimensional representation produced by the shared LSTM.
- $Wz$ gives the baseline forecast.
- $V(z \odot g)$ gives the airport-specific adjustment. The operator $\odot$ denotes element-wise multiplication.
The paper trains the model by minimizing mean squared error (MSE). The repository notes document a separate fixed-gate configuration.
Main Results
HoFeL achieved the lowest mean wMAPE overall (14.94%) and on holidays (15.51%). On holidays, its wMAPE was 0.76 percentage points lower than FedAvg’s. FedPer achieved the lowest holiday RMSE.
Method	All days · wMAPE (%)	All days · RMSE	Holiday · wMAPE (%)	Holiday · RMSE
HoFeL	14.94 ± 0.32	199.0 ± 0.5	15.51 ± 0.26	193.9 ± 0.9
Ditto	15.17 ± 0.16	202.5 ± 0.6	15.71 ± 0.17	198.2 ± 1.3
FedPer	15.25 ± 0.36	199.5 ± 0.3	15.76 ± 0.26	193.8 ± 0.3
FedAvg	15.75 ± 0.25	210.7 ± 3.2	16.27 ± 0.19	205.9 ± 3.4
Centralized	15.59 ± 0.16	208.3 ± 1.3	16.56 ± 0.46	207.7 ± 0.9
Local Only	17.75 ± 0.23	208.2 ± 1.6	17.99 ± 0.52	204.0 ± 2.1
Tables 5 and 7 of the paper. Values are means ± standard deviations over three runs. Lower is better. Bold values mark the lowest mean in each column.
Airport-Level Forecasts
<p align="center">
  <img src="assets/hofel/forecasts.png" width="960" alt="Actual and predicted departures at Cheongju, Daegu and Muan in September 2024. HoFeL is green and observed departures are gray.">
  <br>
  <em>Figure 6 from the paper · Daily departures at Cheongju, Daegu and Muan. The shaded interval marks the holiday period.</em>
</p>Holiday Window Sensitivity
The study compared holiday windows of 1, 2, 3, 5 and 7 days. The selected two-day window controls how far the holiday context extends. The input history remains 14 days.
<p align="center">
  <img src="assets/hofel/window-size.png" width="590" alt="Four bar charts compare wMAPE and RMSE for five holiday window sizes. Green bars indicate the selected two-day window.">
  <br>
  <em>Figure 7 from the paper · Effect of holiday window size on forecast error.</em>
</p>Requirements
- Python 3.10+
- PyTorch 2.4.0
- CUDA 11.8 (optional)
git clone https://github.com/seosubin7/HoFeL.git
cd HoFeL
python -m pip install -r requirements.txt
Dataset Preparation
Daily passenger arrivals and departures come from Airportal and span January 1, 2017 through December 31, 2025. The [holiday calendar](data/calendar.csv) covers the same nine years.
Data Collection and Preprocessing
From the repository root, run the following commands to prepare the data.
cd data
python crawler_airports.py
python preprocess.py
cd ..
<details>
<summary><strong>Airports and ICAO codes</strong></summary>ICAO	Airport	Size
RKTN	Daegu	Medium
RKTU	Cheongju	Medium
RKJB	Muan	Medium
RKNY	Yangyang	Medium
RKJY	Yeosu	Small
RKJJ	Gwangju	Small
RKJK	Gunsan	Small
RKPU	Ulsan	Small
RKPS	Sacheon	Small
RKTH	Pohang	Small
RKNW	Wonju	Small
</details>Experimental Setup
The paper reports the following training settings in Table 4.
Parameter	Value
Airports	11
Communication rounds	100
Local epochs per round	1
Batch size	16
Input / forecast horizon	14 / 7 days
LSTM hidden dimension	32
Holiday window	2 days
Optimizer	Adam
Learning rate	0.001
Usage
Run all commands from the repository root.

Train HoFeL
python hofel/main.py
Compare HoFeL with the baselines and run ablations
python hofel/run_all.py
Run individual experiments
python scripts/run_holicluster.py
python scripts/run_ditto_hol.py
Generate figures
python scripts/plot_fig5_all.py
python scripts/plot_fig6_ablation.py
[Main results](results/final_results.csv) · [Baseline comparison](results/baseline_comparison_results.csv) · [Ablation results](results/ablation_results.csv)
Repository Notes
The original repository README describes a fixed calendar gate and weighted Huber loss. Its reported metrics differ from the published results above. Check the configuration before comparing runs with the paper.
<details>
<summary><strong>Original repository configuration and results</strong></summary>
The original README defines the airport forecast as

\(\hat{y}_{t}^{(i)} = f_{\mathrm{global}}(x_t) + h_t \cdot g_i(x_t)\)

The shared model supplies the baseline, and the calendar weight scales the local residual.
Holiday Gate
| Day type | Regular | Pre-holiday | Holiday | Post-holiday |
|:
Hyperparameters
Key hyperparameters in hofel/config.py:

| Parameter | Value | Description |
|
Original README results
Method	All days · wMAPE (%)	All days · RMSE	Holiday · wMAPE (%)	Holiday · RMSE
HoFeL	15.00 ± 0.38	199.0 ± 0.5	15.46 ± 0.36	193.9 ± 0.8
Ditto	15.17 ± 0.16	202.5 ± 0.6	15.71 ± 0.17	198.2 ± 1.3
FedPer	15.25 ± 0.36	199.6 ± 0.3	15.76 ± 0.26	193.8 ± 0.3
FedAvg	15.75 ± 0.25	210.7 ± 3.2	16.27 ± 0.19	205.9 ± 3.4
Centralized	15.59 ± 0.16	208.3 ± 1.3	16.56 ± 0.46	207.7 ± 0.9
Local Only	17.75 ± 0.23	208.2 ± 1.6	17.99 ± 0.52	204.0 ± 2.1
</details><details>
<summary><strong>Repository structure</strong></summary>| Path | Contents |
|:
</details>Citation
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
This project is for academic research purposes.
