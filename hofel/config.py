from dataclasses import dataclass, field
from typing import List
import os
import torch


@dataclass
class Config:
    # ── 데이터 ──────────────────────────────────────────────────
    data_dir: str = os.path.join(os.path.dirname(__file__), '..', 'data')
    airports: List[str] = field(default_factory=lambda: [
        'RKTN', 'RKTU', 'RKJB', 'RKNY',
        'RKJY', 'RKJJ', 'RKJK', 'RKPU', 'RKPS', 'RKTH', 'RKNW',
    ])
    train_end: str = '2022-12-31'
    val_end:   str = '2023-12-31'

    # ── 시계열 ──────────────────────────────────────────────────
    seq_len:   int = 14
    pred_len:  int = 7
    input_dim: int = 6      # pax_dep, pax_arr, dow, is_weekend, is_holiday, d_norm

    # ── 모델 (공통 backbone) ────────────────────────────────────
    hidden_dim:  int   = 32
    num_layers:  int   = 1
    dropout:     float = 0.1

    # ── HARPeFL 전용: 로컬 잔차 헤드 ────────────────────────────
    # residual_hidden = 0 → linear (추천 시작점)
    # residual_hidden > 0 → 해당 크기의 1-hidden MLP
    residual_hidden: int = 0

    # ── FL ──────────────────────────────────────────────────────
    num_rounds:    int   = 100
    global_epochs: int   = 1
    batch_size:    int   = 16
    lr:            float = 1e-3
    grad_clip:     float = 1.0

    # ── Ditto / FedProx 하이퍼파라미터 ─────────────────────────
    fedprox_mu:   float = 0.01
    ditto_lambda: float = 0.1

    # ── HARPeFL h_t 게이트 (fixed soft weight) ─────────────────
    pre_window:  int   = 3     # pre-holiday 범위: d ∈ [-pre_window, -1]
    post_window: int   = 3     # post-holiday 범위: d ∈ [1, post_window]
    h_normal:    float = 0.0
    h_pre:       float = 0.5
    h_holiday:   float = 1.0
    h_post:      float = 0.5

    # ── Weighted Huber loss 가중치 ──────────────────────────────
    w_normal:    float = 1.0
    w_pre:       float = 2.0
    w_holiday:   float = 3.0
    w_post:      float = 2.0
    huber_delta: float = 1.0

    # ── 평가 ────────────────────────────────────────────────────
    holiday_window_k: int = 7   # |d| <= k → holiday window sample

    # ── 코로나 구간 다운웨이팅 ─────────────────────────────────
    covid_weight: float = 0.3
    covid_start:  str   = '2020-01-01'
    covid_end:    str   = '2021-12-31'

    # ── Proposed 실험 플래그 ────────────────────────────────────
    residual_lag:            int   = 0       # 0=비활성, 7=y_{t-7} 잔차 예측
    use_oversampling:        bool  = False   # holiday-related 샘플 oversampling
    holiday_oversample_mult: float = 2.0    # oversampling 배수
    use_expanded_feats:      bool  = False   # holiday feature 확장 (run_len 등)
    use_mlp_head:            bool  = False   # local head linear→small MLP
    head_mlp_hidden:         int   = 16     # MLP 중간 hidden 크기
    # best model selection: 0.0=rmse_all only, >0=0.7*rmse_all + 0.3*rmse_holiday
    val_holiday_alpha:       float = 0.0

    # ── 기타 ────────────────────────────────────────────────────
    device:     str = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir: str = os.path.join(os.path.dirname(__file__), '..', 'outputs')
