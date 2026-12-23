"""
E3: Holiday-aware Weighted FedAvg
- 공항별 공휴일 수요 민감도(holiday sensitivity) 기반 가중 집계
- 민감도 = 공휴일 평균 수요 / 전체 평균 수요 (raw data에서 사전 계산)
- backbone 집계 시 단순 평균 대신 similarity-weighted average
- head: 로컬 유지 (HolidayEmbeddingHeadV2 D버전)
"""
import os, sys, copy, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_DIR))

from hofel.data.dataset import load_airport_data
from hofel.models.lstm import LSTMBackbone
from hofel.loss.losses import mse_loss
from hofel.utils.metrics import evaluate
from hofel.config import Config


def _build_hol_context(d, pre_w, post_w, device):
    d = d.float().to(device)
    is_pre  = ((d >= -pre_w) & (d < 0)).float()
    is_hol  = (d == 0).float()
    is_post = ((d > 0) & (d <= post_w)).float()
    d_norm  = d / (pre_w + 1.0)
    return torch.stack([is_pre, is_hol, is_post, d_norm], dim=-1)


class HolidayEmbeddingHeadLarge(nn.Module):
    def __init__(self, hidden_dim, pred_len, hol_dim=4, emb_dim=16):
        super().__init__()
        self.pred_len    = pred_len
        self.airport_emb = nn.Parameter(torch.zeros(emb_dim))
        self.W  = nn.Linear(hidden_dim, pred_len * 2)
        self.U  = nn.Linear(hol_dim, 2, bias=False)
        self.V  = nn.Linear(emb_dim, hol_dim, bias=False)
        self.V2 = nn.Linear(hol_dim, 2, bias=False)

    def forward(self, z, c):
        base     = self.W(z).view(-1, self.pred_len, 2)
        global_e = self.U(c)
        scale    = self.V2(self.V(self.airport_emb) * c)
        return base + global_e + scale


def _compute_sensitivity(airports, data_dir, train_end):
    """공항별 공휴일 수요 민감도 (공휴일 평균 / 전체 평균)"""
    sens = {}
    for code in airports:
        df = pd.read_csv(os.path.join(data_dir, 'airport_data', f'{code}.csv'), parse_dates=['date'])
        df = df[df['date'] <= pd.Timestamp(train_end)]
        overall = df['pax_dep'].mean()
        holiday = df[df['is_holiday'] == 1]['pax_dep'].mean()
        sens[code] = holiday / (overall + 1e-8)
    return sens


def run_e3_wfedavg(config=None):
    if config is None:
        config = Config()
    config.use_expanded_feats = True
    config.input_dim = 12

    airports = config.airports
    print(f'\n=== E3: Weighted FedAvg | {config.num_rounds}R ===\n')

    # 공항별 공휴일 민감도 계산 → aggregation weight
    sens = _compute_sensitivity(airports, config.data_dir, config.train_end)
    sens_arr = np.array([sens[c] for c in airports])
    # 유사도 기반 weight: 민감도가 비슷한 공항끼리 더 많이 공유
    # cosine-sim matrix → row softmax → 각 공항이 다른 공항에게 주는 weight
    sens_norm = sens_arr / (np.linalg.norm(sens_arr) + 1e-8)
    sim_mat = np.outer(sens_norm, sens_norm)  # (N, N)
    # 각 공항의 집계 weight = 자신과 유사한 공항의 weight
    agg_weights = np.exp(sim_mat / 0.5)
    agg_weights = agg_weights / agg_weights.sum(axis=0, keepdims=True)  # column-normalize
    print(f'  공항별 공휴일 민감도: { {c: round(s,3) for c,s in sens.items()} }')

    global_backbone = LSTMBackbone(
        config.input_dim, config.hidden_dim, config.num_layers, config.dropout
    ).to(config.device)

    loaders, val_info, test_info, test_dates, local_heads = {}, {}, {}, {}, {}
    for code in airports:
        train_ds, val_ds, test_ds, scaler = load_airport_data(code, config)
        loaders[code]     = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0)
        val_info[code]    = (val_ds, scaler)
        test_info[code]   = (test_ds, scaler)
        local_heads[code] = HolidayEmbeddingHeadLarge(config.hidden_dim, config.pred_len).to(config.device)
        raw = pd.read_csv(os.path.join(config.data_dir, 'airport_data', f'{code}.csv'), parse_dates=['date'])
        test_dates[code]  = raw[raw['date'] > pd.Timestamp(config.val_end)]['date'].values
        print(f'  {code}: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}')

    round_rows = []
    total_start = time.time()

    for r in range(1, config.num_rounds + 1):
        local_bb_states = []
        train_losses    = {}
        for code in airports:
            bb = copy.deepcopy(global_backbone)
            hd = local_heads[code]
            bb.train(); hd.train()
            opt = torch.optim.Adam(list(bb.parameters()) + list(hd.parameters()), lr=config.lr)
            total_l, n_b = 0.0, 0
            for _ in range(config.global_epochs):
                for x, y, d, w in loaders[code]:
                    x, y = x.to(config.device), y.to(config.device)
                    c = _build_hol_context(d, config.pre_window, config.post_window, config.device)
                    loss = mse_loss(hd(bb(x), c), y)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(bb.parameters()) + list(hd.parameters()), config.grad_clip)
                    opt.step()
                    total_l += loss.item(); n_b += 1
            train_losses[code] = total_l / max(n_b, 1)
            local_bb_states.append({k: v.cpu().clone() for k, v in bb.state_dict().items()})

        # Similarity-weighted FedAvg
        avg_bb = {}
        for key in local_bb_states[0]:
            stacked = torch.stack([s[key].float() for s in local_bb_states])  # (N, ...)
            w_tensor = torch.tensor(agg_weights.mean(axis=1), dtype=torch.float32)  # (N,)
            while w_tensor.dim() < stacked.dim():
                w_tensor = w_tensor.unsqueeze(-1)
            avg_bb[key] = (stacked * w_tensor).sum(0)
        global_backbone.load_state_dict(avg_bb)

        v_rmse_list = []
        for code in airports:
            metrics, _ = evaluate(global_backbone, local_heads[code], val_info[code][0],
                                  config, val_info[code][1], metrics_only=True,
                                  hol_context_fn=_build_hol_context)
            v_rmse_list.append(metrics.get('rmse_all', float('nan')))
            round_rows.append({'round': r, 'airport': code, 'split': 'val',
                               'train_loss': round(train_losses[code], 6),
                               **{k: round(v, 4) for k, v in metrics.items()}})

        elapsed = time.time() - total_start
        if r % 10 == 0 or r == 1:
            print(f'  [R{r:3d}] avg RMSE={np.nanmean(v_rmse_list):.1f}  {elapsed/60:.1f}분', flush=True)

    pred_dfs = []
    for code in airports:
        test_ds, scaler = test_info[code]
        metrics, pred_df = evaluate(global_backbone, local_heads[code], test_ds, config, scaler,
                                    date_arr=test_dates[code], hol_context_fn=_build_hol_context)
        pred_df['airport'] = code
        pred_dfs.append(pred_df)
        round_rows.append({'round': config.num_rounds + 1, 'airport': code, 'split': 'test',
                           **{k: round(v, 4) for k, v in metrics.items()}})
        print(f'  {code}: RMSE={metrics["rmse_all"]:.1f} | RMSE_hol={metrics.get("rmse_holiday", float("nan")):.1f}')

    return round_rows, pd.concat(pred_dfs, ignore_index=True)
