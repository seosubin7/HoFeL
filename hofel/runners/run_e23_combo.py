"""
E2+E3 Combo: Attention Gate Head + Weighted FedAvg
- backbone: holiday 민감도 기반 weighted FedAvg 집계
- head: HolidayGateHead (local, attention gate)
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


class HolidayGateHead(nn.Module):
    def __init__(self, hidden_dim, pred_len, hol_dim=4):
        super().__init__()
        self.pred_len = pred_len
        self.W    = nn.Linear(hidden_dim, pred_len * 2)
        self.gate = nn.Linear(hol_dim, hidden_dim)
        self.V    = nn.Linear(hidden_dim, pred_len * 2)

    def forward(self, z, c):
        base   = self.W(z).view(-1, self.pred_len, 2)
        c_mean = c.mean(dim=1)
        gate   = torch.sigmoid(self.gate(c_mean))
        corr   = self.V(z * gate).view(-1, self.pred_len, 2)
        return base + corr


def _compute_agg_weights(airports, data_dir, train_end):
    """공항별 공휴일 민감도 기반 weighted aggregation matrix"""
    sens = {}
    for code in airports:
        df = pd.read_csv(os.path.join(data_dir, 'airport_data', f'{code}.csv'), parse_dates=['date'])
        df = df[df['date'] <= pd.Timestamp(train_end)]
        overall = df['pax_dep'].mean()
        holiday = df[df['is_holiday'] == 1]['pax_dep'].mean()
        sens[code] = holiday / (overall + 1e-8)
    sens_arr  = np.array([sens[c] for c in airports])
    sens_norm = sens_arr / (np.linalg.norm(sens_arr) + 1e-8)
    sim_mat   = np.outer(sens_norm, sens_norm)
    agg_w     = np.exp(sim_mat / 0.5)
    agg_w     = agg_w / agg_w.sum(axis=0, keepdims=True)
    return agg_w.mean(axis=1)   # (N,) 각 공항의 집계 가중치


def run_e23_combo(config=None):
    if config is None:
        config = Config()
    config.use_expanded_feats = True
    config.input_dim = 12

    airports = config.airports
    print(f'\n=== E2+E3 Combo: AttnGate + WgtFedAvg | {config.num_rounds}R ===\n')

    agg_weights = _compute_agg_weights(airports, config.data_dir, config.train_end)
    print(f'  집계 가중치: { {c: round(float(w),3) for c,w in zip(airports, agg_weights)} }')

    global_backbone = LSTMBackbone(
        config.input_dim, config.hidden_dim, config.num_layers, config.dropout
    ).to(config.device)

    loaders, val_info, test_info, test_dates, local_heads = {}, {}, {}, {}, {}
    for code in airports:
        train_ds, val_ds, test_ds, scaler = load_airport_data(code, config)
        loaders[code]     = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0)
        val_info[code]    = (val_ds, scaler)
        test_info[code]   = (test_ds, scaler)
        local_heads[code] = HolidayGateHead(config.hidden_dim, config.pred_len).to(config.device)
        raw = pd.read_csv(os.path.join(config.data_dir, 'airport_data', f'{code}.csv'), parse_dates=['date'])
        test_dates[code]  = raw[raw['date'] > pd.Timestamp(config.val_end)]['date'].values
        print(f'  {code}: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}')

    round_rows = []
    total_start = time.time()
    agg_w_tensor = torch.tensor(agg_weights, dtype=torch.float32)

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

        # Weighted FedAvg
        avg_bb = {}
        for key in local_bb_states[0]:
            stacked = torch.stack([s[key].float() for s in local_bb_states])
            w = agg_w_tensor.clone()
            while w.dim() < stacked.dim():
                w = w.unsqueeze(-1)
            avg_bb[key] = (stacked * w).sum(0)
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
