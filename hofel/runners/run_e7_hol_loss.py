"""
E7: Holiday-aware Loss Weighting + AttnGate
- 공휴일 구간 샘플에 높은 손실 가중치 적용
- head: HolidayGateHead (로컬)
- backbone: FedAvg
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
from hofel.utils.metrics import evaluate
from hofel.config import Config

HOL_WEIGHT  = 3.0   # 공휴일 손실 가중치
PRE_WEIGHT  = 2.0
POST_WEIGHT = 2.0


def _build_hol_context(d, pre_w, post_w, device):
    d = d.float().to(device)
    is_pre  = ((d >= -pre_w) & (d < 0)).float()
    is_hol  = (d == 0).float()
    is_post = ((d > 0) & (d <= post_w)).float()
    d_norm  = d / (pre_w + 1.0)
    return torch.stack([is_pre, is_hol, is_post, d_norm], dim=-1)


def _weighted_mse(pred, target, d, pre_w, post_w):
    """공휴일 근접 구간에 높은 가중치 MSE"""
    w = torch.ones_like(target[..., 0])
    is_pre  = ((d >= -pre_w) & (d < 0)).float().to(target.device)
    is_hol  = (d == 0).float().to(target.device)
    is_post = ((d > 0) & (d <= post_w)).float().to(target.device)
    w = w + (PRE_WEIGHT - 1) * is_pre + (HOL_WEIGHT - 1) * is_hol + (POST_WEIGHT - 1) * is_post
    w = w.unsqueeze(-1)  # (B, pred_len, 1)
    return (w * (pred - target) ** 2).mean()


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


def run_e7_hol_loss(config=None):
    if config is None:
        config = Config()
    config.use_expanded_feats = True
    config.input_dim = 12

    airports = config.airports
    print(f'\n=== E7: AttnGate + HolLoss (w={HOL_WEIGHT}) | {config.num_rounds}R ===\n')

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

    for r in range(1, config.num_rounds + 1):
        new_bb_states = []
        train_losses  = {}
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
                    pred = hd(bb(x), c)
                    loss = _weighted_mse(pred, y, d, config.pre_window, config.post_window)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(bb.parameters()) + list(hd.parameters()), config.grad_clip)
                    opt.step()
                    total_l += loss.item(); n_b += 1
            train_losses[code] = total_l / max(n_b, 1)
            new_bb_states.append({k: v.cpu().clone() for k, v in bb.state_dict().items()})

        avg_bb = copy.deepcopy(new_bb_states[0])
        for key in avg_bb:
            avg_bb[key] = sum(s[key].float() for s in new_bb_states) / len(new_bb_states)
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
