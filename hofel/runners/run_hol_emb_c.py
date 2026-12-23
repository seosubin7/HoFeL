"""
Option C: HolEmb + Ditto + Holiday-weighted Loss
- A + B 결합
"""
import os, sys, copy, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_DIR))

from hofel.data.dataset import load_airport_data
from hofel.models.lstm import LSTMBackbone
from hofel.models.heads import HolidayEmbeddingHeadV2
from hofel.loss.losses import weighted_huber_loss
from hofel.utils.metrics import evaluate
from hofel.config import Config


def _build_hol_context(d, pre_w, post_w, device):
    d = d.float().to(device)
    is_pre  = ((d >= -pre_w) & (d < 0)).float()
    is_hol  = (d == 0).float()
    is_post = ((d > 0) & (d <= post_w)).float()
    d_norm  = d / (pre_w + 1.0)
    return torch.stack([is_pre, is_hol, is_post, d_norm], dim=-1)


def run_hol_emb_c(config=None):
    if config is None:
        config = Config()
    config.use_expanded_feats = True
    config.input_dim = 12

    airports = config.airports
    print(f'\n=== HolEmb+Ditto+HolLoss (C) | λ={config.ditto_lambda} | {config.num_rounds}R ===\n')

    global_backbone = LSTMBackbone(
        config.input_dim, config.hidden_dim, config.num_layers, config.dropout
    ).to(config.device)

    loaders, val_info, test_info, test_dates = {}, {}, {}, {}
    local_backbones, local_heads = {}, {}

    for code in airports:
        train_ds, val_ds, test_ds, scaler = load_airport_data(code, config)
        loaders[code]         = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0)
        val_info[code]        = (val_ds, scaler)
        test_info[code]       = (test_ds, scaler)
        local_backbones[code] = copy.deepcopy(global_backbone)
        local_heads[code]     = HolidayEmbeddingHeadV2(config.hidden_dim, config.pred_len, hol_dim=4).to(config.device)
        raw = pd.read_csv(os.path.join(config.data_dir, 'airport_data', f'{code}.csv'), parse_dates=['date'])
        test_dates[code] = raw[raw['date'] > pd.Timestamp(config.val_end)]['date'].values
        print(f'  {code}: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}')

    round_rows = []
    total_start = time.time()

    for r in range(1, config.num_rounds + 1):
        # Step 1: global backbone FedAvg with HolLoss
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
                    loss = weighted_huber_loss(hd(bb(x), c), y, d.to(config.device), config)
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

        # Step 2: Ditto local backbone + HolLoss
        g_bb = {k: v.clone().to(config.device) for k, v in global_backbone.state_dict().items()}
        for code in airports:
            lb = local_backbones[code]
            lh = local_heads[code]
            lb.train(); lh.train()
            opt = torch.optim.Adam(list(lb.parameters()) + list(lh.parameters()), lr=config.lr)
            for _ in range(config.global_epochs):
                for x, y, d, w in loaders[code]:
                    x, y = x.to(config.device), y.to(config.device)
                    c = _build_hol_context(d, config.pre_window, config.post_window, config.device)
                    loss = weighted_huber_loss(lh(lb(x), c), y, d.to(config.device), config)
                    prox = sum(((p - g_bb[n]) ** 2).sum() for n, p in lb.named_parameters())
                    loss = loss + (config.ditto_lambda / 2.0) * prox
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(lb.parameters()) + list(lh.parameters()), config.grad_clip)
                    opt.step()

        v_rmse_list = []
        for code in airports:
            vd, scaler = val_info[code]
            metrics, _ = evaluate(local_backbones[code], local_heads[code], vd, config, scaler,
                                  metrics_only=True, hol_context_fn=_build_hol_context)
            v_rmse_list.append(metrics.get('rmse_all', float('nan')))
            round_rows.append({'round': r, 'airport': code, 'split': 'val',
                               'train_loss': round(train_losses[code], 6),
                               **{k: round(val, 4) for k, val in metrics.items()}})

        elapsed = time.time() - total_start
        if r % 10 == 0 or r == 1:
            print(f'  [R{r:3d}] avg RMSE={np.nanmean(v_rmse_list):.1f}  {elapsed/60:.1f}분', flush=True)

    pred_dfs = []
    for code in airports:
        test_ds, scaler = test_info[code]
        metrics, pred_df = evaluate(local_backbones[code], local_heads[code], test_ds, config, scaler,
                                    date_arr=test_dates[code], hol_context_fn=_build_hol_context)
        pred_df['airport'] = code
        pred_dfs.append(pred_df)
        round_rows.append({'round': config.num_rounds + 1, 'airport': code, 'split': 'test',
                           'train_loss': float('nan'), 'val_loss': float('nan'),
                           **{k: round(v, 4) for k, v in metrics.items()}})
        print(f'  {code}: RMSE={metrics["rmse_all"]:.1f} | RMSE_hol={metrics.get("rmse_holiday", float("nan")):.1f}')

    return round_rows, pd.concat(pred_dfs, ignore_index=True)
