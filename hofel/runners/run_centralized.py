"""Centralized-LSTM: 모든 공항 데이터 pooled, 단일 모델 학습"""
import os, sys, copy, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, ConcatDataset

_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_DIR))

from hofel.data.dataset import load_airport_data
from hofel.models.lstm import LSTMBackbone
from hofel.models.heads import SharedHead
from hofel.loss.losses import mse_loss
from hofel.utils.metrics import evaluate, val_loss
from hofel.config import Config


def run_centralized(config=None):
    if config is None:
        config = Config()

    total_epochs = config.num_rounds * config.global_epochs
    print(f'\n=== Centralized-LSTM | {total_epochs} epochs | '
          f'{len(config.airports)}개 공항 ===\n')

    all_train, val_info, test_info, test_dates, scalers = [], {}, {}, {}, {}
    for code in config.airports:
        train_ds, val_ds, test_ds, scaler = load_airport_data(code, config)
        all_train.append(train_ds)
        val_info[code]  = (val_ds, scaler)
        test_info[code] = (test_ds, scaler)
        scalers[code]   = scaler
        raw = pd.read_csv(os.path.join(config.data_dir, 'airport_data', f'{code}.csv'), parse_dates=['date'])
        test_dates[code] = raw[raw['date'] > pd.Timestamp(config.val_end)]['date'].values
        print(f'  {code}: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}')

    pooled_loader = DataLoader(
        ConcatDataset(all_train), batch_size=config.batch_size, shuffle=True, num_workers=0)

    backbone = LSTMBackbone(config.input_dim, config.hidden_dim, config.num_layers, config.dropout).to(config.device)
    head     = SharedHead(config.hidden_dim, config.pred_len).to(config.device)
    opt      = torch.optim.Adam(list(backbone.parameters()) + list(head.parameters()), lr=config.lr)

    round_rows  = []
    total_start = time.time()

    for r in range(1, config.num_rounds + 1):
        backbone.train(); head.train()
        total_l, n_b = 0.0, 0
        for _ in range(config.global_epochs):
            for x, y, d, w in pooled_loader:
                x, y, w = x.to(config.device), y.to(config.device), w.to(config.device)
                pred = head(backbone(x))
                loss = mse_loss(pred, y, sample_w=w)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head.parameters()), config.grad_clip)
                opt.step()
                total_l += loss.item(); n_b += 1
        train_loss_val = total_l / max(n_b, 1)

        v_rmse_list = []
        for code in config.airports:
            vd, scaler = val_info[code]
            v = val_loss(backbone, head, vd, config.device)
            metrics, _ = evaluate(backbone, head, vd, config, scaler, metrics_only=True)
            v_rmse_list.append(metrics.get('rmse_all', float('nan')))
            round_rows.append({'round': r, 'airport': code, 'split': 'val',
                               'train_loss': round(train_loss_val, 6), 'val_loss': round(v, 6),
                               **{k: round(val, 4) for k, val in metrics.items()}})

        avg_rmse = float(np.nanmean(v_rmse_list))
        elapsed = time.time() - total_start
        if r % 10 == 0 or r == 1:
            print(f'  [R{r:3d}] avg RMSE={avg_rmse:.1f} | {elapsed/60:.1f}분', flush=True)

    pred_dfs = []
    for code in config.airports:
        test_ds, scaler = test_info[code]
        metrics, pred_df = evaluate(backbone, head, test_ds, config, scaler, date_arr=test_dates[code])
        pred_df['airport'] = code
        pred_dfs.append(pred_df)
        round_rows.append({'round': config.num_rounds + 1, 'airport': code, 'split': 'test',
                           'train_loss': float('nan'), 'val_loss': float('nan'),
                           **{k: round(v, 4) for k, v in metrics.items()}})
        print(f'  {code}: RMSE={metrics["rmse_all"]:.1f} | RMSE_hol={metrics.get("rmse_holiday", float("nan")):.1f}')

    return round_rows, pd.concat(pred_dfs, ignore_index=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=str, default='hofel_centralized')
    args = parser.parse_args()
    config = Config()
    out_dir = os.path.join(config.output_dir, args.output)
    os.makedirs(out_dir, exist_ok=True)
    rows, pred_df = run_centralized(config)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'results.csv'), index=False)
    pred_df.to_csv(os.path.join(out_dir, 'predictions.csv'), index=False)
    test_rows = [r for r in rows if r['split'] == 'test']
    print(f'[Centralized] avg RMSE={np.mean([r["rmse_all"] for r in test_rows]):.1f}')
