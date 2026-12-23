"""
Ditto-LSTM: 글로벌 FedAvg + 공항별 로컬 모델 (proximal regularization)
Step 1: global model FedAvg 업데이트
Step 2: local model 업데이트 with loss + λ||w_local - w_global||²
추론 시 local model 사용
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
from hofel.models.heads import SharedHead
from hofel.loss.losses import mse_loss
from hofel.utils.metrics import evaluate, val_loss
from hofel.config import Config


def run_ditto(config=None):
    if config is None:
        config = Config()

    print(f'\n=== Ditto (λ={config.ditto_lambda}) | {config.num_rounds}라운드 | '
          f'{len(config.airports)}개 공항 ===\n')

    global_backbone = LSTMBackbone(
        config.input_dim, config.hidden_dim, config.num_layers, config.dropout
    ).to(config.device)
    global_head = SharedHead(config.hidden_dim, config.pred_len).to(config.device)

    loaders, val_info, test_info, test_dates = {}, {}, {}, {}
    local_backbones, local_heads = {}, {}

    for code in config.airports:
        train_ds, val_ds, test_ds, scaler = load_airport_data(code, config)
        loaders[code]         = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=0)
        val_info[code]        = (val_ds, scaler)
        test_info[code]       = (test_ds, scaler)
        local_backbones[code] = copy.deepcopy(global_backbone)
        local_heads[code]     = copy.deepcopy(global_head)
        raw = pd.read_csv(os.path.join(config.data_dir, 'airport_data', f'{code}.csv'), parse_dates=['date'])
        test_dates[code] = raw[raw['date'] > pd.Timestamp(config.val_end)]['date'].values
        print(f'  {code}: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}')

    round_rows  = []
    total_start = time.time()

    for r in range(1, config.num_rounds + 1):
        # Step 1: global FedAvg
        new_bb_states, new_hd_states = [], []
        train_losses = {}

        for code in config.airports:
            bb = copy.deepcopy(global_backbone)
            hd = copy.deepcopy(global_head)
            bb.train(); hd.train()
            opt = torch.optim.Adam(list(bb.parameters()) + list(hd.parameters()), lr=config.lr)
            total_l, n_b = 0.0, 0
            for _ in range(config.global_epochs):
                for x, y, d, w in loaders[code]:
                    x, y, w = x.to(config.device), y.to(config.device), w.to(config.device)
                    pred = hd(bb(x))
                    loss = mse_loss(pred, y, sample_w=w)
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(bb.parameters()) + list(hd.parameters()), config.grad_clip)
                    opt.step()
                    total_l += loss.item(); n_b += 1
            train_losses[code] = total_l / max(n_b, 1)
            new_bb_states.append({k: v.cpu().clone() for k, v in bb.state_dict().items()})
            new_hd_states.append({k: v.cpu().clone() for k, v in hd.state_dict().items()})

        avg_bb = copy.deepcopy(new_bb_states[0])
        avg_hd = copy.deepcopy(new_hd_states[0])
        for key in avg_bb:
            avg_bb[key] = sum(s[key].float() for s in new_bb_states) / len(new_bb_states)
        for key in avg_hd:
            avg_hd[key] = sum(s[key].float() for s in new_hd_states) / len(new_hd_states)
        global_backbone.load_state_dict(avg_bb)
        global_head.load_state_dict(avg_hd)

        # Step 2: local personalization with proximal term
        g_bb = {k: v.clone().to(config.device) for k, v in global_backbone.state_dict().items()}
        g_hd = {k: v.clone().to(config.device) for k, v in global_head.state_dict().items()}
        for code in config.airports:
            lb = local_backbones[code]
            lh = local_heads[code]
            lb.train(); lh.train()
            opt = torch.optim.Adam(list(lb.parameters()) + list(lh.parameters()), lr=config.lr)
            for _ in range(config.global_epochs):
                for x, y, d, w in loaders[code]:
                    x, y, w = x.to(config.device), y.to(config.device), w.to(config.device)
                    pred = lh(lb(x))
                    loss = mse_loss(pred, y, sample_w=w)
                    prox = sum(((p - g_bb[n]) ** 2).sum() for n, p in lb.named_parameters())
                    prox += sum(((p - g_hd[n]) ** 2).sum() for n, p in lh.named_parameters())
                    loss = loss + (config.ditto_lambda / 2.0) * prox
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(lb.parameters()) + list(lh.parameters()), config.grad_clip)
                    opt.step()

        v_rmse_list = []
        for code in config.airports:
            vd, scaler = val_info[code]
            v = val_loss(local_backbones[code], local_heads[code], vd, config.device)
            metrics, _ = evaluate(local_backbones[code], local_heads[code], vd, config, scaler, metrics_only=True)
            v_rmse_list.append(metrics.get('rmse_all', float('nan')))
            round_rows.append({'round': r, 'airport': code, 'split': 'val',
                               'train_loss': round(train_losses[code], 6), 'val_loss': round(v, 6),
                               **{k: round(val, 4) for k, val in metrics.items()}})

        avg_rmse = float(np.nanmean(v_rmse_list))

        elapsed = time.time() - total_start
        if r % 10 == 0 or r == 1:
            print(f'  [R{r:3d}] avg RMSE={avg_rmse:.1f}{elapsed/60:.1f}분', flush=True)

    pred_dfs = []
    for code in config.airports:
        test_ds, scaler = test_info[code]
        metrics, pred_df = evaluate(local_backbones[code], local_heads[code], test_ds, config, scaler, date_arr=test_dates[code])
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
    parser.add_argument('--output', type=str, default='hofel_ditto')
    args = parser.parse_args()
    config = Config()
    out_dir = os.path.join(config.output_dir, args.output)
    os.makedirs(out_dir, exist_ok=True)
    rows, pred_df = run_ditto(config)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'results.csv'), index=False)
    pred_df.to_csv(os.path.join(out_dir, 'predictions.csv'), index=False)
    test_rows = [r for r in rows if r['split'] == 'test']
    print(f'[Ditto] avg RMSE={np.mean([r["rmse_all"] for r in test_rows]):.1f}')
