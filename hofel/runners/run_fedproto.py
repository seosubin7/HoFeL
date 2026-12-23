"""
FedProto for Airport Demand Forecasting (Option 4)
====================================================
- 각 공항: 공휴일/일반 구간별 prototype z_hol, z_nor 추출
- 서버: prototype FedAvg 집계 → global prototypes
- 로컬 업데이트: task loss + μ * ||z - proto_global||²
- Backbone FedAvg 없음 — prototype만 공유
- Head: 공항별 로컬 (FedPer 스타일)
- 12차원 입력 (fair 비교)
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
from hofel.models.heads import LocalHead
from hofel.loss.losses import mse_loss
from hofel.utils.metrics import evaluate, val_loss
from hofel.config import Config

PROTO_MU = 0.1   # prototype regularization strength


def _extract_prototypes(backbone, loader, config):
    """공휴일/일반 구간별 평균 hidden representation 추출"""
    backbone.eval()
    z_hol, z_nor = [], []
    with torch.no_grad():
        for x, y, d, _ in loader:
            x = x.to(config.device)
            z = backbone(x)  # (B, hidden_dim)
            # 배치 내 공휴일 여부: d[:,0] == 0 (첫 예측 스텝이 공휴일)
            is_hol = (d[:, 0] == 0)
            if is_hol.any():
                z_hol.append(z[is_hol].cpu())
            if (~is_hol).any():
                z_nor.append(z[~is_hol].cpu())
    proto_hol = torch.cat(z_hol).mean(0) if z_hol else torch.zeros(config.hidden_dim)
    proto_nor = torch.cat(z_nor).mean(0) if z_nor else torch.zeros(config.hidden_dim)
    return proto_hol, proto_nor


def run_fedproto(config=None):
    if config is None:
        config = Config()

    config.use_expanded_feats = True
    config.input_dim = 12

    airports = config.airports
    print(f'\n=== FedProto | μ={PROTO_MU} | {config.num_rounds}R | '
          f'{len(airports)}개 공항 ===\n')

    # 공항별 독립 backbone + head (집계 없이 prototype만 공유)
    local_backbones, local_heads = {}, {}
    loaders, val_info, test_info, test_dates = {}, {}, {}, {}

    for code in airports:
        train_ds, val_ds, test_ds, scaler = load_airport_data(code, config)
        loaders[code]         = DataLoader(train_ds, batch_size=config.batch_size,
                                           shuffle=True, num_workers=0)
        val_info[code]        = (val_ds, scaler)
        test_info[code]       = (test_ds, scaler)
        local_backbones[code] = LSTMBackbone(
            config.input_dim, config.hidden_dim, config.num_layers, config.dropout
        ).to(config.device)
        local_heads[code] = LocalHead(config.hidden_dim, config.pred_len).to(config.device)
        raw = pd.read_csv(
            os.path.join(config.data_dir, 'airport_data', f'{code}.csv'),
            parse_dates=['date'])
        test_dates[code] = raw[raw['date'] > pd.Timestamp(config.val_end)]['date'].values
        print(f'  {code}: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}')

    # 초기 global prototype: 0벡터
    global_proto_hol = torch.zeros(config.hidden_dim).to(config.device)
    global_proto_nor = torch.zeros(config.hidden_dim).to(config.device)

    round_rows  = []
    total_start = time.time()

    for r in range(1, config.num_rounds + 1):
        # Step 1: 각 공항 로컬 학습 (prototype regularization 포함)
        local_proto_hols, local_proto_nors = [], []
        train_losses = {}

        for code in airports:
            bb = local_backbones[code]
            hd = local_heads[code]
            bb.train(); hd.train()
            opt = torch.optim.Adam(
                list(bb.parameters()) + list(hd.parameters()), lr=config.lr)
            total_l, n_b = 0.0, 0
            for _ in range(config.global_epochs):
                for x, y, d, w in loaders[code]:
                    x, y = x.to(config.device), y.to(config.device)
                    z    = bb(x)
                    pred = hd(z)
                    task_loss = mse_loss(pred, y)

                    # prototype regularization
                    is_hol = (d[:, 0] == 0).to(config.device)
                    proto_reg = torch.tensor(0.0, device=config.device)
                    if is_hol.any():
                        proto_reg = proto_reg + ((z[is_hol] - global_proto_hol) ** 2).mean()
                    if (~is_hol).any():
                        proto_reg = proto_reg + ((z[~is_hol] - global_proto_nor) ** 2).mean()

                    loss = task_loss + PROTO_MU * proto_reg
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        list(bb.parameters()) + list(hd.parameters()), config.grad_clip)
                    opt.step()
                    total_l += task_loss.item(); n_b += 1
            train_losses[code] = total_l / max(n_b, 1)

            # prototype 추출
            ph, pn = _extract_prototypes(bb, loaders[code], config)
            local_proto_hols.append(ph)
            local_proto_nors.append(pn)

        # Step 2: global prototype 집계 (FedAvg)
        global_proto_hol = torch.stack(local_proto_hols).mean(0).to(config.device)
        global_proto_nor = torch.stack(local_proto_nors).mean(0).to(config.device)

        v_rmse_list = []
        for code in airports:
            vd, scaler = val_info[code]
            metrics, _ = evaluate(local_backbones[code], local_heads[code],
                                  vd, config, scaler, metrics_only=True)
            v_rmse_list.append(metrics.get('rmse_all', float('nan')))
            round_rows.append({'round': r, 'airport': code, 'split': 'val',
                               'train_loss': round(train_losses[code], 6),
                               'val_loss': round(metrics.get('rmse_all', float('nan')), 6),
                               **{k: round(val, 4) for k, val in metrics.items()}})

        avg_rmse = float(np.nanmean(v_rmse_list))
        elapsed  = time.time() - total_start
        if r % 10 == 0 or r == 1:
            print(f'  [R{r:3d}] avg RMSE={avg_rmse:.1f}  {elapsed/60:.1f}분', flush=True)

    pred_dfs = []
    for code in airports:
        test_ds, scaler = test_info[code]
        metrics, pred_df = evaluate(local_backbones[code], local_heads[code],
                                    test_ds, config, scaler, date_arr=test_dates[code])
        pred_df['airport'] = code
        pred_dfs.append(pred_df)
        round_rows.append({'round': config.num_rounds + 1, 'airport': code, 'split': 'test',
                           'train_loss': float('nan'), 'val_loss': float('nan'),
                           **{k: round(v, 4) for k, v in metrics.items()}})
        print(f'  {code}: RMSE={metrics["rmse_all"]:.1f} | '
              f'RMSE_hol={metrics.get("rmse_holiday", float("nan")):.1f}')

    return round_rows, pd.concat(pred_dfs, ignore_index=True)
