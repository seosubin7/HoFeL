"""
HARPeFL: Holiday-Aware Residual Personalized Federated Learning
===============================================================

예측 수식:
    ŷ_t^(i) = f_global(x_t) + h_t · g_i(x_t)

    f_global = LSTMBackbone + SharedHead  (FedAvg 집계)
    g_i      = HolidayResidualHead        (공항별 로컬, 집계 안 함)
    h_t      = fixed soft gate            (normal=0, pre=0.5, holiday=1, post=0.5)

비교 baseline:
    run_fedavg.py, run_fedper.py, run_fedprox.py,
    run_ditto.py, run_local.py, run_centralized.py
"""
import os, sys, copy, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_DIR))

from hofel.data.dataset import load_airport_data
from hofel.models.lstm import LSTMBackbone
from hofel.models.heads import SharedHead, HolidayResidualHead
from hofel.loss.losses import compute_holiday_gate, weighted_huber_loss
from hofel.utils.metrics import evaluate, val_loss
from hofel.config import Config


def run_hofel(config=None):
    if config is None:
        config = Config()

    print(f'\n=== HARPeFL | {config.num_rounds}라운드 | '
          f'{len(config.airports)}개 공항 ===\n')

    # ── 글로벌 모델 초기화 ────────────────────────────────────
    global_backbone = LSTMBackbone(
        config.input_dim, config.hidden_dim,
        config.num_layers, config.dropout
    ).to(config.device)
    global_shared_head = SharedHead(
        config.hidden_dim, config.pred_len
    ).to(config.device)

    # ── 공항별 초기화 ─────────────────────────────────────────
    loaders, val_info, test_info, test_dates = {}, {}, {}, {}
    residual_heads = {}

    for code in config.airports:
        train_ds, val_ds, test_ds, scaler = load_airport_data(code, config)
        loaders[code]   = DataLoader(
            train_ds, batch_size=config.batch_size,
            shuffle=True, num_workers=0)
        val_info[code]  = (val_ds, scaler)
        test_info[code] = (test_ds, scaler)
        residual_heads[code] = HolidayResidualHead(
            config.hidden_dim, config.pred_len, config.residual_hidden
        ).to(config.device)
        raw = pd.read_csv(
            os.path.join(config.data_dir, 'airport_data', f'{code}.csv'),
            parse_dates=['date'])
        test_dates[code] = raw[raw['date'] > pd.Timestamp(config.val_end)]['date'].values
        print(f'  {code}: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}')

    round_rows  = []
    total_start = time.time()

    for r in range(1, config.num_rounds + 1):
        # 현재 글로벌 파라미터 스냅샷
        global_bb_state = {k: v.clone() for k, v in global_backbone.state_dict().items()}
        global_sh_state = {k: v.clone() for k, v in global_shared_head.state_dict().items()}

        new_bb_states, new_sh_states = [], []
        train_losses = {}

        for code in config.airports:
            # 글로벌 파라미터 복사 (로컬 학습용)
            bb = copy.deepcopy(global_backbone)
            sh = copy.deepcopy(global_shared_head)
            rh = residual_heads[code]   # 로컬 헤드: 복사하지 않음, in-place 업데이트

            bb.train(); sh.train(); rh.train()
            opt = torch.optim.Adam(
                list(bb.parameters()) + list(sh.parameters()) + list(rh.parameters()),
                lr=config.lr)

            total_l, n_b = 0.0, 0
            for _ in range(config.global_epochs):
                for x, y, d, w in loaders[code]:
                    x = x.to(config.device)
                    y = y.to(config.device)
                    d = d.to(config.device)
                    w = w.to(config.device)

                    z    = bb(x)
                    h_t  = compute_holiday_gate(d, config)     # (B, pred_len, 1)
                    pred = sh(z) + h_t * rh(z)                 # ŷ = f_global + h_t·g_i

                    loss = weighted_huber_loss(pred, y, d, config, sample_w=w)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        list(bb.parameters()) + list(sh.parameters()) + list(rh.parameters()),
                        config.grad_clip)
                    opt.step()
                    total_l += loss.item(); n_b += 1

            train_losses[code] = total_l / max(n_b, 1)
            # backbone + shared_head만 집계 대상
            new_bb_states.append({k: v.cpu().clone() for k, v in bb.state_dict().items()})
            new_sh_states.append({k: v.cpu().clone() for k, v in sh.state_dict().items()})
            # residual_head는 이미 in-place 업데이트됨 → 저장 불필요

        # ── FedAvg: backbone + shared_head만 집계 ────────────
        avg_bb = copy.deepcopy(new_bb_states[0])
        avg_sh = copy.deepcopy(new_sh_states[0])
        for key in avg_bb:
            avg_bb[key] = sum(s[key].float() for s in new_bb_states) / len(new_bb_states)
        for key in avg_sh:
            avg_sh[key] = sum(s[key].float() for s in new_sh_states) / len(new_sh_states)
        global_backbone.load_state_dict(avg_bb)
        global_shared_head.load_state_dict(avg_sh)

        # ── Val 평가 ──────────────────────────────────────────
        print(f'\n[Round {r:3d}/{config.num_rounds}]', flush=True)
        v_rmse_list = []
        for code in config.airports:
            vd, scaler = val_info[code]
            v = val_loss(global_backbone, global_shared_head, vd,
                         config.device, residual_head=residual_heads[code], config=config)
            metrics, _ = evaluate(
                global_backbone, global_shared_head, vd, config, scaler,
                metrics_only=True, residual_head=residual_heads[code])
            v_rmse_list.append(metrics.get('rmse_all', float('nan')))
            round_rows.append({
                'round': r, 'airport': code, 'split': 'val',
                'train_loss': round(train_losses[code], 6),
                'val_loss': round(v, 6),
                **{k: round(val, 4) for k, val in metrics.items()},
            })
            print(f'  {code} | RMSE={metrics["rmse_all"]:.1f} | '
                  f'RMSE_hol={metrics.get("rmse_holiday", float("nan")):.1f} | '
                  f'wMAPE={metrics["wmape_all"]:.2f}%', flush=True)

        avg_rmse = float(np.nanmean(v_rmse_list))
        elapsed   = time.time() - total_start
        remaining = elapsed / r * (config.num_rounds - r)
        print(f'  → avg RMSE={avg_rmse:.1f} | '
              f'{elapsed/60:.1f}분 경과 | 남은 {remaining/60:.1f}분', flush=True)

    print(f'\n=== 학습 완료 ===\n')

    # ── 테스트 평가 ───────────────────────────────────────────
    pred_dfs = []
    for code in config.airports:
        test_ds, scaler = test_info[code]
        metrics, pred_df = evaluate(
            global_backbone, global_shared_head, test_ds, config, scaler,
            date_arr=test_dates[code], residual_head=residual_heads[code])
        pred_df['airport'] = code
        pred_dfs.append(pred_df)
        round_rows.append({
            'round': config.num_rounds + 1, 'airport': code, 'split': 'test',
            'train_loss': float('nan'), 'val_loss': float('nan'),
            **{k: round(v, 4) for k, v in metrics.items()},
        })
        print(f'  {code}: RMSE={metrics["rmse_all"]:.1f} | '
              f'RMSE_hol={metrics.get("rmse_holiday", float("nan")):.1f} | '
              f'wMAPE={metrics["wmape_all"]:.2f}%')

    return round_rows, pd.concat(pred_dfs, ignore_index=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds', type=int, default=None)
    parser.add_argument('--run', type=int, default=0, help='반복 실험 번호 (파일명 구분용)')
    parser.add_argument('--output', type=str, default='hofel')
    args = parser.parse_args()

    config = Config()
    if args.rounds:
        config.num_rounds = args.rounds
    out_dir = os.path.join(config.output_dir, args.output)
    os.makedirs(out_dir, exist_ok=True)

    rows, pred_df = run_hofel(config)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'run{args.run}.csv'), index=False)
    pred_df.to_csv(os.path.join(out_dir, f'run{args.run}_pred.csv'), index=False)

    test_rows = [r for r in rows if r['split'] == 'test']
    print(f'\n[HARPeFL] 평균 RMSE={np.mean([r["rmse_all"] for r in test_rows]):.1f} | '
          f'RMSE_hol={np.nanmean([r.get("rmse_holiday", float("nan")) for r in test_rows]):.1f}')
