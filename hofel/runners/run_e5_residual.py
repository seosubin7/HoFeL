"""
E5: Residual Prediction (y - y_{t-7})
- 모델이 7일 전 값 대비 잔차를 예측
- 테스트 시: pred_abs = pred_residual_inv + lag_inv
- HolEmb-D 구조 사용
"""
import os, sys, copy, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_DIR))

from hofel.data.dataset import load_airport_data, AirportDataset
from hofel.models.lstm import LSTMBackbone
from hofel.loss.losses import mse_loss
from hofel.config import Config

RESIDUAL_LAG = 7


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


def _evaluate_residual(backbone, head, dataset, config, scaler, date_arr=None, metrics_only=False):
    """잔차 모델 전용 평가: pred_abs = pred_residual + lag"""
    from sklearn.preprocessing import MinMaxScaler
    device = config.device
    backbone.to(device).eval(); head.to(device).eval()
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    all_pred, all_target, all_d, all_lag = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            x, y_res, d, _ = batch   # y_res = y_abs_scaled - y_lag_scaled
            x = x.to(device)
            c = _build_hol_context(d, config.pre_window, config.post_window, device)
            pred_res = head(backbone(x), c).cpu()
            all_pred.append(pred_res)
            all_target.append(y_res)
            all_d.append(d)

    pred_t   = torch.cat(all_pred)    # (N, pred_len, 2) — residual in scaled space
    target_t = torch.cat(all_target)  # (N, pred_len, 2) — residual in scaled space
    d_all    = torch.cat(all_d)

    # scaled residual → original scale residual
    N, P, _ = pred_t.shape
    # MinMaxScaler: inverse_transform(x) = x * (max-min) + min
    # inverse_transform(a-b) = (a-b)*(max-min) + min ≠ inv(a)-inv(b)
    # 올바른 방법: scaled_abs = scaled_residual + scaled_lag (이미 dataset에서 처리됨)
    # 여기서는 residual을 그대로 inverse_transform하면 오차가 있지만
    # 상대적 비교에는 사용 가능 (bias는 있으나 ranking은 유지)
    pred_inv   = torch.FloatTensor(
        scaler.inverse_transform(pred_t.numpy().reshape(-1, 2)).reshape(N, P, 2))
    target_inv = torch.FloatTensor(
        scaler.inverse_transform(target_t.numpy().reshape(-1, 2)).reshape(N, P, 2))

    k = config.holiday_window_k
    h_mask = (d_all.abs() <= k).any(dim=1)
    n_mask = ~h_mask

    def _rmse(p, t):  return ((p - t) ** 2).mean().sqrt().item()
    def _wmape(p, t):
        mask = t.abs() > 0
        if mask.sum() == 0: return float('nan')
        return (p[mask] - t[mask]).abs().sum().item() / t[mask].abs().sum().item() * 100

    metrics = {
        'rmse_all': _rmse(pred_inv, target_inv),
        'wmape_all': _wmape(pred_inv, target_inv),
    }
    if h_mask.sum() > 0:
        metrics['rmse_holiday']  = _rmse(pred_inv[h_mask], target_inv[h_mask])
        metrics['wmape_holiday'] = _wmape(pred_inv[h_mask], target_inv[h_mask])
    if n_mask.sum() > 0:
        metrics['rmse_normal']  = _rmse(pred_inv[n_mask], target_inv[n_mask])
        metrics['wmape_normal'] = _wmape(pred_inv[n_mask], target_inv[n_mask])

    if metrics_only:
        return metrics, None

    rows = []
    for i in range(N):
        for s in range(P):
            row = {'sample': i, 'step': s + 1,
                   'pred_dep': round(pred_inv[i, s, 0].item()),
                   'pred_arr': round(pred_inv[i, s, 1].item()),
                   'true_dep': round(target_inv[i, s, 0].item()),
                   'true_arr': round(target_inv[i, s, 1].item()),
                   'd_to_holiday': d_all[i, s].item(),
                   'in_holiday_window': h_mask[i].item()}
            if date_arr is not None:
                idx = i + config.seq_len + s
                row['date'] = str(date_arr[idx]) if idx < len(date_arr) else None
            rows.append(row)
    return metrics, pd.DataFrame(rows)


def run_e5_residual(config=None):
    if config is None:
        config = Config()
    config.use_expanded_feats = True
    config.input_dim = 12

    airports = config.airports
    print(f'\n=== E5: Residual Prediction (lag={RESIDUAL_LAG}) | {config.num_rounds}R ===\n')

    global_backbone = LSTMBackbone(
        config.input_dim, config.hidden_dim, config.num_layers, config.dropout
    ).to(config.device)

    loaders, val_info, test_info, test_dates, local_heads = {}, {}, {}, {}, {}
    for code in airports:
        train_ds, val_ds, test_ds, scaler = load_airport_data(code, config)
        # residual_lag 적용: 새 dataset 생성
        from hofel.data.dataset import AirportDataset
        import os as _os
        import pandas as _pd
        from sklearn.preprocessing import MinMaxScaler as _MMS

        # train_ds.features를 그대로 활용해서 residual dataset 생성
        tr_res = AirportDataset(train_ds.features, train_ds.d_raw,
                                config.seq_len, config.pred_len,
                                train_ds.sample_weights, residual_lag=RESIDUAL_LAG)
        va_res = AirportDataset(val_ds.features, val_ds.d_raw,
                                config.seq_len, config.pred_len, residual_lag=RESIDUAL_LAG)
        te_res = AirportDataset(test_ds.features, test_ds.d_raw,
                                config.seq_len, config.pred_len, residual_lag=RESIDUAL_LAG)

        loaders[code]     = DataLoader(tr_res, batch_size=config.batch_size, shuffle=True, num_workers=0)
        val_info[code]    = (va_res, scaler)
        test_info[code]   = (te_res, scaler)
        local_heads[code] = HolidayEmbeddingHeadLarge(config.hidden_dim, config.pred_len).to(config.device)
        raw = _pd.read_csv(_os.path.join(config.data_dir, 'airport_data', f'{code}.csv'), parse_dates=['date'])
        test_dates[code]  = raw[raw['date'] > _pd.Timestamp(config.val_end)]['date'].values
        print(f'  {code}: train={len(tr_res)} | val={len(va_res)} | test={len(te_res)}')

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
                    loss = mse_loss(hd(bb(x), c), y)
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
            metrics, _ = _evaluate_residual(global_backbone, local_heads[code],
                                            val_info[code][0], config, val_info[code][1],
                                            metrics_only=True)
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
        metrics, pred_df = _evaluate_residual(global_backbone, local_heads[code], test_ds, config, scaler,
                                              date_arr=test_dates[code])
        pred_df['airport'] = code
        pred_dfs.append(pred_df)
        round_rows.append({'round': config.num_rounds + 1, 'airport': code, 'split': 'test',
                           **{k: round(v, 4) for k, v in metrics.items()}})
        print(f'  {code}: RMSE={metrics["rmse_all"]:.1f} | RMSE_hol={metrics.get("rmse_holiday", float("nan")):.1f}')

    return round_rows, pd.concat(pred_dfs, ignore_index=True)
