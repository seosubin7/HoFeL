import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader


# ─────────────────────────────────────────────────────────────────
# 공통 forward 함수들
# ─────────────────────────────────────────────────────────────────

def _forward_standard(backbone, head, x, device):
    """backbone + head (FedAvg, FedPer, Local, Centralized, FedProx, Ditto)"""
    return head(backbone(x.to(device)))


def _forward_hofel(backbone, shared_head, residual_head, x, d, config):
    """HARPeFL: ŷ = f_global(x) + h_t · g_i(x)"""
    from hofel.loss.losses import compute_holiday_gate
    z    = backbone(x.to(config.device))
    y_g  = shared_head(z)                         # (B, pred_len, 2)
    h_t  = compute_holiday_gate(d.to(config.device), config)  # (B, pred_len, 1)
    y_r  = residual_head(z)                        # (B, pred_len, 2)
    return y_g + h_t * y_r


# ─────────────────────────────────────────────────────────────────
# 평가
# ─────────────────────────────────────────────────────────────────

def evaluate(backbone, head, dataset, config, scaler,
             date_arr=None, metrics_only=False,
             residual_head=None, hol_context_fn=None):
    """
    residual_head가 None이면 standard (backbone + head),
    아니면 HARPeFL (backbone + head + h_t * residual_head).
    hol_context_fn이 있으면 head(bb(x), c) 형태로 호출 (Holiday Embedding).
    """
    device = config.device
    k = config.holiday_window_k
    backbone.to(device).eval()
    head.to(device).eval()
    if residual_head is not None:
        residual_head.to(device).eval()

    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    all_pred, all_target, all_d = [], [], []

    with torch.no_grad():
        for x, y, d, _ in loader:
            if residual_head is not None:
                pred = _forward_hofel(backbone, head, residual_head, x, d, config)
            elif hol_context_fn is not None:
                c = hol_context_fn(d, config.pre_window, config.post_window, device)
                pred = head(backbone(x.to(device)), c)
            else:
                pred = _forward_standard(backbone, head, x, device)
            all_pred.append(pred.cpu())
            all_target.append(y)
            all_d.append(d)

    pred_t   = torch.cat(all_pred)
    target_t = torch.cat(all_target)
    d_all    = torch.cat(all_d)

    if scaler is not None:
        N, P, _ = pred_t.shape
        pred_t   = torch.FloatTensor(
            scaler.inverse_transform(pred_t.numpy().reshape(-1, 2)).reshape(N, P, 2))
        target_t = torch.FloatTensor(
            scaler.inverse_transform(target_t.numpy().reshape(-1, 2)).reshape(N, P, 2))

    h_mask = (d_all.abs() <= k).any(dim=1)
    n_mask = ~h_mask

    def _rmse(p, t):  return ((p - t) ** 2).mean().sqrt().item()
    def _mae(p, t):   return (p - t).abs().mean().item()
    def _wmape(p, t, eps=1.0):
        return (p - t).abs().sum().item() / t.abs().sum().clamp(min=eps).item() * 100
    def _r2(p, t):
        ss_res = ((p - t) ** 2).sum().item()
        ss_tot = ((t - t.mean()) ** 2).sum().item()
        return 1 - ss_res / ss_tot if ss_tot > 1e-8 else float('nan')

    metrics = {
        'rmse_all':  _rmse(pred_t, target_t),
        'mae_all':   _mae(pred_t,  target_t),
        'wmape_all': _wmape(pred_t, target_t),
        'r2_all':    _r2(pred_t,   target_t),
    }
    if h_mask.sum() > 0:
        metrics.update({
            'rmse_holiday':  _rmse(pred_t[h_mask],  target_t[h_mask]),
            'mae_holiday':   _mae(pred_t[h_mask],   target_t[h_mask]),
            'wmape_holiday': _wmape(pred_t[h_mask], target_t[h_mask]),
            'r2_holiday':    _r2(pred_t[h_mask],    target_t[h_mask]),
        })
    if n_mask.sum() > 0:
        metrics.update({
            'rmse_normal':  _rmse(pred_t[n_mask],  target_t[n_mask]),
            'mae_normal':   _mae(pred_t[n_mask],   target_t[n_mask]),
            'wmape_normal': _wmape(pred_t[n_mask], target_t[n_mask]),
            'r2_normal':    _r2(pred_t[n_mask],    target_t[n_mask]),
        })

    if metrics_only:
        return metrics, None

    rows = []
    for i in range(len(pred_t)):
        for s in range(pred_t.shape[1]):
            row = {
                'sample': i, 'step': s + 1,
                'pred_dep': round(pred_t[i, s, 0].item()),
                'pred_arr': round(pred_t[i, s, 1].item()),
                'true_dep': round(target_t[i, s, 0].item()),
                'true_arr': round(target_t[i, s, 1].item()),
                'd_to_holiday': d_all[i, s].item(),
                'in_holiday_window': h_mask[i].item(),
            }
            if date_arr is not None:
                idx = i + config.seq_len + s
                row['date'] = str(date_arr[idx]) if idx < len(date_arr) else None
            rows.append(row)
    return metrics, pd.DataFrame(rows)


def val_loss(backbone, head, val_ds, device, residual_head=None, config=None,
             hol_context_fn=None):
    from hofel.loss.losses import mse_loss, compute_holiday_gate
    loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    backbone.to(device).eval()
    head.to(device).eval()
    if residual_head is not None:
        residual_head.to(device).eval()

    total, n = 0.0, 0
    with torch.no_grad():
        for x, y, d, _ in loader:
            x, y = x.to(device), y.to(device)
            if residual_head is not None:
                h_t = compute_holiday_gate(d.to(device), config)
                z   = backbone(x)
                pred = head(z) + h_t * residual_head(z)
            elif hol_context_fn is not None:
                c = hol_context_fn(d, config.pre_window, config.post_window, device)
                pred = head(backbone(x), c)
            else:
                pred = head(backbone(x))
            total += mse_loss(pred, y).item()
            n += 1
    return total / n if n > 0 else float('nan')
