import torch
import torch.nn.functional as F


def compute_holiday_gate(d, config):
    """
    Fixed soft holiday gate h_t.
    d: (B, pred_len) raw d_to_holiday 값 (integer-valued floats)
    returns h: (B, pred_len, 1)

    normal   → h_normal  (default 0.0)
    pre      → h_pre     (default 0.5)  d ∈ [-pre_window, -1]
    holiday  → h_holiday (default 1.0)  d == 0
    post     → h_post    (default 0.5)  d ∈ [1, post_window]
    """
    h = torch.full_like(d, config.h_normal)
    h = torch.where((d >= -config.pre_window) & (d < 0),
                    torch.full_like(h, config.h_pre), h)
    h = torch.where(d == 0,
                    torch.full_like(h, config.h_holiday), h)
    h = torch.where((d > 0) & (d <= config.post_window),
                    torch.full_like(h, config.h_post), h)
    return h.unsqueeze(-1)   # (B, pred_len, 1)


def compute_loss_weights(d, config):
    """
    샘플 단계별 loss weight. h_t 게이트와 독립적으로 설정.
    d: (B, pred_len)
    returns w: (B, pred_len)
    """
    w = torch.full_like(d, config.w_normal)
    w = torch.where((d >= -config.pre_window) & (d < 0),
                    torch.full_like(w, config.w_pre), w)
    w = torch.where(d == 0,
                    torch.full_like(w, config.w_holiday), w)
    w = torch.where((d > 0) & (d <= config.post_window),
                    torch.full_like(w, config.w_post), w)
    return w   # (B, pred_len)


def weighted_huber_loss(pred, target, d, config, sample_w=None):
    """
    Weighted Huber loss for HARPeFL.
    pred, target: (B, pred_len, 2)
    d:            (B, pred_len) raw d_to_holiday
    sample_w:     (B,)  covid downweight 등 sample-level weight
    """
    loss_w = compute_loss_weights(d, config)   # (B, pred_len)
    huber  = F.huber_loss(pred, target, delta=config.huber_delta,
                          reduction='none')    # (B, pred_len, 2)
    huber  = huber.mean(dim=-1)                # (B, pred_len)
    weighted = huber * loss_w                  # (B, pred_len)

    if sample_w is not None:
        weighted = weighted * sample_w.unsqueeze(1)   # (B, pred_len)

    # 마스크: 타겟이 0인 스텝(결측) 제외
    mask = (target.sum(-1) > 0).float()       # (B, pred_len)
    denom = (mask * (loss_w if sample_w is None
                     else loss_w * sample_w.unsqueeze(1))).sum().clamp(min=1e-8)
    return (weighted * mask).sum() / denom


def mse_loss(pred, target, sample_w=None):
    """
    기준선 방법들용 표준 MSE.
    pred, target: (B, pred_len, 2)
    sample_w:     (B,)
    """
    mse  = ((pred - target) ** 2).mean(dim=-1)   # (B, pred_len)
    mask = (target.sum(-1) > 0).float()

    if sample_w is not None:
        mse = mse * sample_w.unsqueeze(1)
        denom = (mask * sample_w.unsqueeze(1)).sum().clamp(min=1e-8)
    else:
        denom = mask.sum().clamp(min=1e-8)

    return (mse * mask).sum() / denom
