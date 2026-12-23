import torch
import torch.nn as nn


class SharedHead(nn.Module):
    """글로벌 shared prediction head — FedAvg 집계 대상"""
    def __init__(self, hidden_dim, pred_len):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, pred_len * 2)
        self.pred_len = pred_len

    def forward(self, z):
        return self.fc(z).view(-1, self.pred_len, 2)


class HolidayResidualHead(nn.Module):
    """
    공항별 로컬 잔차 헤드 g_i — 절대 집계하지 않음.
    h_t 게이트를 통해 공휴일/전후 구간에서만 유효한 보정값 생성.

    residual_hidden = 0  → linear: g_i(z) = W_i z + b_i
    residual_hidden > 0  → 1-hidden MLP
    """
    def __init__(self, hidden_dim, pred_len, residual_hidden=0):
        super().__init__()
        self.pred_len = pred_len
        if residual_hidden == 0:
            self.net = nn.Linear(hidden_dim, pred_len * 2)
        else:
            self.net = nn.Sequential(
                nn.Linear(hidden_dim, residual_hidden),
                nn.ReLU(),
                nn.Linear(residual_hidden, pred_len * 2),
            )

    def forward(self, z):
        return self.net(z).view(-1, self.pred_len, 2)


class LocalHead(nn.Module):
    """FedPer용: 공항별 full prediction head (잔차 아님, 그대로 예측)"""
    def __init__(self, hidden_dim, pred_len):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, pred_len * 2)
        self.pred_len = pred_len

    def forward(self, z):
        return self.fc(z).view(-1, self.pred_len, 2)


class HolidayAwareLocalHead(nn.Module):
    """
    Holiday-aware FedPer head.
    ŷ_t^(i) = W_i(z_t) + U_i * c_t + b_i

    z: (B, hidden_dim)          — shared LSTM output
    c: (B, pred_len, hol_dim)   — holiday context [is_pre, is_hol, is_post, d_norm]

    mlp_hidden=0  → W_i: linear
    mlp_hidden>0  → W_i: Linear → ReLU → Linear (small MLP)
    """
    def __init__(self, hidden_dim, pred_len, hol_dim=4, mlp_hidden=0):
        super().__init__()
        self.pred_len = pred_len
        if mlp_hidden > 0:
            self.W = nn.Sequential(
                nn.Linear(hidden_dim, mlp_hidden),
                nn.ReLU(),
                nn.Dropout(0.05),
                nn.Linear(mlp_hidden, pred_len * 2),
            )
        else:
            self.W = nn.Linear(hidden_dim, pred_len * 2)
        self.U = nn.Linear(hol_dim, 2, bias=False)

    def forward(self, z, c):
        base = self.W(z).view(-1, self.pred_len, 2)  # (B, pred_len, 2)
        hol  = self.U(c)                              # (B, pred_len, 2)
        return base + hol


class DualLocalHead(nn.Module):
    """
    Dual-branch local head:
      ŷ = ŷ_base + α_t * ŷ_corr

      base_head   : 항상 사용 (FedPer 스타일 full prediction)
      corr_head   : holiday correction (작은 linear)
      α_t         : soft gate — normal=0, pre=α_pre, holiday=α_hol, post=α_post

    핵심: 주 예측은 base_head가 담당, holiday는 corr_head가 작게 보정만.
    """
    def __init__(self, hidden_dim, pred_len,
                 alpha_pre=0.25, alpha_hol=0.5, alpha_post=0.25):
        super().__init__()
        self.pred_len   = pred_len
        self.alpha_pre  = alpha_pre
        self.alpha_hol  = alpha_hol
        self.alpha_post = alpha_post
        self.base_head  = nn.Linear(hidden_dim, pred_len * 2)
        self.corr_head  = nn.Linear(hidden_dim, pred_len * 2)

    def forward(self, z, d, config):
        """
        z: (B, hidden_dim)
        d: (B, pred_len) raw d_to_holiday
        """
        import torch
        pre_w  = config.pre_window
        post_w = config.post_window

        # soft gate α_t: (B, pred_len, 1)
        alpha = torch.zeros_like(d)
        alpha = torch.where((d >= -pre_w) & (d < 0),
                            torch.full_like(alpha, self.alpha_pre), alpha)
        alpha = torch.where(d == 0,
                            torch.full_like(alpha, self.alpha_hol), alpha)
        alpha = torch.where((d > 0) & (d <= post_w),
                            torch.full_like(alpha, self.alpha_post), alpha)
        alpha = alpha.unsqueeze(-1)  # (B, pred_len, 1)

        base = self.base_head(z).view(-1, self.pred_len, 2)   # (B, pred_len, 2)
        corr = self.corr_head(z).view(-1, self.pred_len, 2)   # (B, pred_len, 2)
        return base + alpha * corr


class HolidayEmbeddingHead(nn.Module):
    """
    Airport Holiday Embedding Head.

    각 공항이 공휴일에 얼마나, 어떤 방향으로 반응하는지를
    학습 가능한 embedding e_i 로 포착.

    ŷ = W_i(z) + U(c) * tanh(V(e_i))
        W_i : 기본 예측 (local)
        U   : holiday context → per-step correction (local)
        V   : airport embedding → holiday 반응 gate (local)
        e_i : 공항별 holiday personality embedding (local, NOT aggregated)

    gate = tanh(V(e_i)) ∈ (-1, 1)²
      - 양수: 공휴일에 수요 증가하는 공항
      - 음수: 공휴일에 수요 감소하는 공항
      - 크기: 민감도
    """
    def __init__(self, hidden_dim, pred_len, hol_dim=4, emb_dim=8):
        super().__init__()
        self.pred_len    = pred_len
        self.airport_emb = nn.Parameter(torch.zeros(emb_dim))  # (emb_dim,)
        self.W           = nn.Linear(hidden_dim, pred_len * 2)
        self.U           = nn.Linear(hol_dim, 2, bias=False)   # context → correction
        self.V           = nn.Linear(emb_dim,  2, bias=False)  # emb → gate

    def forward(self, z, c):
        # z: (B, hidden_dim), c: (B, pred_len, hol_dim)
        base = self.W(z).view(-1, self.pred_len, 2)        # (B, pred_len, 2)
        hol  = self.U(c)                                   # (B, pred_len, 2)
        gate = torch.tanh(self.V(self.airport_emb))        # (2,)
        return base + hol * gate


class HolidayEmbeddingHeadV2(nn.Module):
    """
    ŷ = W*z + U*c + V(e_i ⊙ c) + b

    e_i : (hol_dim,) — airport holiday personality embedding
          e_i ⊙ c_t : 공항별로 각 holiday feature를 얼마나 강조할지
          e_i[0] = pre-holiday 민감도
          e_i[1] = holiday 당일 민감도
          e_i[2] = post-holiday 민감도
          e_i[3] = d_norm 반응 강도
    """
    def __init__(self, hidden_dim, pred_len, hol_dim=4):
        super().__init__()
        self.pred_len    = pred_len
        self.hol_dim     = hol_dim
        self.airport_emb = nn.Parameter(torch.zeros(hol_dim))   # (hol_dim,)
        self.W           = nn.Linear(hidden_dim, pred_len * 2)   # z → base
        self.U           = nn.Linear(hol_dim, 2, bias=False)     # c → 공통 holiday 효과
        self.V           = nn.Linear(hol_dim, 2, bias=False)     # e⊙c → 공항별 holiday 반응

    def forward(self, z, c):
        # z: (B, hidden_dim), c: (B, pred_len, hol_dim)
        base     = self.W(z).view(-1, self.pred_len, 2)    # (B, pred_len, 2)
        global_e = self.U(c)                               # (B, pred_len, 2)
        personal = self.V(self.airport_emb * c)            # (B, pred_len, 2)
        return base + global_e + personal
