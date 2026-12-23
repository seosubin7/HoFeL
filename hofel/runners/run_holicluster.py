"""
HoliCluster-FL: 공휴일 반응 패턴 기반 클러스터 FL + Ditto 개인화
=================================================================
Phase 1 (Warmup):    FedAvg로 글로벌 backbone 학습
Phase 2 (Cluster):   공항별 공휴일 반응 패턴 → K-means 군집화
Phase 3 (Cluster FL): 클러스터별 FedAvg backbone + Ditto 개인화
"""
import os, sys, copy, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(_DIR))

from hofel.data.dataset import load_airport_data
from hofel.models.lstm import LSTMBackbone
from hofel.models.heads import SharedHead
from hofel.loss.losses import mse_loss
from hofel.utils.metrics import evaluate, val_loss
from hofel.config import Config

HOL_WINDOW = 3   # D-3 ~ D+3


def _collect_holiday_pattern(backbone, head, dataset, config, scaler):
    """
    공항별 공휴일 반응 패턴 추출.
    Returns: feature vector (2*HOL_WINDOW+1,) — 각 상대일의 정규화 수요 편차
    """
    device = config.device
    backbone.eval(); head.eval()
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    buckets = {d: [] for d in range(-HOL_WINDOW, HOL_WINDOW + 1)}
    all_true = []

    with torch.no_grad():
        for x, y, d_tensor, _ in loader:
            x = x.to(device)
            pred = head(backbone(x)).cpu()  # (B, pred_len, 2)
            # inverse transform
            B, P, _ = pred.shape
            pred_inv = torch.FloatTensor(
                scaler.inverse_transform(pred.numpy().reshape(-1, 2)
                ).reshape(B, P, 2))
            true_inv = torch.FloatTensor(
                scaler.inverse_transform(y.numpy().reshape(-1, 2)
                ).reshape(B, P, 2))

            # dep only (dim 0)
            pred_dep = pred_inv[:, :, 0]  # (B, pred_len)
            true_dep = true_inv[:, :, 0]

            for b in range(B):
                for p in range(d_tensor.shape[1]):
                    d_val = int(d_tensor[b, p].item())
                    if d_val in buckets:
                        buckets[d_val].append(true_dep[b, p].item())
                all_true.extend(true_dep[b].tolist())

    global_mean = np.mean(all_true) if all_true else 1.0
    feature = []
    for d in range(-HOL_WINDOW, HOL_WINDOW + 1):
        if buckets[d]:
            feature.append(np.mean(buckets[d]) / (global_mean + 1e-8))
        else:
            feature.append(1.0)
    return np.array(feature, dtype=np.float32)


def run_holicluster(config=None, n_clusters=2, warmup_rounds=25):
    if config is None:
        config = Config()

    config.use_expanded_feats = True
    config.input_dim = 12

    airports = config.airports
    print(f'\n=== HoliCluster-FL | n_clusters={n_clusters} | '
          f'warmup={warmup_rounds} | total={config.num_rounds}R ===\n')

    # ── 데이터 로드 ──────────────────────────────────────────────
    loaders, val_info, test_info, test_dates = {}, {}, {}, {}
    for code in airports:
        train_ds, val_ds, test_ds, scaler = load_airport_data(code, config)
        loaders[code]   = DataLoader(train_ds, batch_size=config.batch_size,
                                     shuffle=True, num_workers=0)
        val_info[code]  = (val_ds, scaler)
        test_info[code] = (test_ds, scaler)
        raw = pd.read_csv(
            os.path.join(config.data_dir, 'airport_data', f'{code}.csv'),
            parse_dates=['date'])
        test_dates[code] = raw[raw['date'] > pd.Timestamp(config.val_end)]['date'].values
        print(f'  {code}: train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)}')

    # ── 글로벌 모델 초기화 ───────────────────────────────────────
    global_bb = LSTMBackbone(
        config.input_dim, config.hidden_dim, config.num_layers, config.dropout
    ).to(config.device)
    global_hd = SharedHead(config.hidden_dim, config.pred_len).to(config.device)

    # ─────────────────────────────────────────────────────────────
    # Phase 1: Warmup — FedAvg
    # ─────────────────────────────────────────────────────────────
    print(f'\n[Phase 1] Warmup FedAvg ({warmup_rounds}R)')
    for r in range(1, warmup_rounds + 1):
        new_bb, new_hd = [], []
        for code in airports:
            bb = copy.deepcopy(global_bb)
            hd = copy.deepcopy(global_hd)
            opt = torch.optim.Adam(
                list(bb.parameters()) + list(hd.parameters()), lr=config.lr)
            bb.train(); hd.train()
            for x, y, _, w in loaders[code]:
                x, y = x.to(config.device), y.to(config.device)
                opt.zero_grad()
                loss = mse_loss(hd(bb(x)), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(bb.parameters()) + list(hd.parameters()), config.grad_clip)
                opt.step()
            new_bb.append(copy.deepcopy(bb.state_dict()))
            new_hd.append(copy.deepcopy(hd.state_dict()))

        # FedAvg 집계
        avg_bb = {k: torch.stack([s[k].float() for s in new_bb]).mean(0)
                  for k in new_bb[0]}
        avg_hd = {k: torch.stack([s[k].float() for s in new_hd]).mean(0)
                  for k in new_hd[0]}
        global_bb.load_state_dict(avg_bb)
        global_hd.load_state_dict(avg_hd)

        if r % 10 == 0 or r == warmup_rounds:
            val_scores = [val_loss(global_bb, global_hd, val_info[c][0],
                                   config.device) for c in airports]
            print(f'  Warmup R{r:3d} | val_loss={np.mean(val_scores):.4f}')

    # ─────────────────────────────────────────────────────────────
    # Phase 2: 공휴일 반응 패턴 수집 → K-means 군집화
    # ─────────────────────────────────────────────────────────────
    print(f'\n[Phase 2] 공휴일 반응 패턴 수집 및 K-means (k={n_clusters})')
    patterns = {}
    for code in airports:
        val_ds, scaler = val_info[code]
        feat = _collect_holiday_pattern(global_bb, global_hd, val_ds, config, scaler)
        patterns[code] = feat
        print(f'  {code}: {np.round(feat, 3)}')

    feat_matrix = np.stack([patterns[c] for c in airports])
    scaler_km = StandardScaler()
    feat_scaled = scaler_km.fit_transform(feat_matrix)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(feat_scaled)
    cluster_map = {code: int(labels[i]) for i, code in enumerate(airports)}

    print(f'\n  클러스터 배정:')
    for cl in range(n_clusters):
        members = [c for c, l in cluster_map.items() if l == cl]
        print(f'    Cluster {cl}: {members}')

    # ─────────────────────────────────────────────────────────────
    # Phase 3: Cluster FL + Ditto 개인화
    # ─────────────────────────────────────────────────────────────
    print(f'\n[Phase 3] Cluster FL + Ditto ({config.num_rounds - warmup_rounds}R)')

    # 클러스터별 backbone 초기화 (글로벌에서 복사)
    cluster_bb = {cl: copy.deepcopy(global_bb) for cl in range(n_clusters)}
    cluster_hd = {cl: copy.deepcopy(global_hd) for cl in range(n_clusters)}

    # 공항별 로컬 모델 (Ditto)
    local_bb = {code: copy.deepcopy(global_bb) for code in airports}
    local_hd = {code: copy.deepcopy(global_hd) for code in airports}

    best_val   = {code: float('inf') for code in airports}
    best_bb    = {code: copy.deepcopy(local_bb[code].state_dict()) for code in airports}
    best_hd    = {code: copy.deepcopy(local_hd[code].state_dict()) for code in airports}
    round_rows = []

    remaining = config.num_rounds - warmup_rounds
    for r in range(1, remaining + 1):
        # Step A: 클러스터별 FedAvg
        new_cl_bb = {cl: [] for cl in range(n_clusters)}
        new_cl_hd = {cl: [] for cl in range(n_clusters)}

        for code in airports:
            cl = cluster_map[code]
            bb = copy.deepcopy(cluster_bb[cl])
            hd = copy.deepcopy(cluster_hd[cl])
            opt = torch.optim.Adam(
                list(bb.parameters()) + list(hd.parameters()), lr=config.lr)
            bb.train(); hd.train()
            for x, y, _, w in loaders[code]:
                x, y = x.to(config.device), y.to(config.device)
                opt.zero_grad()
                mse_loss(hd(bb(x)), y).backward()
                torch.nn.utils.clip_grad_norm_(
                    list(bb.parameters()) + list(hd.parameters()), config.grad_clip)
                opt.step()
            new_cl_bb[cl].append(copy.deepcopy(bb.state_dict()))
            new_cl_hd[cl].append(copy.deepcopy(hd.state_dict()))

        # 클러스터 집계
        for cl in range(n_clusters):
            if not new_cl_bb[cl]: continue
            avg_bb = {k: torch.stack([s[k].float() for s in new_cl_bb[cl]]).mean(0)
                      for k in new_cl_bb[cl][0]}
            avg_hd = {k: torch.stack([s[k].float() for s in new_cl_hd[cl]]).mean(0)
                      for k in new_cl_hd[cl][0]}
            cluster_bb[cl].load_state_dict(avg_bb)
            cluster_hd[cl].load_state_dict(avg_hd)

        # Step B: Ditto 로컬 업데이트
        for code in airports:
            cl = cluster_map[code]
            bb_l = local_bb[code]
            hd_l = local_hd[code]
            opt = torch.optim.Adam(
                list(bb_l.parameters()) + list(hd_l.parameters()), lr=config.lr)
            bb_l.train(); hd_l.train()
            for x, y, _, w in loaders[code]:
                x, y = x.to(config.device), y.to(config.device)
                opt.zero_grad()
                loss = mse_loss(hd_l(bb_l(x)), y)
                # proximal term: ||w_local - w_cluster||²
                prox = 0.0
                for (p_l, p_c) in zip(bb_l.parameters(),
                                      cluster_bb[cl].parameters()):
                    prox += ((p_l - p_c.detach()) ** 2).sum()
                for (p_l, p_c) in zip(hd_l.parameters(),
                                      cluster_hd[cl].parameters()):
                    prox += ((p_l - p_c.detach()) ** 2).sum()
                (loss + config.ditto_lambda * prox).backward()
                torch.nn.utils.clip_grad_norm_(
                    list(bb_l.parameters()) + list(hd_l.parameters()), config.grad_clip)
                opt.step()

            # best model 저장
            vl = val_loss(bb_l, hd_l, val_info[code][0], config.device)
            if vl < best_val[code]:
                best_val[code] = vl
                best_bb[code]  = copy.deepcopy(bb_l.state_dict())
                best_hd[code]  = copy.deepcopy(hd_l.state_dict())

        if r % 10 == 0 or r == remaining:
            val_scores = [val_loss(local_bb[c], local_hd[c],
                                   val_info[c][0], config.device) for c in airports]
            print(f'  Phase3 R{r:3d} | val_loss={np.mean(val_scores):.4f}')

    # ─────────────────────────────────────────────────────────────
    # 테스트 평가
    # ─────────────────────────────────────────────────────────────
    print('\n[Test Evaluation]')
    rows, pred_rows = [], []

    for code in airports:
        test_ds, scaler = test_info[code]
        bb = copy.deepcopy(global_bb)
        hd = copy.deepcopy(global_hd)
        bb.load_state_dict(best_bb[code])
        hd.load_state_dict(best_hd[code])

        metrics, pred_df = evaluate(bb, hd, test_ds, config, scaler,
                                    date_arr=test_dates[code])
        print(f'  {code}: wMAPE={metrics["wmape_all"]:.2f}% | '
              f'RMSE={metrics["rmse_all"]:.1f}')

        row = {'airport': code, 'split': 'test', 'cluster': cluster_map[code]}
        row.update(metrics)
        rows.append(row)

        if pred_df is not None:
            pred_df['airport'] = code
            pred_rows.append(pred_df)

    pred_all = pd.concat(pred_rows) if pred_rows else pd.DataFrame()
    return rows, pred_all, cluster_map
