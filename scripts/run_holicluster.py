"""
HoliCluster-FL 실험 실행
run 0, 1, 2 각각 실행:
  python3 run_holicluster.py --run 0
  python3 run_holicluster.py --run 1
  python3 run_holicluster.py --run 2
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import os, sys, argparse
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ROOT)

from hofel.config import Config
from hofel.runners.run_holicluster import run_holicluster

N_CLUSTERS    = 2
WARMUP_ROUNDS = 25
OUT_DIR       = ROOT + '/outputs/holicluster'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=int, default=0)
    parser.add_argument('--n_clusters', type=int, default=N_CLUSTERS)
    parser.add_argument('--warmup', type=int, default=WARMUP_ROUNDS)
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else args.run * 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    config = Config()
    config.num_rounds = 100

    print(f'Run {args.run} | seed={seed} | n_clusters={args.n_clusters} | warmup={args.warmup}')

    rows, pred_df, cluster_map = run_holicluster(
        config, n_clusters=args.n_clusters, warmup_rounds=args.warmup)

    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(f'{OUT_DIR}/run{args.run}.csv', index=False)
    pred_df.to_csv(f'{OUT_DIR}/run{args.run}_pred.csv', index=False)

    print(f'\n결과 저장: {OUT_DIR}/run{args.run}_pred.csv')
    print(f'클러스터: {cluster_map}')

    # 요약
    test_rows = [r for r in rows if r['split'] == 'test']
    wmape_mean = np.nanmean([r['wmape_all'] for r in test_rows])
    rmse_mean  = np.nanmean([r['rmse_all']  for r in test_rows])
    print(f'\n=== Run {args.run} 결과 ===')
    print(f'wMAPE (macro): {wmape_mean:.2f}%')
    print(f'RMSE  (macro): {rmse_mean:.2f}')

if __name__ == '__main__':
    main()
