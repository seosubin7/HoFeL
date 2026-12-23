"""
Ditto + Holiday-weighted Loss 실험 실행
  python3 run_ditto_hol.py --run 0
  python3 run_ditto_hol.py --run 1
  python3 run_ditto_hol.py --run 2
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import os, sys, argparse
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ROOT)

from hofel.config import Config
from hofel.runners.run_ditto_hol import run_ditto_hol

OUT_DIR = ROOT + '/outputs/ditto_hol'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',  type=int, default=0)
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else args.run * 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    config = Config()
    config.num_rounds = 100

    print(f'Run {args.run} | seed={seed}')

    rows, pred_df = run_ditto_hol(config)

    os.makedirs(OUT_DIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(f'{OUT_DIR}/run{args.run}.csv', index=False)
    pred_df.to_csv(f'{OUT_DIR}/run{args.run}_pred.csv', index=False)

    test_rows  = [r for r in rows if r['split'] == 'test']
    wmape_mean = np.nanmean([r['wmape_all'] for r in test_rows])
    rmse_mean  = np.nanmean([r['rmse_all']  for r in test_rows])
    print(f'\n=== Run {args.run} 결과 ===')
    print(f'wMAPE (macro): {wmape_mean:.2f}%')
    print(f'RMSE  (macro): {rmse_mean:.2f}')
    print(f'결과 저장: {OUT_DIR}/run{args.run}_pred.csv')

if __name__ == '__main__':
    main()
