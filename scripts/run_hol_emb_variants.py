"""
HolEmb A/B/C/D 각 1회 실행 스크립트
  python3 run_hol_emb_variants.py --variant a  (또는 b, c, d)
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import os, sys, argparse
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ROOT)

from hofel.config import Config

VARIANTS = {
    'a': ('hofel.runners.run_hol_emb_a', 'run_hol_emb_a', 'hol_emb_a'),
    'b': ('hofel.runners.run_hol_emb_b', 'run_hol_emb_b', 'hol_emb_b'),
    'c': ('hofel.runners.run_hol_emb_c', 'run_hol_emb_c', 'hol_emb_c'),
    'd': ('hofel.runners.run_hol_emb_d', 'run_hol_emb_d', 'hol_emb_d'),
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', type=str, required=True, choices=['a','b','c','d'])
    parser.add_argument('--run', type=int, default=0)
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else args.run * 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    module_name, fn_name, out_name = VARIANTS[args.variant]
    import importlib
    mod = importlib.import_module(module_name)
    fn  = getattr(mod, fn_name)

    config = Config()
    config.num_rounds = 100
    print(f'Variant={args.variant.upper()} | run={args.run} | seed={seed}')

    rows, pred_df = fn(config)

    out_dir = f'{ROOT}/outputs/{out_name}'
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(f'{out_dir}/run{args.run}.csv', index=False)
    pred_df.to_csv(f'{out_dir}/run{args.run}_pred.csv', index=False)

    test_rows  = [r for r in rows if r['split'] == 'test']
    wmape_mean = np.nanmean([r['wmape_all'] for r in test_rows])
    rmse_mean  = np.nanmean([r['rmse_all']  for r in test_rows])
    print(f'\n=== Variant {args.variant.upper()} Run {args.run} 결과 ===')
    print(f'wMAPE: {wmape_mean:.2f}%  RMSE: {rmse_mean:.2f}')

if __name__ == '__main__':
    main()
