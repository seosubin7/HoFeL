"""
Hyperparameter window experiment: run1 and run2 for window=1,3,5,7
Results saved to /home/subin/PBL/outputs/hparam_window/run{1,2}_window{1,3,5,7}_pred.csv
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd

sys.path.insert(0, ROOT)

from hofel.runners.run_e2_attn import run_e2_attn
from hofel.config import Config

OUT_DIR = ROOT + '/outputs/hparam_window'
os.makedirs(OUT_DIR, exist_ok=True)

WINDOWS = [1, 3, 5, 7]
RUNS = [1, 2]

for w in WINDOWS:
    for run_idx in RUNS:
        out_path = os.path.join(OUT_DIR, f'run{run_idx}_window{w}_pred.csv')
        if os.path.exists(out_path):
            print(f'  [SKIP] {out_path} already exists')
            continue

        print(f'\n{"="*50}')
        print(f'  window={w}, run={run_idx}')
        print(f'{"="*50}')

        cfg = Config()
        cfg.pre_window  = w
        cfg.post_window = w

        _, pred_df = run_e2_attn(cfg)
        pred_df.to_csv(out_path, index=False)
        print(f'  Saved → {out_path}')

print('\n=== All done ===')
