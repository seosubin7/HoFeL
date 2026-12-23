"""
E2 window=2 3-run: round-level CSV 저장 (수렴 그래프용)
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd

sys.path.insert(0, ROOT)

from hofel.runners.run_e2_attn import run_e2_attn
from hofel.config import Config

OUT_DIR = ROOT + '/outputs/e2_attn_w2'
os.makedirs(OUT_DIR, exist_ok=True)

for run_idx in range(3):
    round_path = os.path.join(OUT_DIR, f'run{run_idx}.csv')
    pred_path  = os.path.join(OUT_DIR, f'run{run_idx}_pred.csv')
    if os.path.exists(round_path):
        print(f'  [SKIP] run{run_idx} already exists')
        continue

    print(f'\n{"="*50}  run={run_idx}  {"="*50}')
    cfg = Config()
    cfg.pre_window  = 2
    cfg.post_window = 2

    round_rows, pred_df = run_e2_attn(cfg)
    pd.DataFrame(round_rows).to_csv(round_path, index=False)
    pred_df.to_csv(pred_path, index=False)
    print(f'  Saved → {round_path}')

print('\n=== All done ===')
