"""
HARPeFL 전체 실험 실행 스크립트
모든 방법을 동일 seed로 실행하고 결과를 비교 테이블로 출력
"""
import os, sys, argparse
import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_DIR))

from hofel.config import Config
from hofel.main import run_hofel
from hofel.runners.run_fedavg import run_fedavg
from hofel.runners.run_fedper import run_fedper
from hofel.runners.run_fedprox import run_fedprox
from hofel.runners.run_ditto import run_ditto
from hofel.runners.run_local import run_local
from hofel.runners.run_centralized import run_centralized
from hofel.runners.run_proposed import run_proposed
from hofel.runners.run_proposed_v1 import run_proposed_v1
from hofel.runners.run_proposed_v2 import run_proposed_v2
from hofel.runners.run_proposed_v3 import run_proposed_v3
from hofel.runners.run_proposed_v4 import run_proposed_v4
from hofel.runners.run_proposed_v5 import run_proposed_v5
from hofel.runners.run_proposed_v6 import run_proposed_v6
from hofel.runners.run_proposed_v7 import run_proposed_v7
from hofel.runners.run_proposed_v8 import run_proposed_v8
from hofel.runners.run_proposed_v9 import run_proposed_v9
from hofel.runners.run_proposed_v10 import run_proposed_v10
from hofel.runners.run_proposed_v11 import run_proposed_v11
from hofel.runners.run_proposed_v12 import run_proposed_v12
from hofel.runners.run_proposed_v13 import run_proposed_v13
from hofel.runners.run_proposed_v14 import run_proposed_v14
from hofel.runners.run_proposed_v15 import run_proposed_v15
from hofel.runners.run_proposed_v16 import run_proposed_v16
from hofel.runners.run_proposed_v17 import run_proposed_v17
from hofel.runners.run_proposed_v18 import run_proposed_v18
from hofel.runners.run_proposed_v19 import run_proposed_v19
from hofel.runners.run_baselines_fair import (
    run_fedavg_fair, run_fedprox_fair, run_fedper_fair,
    run_ditto_fair, run_local_fair, run_centralized_fair,
)
from hofel.runners.run_abl_base import run_abl_base
from hofel.runners.run_abl_mlp import run_abl_mlp
from hofel.runners.run_abl_oversamp import run_abl_oversamp
from hofel.runners.run_abl_no_holfeat import run_abl_no_holfeat


METHODS = {
    # ── 원본 베이스라인 (6차원) ──────────────────────────────────
    'Local':             run_local,
    'Centralized':       run_centralized,
    'FedAvg':            run_fedavg,
    'FedProx':           run_fedprox,
    'FedPer':            run_fedper,
    'Ditto':             run_ditto,
    # ── Fair 베이스라인 (12차원, Proposed_v2와 동일 입력) ────────
    'Local_fair':        run_local_fair,
    'Centralized_fair':  run_centralized_fair,
    'FedAvg_fair':       run_fedavg_fair,
    'FedProx_fair':      run_fedprox_fair,
    'FedPer_fair':       run_fedper_fair,
    'Ditto_fair':        run_ditto_fair,
    # ── Proposed 계열 ────────────────────────────────────────────
    'Proposed':          run_proposed,
    'Proposed_v1':       run_proposed_v1,   # + oversampling
    'Proposed_v2':       run_proposed_v2,   # + expanded feats (12차원)
    'Proposed_v3':       run_proposed_v3,   # + MLP head
    'Proposed_v4':       run_proposed_v4,   # all combined
    'Proposed_v5':       run_proposed_v5,   # weight 1/1.5/2/1.5
    'Proposed_v6':       run_proposed_v6,   # weight 1/1.5/2.5/1.5
    'Proposed_v7':       run_proposed_v7,   # weight 1/2/2.5/2
    'Proposed_v8':       run_proposed_v8,   # dual-head + weight 1/1.5/2.5/1.5
    # ── v5 기반 세부 튜닝 ────────────────────────────────────────
    'Proposed_v9':       run_proposed_v9,   # v5 + weight 1/1.25/1.75/1.25
    'Proposed_v10':      run_proposed_v10,  # v5 + weight 1/1.75/2.25/1.75
    'Proposed_v11':      run_proposed_v11,  # v5 + oversamp 1.25x
    'Proposed_v12':      run_proposed_v12,  # v5 + oversamp 1.5x
    'Proposed_v13':      run_proposed_v13,  # v5 + MLP head hidden=8
    'Proposed_v14':      run_proposed_v14,  # v5 + weight 1/1.4/1.9/1.4
    'Proposed_v15':      run_proposed_v15,  # v5 + weight 1/1.6/2.1/1.6
    'Proposed_v16':      run_proposed_v16,  # v5 + residual target (y - y_{t-7})
    'Proposed_v17':      run_proposed_v17,  # Airport Holiday Embedding (v1)
    'Proposed_v18':      run_proposed_v18,  # Airport Holiday Embedding V2 (e_i ⊙ c)
    'Proposed_v19':      run_proposed_v19,  # FedPer_fair + Weighted Loss only (ablation)
    # ── Ablation ────────────────────────────────────────────────
    'Abl_base':          run_abl_base,       # w/o Holiday Weighting
    'Abl_mlp':           run_abl_mlp,        # w/o Holiday Weighting + MLP head
    'Abl_oversamp':      run_abl_oversamp,   # w/o Holiday Weighting + Oversampling
    'Abl_no_holfeat':    run_abl_no_holfeat, # w/o Holiday Features (6-dim) + w/o Weighting
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds', type=int, default=None)
    parser.add_argument('--method', type=str, default=None,
                        help=f'단일 방법만 실행. 가능: {list(METHODS.keys())}')
    parser.add_argument('--run', type=int, default=0, help='반복 실험 번호 (파일명 구분용)')
    args = parser.parse_args()

    config = Config()
    if args.rounds:
        config.num_rounds = args.rounds

    out_root = config.output_dir
    os.makedirs(out_root, exist_ok=True)

    methods_to_run = {args.method: METHODS[args.method]} if args.method else METHODS
    summary = []

    for name, fn in methods_to_run.items():
        print(f'\n{"="*60}')
        print(f' {name}')
        print(f'{"="*60}')

        import copy
        cfg = copy.deepcopy(config)
        rows, pred_df = fn(cfg)

        out_dir = os.path.join(out_root, f'hofel_{name.lower()}')
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, f'run{args.run}.csv'), index=False)
        pred_df.to_csv(os.path.join(out_dir, f'run{args.run}_pred.csv'), index=False)

        test_rows = [r for r in rows if r['split'] == 'test']
        rmse_all = np.mean([r['rmse_all'] for r in test_rows])
        rmse_hol = np.nanmean([r.get('rmse_holiday', float('nan')) for r in test_rows])
        rmse_nor = np.nanmean([r.get('rmse_normal', float('nan')) for r in test_rows])
        wmape    = np.mean([r['wmape_all'] for r in test_rows])
        summary.append({
            'Method':       name,
            'RMSE_all':     round(rmse_all, 1),
            'RMSE_holiday': round(rmse_hol, 1),
            'RMSE_normal':  round(rmse_nor, 1),
            'wMAPE_all':    round(wmape, 2),
        })

    print('\n\n' + '='*60)
    print(' 결과 비교 (test set, 평균)')
    print('='*60)
    df_sum = pd.DataFrame(summary)
    print(df_sum.to_string(index=False))
    df_sum.to_csv(os.path.join(out_root, 'hofel_summary.csv'), index=False)
    print(f'\n→ 결과 저장: {out_root}/hofel_summary.csv')


if __name__ == '__main__':
    main()
