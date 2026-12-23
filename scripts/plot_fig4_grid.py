"""
Fig 4: 2024~2025 전체 공휴일 클러스터 예측 비교 (20개)
- run_len 구분 없이 시간 순서대로 5×4 그리드
- 각 패널: 공휴일 ±2일 윈도우
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

try:
    from matplotlib import rc
    rc('font', family='NanumGothic')
except:
    pass
plt.rcParams['axes.unicode_minus'] = False

AIRPORT  = 'RKTN'
OUTPUT24 = ROOT + '/paper/fig4_grid_2024.png'
OUTPUT25 = ROOT + '/paper/fig4_grid_2025.png'
PAD      = 2

METHODS = {
    'HoFeL (Proposed)': (ROOT + '/outputs/hofel_proposed_v5', '#e74c3c', '-',  2.0),
    'FedAvg':           (ROOT + '/outputs/hofel_fedavg_fair', '#3498db', '--', 1.3),
    'FedPer':           (ROOT + '/outputs/hofel_fedper_fair', '#2ecc71', ':',  1.3),
    'Ditto':            (ROOT + '/outputs/hofel_ditto_fair',  '#9b59b6', '-.', 1.3),
}

# run_len별 음영색
def shade_color(rl):
    if rl == 1: return '#BFDBFE'
    if rl <= 3: return '#FDE68A'
    if rl == 4: return '#FCA5A5'
    return '#BBF7D0'

# ── 공휴일 클러스터 추출 ──
def compute_run_length(df):
    df = df.sort_values('date').copy()
    df['non_working'] = (df['is_holiday'] == 1) | (df['is_weekend'] == 1)
    df['group'] = (df['non_working'] != df['non_working'].shift()).cumsum()
    group_len = df[df['non_working']].groupby('group')['non_working'].transform('sum')
    df.loc[df['non_working'], 'run_len'] = group_len
    df['run_len'] = df['run_len'].fillna(0).astype(int)
    return df

raw = pd.read_csv(ROOT + '/data/airport_data/RKTN.csv')
raw['date'] = pd.to_datetime(raw['date'])
raw = compute_run_length(raw)
raw['run_has_holiday'] = raw.groupby('group')['is_holiday'].transform('max')

hol_runs = raw[
    (raw['non_working']) & (raw['run_has_holiday'] == 1) &
    (raw['date'] >= '2024-01-15') & (raw['date'] <= '2025-12-31')
]

clusters = []
for grp, g in hol_runs.groupby('group'):
    rl = g['run_len'].max()
    clusters.append({
        'hol_start': g['date'].min(),
        'hol_end':   g['date'].max(),
        'run_len':   rl,
    })
clusters.sort(key=lambda x: x['hol_start'])

# ── 예측 데이터 로드 ──
def load_preds(path, airport, step=1):
    runs = []
    for r in range(3):
        try:
            df = pd.read_csv(f'{path}/run{r}_pred.csv')
            df['date'] = pd.to_datetime(df['date'])
            runs.append(df)
        except FileNotFoundError:
            pass
    if not runs:
        return None
    combined = pd.concat(runs)
    d = combined[(combined['step'] == step) & (combined['airport'] == airport)].copy()
    d = (d.groupby('date')
          .agg(pred_dep=('pred_dep', 'mean'),
               true_dep=('true_dep', 'mean'))
          .reset_index()
          .sort_values('date'))
    return d

print("Loading prediction data...")
pred_data = {}
actual_df = None
for name, (path, color, ls, lw) in METHODS.items():
    df = load_preds(path, AIRPORT)
    if df is not None:
        pred_data[name] = df
        if actual_df is None:
            actual_df = df[['date', 'true_dep']].copy()

ACTUAL_COLOR = '#1e293b'

def draw_grid(cluster_list, output, year_label, n_cols=4):
    n_rows = int(np.ceil(len(cluster_list) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(n_cols * 4.5, n_rows * 4.0))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    fig.subplots_adjust(hspace=0.65, wspace=0.30)

    for idx, cl in enumerate(cluster_list):
        row, col = divmod(idx, n_cols)
        ax = axes[row, col]

        hs = cl['hol_start']
        he = cl['hol_end']
        rl = cl['run_len']
        ws = hs - pd.Timedelta(days=PAD)
        we = he + pd.Timedelta(days=PAD)

        ax.set_facecolor('#FAFAFA')
        ax.axvspan(hs - pd.Timedelta(hours=12),
                   he + pd.Timedelta(hours=12),
                   color=shade_color(rl), alpha=0.55, zorder=0)

        act = actual_df[(actual_df['date'] >= ws) & (actual_df['date'] <= we)]
        ax.plot(act['date'], act['true_dep'],
                color=ACTUAL_COLOR, linewidth=2.0, linestyle='-',
                marker='o', markersize=4, zorder=5, label='Actual')

        for name, (path, color, ls, lw) in METHODS.items():
            if name not in pred_data:
                continue
            pred = pred_data[name]
            pred = pred[(pred['date'] >= ws) & (pred['date'] <= we)]
            ax.plot(pred['date'], pred['pred_dep'],
                    color=color, linewidth=lw, linestyle=ls,
                    zorder=4, alpha=0.9, label=name)

        if hs == he:
            date_str = hs.strftime('%m-%d')
        else:
            date_str = f"{hs.strftime('%m-%d')}~{he.strftime('%m-%d')}"
        ax.set_title(f'{date_str}  ({rl}일 연속)',
                     fontsize=10, fontweight='bold', pad=5)

        ax.set_xlim(ws, we)
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%m/%d'))
        ax.xaxis.set_major_locator(plt.matplotlib.dates.DayLocator(interval=1))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=40, ha='right', fontsize=9)
        ax.yaxis.set_major_formatter(
            plt.matplotlib.ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
        ax.tick_params(axis='y', labelsize=9)
        ax.grid(True, linestyle='--', alpha=0.30)

    for idx in range(len(cluster_list), n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        axes[row, col].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5,
               fontsize=11, frameon=True, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(f'공휴일 구간별 여객 예측 비교 — {AIRPORT} (대구), {year_label}\n'
                 f'(음영: 파랑=1일, 노랑=3일, 빨강=4일, 초록=5일+)',
                 fontsize=13, fontweight='bold', y=1.01)

    plt.savefig(output, dpi=180, bbox_inches='tight')
    print(f"Saved: {output}")
    plt.close()

clusters_2024 = [c for c in clusters if c['hol_start'].year == 2024]
clusters_2025 = [c for c in clusters if c['hol_start'].year == 2025]

draw_grid(clusters_2024, OUTPUT24, '2024')
draw_grid(clusters_2025, OUTPUT25, '2025')
