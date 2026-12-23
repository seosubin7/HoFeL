"""
Fig 5: HoFeL이 모든 베이스라인을 앞서는 공휴일 구간 선택
- margin (2nd-best - HoFeL) 기준 상위 + run_len 다양성 고려
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

try:
    from matplotlib import rc
    rc('font', family='NanumGothic')
except:
    pass
plt.rcParams['axes.unicode_minus'] = False

AIRPORT = 'RKTN'
OUTPUT  = ROOT + '/paper/fig5_best_prediction.png'
PAD     = 2

METHODS = {
    'HoFeL (Proposed)': (ROOT + '/outputs/hofel_proposed_v5', '#e74c3c', '-',  2.2),
    'FedAvg':           (ROOT + '/outputs/hofel_fedavg_fair', '#3498db', '--', 1.4),
    'FedPer':           (ROOT + '/outputs/hofel_fedper_fair', '#2ecc71', ':',  1.4),
    'Ditto':            (ROOT + '/outputs/hofel_ditto_fair',  '#9b59b6', '-.', 1.4),
}

SHADE_COLORS = {1: '#BFDBFE', 3: '#FDE68A', 5: '#BBF7D0'}

# HoFeL이 모든 베이스라인 대비 우위인 구간 (margin 큰 순, run_len 다양하게 선택)
PANELS = [
    # (run_len, hol_start, hol_end, title_ko, hofel_wmape, margin)
    (5,  '2025-10-03', '2025-10-07', '추석·개천절 2025\n(10/03~07)',  6.7, 2.58),
    (1,  '2025-10-09', '2025-10-09', '한글날 2025\n(10/09)',           8.2, 1.62),
    (1,  '2024-10-03', '2024-10-03', '개천절 2024\n(10/03)',           6.3, 0.31),
    (3,  '2025-06-06', '2025-06-08', '현충일 2025\n(06/06~08)',        6.7, 0.16),
    (3,  '2025-08-15', '2025-08-17', '광복절 2025\n(08/15~17)',        7.2, 0.05),
]

# ── 예측 데이터 로드 ──
def load_preds(path, airport):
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
    d = combined[combined['airport'] == airport].copy()
    # 날짜별로 가장 짧은 step(최근접 예측) 선택 후 run 평균
    d = d.sort_values('step')
    d = (d.groupby(['date', 'step'])
          .agg(pred_dep=('pred_dep', 'mean'), true_dep=('true_dep', 'mean'))
          .reset_index())
    d = d.sort_values('step').drop_duplicates('date', keep='first')
    return d.sort_values('date').reset_index(drop=True)

print("Loading prediction data...")
pred_data = {}
actual_df = None
for name, (path, color, ls, lw) in METHODS.items():
    df = load_preds(path, AIRPORT)
    if df is not None:
        pred_data[name] = df
        if actual_df is None:
            actual_df = df[['date', 'true_dep']].copy()
        print(f"  {name}: {df['date'].min().date()} ~ {df['date'].max().date()}")

# ── Plot: 1×5 그리드 ──
n_cols = 5
fig, axes = plt.subplots(1, n_cols, figsize=(n_cols * 4.0, 4.5))
fig.subplots_adjust(hspace=0.55, wspace=0.32)

ACTUAL_COLOR = '#2c3e50'

for col_idx, (rl, hol_s, hol_e, title_ko, hofel_wmape, margin) in enumerate(PANELS):
    ax = axes[col_idx]

    hol_start = pd.Timestamp(hol_s)
    hol_end   = pd.Timestamp(hol_e)
    win_start = hol_start - pd.Timedelta(days=PAD)
    win_end   = hol_end   + pd.Timedelta(days=PAD)

    shade_c = SHADE_COLORS.get(rl, '#E5E7EB')
    ax.set_facecolor('#FAFAFA')
    ax.axvspan(hol_start - pd.Timedelta(hours=12),
               hol_end   + pd.Timedelta(hours=12),
               color=shade_c, alpha=0.55, zorder=0)

    # Actual
    act = actual_df[(actual_df['date'] >= win_start) & (actual_df['date'] <= win_end)]
    ax.plot(act['date'], act['true_dep'],
            color=ACTUAL_COLOR, linewidth=2.0, linestyle='-',
            marker='o', markersize=4.5, zorder=5, label='Actual')

    # Predictions
    for name, (path, color, ls, lw) in METHODS.items():
        if name not in pred_data:
            continue
        pred = pred_data[name]
        pred = pred[(pred['date'] >= win_start) & (pred['date'] <= win_end)]
        if len(pred):
            ax.plot(pred['date'], pred['pred_dep'],
                    color=color, linewidth=lw, linestyle=ls,
                    zorder=4, alpha=0.9, label=name)

    # 제목: 공휴일명 + HoFeL wMAPE + margin
    ax.set_title(f'{title_ko}\nHoFeL {hofel_wmape:.1f}%  (↓{margin:.2f}%p)',
                 fontsize=9, fontweight='bold', pad=5)

    ax.set_xlim(win_start, win_end)
    ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%m/%d'))
    ax.xaxis.set_major_locator(plt.matplotlib.dates.DayLocator(interval=1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=40, ha='right', fontsize=8)
    ax.yaxis.set_major_formatter(
        plt.matplotlib.ticker.FuncFormatter(lambda x, _: f'{int(x/1000)}k'))
    ax.tick_params(axis='y', labelsize=8.5)
    ax.grid(True, linestyle='--', alpha=0.30)

    if col_idx == 0:
        ax.set_ylabel('일별 출발 여객 (명)', fontsize=10)

# 통합 범례 (선)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=5,
           fontsize=10, frameon=True, bbox_to_anchor=(0.5, -0.06))

# run_len 음영 범례
rl_patches = [
    mpatches.Patch(color='#BFDBFE', alpha=0.6, label='1일 연속'),
    mpatches.Patch(color='#FDE68A', alpha=0.6, label='3일 연속'),
    mpatches.Patch(color='#BBF7D0', alpha=0.6, label='5일+ 연속'),
]
fig.legend(handles=rl_patches, loc='lower center', ncol=3,
           fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.15))

fig.suptitle(f'HoFeL이 모든 베이스라인을 상회하는 공휴일 예측 구간 — {AIRPORT} (대구)\n'
             f'(wMAPE 기준, ↓ = 2nd-best 대비 개선 폭, 공휴일 ±{PAD}일 윈도우)',
             fontsize=12, fontweight='bold', y=1.03)

plt.savefig(OUTPUT, dpi=180, bbox_inches='tight')
print(f"Saved: {OUTPUT}")
plt.close()
