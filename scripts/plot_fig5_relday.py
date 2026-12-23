"""
Fig 5: run_len별 대표 공휴일 예측 비교
- x축: 공휴일 기준 상대일 (D0=공휴일 첫날, PAD=±2일)
- y축: 테스트 기간 일평균 대비 비율 (%)
- 2×2 레이아웃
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
OUTPUT  = ROOT + '/paper/fig5_relday.png'
PAD     = 2

METHODS = {
    'HoFeL (Proposed)': (ROOT + '/outputs/hofel_proposed_v5', '#e74c3c', '-',  2.2),
    'FedAvg':           (ROOT + '/outputs/hofel_fedavg_fair', '#3498db', '--', 1.4),
    'FedPer':           (ROOT + '/outputs/hofel_fedper_fair', '#2ecc71', ':',  1.4),
    'Ditto':            (ROOT + '/outputs/hofel_ditto_fair',  '#9b59b6', '-.', 1.4),
}

# run_len별 배경색
SHADE = {1: '#BFDBFE', 3: '#FDE68A', 4: '#FCA5A5', 5: '#BBF7D0'}

# 대표 패널 (run_len, hol_start, hol_end, 제목)
PANELS = [
    (1, '2024-10-03', '2024-10-03', '개천절 2024\n(1일 연속)'),
    (3, '2025-06-06', '2025-06-08', '현충일 2025\n(3일 연속)'),
    (4, '2024-02-09', '2024-02-12', '설날 2024\n(4일 연속)'),
    (5, '2025-10-03', '2025-10-07', '추석·개천절 2025\n(5일 연속)'),
]

# ── 예측 데이터 로드 (날짜별 최단 step) ──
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

# ── 전체 테스트 기간 일평균 (정규화 기준) ──
daily_mean = actual_df['true_dep'].mean()
print(f"전체 일평균: {daily_mean:,.0f}명")

# ── Plot ──
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()
fig.subplots_adjust(hspace=0.55, wspace=0.35)

ACTUAL_COLOR = '#2c3e50'

for idx, (rl, hol_s, hol_e, title) in enumerate(PANELS):
    ax = axes[idx]

    hol_start = pd.Timestamp(hol_s)
    hol_end   = pd.Timestamp(hol_e)
    hol_len   = (hol_end - hol_start).days + 1  # 공휴일 일수

    # 날짜 시퀀스: D-PAD ~ D+(hol_len-1)+PAD
    dates = pd.date_range(hol_start - pd.Timedelta(days=PAD),
                          hol_end   + pd.Timedelta(days=PAD), freq='D')
    n = len(dates)
    xs = list(range(n))

    # x 레이블: D-2, D-1, D0, D1, ..., D(hol_len-1), D+1, D+2
    x_labels = []
    for i, d in enumerate(dates):
        offset = (d - hol_start).days
        if offset < 0:
            x_labels.append(f'D{offset}')
        elif offset < hol_len:
            x_labels.append(f'D+{offset}' if offset > 0 else 'D0')
        else:
            post = offset - hol_len + 1
            x_labels.append(f'D+{offset}')

    # 공휴일 구간 음영
    hol_xs = [i for i, d in enumerate(dates)
               if hol_start <= d <= hol_end]
    if hol_xs:
        ax.axvspan(min(hol_xs) - 0.5, max(hol_xs) + 0.5,
                   color=SHADE.get(rl, '#E5E7EB'), alpha=0.5, zorder=0)

    ax.set_facecolor('#FAFAFA')

    # Actual
    act_vals = []
    for d in dates:
        row = actual_df[actual_df['date'] == d]['true_dep']
        act_vals.append(row.values[0] / daily_mean * 100 if len(row) else np.nan)

    ax.plot(xs, act_vals,
            color=ACTUAL_COLOR, linewidth=2.0, linestyle='-',
            marker='o', markersize=5, zorder=5, label='Actual')

    # Predictions
    for name, (path, color, ls, lw) in METHODS.items():
        if name not in pred_data:
            continue
        df = pred_data[name]
        pred_vals = []
        for d in dates:
            row = df[df['date'] == d]['pred_dep']
            pred_vals.append(row.values[0] / daily_mean * 100 if len(row) else np.nan)
        ax.plot(xs, pred_vals,
                color=color, linewidth=lw, linestyle=ls,
                zorder=4, alpha=0.9, label=name)

    # 평균선 (100% 기준선)
    ax.axhline(100, color='gray', linewidth=0.8, linestyle=':', alpha=0.6, zorder=1)

    ax.set_title(title, fontsize=11, fontweight='bold', pad=6)
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=9, rotation=30, ha='right')
    ax.yaxis.set_major_formatter(
        plt.matplotlib.ticker.FuncFormatter(lambda x, _: f'{int(x)}%'))
    ax.tick_params(axis='y', labelsize=9)
    ax.set_ylabel('일평균 대비 비율 (%)', fontsize=9)
    ax.grid(True, axis='y', linestyle='--', alpha=0.30)

# 통합 범례
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=5,
           fontsize=10, frameon=True, bbox_to_anchor=(0.5, -0.04))

# run_len 음영 범례
shade_patches = [
    mpatches.Patch(color='#BFDBFE', alpha=0.6, label='1일 연속'),
    mpatches.Patch(color='#FDE68A', alpha=0.6, label='3일 연속'),
    mpatches.Patch(color='#FCA5A5', alpha=0.6, label='4일 연속'),
    mpatches.Patch(color='#BBF7D0', alpha=0.6, label='5일+ 연속'),
]
fig.legend(handles=shade_patches, loc='lower center', ncol=4,
           fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.10))

fig.suptitle(f'연속 비근무일 길이별 공휴일 예측 비교 — {AIRPORT} (대구)\n'
             f'(x축: 공휴일 기준 상대일, y축: 테스트 기간 일평균 대비 비율)',
             fontsize=12, fontweight='bold', y=1.02)

plt.savefig(OUTPUT, dpi=180, bbox_inches='tight')
print(f"Saved: {OUTPUT}")
plt.close()
