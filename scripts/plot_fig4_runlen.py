"""
Fig 4: 연속 비근무일 길이별 공휴일 예측 비교
- 각 run_len 카테고리별 대표 사례를 ±2일 윈도우로 표시
- 전체를 하나의 figure에 그리드 배치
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

AIRPORT = 'RKTN'
OUTPUT  = ROOT + '/paper/fig4_runlen_prediction.png'
PAD     = 2   # 공휴일 전후 ±2일

METHODS = {
    'HoFeL (Proposed)': (ROOT + '/outputs/hofel_proposed_v5', '#e74c3c', '-',  2.2),
    'FedAvg':           (ROOT + '/outputs/hofel_fedavg_fair', '#3498db', '--', 1.4),
    'FedPer':           (ROOT + '/outputs/hofel_fedper_fair', '#2ecc71', ':',  1.4),
    'Ditto':            (ROOT + '/outputs/hofel_ditto_fair',  '#9b59b6', '-.', 1.4),
}

# 카테고리별 holiday cluster 목록
# (run_len_label, hol_start, hol_end, title)
PANELS = [
    # ── 1일 ──────────────────────────────────
    ('1일',  '2024-08-15', '2024-08-15', '광복절 2024\n(08/15)'),
    ('1일',  '2024-10-03', '2024-10-03', '개천절 2024\n(10/03)'),
    ('1일',  '2024-10-09', '2024-10-09', '한글날 2024\n(10/09)'),
    ('1일',  '2025-01-01', '2025-01-01', '신정 2025\n(01/01)'),
    # ── 3일 ──────────────────────────────────
    ('3일',  '2024-03-01', '2024-03-01', '삼일절 2024\n(03/01~03)'),
    ('3일',  '2024-05-05', '2024-05-06', '어린이날 2024\n(05/05~06)'),
    ('3일',  '2025-01-28', '2025-01-30', '설날 2025\n(01/28~30)'),
    ('3일',  '2025-06-06', '2025-06-06', '현충일 2025\n(06/06~08)'),
    # ── 4일 ──────────────────────────────────
    ('4일',  '2024-02-09', '2024-02-12', '설날 2024\n(02/09~12)'),
    # ── 5일+ ─────────────────────────────────
    ('5일+', '2024-09-16', '2024-09-18', '추석 2024\n(09/14~18)'),
    ('5일+', '2025-10-05', '2025-10-07', '추석·개천절 2025\n(10/03~07)'),
]

# ──────────────────────────────────────────────
# 예측 데이터 로드
# ──────────────────────────────────────────────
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
        print(f"  {name}: {len(df)} rows, {df['date'].min().date()}~{df['date'].max().date()}")

# ──────────────────────────────────────────────
# 레이아웃: 카테고리별 행, 4열
# 4일·5일+ 공유 행
# ──────────────────────────────────────────────
CATS    = ['1일', '3일', '4일/5일+']
COL_MAX = 4

# 패널을 행으로 그루핑
rows = {
    '1일':      [p for p in PANELS if p[0] == '1일'],
    '3일':      [p for p in PANELS if p[0] == '3일'],
    '4일/5일+': [p for p in PANELS if p[0] in ('4일', '5일+')],
}

n_rows = len(CATS)
n_cols = COL_MAX

fig, axes = plt.subplots(n_rows, n_cols,
                          figsize=(n_cols * 3.8, n_rows * 3.5))
fig.subplots_adjust(hspace=0.55, wspace=0.35)

ACTUAL_COLOR = '#2c3e50'
ROW_COLORS   = {'1일': '#EFF6FF', '3일': '#FFF7ED', '4일/5일+': '#F0FDF4'}

for row_idx, (cat, panel_list) in enumerate(rows.items()):
    for col_idx in range(n_cols):
        ax = axes[row_idx, col_idx]

        # 남는 칸 숨기기
        if col_idx >= len(panel_list):
            ax.set_visible(False)
            continue

        _, hol_s, hol_e, title = panel_list[col_idx]
        hol_start = pd.Timestamp(hol_s)
        hol_end   = pd.Timestamp(hol_e)
        win_start = hol_start - pd.Timedelta(days=PAD)
        win_end   = hol_end   + pd.Timedelta(days=PAD)

        # 배경 음영
        ax.set_facecolor(ROW_COLORS[cat])
        ax.axvspan(hol_start - pd.Timedelta(hours=12),
                   hol_end   + pd.Timedelta(hours=12),
                   color='#f39c12', alpha=0.25, zorder=0)

        # Actual
        act = actual_df[(actual_df['date'] >= win_start) &
                        (actual_df['date'] <= win_end)]
        if len(act):
            ax.plot(act['date'], act['true_dep'],
                    color=ACTUAL_COLOR, linewidth=2.0, linestyle='-',
                    label='Actual', zorder=5,
                    marker='o', markersize=4)

        # Predictions
        for name, (path, color, ls, lw) in METHODS.items():
            if name not in pred_data:
                continue
            pred = pred_data[name]
            pred = pred[(pred['date'] >= win_start) & (pred['date'] <= win_end)]
            if len(pred):
                ax.plot(pred['date'], pred['pred_dep'],
                        color=color, linewidth=lw, linestyle=ls,
                        label=name, zorder=4, alpha=0.9)

        ax.set_title(title, fontsize=9, fontweight='bold', pad=4)
        ax.set_xlim(win_start, win_end)
        ax.xaxis.set_major_formatter(
            plt.matplotlib.dates.DateFormatter('%m/%d'))
        ax.xaxis.set_major_locator(
            plt.matplotlib.dates.DayLocator(interval=1))
        plt.setp(ax.xaxis.get_majorticklabels(),
                 rotation=40, ha='right', fontsize=7.5)
        ax.yaxis.set_major_formatter(
            plt.matplotlib.ticker.FuncFormatter(lambda x, _: f'{int(x/1000)}k'))
        ax.tick_params(axis='y', labelsize=8)
        ax.grid(True, linestyle='--', alpha=0.35)

    # 행 레이블 (왼쪽)
    axes[row_idx, 0].set_ylabel(f'【{cat}】\n출발 여객 (명)', fontsize=9,
                                 fontweight='bold', labelpad=6)

# 통합 범례
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels,
           loc='lower center', ncol=5,
           fontsize=9, frameon=True,
           bbox_to_anchor=(0.5, -0.03))

fig.suptitle(f'연속 비근무일 길이별 공휴일 예측 비교 — {AIRPORT} (대구)\n'
             f'(공휴일 ±{PAD}일 윈도우, 2024~2025 테스트 기간)',
             fontsize=13, fontweight='bold', y=1.02)

plt.savefig(OUTPUT, dpi=180, bbox_inches='tight')
print(f"\nSaved: {OUTPUT}")
plt.close()
