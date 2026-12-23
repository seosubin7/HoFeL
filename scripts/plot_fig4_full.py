"""
Fig 4: 2024~2025 전체 테스트 기간 예측 vs 실제
- 하나의 그래프에 전체 기간 표시
- 공휴일 구간을 run_len별 색상으로 음영 처리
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
OUTPUT  = ROOT + '/paper/fig4_full_period.png'
PAD     = 1  # 공휴일 전후 ±1일 음영

METHODS = {
    'HoFeL (Proposed)': (ROOT + '/outputs/hofel_proposed_v5', '#e74c3c', '-',  2.0),
    'FedAvg':           (ROOT + '/outputs/hofel_fedavg_fair', '#3498db', '--', 1.3),
    'FedPer':           (ROOT + '/outputs/hofel_fedper_fair', '#2ecc71', ':',  1.3),
    'Ditto':            (ROOT + '/outputs/hofel_ditto_fair',  '#9b59b6', '-.', 1.3),
}

# run_len별 음영 색상
SHADE = {
    1:   ('#BFDBFE', '1일'),    # 파랑
    3:   ('#FDE68A', '3일'),    # 노랑
    4:   ('#FCA5A5', '4일'),    # 빨강
    5:   ('#BBF7D0', '5일+'),   # 초록
}

# ──────────────────────────────────────────────
# 공휴일 구간 계산
# ──────────────────────────────────────────────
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

# 공휴일이 포함된 연속 구간 추출 (is_holiday=1이 하나라도 있는 run)
raw['run_has_holiday'] = raw.groupby('group')['is_holiday'].transform('max')
hol_runs = raw[(raw['non_working']) & (raw['run_has_holiday'] == 1) &
               (raw['date'] >= '2024-01-15') & (raw['date'] <= '2025-12-31')]

# run별 start/end/run_len 추출
holiday_bands = []
for grp, g in hol_runs.groupby('group'):
    rl = g['run_len'].max()
    rl_cap = min(rl, 5)
    holiday_bands.append({
        'start':   g['date'].min(),
        'end':     g['date'].max(),
        'run_len': rl_cap,
    })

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
        print(f"  {name}: {df['date'].min().date()} ~ {df['date'].max().date()}")

# ──────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(20, 6))

# 공휴일 구간 음영
drawn_labels = set()
for band in holiday_bands:
    rl  = band['run_len']
    if rl not in SHADE:
        continue
    color, label = SHADE[rl]
    ax.axvspan(band['start'] - pd.Timedelta(days=PAD),
               band['end']   + pd.Timedelta(days=PAD),
               color=color, alpha=0.45, zorder=0,
               label=label if label not in drawn_labels else '_nolegend_')
    drawn_labels.add(label)

# Actual
ax.plot(actual_df['date'], actual_df['true_dep'],
        color='#1e293b', linewidth=1.6, linestyle='-',
        label='Actual', zorder=5, alpha=0.9)

# Predictions
for name, (path, color, ls, lw) in METHODS.items():
    if name not in pred_data:
        continue
    df = pred_data[name]
    ax.plot(df['date'], df['pred_dep'],
            color=color, linewidth=lw, linestyle=ls,
            label=name, zorder=4, alpha=0.85)

# 축 설정
ax.set_xlim(pd.Timestamp('2024-01-15'), pd.Timestamp('2025-12-31'))
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%y/%m'))
ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(interval=2))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=10)
ax.yaxis.set_major_formatter(
    plt.matplotlib.ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.set_ylabel('일별 출발 여객 (명)', fontsize=12)
ax.set_xlabel('날짜 (2024~2025)', fontsize=12)
ax.set_title(
    f'테스트 기간 전체 예측 비교 — {AIRPORT} (대구)\n'
    '(음영: 공휴일 포함 연속 비근무일 구간, run_len별 색상 구분)',
    fontsize=13, fontweight='bold', pad=10)
ax.grid(True, linestyle='--', alpha=0.3)

# 범례 정렬: 음영 범례 먼저, 선 범례 뒤
handles, labels = ax.get_legend_handles_labels()
# 음영 범례 패치 순서 맞추기
shade_patches = [mpatches.Patch(color=v[0], alpha=0.55, label=f'공휴일 {v[1]}')
                 for k, v in sorted(SHADE.items())]
line_handles  = [h for h, l in zip(handles, labels) if l in ('Actual', *METHODS.keys())]
line_labels   = [l for l in labels if l in ('Actual', *METHODS.keys())]

ax.legend(handles=shade_patches + line_handles,
          labels=[p.get_label() for p in shade_patches] + line_labels,
          loc='upper left', fontsize=9.5, framealpha=0.9, ncol=2)

plt.tight_layout()
plt.savefig(OUTPUT, dpi=180, bbox_inches='tight')
print(f"\nSaved: {OUTPUT}")
plt.close()
