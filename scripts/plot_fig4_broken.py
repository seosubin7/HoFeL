"""
Fig 4: 공휴일 구간만 잘라서 하나의 그래프에 이어 붙이기
- 각 공휴일 ±2일 윈도우를 순서대로 배치
- 구간 사이에 // 끊김 표시
- run_len별 배경색 구분
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
import warnings
warnings.filterwarnings('ignore')

try:
    from matplotlib import rc
    rc('font', family='NanumGothic')
except:
    pass
plt.rcParams['axes.unicode_minus'] = False

AIRPORT = 'RKTN'
OUTPUT  = ROOT + '/paper/fig4_broken.png'
PAD     = 2   # 공휴일 전후 ±2일

METHODS = {
    'HoFeL (Proposed)': (ROOT + '/outputs/hofel_proposed_v5', '#e74c3c', '-',  2.0),
    'FedAvg':           (ROOT + '/outputs/hofel_fedavg_fair', '#3498db', '--', 1.3),
    'FedPer':           (ROOT + '/outputs/hofel_fedper_fair', '#2ecc71', ':',  1.3),
    'Ditto':            (ROOT + '/outputs/hofel_ditto_fair',  '#9b59b6', '-.', 1.3),
}

SHADE = {
    1: ('#BFDBFE', '1일'),
    3: ('#FDE68A', '3일'),
    4: ('#FCA5A5', '4일'),
    5: ('#BBF7D0', '5일+'),
}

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

# 예측 기간 내 공휴일 포함 구간만
hol_runs = raw[(raw['non_working']) & (raw['run_has_holiday'] == 1) &
               (raw['date'] >= '2024-01-15') & (raw['date'] <= '2025-12-25')]

clusters = []
for grp, g in hol_runs.groupby('group'):
    rl = min(g['run_len'].max(), 5)
    clusters.append({
        'hol_start': g['date'].min(),
        'hol_end':   g['date'].max(),
        'run_len':   rl,
        'win_start': g['date'].min() - pd.Timedelta(days=PAD),
        'win_end':   g['date'].max() + pd.Timedelta(days=PAD),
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

# ── 세그먼트별 x좌표 계산 ──
# 각 윈도우의 날짜를 연속 정수 인덱스로 변환
GAP = 3   # 구간 사이 간격 (칸 수)

seg_list    = []   # (seg_idx, date) -> x 좌표 매핑 포함
x_ticks     = []   # x 위치
x_labels    = []   # x 레이블 (월/일)
seg_bounds  = []   # (x_start, x_end, run_len, title) per cluster
x_cursor    = 0

for cl in clusters:
    dates_in_win = pd.date_range(cl['win_start'], cl['win_end'], freq='D')
    n = len(dates_in_win)
    x_start = x_cursor

    for i, d in enumerate(dates_in_win):
        seg_list.append({'date': d, 'x': x_cursor + i})
        # 레이블: 시작·끝·공휴일 당일만
        if i == 0 or i == n-1 or (cl['hol_start'] <= d <= cl['hol_end']):
            x_ticks.append(x_cursor + i)
            x_labels.append(d.strftime('%m/%d'))

    x_end = x_cursor + n - 1
    rl    = cl['run_len']
    title = f"{cl['hol_start'].strftime('%y.%m.%d')}~{cl['hol_end'].strftime('%m.%d')}"
    seg_bounds.append((x_start, x_end, rl, title))
    x_cursor += n + GAP

seg_df = pd.DataFrame(seg_list).drop_duplicates('date').set_index('date')['x']

# ── Plot ──
fig, ax = plt.subplots(figsize=(22, 5.5))

# 구간별 배경색 + 공휴일 음영
drawn_shade = set()
for x_start, x_end, rl, title in seg_bounds:
    shade_color = SHADE.get(rl, ('#F3F4F6', '?'))[0]
    shade_label = SHADE.get(rl, ('#F3F4F6', '?'))[1]

    # 전체 윈도우 배경 (연하게)
    ax.axvspan(x_start - 0.5, x_end + 0.5,
               color=shade_color, alpha=0.30, zorder=0)

    # 공휴일 당일 진하게
    cl = next((c for c in clusters
               if c['hol_start'].strftime('%y.%m.%d') == title.split('~')[0]), None)
    if cl is None:
        continue
    hol_dates = pd.date_range(cl['hol_start'], cl['hol_end'], freq='D')
    for hd in hol_dates:
        if hd in seg_df.index:
            hx = float(seg_df[hd])
            ax.axvspan(hx - 0.5, hx + 0.5,
                       color=shade_color, alpha=0.65, zorder=0,
                       label=f'공휴일 {shade_label}' if shade_label not in drawn_shade else '_nolegend_')
            drawn_shade.add(shade_label)

    # 구간 제목
    mid_x = (x_start + x_end) / 2
    ax.text(mid_x, ax.get_ylim()[1] if ax.get_ylim()[1] != 1.0 else 1,
            title, ha='center', va='bottom', fontsize=7.5,
            color='#374151', fontweight='bold',
            transform=ax.get_xaxis_transform())

    # // 끊김 표시 (구간 사이)
    if x_end + GAP < x_cursor:
        for dx in [x_end + 1.2, x_end + 1.8]:
            ax.plot([dx, dx + 0.4], [-0.03, 0.03],
                    transform=ax.get_xaxis_transform(),
                    color='#9CA3AF', linewidth=1.5, clip_on=False)

# Actual + Predictions 선 그리기
all_method_lines = {}
for name, (path, color, ls, lw) in METHODS.items():
    if name in pred_data:
        all_method_lines[name] = (color, ls, lw)

first_plot = {n: True for n in ['Actual'] + list(all_method_lines.keys())}

for cl in clusters:
    dates_in_win = pd.date_range(cl['win_start'], cl['win_end'], freq='D')
    xs = [seg_df[d] for d in dates_in_win if d in seg_df.index]
    dates_filt = [d for d in dates_in_win if d in seg_df.index]

    # Actual
    act_vals = [actual_df[actual_df['date'] == d]['true_dep'].values for d in dates_filt]
    act_vals = [v[0] if len(v) else np.nan for v in act_vals]
    ax.plot(xs, act_vals,
            color='#1e293b', linewidth=1.8, linestyle='-',
            marker='o', markersize=3.5, zorder=5,
            label='Actual' if first_plot['Actual'] else '_nolegend_')
    first_plot['Actual'] = False

    # Predictions
    for name, (color, ls, lw) in all_method_lines.items():
        df = pred_data[name]
        pred_vals = [df[df['date'] == d]['pred_dep'].values for d in dates_filt]
        pred_vals = [v[0] if len(v) else np.nan for v in pred_vals]
        ax.plot(xs, pred_vals,
                color=color, linewidth=lw, linestyle=ls, zorder=4, alpha=0.9,
                label=name if first_plot[name] else '_nolegend_')
        first_plot[name] = False

# 구간 제목 다시 (ylim 확정 후)
for x_start, x_end, rl, title in seg_bounds:
    mid_x = (x_start + x_end) / 2
    ymax  = ax.get_ylim()[1]
    ax.text(mid_x, ymax * 0.97, title,
            ha='center', va='top', fontsize=7.5,
            color='#374151', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                      edgecolor='#D1D5DB', alpha=0.8))

# // 끊김 기호
ymin, ymax = ax.get_ylim()
for x_start, x_end, rl, title in seg_bounds:
    for sign_x in [x_end + 0.9, x_end + 1.4]:
        if sign_x < x_cursor - GAP + 1:
            ax.annotate('', xy=(sign_x + 0.3, ymin + (ymax-ymin)*0.15),
                        xytext=(sign_x, ymin + (ymax-ymin)*0.05),
                        arrowprops=dict(arrowstyle='-', color='#9CA3AF', lw=1.5))

# 축
ax.set_xticks(x_ticks)
ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=7.5)
ax.set_xlim(-0.5, x_cursor - GAP + 0.5)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.set_ylabel('일별 출발 여객 (명)', fontsize=11)
ax.set_title(
    f'테스트 기간 공휴일 구간 예측 비교 — {AIRPORT} (대구)  '
    f'[공휴일 ±{PAD}일, 2024~2025]',
    fontsize=12, fontweight='bold', pad=10)
ax.grid(True, axis='y', linestyle='--', alpha=0.3)

# 범례
shade_patches = [mpatches.Patch(color=v[0], alpha=0.6, label=f'공휴일 {v[1]}')
                 for v in SHADE.values()]
handles, labels = ax.get_legend_handles_labels()
line_h = [(h, l) for h, l in zip(handles, labels)
          if l in ('Actual', *all_method_lines.keys())]
ax.legend(handles=shade_patches + [h for h, l in line_h],
          labels=[p.get_label() for p in shade_patches] + [l for h, l in line_h],
          loc='upper left', fontsize=9, framealpha=0.9, ncol=3)

plt.tight_layout()
plt.savefig(OUTPUT, dpi=180, bbox_inches='tight')
print(f"Saved: {OUTPUT}")
plt.close()
