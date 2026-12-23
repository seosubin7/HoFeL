"""
Fig 5: 테스트 기간 전체 공휴일 예측 비교 (2024 / 2025 분리)
- x축: 공휴일 기준 상대일 (D0=공휴일 첫날)
- y축: 테스트 기간 일평균 대비 비율 (%)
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

AIRPORT  = 'RKTN'
OUTPUT24 = ROOT + '/paper/fig5_all_2024.png'
OUTPUT25 = ROOT + '/paper/fig5_all_2025.png'
PAD      = 2

METHODS = {
    'HoFeL (Proposed)': (ROOT + '/outputs/hofel_proposed_v5', '#e74c3c', '-',  2.0),
    'FedAvg':           (ROOT + '/outputs/hofel_fedavg_fair', '#3498db', '--', 1.3),
    'FedPer':           (ROOT + '/outputs/hofel_fedper_fair', '#2ecc71', ':',  1.3),
    'Ditto':            (ROOT + '/outputs/hofel_ditto_fair',  '#9b59b6', '-.', 1.3),
}

SHADE = {1: '#BFDBFE', 2: '#FDE68A', 3: '#FDE68A', 4: '#FCA5A5'}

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

daily_mean = actual_df['true_dep'].mean()
print(f"전체 일평균: {daily_mean:,.0f}명")

# ── 그리드 그리기 ──
def draw_grid(cluster_list, output, year_label, n_cols=4):
    n_rows = int(np.ceil(len(cluster_list) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(n_cols * 3.8, n_rows * 3.8))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    fig.subplots_adjust(hspace=0.70, wspace=0.35)

    ACTUAL_COLOR = '#2c3e50'

    for idx, cl in enumerate(cluster_list):
        row, col = divmod(idx, n_cols)
        ax = axes[row, col]

        hol_start = cl['hol_start']
        hol_end   = cl['hol_end']
        rl        = cl['run_len']
        hol_len   = (hol_end - hol_start).days + 1

        dates = pd.date_range(hol_start - pd.Timedelta(days=PAD),
                              hol_end   + pd.Timedelta(days=PAD), freq='D')
        xs = list(range(len(dates)))

        # x 레이블
        x_labels = []
        for d in dates:
            offset = (d - hol_start).days
            if offset < 0:
                x_labels.append(f'D{offset}')
            elif offset < hol_len:
                x_labels.append('D0' if offset == 0 else f'D+{offset}')
            else:
                x_labels.append(f'D+{offset}')

        # 공휴일 음영
        hol_xs = [i for i, d in enumerate(dates) if hol_start <= d <= hol_end]
        if hol_xs:
            ax.axvspan(min(hol_xs) - 0.5, max(hol_xs) + 0.5,
                       color=shade_color(rl), alpha=0.50, zorder=0)
        ax.set_facecolor('#FAFAFA')

        # 100% 기준선
        ax.axhline(100, color='gray', linewidth=0.8, linestyle=':', alpha=0.6)

        # Actual
        act_vals = []
        for d in dates:
            row_ = actual_df[actual_df['date'] == d]['true_dep']
            act_vals.append(row_.values[0] / daily_mean * 100 if len(row_) else np.nan)
        ax.plot(xs, act_vals, color=ACTUAL_COLOR, linewidth=1.8, linestyle='-',
                marker='o', markersize=4, zorder=5, label='Actual')

        # Predictions
        for name, (path, color, ls, lw) in METHODS.items():
            if name not in pred_data:
                continue
            df = pred_data[name]
            pred_vals = []
            for d in dates:
                row_ = df[df['date'] == d]['pred_dep']
                pred_vals.append(row_.values[0] / daily_mean * 100 if len(row_) else np.nan)
            ax.plot(xs, pred_vals, color=color, linewidth=lw, linestyle=ls,
                    zorder=4, alpha=0.9, label=name)

        # 제목
        if hol_start == hol_end:
            date_str = hol_start.strftime('%m/%d')
        else:
            date_str = f"{hol_start.strftime('%m/%d')}~{hol_end.strftime('%m/%d')}"
        ax.set_title(f'{date_str}  ({rl}일 연속)',
                     fontsize=9.5, fontweight='bold', pad=5)

        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=8, rotation=35, ha='right')
        ax.yaxis.set_major_formatter(
            plt.matplotlib.ticker.FuncFormatter(lambda x, _: f'{int(x)}%'))
        ax.tick_params(axis='y', labelsize=8.5)
        ax.grid(True, axis='y', linestyle='--', alpha=0.25)
        if col == 0:
            ax.set_ylabel('일평균 대비 (%)', fontsize=8.5)

    # 빈 칸 숨기기
    for idx in range(len(cluster_list), n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r, c].set_visible(False)

    # 범례
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5,
               fontsize=10, frameon=True, bbox_to_anchor=(0.5, -0.03))

    shade_patches = [
        mpatches.Patch(color='#BFDBFE', alpha=0.6, label='1일'),
        mpatches.Patch(color='#FDE68A', alpha=0.6, label='2~3일'),
        mpatches.Patch(color='#FCA5A5', alpha=0.6, label='4일'),
        mpatches.Patch(color='#BBF7D0', alpha=0.6, label='5일+'),
    ]
    fig.legend(handles=shade_patches, loc='lower center', ncol=4,
               fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.08))

    fig.suptitle(
        f'공휴일 구간별 예측 비교 — {AIRPORT} (대구), {year_label}\n'
        f'(x축: 공휴일 기준 상대일, y축: 테스트 기간 일평균 대비 비율)',
        fontsize=12, fontweight='bold', y=1.01)

    plt.savefig(output, dpi=180, bbox_inches='tight')
    print(f"Saved: {output}")
    plt.close()

draw_grid(clusters, ROOT + '/paper/fig5_all.png', '2024~2025', n_cols=5)
