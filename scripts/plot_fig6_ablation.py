"""
Fig 6: Ablation Study 결과 — 구간별 wMAPE 막대그래프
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
OUTPUT  = ROOT + '/paper/fig6_ablation.png'

VARIANTS = {
    'HoFeL\n(Proposed)':          ROOT + '/outputs/hofel_proposed_v5',
    'w/o Holiday\nWeight':        ROOT + '/outputs/hofel_abl_base',
    'w/o Holiday Weight\n+ MLP':  ROOT + '/outputs/hofel_abl_mlp',
    'w/o Holiday Weight\n+ Oversamp': ROOT + '/outputs/hofel_abl_oversamp',
}

COLORS = {
    'HoFeL\n(Proposed)':          '#e74c3c',
    'w/o Holiday\nWeight':        '#95a5a6',
    'w/o Holiday Weight\n+ MLP':  '#95a5a6',
    'w/o Holiday Weight\n+ Oversamp': '#95a5a6',
}

def load_preds(path, airport):
    runs = []
    for r in range(3):
        try:
            df = pd.read_csv(f'{path}/run{r}_pred.csv')
            df['date'] = pd.to_datetime(df['date'])
            runs.append(df)
        except FileNotFoundError:
            pass
    if not runs: return None
    combined = pd.concat(runs)
    d = combined[combined['airport'] == airport].copy()
    d = (d.groupby(['date','step'])
          .agg(pred_dep=('pred_dep','mean'), true_dep=('true_dep','mean'))
          .reset_index())
    return d.sort_values('step').drop_duplicates('date', keep='first').sort_values('date').reset_index(drop=True)

def compute_run_length(df):
    df = df.sort_values('date').copy()
    df['non_working'] = (df['is_holiday']==1)|(df['is_weekend']==1)
    df['group'] = (df['non_working']!=df['non_working'].shift()).cumsum()
    group_len = df[df['non_working']].groupby('group')['non_working'].transform('sum')
    df.loc[df['non_working'],'run_len'] = group_len
    df['run_len'] = df['run_len'].fillna(0).astype(int)
    return df

raw = pd.read_csv(ROOT + '/data/airport_data/RKTN.csv')
raw['date'] = pd.to_datetime(raw['date'])
raw = compute_run_length(raw)
raw['run_has_holiday'] = raw.groupby('group')['is_holiday'].transform('max')
hol_dates = set(raw[
    (raw['non_working']) & (raw['run_has_holiday']==1) &
    (raw['date']>='2024-01-15') & (raw['date']<='2025-12-31')
]['date'])

def wmape(pred, true):
    mask = ~(np.isnan(pred)|np.isnan(true)) & (true != 0)
    return np.abs(pred[mask]-true[mask]).sum() / np.abs(true[mask]).sum() * 100

results = {'전체': {}, '공휴일': {}, '일반': {}}

for name, path in VARIANTS.items():
    df = load_preds(path, AIRPORT)
    if df is None: continue
    hol_mask = df['date'].isin(hol_dates)
    results['전체'][name]  = wmape(df['pred_dep'].values, df['true_dep'].values)
    results['공휴일'][name] = wmape(df[hol_mask]['pred_dep'].values, df[hol_mask]['true_dep'].values)
    results['일반'][name]  = wmape(df[~hol_mask]['pred_dep'].values, df[~hol_mask]['true_dep'].values)

# ── Plot: 1×3 서브플롯 ──
fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
fig.subplots_adjust(wspace=0.35)

names  = list(VARIANTS.keys())
x      = np.arange(len(names))
width  = 0.55
bar_colors = [COLORS[n] for n in names]

for ax, (seg, data) in zip(axes, results.items()):
    vals = [data[n] for n in names]
    bars = ax.bar(x, vals, width=width, color=bar_colors,
                  edgecolor='white', linewidth=0.8, zorder=3)

    # 수치 레이블
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                f'{v:.2f}%', ha='center', va='bottom', fontsize=9.5, fontweight='bold')

    ax.set_title(f'{seg} 구간', fontsize=12, fontweight='bold', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel('wMAPE (%)', fontsize=10)
    ax.set_ylim(0, max(vals) * 1.20)
    ax.yaxis.set_major_formatter(
        plt.matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.1f}%'))
    ax.tick_params(axis='y', labelsize=9)
    ax.grid(True, axis='y', linestyle='--', alpha=0.35, zorder=0)
    ax.set_axisbelow(True)

    # HoFeL 강조 표시
    axes_min = ax.get_ylim()[0]
    bars[0].set_edgecolor('#c0392b')
    bars[0].set_linewidth(2.0)

fig.suptitle(f'Ablation Study — {AIRPORT} (대구)\n(wMAPE 기준, 낮을수록 우수)',
             fontsize=13, fontweight='bold', y=1.03)

plt.savefig(OUTPUT, dpi=180, bbox_inches='tight')
print(f"Saved: {OUTPUT}")
plt.close()
