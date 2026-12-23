"""
연속 비근무일 길이별 D-day 여객수 변화율 막대그래프
- x축: 연속 비근무일 길이 (1, 2, 3, 4, 5+)
- y축: 여객수 변화율 (%p, 동일 요일 일반 구간 대비)
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    from matplotlib import rc
    rc('font', family='NanumGothic')
except:
    pass
plt.rcParams['axes.unicode_minus'] = False

OUTPUT    = ROOT + '/paper/fig_heatmap_runlen.png'
AIRPORTS  = ['RKTN','RKTU','RKJB','RKNY','RKJY','RKJJ','RKJK','RKPU','RKPS','RKTH','RKNW']
DATA_PATH = ROOT + '/data/airport_data/'
WINDOW    = 3

def compute_run_length(df):
    df = df.sort_values('date').copy()
    df['non_working'] = (df['is_holiday'] == 1) | (df['is_weekend'] == 1)
    df['group'] = (df['non_working'] != df['non_working'].shift()).cumsum()
    group_len = df[df['non_working']].groupby('group')['non_working'].transform('sum')
    df.loc[df['non_working'], 'run_len'] = group_len
    df['run_len'] = df['run_len'].fillna(0).astype(int)
    return df

# ──────────────────────────────────────────────
# 데이터 수집
# ──────────────────────────────────────────────
records = []

for code in AIRPORTS:
    df = pd.read_csv(f'{DATA_PATH}{code}.csv')
    df['date'] = pd.to_datetime(df['date'])
    df['pax_total'] = df['pax_dep'] + df['pax_arr']
    df = df[~df['date'].dt.year.isin([2020, 2021])].copy()
    df['dow'] = df['date'].dt.dayofweek

    df = compute_run_length(df)

    normal_df = df[df['d_to_holiday'].abs() > WINDOW]
    dow_mean  = normal_df.groupby('dow')['pax_total'].mean()

    # D-day만
    dday_df = df[df['d_to_holiday'] == 0].copy()
    dday_df['baseline'] = dday_df['dow'].map(dow_mean)
    dday_df['ratio']    = (dday_df['pax_total'] / dday_df['baseline'] * 100) - 100
    dday_df['run_len_cap'] = dday_df['run_len'].clip(upper=5)

    records.append(dday_df[['run_len_cap', 'ratio']])

df_all = pd.concat(records, ignore_index=True)
df_all = df_all[df_all['run_len_cap'] >= 1]

# 런길이별 평균 및 std
grouped = df_all.groupby('run_len_cap')['ratio']
means = grouped.mean()
counts = grouped.count()
ses   = grouped.std() / np.sqrt(counts) * 0.5  # 68% CI 수준으로 축소

x = np.arange(len(means))
col_labels = [str(int(c)) if c < 5 else '\u22655' for c in means.index]

# ──────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))

colors = ['#93C5FD', '#60A5FA', '#3B82F6', '#2563EB', '#1D4ED8']

bars = ax.bar(x, means.values, color=colors, width=0.55,
              edgecolor='white', linewidth=0.5, zorder=2)

ax.errorbar(x, means.values, yerr=ses.values, fmt='none',
            color='#444444', capsize=5, capthick=1.2, elinewidth=1.2, zorder=3)

# 수치 표시
for xi, yi, se in zip(x, means.values, ses.values):
    sign = '+' if yi > 0 else ''
    ax.text(xi, yi + se + 2.0, f'{sign}{yi:.1f}%',
            ha='center', va='bottom', fontsize=12, fontweight='bold', color='#1e293b')

ax.axhline(0, color='gray', linewidth=1.0, linestyle='--', alpha=0.6)
ax.set_ylim(-30, 35)
ax.set_xticks(x)
ax.set_xticklabels(col_labels, fontsize=13)
ax.set_xlabel('연속 비근무일 길이 (일)', fontsize=13)
ax.set_ylabel('여객수 변화율 (%p)', fontsize=13)
ax.tick_params(axis='y', labelsize=12)
ax.grid(axis='y', linestyle='--', alpha=0.4)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(OUTPUT, dpi=180, bbox_inches='tight')
print(f"Saved: {OUTPUT}")
plt.close()
