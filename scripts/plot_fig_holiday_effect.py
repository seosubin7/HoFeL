"""
공휴일 전후 여객수 변화 패턴 (d_to_holiday 기준)
- x축: 공휴일 기준 상대일 (-7 ~ +7), 0 = 공휴일 당일
- y축: 일반 구간 평균 대비 여객수 비율 (%)
- 11개 공항 평균 + 개별 공항 음영
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    from matplotlib import rc
    rc('font', family='NanumGothic')
except:
    pass
plt.rcParams['axes.unicode_minus'] = False

OUTPUT = ROOT + '/paper/fig_holiday_effect.png'

AIRPORTS = ['RKTN', 'RKTU', 'RKJB', 'RKNY',
            'RKJY', 'RKJJ', 'RKJK', 'RKPU', 'RKPS', 'RKTH', 'RKNW']
NAME_MAP = {
    'RKTN': '대구', 'RKTU': '청주', 'RKJB': '무안', 'RKNY': '양양',
    'RKJY': '여수', 'RKJJ': '광주', 'RKJK': '군산', 'RKPU': '울산',
    'RKPS': '사천', 'RKTH': '포항', 'RKNW': '원주',
}
DATA_PATH = ROOT + '/data/airport_data/'
WINDOW = 7  # ±7일

# ──────────────────────────────────────────────
# Load & compute per-airport ratio curves
# ──────────────────────────────────────────────
all_curves = []

for code in AIRPORTS:
    df = pd.read_csv(f'{DATA_PATH}{code}.csv')
    df['date'] = pd.to_datetime(df['date'])
    df['pax_total'] = df['pax_dep'] + df['pax_arr']

    # 정상 기간만 (코로나 제외)
    df = df[~df['date'].dt.year.isin([2020, 2021])].copy()
    df['dow'] = df['date'].dt.dayofweek  # 0=월, 6=일

    # 요일별 일반 구간 평균 (|d_to_holiday| > WINDOW)
    normal_df = df[df['d_to_holiday'].abs() > WINDOW]
    dow_mean = normal_df.groupby('dow')['pax_total'].mean()

    # d_to_holiday별 평균 비율 (같은 요일 대비)
    hol_df = df[df['d_to_holiday'].abs() <= WINDOW].copy()
    hol_df['baseline'] = hol_df['dow'].map(dow_mean)
    hol_df['ratio'] = hol_df['pax_total'] / hol_df['baseline'] * 100

    curve = (hol_df.groupby('d_to_holiday')['ratio'].mean() - 100).rename(code)
    all_curves.append(curve)

df_curves = pd.DataFrame(all_curves).T.sort_index()
df_curves.index = df_curves.index.astype(int)

mean_curve = df_curves.mean(axis=1)
std_curve  = df_curves.std(axis=1)

# ──────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 6))

x = df_curves.index.values


# 평균 곡선 (선만)
ax.plot(x, mean_curve, color='#9CA3AF', linewidth=1.2,
        zorder=3, label='11개 공항 평균')

# 점: 양수=빨강, 음수=파랑
for xi, yi in zip(x, mean_curve):
    color = '#DC2626' if yi > 0 else '#2563EB'
    ax.scatter(xi, yi, color=color, s=80, zorder=5, edgecolors='white', linewidths=0.8)

# 기준선 (0% = 일반 구간 평균)
ax.axhline(0, color='gray', linewidth=1.2, linestyle='--',
           zorder=3, label='일반 구간 평균 (0%)')


# 수치 표시 (평균)
for xi, yi in zip(x, mean_curve):
    offset = 0.4 if yi >= 0 else -0.4
    va = 'bottom' if yi >= 0 else 'top'
    sign = '+' if yi > 0 else ''
    ax.text(xi, yi + offset, f'{sign}{yi:.1f}%',
            ha='center', va=va, fontsize=17,
            color='#DC2626' if yi > 0 else '#2563EB',
            fontweight='bold')

# D-day 세로 점선
ax.axvline(0, color='#DC2626', linewidth=1.5, linestyle=':', zorder=3, alpha=0.8)

# 구간 레이블

ax.set_xticks(x)
ax.set_xticklabels([f'D{xi:+d}' if xi != 0 else 'D-day' for xi in x],
                   fontsize=15)
ax.set_ylabel('여객수 변화율 (%p)', fontsize=19)
ax.set_xlabel('공휴일 기준 상대일', fontsize=19, labelpad=12)
ax.legend(fontsize=14, loc='upper left')
ax.set_ylim(mean_curve.min() - 3.5, mean_curve.max() + 4.5)
ax.grid(True, linestyle='--', alpha=0.4)
ax.tick_params(axis='y', labelsize=15)

plt.tight_layout()
plt.savefig(OUTPUT, dpi=180, bbox_inches='tight')
print(f"Saved: {OUTPUT}")
plt.close()
