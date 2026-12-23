"""
공항별 일평균 여객수 - 정상 기간 vs 코로나19 기간 (가나다 순)
"""
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 한글 폰트 설정
try:
    from matplotlib import rc
    rc('font', family='NanumGothic')
except:
    pass
plt.rcParams['axes.unicode_minus'] = False

OUTPUT = ROOT + '/outputs/fig_airport_pax_covid.png'

# ──────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────
path = ROOT + '/data/airport_data/'
results = []
name_map = {
    'RKJB': '무안', 'RKJJ': '광주', 'RKJK': '군산', 'RKJY': '여수',
    'RKNW': '원주', 'RKNY': '양양',
    'RKPS': '사천', 'RKPU': '울산', 'RKTH': '포항',
    'RKTN': '대구', 'RKTU': '청주',
}

for f in sorted(os.listdir(path)):
    if not f.endswith('.csv'): continue
    code = f.replace('.csv', '')
    if code not in name_map: continue
    df = pd.read_csv(path + f)
    df['date'] = pd.to_datetime(df['date'])
    df['pax_total'] = df['pax_dep'] + df['pax_arr']
    normal = df[~df['date'].dt.year.isin([2020, 2021])]['pax_total'].mean()
    covid  = df[ df['date'].dt.year.isin([2020, 2021])]['pax_total'].mean()
    results.append({'name': name_map[code], 'normal': normal, 'covid': covid})

df_plot = pd.DataFrame(results).sort_values('name').reset_index(drop=True)
df_plot['change_pct'] = (df_plot['covid'] - df_plot['normal']) / df_plot['normal'] * 100

# ──────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 6))

x = np.arange(len(df_plot))
colors = ['#DC2626' if v > 0 else '#3B82F6' for v in df_plot['change_pct']]

bars = ax.bar(x, df_plot['change_pct'], color=colors,
              edgecolor='white', linewidth=0.6, zorder=3)

# 수치 레이블
for i, val in enumerate(df_plot['change_pct']):
    sign = '+' if val > 0 else ''
    offset = 2 if val >= 0 else -5
    va = 'bottom' if val >= 0 else 'top'
    ax.text(x[i], val + offset, f'{sign}{val:.0f}%',
            ha='center', va=va, fontsize=12,
            color='#DC2626' if val > 0 else '#2563EB',
            fontweight='bold')

# 기준선
ax.axhline(0, color='black', linewidth=0.8, zorder=4)

ax.set_xticks(x)
ax.set_xticklabels(df_plot['name'], fontsize=13)
ax.set_ylabel('여객수 변화율 (%)', fontsize=13)
ax.set_title('코로나19 기간 공항별 여객수 변화율\n(정상 기간 대비, 2020–2021 vs. 2015–2019·2022–2025)',
             fontsize=14, fontweight='bold', pad=10)
ax.tick_params(axis='y', labelsize=12)
ax.grid(True, axis='y', linestyle='--', alpha=0.4, zorder=0)
ax.set_ylim(min(df_plot['change_pct']) - 30, max(df_plot['change_pct']) + 45)

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#DC2626', label='증가 (관광 수요 중심)'),
                   Patch(facecolor='#3B82F6', label='감소')]
ax.legend(handles=legend_elements, fontsize=12, loc='upper right')

plt.tight_layout()
plt.savefig(OUTPUT, dpi=180, bbox_inches='tight')
print(f"Saved: {OUTPUT}")
plt.close()
