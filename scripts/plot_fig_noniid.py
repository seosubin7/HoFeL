"""
Non-IID 이질성 시각화 — 월별 히트맵 (공항 × 월)
- 행: 공항 (수요 규모 순 정렬)
- 열: 월 (1~12월)
- 색: 정규화 월평균 여객수 (공항 내 0~1)
- 오른쪽: 연평균 여객수 바차트
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings('ignore')

try:
    from matplotlib import rc
    rc('font', family='NanumGothic')
except:
    pass
plt.rcParams['axes.unicode_minus'] = False

OUTPUT    = ROOT + '/paper/fig_noniid.png'
DATA_PATH = ROOT + '/data/airport_data/'

AIRPORTS = {
    'RKTU': '청주',
    'RKTN': '대구',
    'RKJJ': '광주',
    'RKJY': '여수',
    'RKPU': '울산',
    'RKJK': '군산',
    'RKPS': '사천',
    'RKTH': '포항',
    'RKNW': '원주',
    'RKJB': '무안',
    'RKNY': '양양',
}

MONTHS_KO = ['1월','2월','3월','4월','5월','6월',
             '7월','8월','9월','10월','11월','12월']

# ── 데이터 로드 ──
monthly = {}   # code → 월별 평균 pax (Series, index=1~12)
annual  = {}   # code → 연평균 pax

for code in AIRPORTS:
    df = pd.read_csv(f'{DATA_PATH}{code}.csv')
    df['date'] = pd.to_datetime(df['date'])
    df = df[~df['date'].dt.year.isin([2020, 2021])]
    df['pax']   = df['pax_dep'] + df['pax_arr']
    df['month'] = df['date'].dt.month
    monthly[code] = df.groupby('month')['pax'].mean()
    annual[code]  = df['pax'].mean()

# 연평균 기준 내림차순 정렬
order = sorted(AIRPORTS.keys(), key=lambda c: annual[c], reverse=True)

# 히트맵 행렬: 공항별 정규화 (0~1)
mat = []
for code in order:
    mon = monthly[code].reindex(range(1, 13)).values.astype(float)
    norm = (mon - mon.min()) / (mon.max() - mon.min())
    mat.append(norm)
mat = np.array(mat)   # shape (11, 12)

# ── 커스텀 컬러맵 ──
cmap = LinearSegmentedColormap.from_list(
    'demand', ['#FFF9F0', '#FFD580', '#FF8C42', '#D94F2B', '#7B1A0E'], N=256)

# ── Plot ──
fig, ax_heat = plt.subplots(figsize=(12, 7))

# ── 히트맵 ──
im = ax_heat.imshow(mat, cmap=cmap, aspect='auto',
                    vmin=0, vmax=1, interpolation='nearest')


# 축
ax_heat.set_xticks(range(12))
ax_heat.set_xticklabels(MONTHS_KO, fontsize=16)
ax_heat.set_yticks(range(len(order)))
ax_heat.set_yticklabels([AIRPORTS[c] for c in order], fontsize=16)
ax_heat.set_xlabel('', fontsize=16)

# 컬러바
cbar = plt.colorbar(im, ax=ax_heat, shrink=0.85, pad=0.02, orientation='vertical')
cbar.set_label('공항 내 정규화 여객수', fontsize=14, labelpad=16)
cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
cbar.ax.tick_params(labelsize=14)




plt.savefig(OUTPUT, dpi=180, bbox_inches='tight')
print(f"Saved: {OUTPUT}")
plt.close()
