#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
한국 공휴일 캘린더 생성 (2015-01-01 ~ 2025-12-31)

포함 공휴일:
  고정: 신정, 삼일절, 어린이날, 현충일, 광복절, 개천절, 한글날, 성탄절
  음력: 설날(전날+당일+다음날), 추석(전날+당일+다음날), 석가탄신일
  대체공휴일: 설날/추석/어린이날이 일요일(또는 공휴일 겹침)일 때

d_to_holiday 정의:
  0  = 공휴일 당일
  양수 = 가장 가까운 공휴일로부터 며칠 이후
  음수 = 가장 가까운 공휴일까지 며칠 전
  (등거리이면 다음 공휴일 기준 음수)
"""

import pandas as pd
import numpy as np
from datetime import date, timedelta

START = date(2015, 1, 1)
END   = date(2025, 12, 31)

# ── 고정 공휴일 (월, 일) ─────────────────────────────────
FIXED = [
    (1,  1),   # 신정
    (3,  1),   # 삼일절
    (5,  5),   # 어린이날
    (6,  6),   # 현충일
    (8,  15),  # 광복절
    (10, 3),   # 개천절
    (10, 9),   # 한글날
    (12, 25),  # 성탄절
]

# ── 음력 기반 공휴일 (연도별 양력 날짜) ──────────────────
# 설날 연휴: 설날 전날, 당일, 다음날
SEOLLAL = {
    2015: ['2015-02-18', '2015-02-19', '2015-02-20'],
    2016: ['2016-02-07', '2016-02-08', '2016-02-09'],
    2017: ['2017-01-27', '2017-01-28', '2017-01-29'],
    2018: ['2018-02-15', '2018-02-16', '2018-02-17'],
    2019: ['2019-02-04', '2019-02-05', '2019-02-06'],
    2020: ['2020-01-24', '2020-01-25', '2020-01-26'],
    2021: ['2021-02-11', '2021-02-12', '2021-02-13'],
    2022: ['2022-01-31', '2022-02-01', '2022-02-02'],
    2023: ['2023-01-21', '2023-01-22', '2023-01-23'],
    2024: ['2024-02-09', '2024-02-10', '2024-02-11'],
    2025: ['2025-01-28', '2025-01-29', '2025-01-30'],
}

# 추석 연휴: 추석 전날, 당일, 다음날
CHUSEOK = {
    2015: ['2015-09-26', '2015-09-27', '2015-09-28'],
    2016: ['2016-09-14', '2016-09-15', '2016-09-16'],
    2017: ['2017-10-03', '2017-10-04', '2017-10-05'],
    2018: ['2018-09-23', '2018-09-24', '2018-09-25'],
    2019: ['2019-09-12', '2019-09-13', '2019-09-14'],
    2020: ['2020-09-30', '2020-10-01', '2020-10-02'],
    2021: ['2021-09-20', '2021-09-21', '2021-09-22'],
    2022: ['2022-09-09', '2022-09-10', '2022-09-11'],
    2023: ['2023-09-28', '2023-09-29', '2023-09-30'],
    2024: ['2024-09-16', '2024-09-17', '2024-09-18'],
    2025: ['2025-10-05', '2025-10-06', '2025-10-07'],
}

# 석가탄신일
BUDDHA = {
    2015: '2015-05-25',
    2016: '2016-05-14',
    2017: '2017-05-03',
    2018: '2018-05-22',
    2019: '2019-05-12',
    2020: '2020-04-30',
    2021: '2021-05-19',
    2022: '2022-05-08',
    2023: '2023-05-27',
    2024: '2024-05-15',
    2025: '2025-05-05',
}

# 임시공휴일 / 선거일 / 대체공휴일 (하드코딩 — 알고리즘 보완)
EXTRA = [
    # 선거일
    '2017-05-09',  # 대선
    '2018-06-13',  # 지방선거
    '2020-04-15',  # 총선
    '2022-03-09',  # 대선
    '2022-06-01',  # 지방선거
    '2024-04-10',  # 총선
    # 임시공휴일
    '2020-08-17',  # 광복절(08-15 토) 대체 임시공휴일
    '2021-08-16',  # 광복절(08-15 일) 대체 임시공휴일
    '2023-10-02',  # 개천절 연휴 징검다리 임시공휴일
    # 설날/추석 대체공휴일 (토요일 겹침 포함 — 알고리즘 보완)
    '2015-09-29',  # 추석(09-27 일) 대체
    '2016-02-10',  # 설날(02-07 일) 대체
    '2017-01-30',  # 설날(01-29 일) 대체
    '2017-10-06',  # 추석(10-03~05)+개천절(10-03) 겹침 대체
    '2018-09-26',  # 추석(09-23 일) 대체
    '2020-01-27',  # 설날(01-25 토, 01-26 일) 대체
    '2021-02-15',  # 설날(02-13 토) 대체
    '2022-09-12',  # 추석(09-11 일) 대체
    '2023-01-24',  # 설날(01-22 일) 대체
    '2024-02-12',  # 설날(02-10 토, 02-11 일) 대체
    # 어린이날 대체공휴일
    '2018-05-07',  # 어린이날(05-05 토) 대체
    '2019-05-06',  # 어린이날(05-05 일) 대체
    '2024-05-06',  # 어린이날(05-05 일) 대체
    # 2022년부터 삼일절/광복절/개천절/한글날 대체공휴일 확대
    '2022-10-10',  # 한글날(10-09 일) 대체
    '2025-03-03',  # 삼일절(03-01 토) 대체
]


def build_holiday_set():
    holidays = set()

    # 고정 공휴일
    for y in range(START.year, END.year + 1):
        for m, d in FIXED:
            try:
                holidays.add(date(y, m, d))
            except ValueError:
                pass

    # 설날
    for dates in SEOLLAL.values():
        for d in dates:
            holidays.add(date.fromisoformat(d))

    # 추석
    for dates in CHUSEOK.values():
        for d in dates:
            holidays.add(date.fromisoformat(d))

    # 석가탄신일
    for d in BUDDHA.values():
        holidays.add(date.fromisoformat(d))

    # 임시공휴일 / 선거일
    for d in EXTRA:
        holidays.add(date.fromisoformat(d))

    # EXTRA에 모든 대체공휴일/임시공휴일/선거일 하드코딩
    return holidays


def compute_d_to_holiday(date_range, holiday_set):
    holiday_list = sorted(d for d in holiday_set
                          if START <= d <= END)
    holiday_arr = np.array([(d - START).days for d in holiday_list])

    d_to_hol = []
    for cur in date_range:
        idx = (cur - START).days
        if cur in holiday_set:
            d_to_hol.append(0)
            continue
        diffs = holiday_arr - idx           # 양수=앞(미래), 음수=뒤(과거)
        future = diffs[diffs > 0]
        past   = diffs[diffs < 0]
        if len(future) == 0:
            d_to_hol.append(int(-past[np.argmax(past)]))   # 양수(after)
        elif len(past) == 0:
            d_to_hol.append(int(-future[np.argmin(future)]))  # 음수(before)
        else:
            nearest_future = future[np.argmin(future)]   # 가장 가까운 미래 공휴일
            nearest_past   = past[np.argmax(past)]       # 가장 가까운 과거 공휴일
            if abs(nearest_future) <= abs(nearest_past):
                d_to_hol.append(int(-nearest_future))    # 음수 (before)
            else:
                d_to_hol.append(int(-nearest_past))      # 양수 (after)
    return d_to_hol


def main():
    holiday_set = build_holiday_set()
    print(f'총 공휴일 수: {len(holiday_set)}일')

    date_range = pd.date_range(START, END, freq='D')
    dates_py   = [d.date() for d in date_range]

    is_holiday  = [1 if d in holiday_set else 0 for d in dates_py]
    day_of_week = [d.weekday() for d in dates_py]   # 0=월 ~ 6=일
    is_weekend  = [1 if d.weekday() >= 5 else 0 for d in dates_py]
    d_to_hol    = compute_d_to_holiday(dates_py, holiday_set)

    df = pd.DataFrame({
        'date':         date_range,
        'day_of_week':  day_of_week,
        'is_weekend':   is_weekend,
        'is_holiday':   is_holiday,
        'd_to_holiday': d_to_hol,
    })

    out = '/home/subin/PBL/data/calendar.csv'
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'저장 완료: {out}  ({len(df)}행)')
    print(df[df['is_holiday'] == 1].head(10).to_string(index=False))
    print('\n샘플 (d_to_holiday):')
    print(df[df['date'].dt.year == 2025].head(10).to_string(index=False))


if __name__ == '__main__':
    main()
