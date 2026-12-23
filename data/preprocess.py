#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
공항 데이터 전처리 스크립트

입력: data/airport_data/rawdata/{CODE}.csv  (크롤러 원본)
출력: data/airport_data/{CODE}.csv          (전처리 완료)

처리 내용:
- 여객_출발 → pax_dep, 여객_도착 → pax_arr (날짜별 합산)
- calendar.csv 병합 (day_of_week, is_weekend, is_holiday, d_to_holiday)
- 빠진 날짜 → 0 채우기
- 출력 컬럼: date, day_of_week, is_weekend, is_holiday, d_to_holiday, pax_dep, pax_arr
"""

import pandas as pd
import os

DATA_DIR    = os.path.dirname(os.path.abspath(__file__))
RAW_DIR     = os.path.join(DATA_DIR, 'airport_data', 'rawdata')
OUT_DIR     = os.path.join(DATA_DIR, 'airport_data')

AIRPORTS = {
    'RKSS': '김포',
    'RKPC': '제주',
    'RKPK': '김해',
    'RKTN': '대구',
    'RKTU': '청주',
    'RKJB': '무안',
    'RKNY': '양양',
    'RKJY': '여수',
    'RKJJ': '광주',
    'RKJK': '군산',
    'RKPU': '울산',
    'RKPS': '사천',
    'RKTH': '포항',
    'RKNW': '원주',
}


def preprocess(code: str, calendar: pd.DataFrame) -> pd.DataFrame:
    raw_path = os.path.join(RAW_DIR, f'{code}.csv')
    raw = pd.read_csv(raw_path, parse_dates=['날짜'])
    raw = raw.rename(columns={'날짜': 'date', '여객_출발': 'pax_dep', '여객_도착': 'pax_arr'})

    # 날짜별 전체 노선/항공사 합산
    daily = raw.groupby('date', as_index=False).agg(
        pax_dep=('pax_dep', 'sum'),
        pax_arr=('pax_arr', 'sum'),
    )

    # calendar 기준 left join → 없는 날짜 0 채우기
    merged = pd.merge(calendar, daily, on='date', how='left')
    merged['pax_dep'] = merged['pax_dep'].fillna(0).astype(int)
    merged['pax_arr'] = merged['pax_arr'].fillna(0).astype(int)

    # 컬럼 순서 고정
    merged = merged[['date', 'day_of_week', 'is_weekend', 'is_holiday', 'd_to_holiday', 'pax_dep', 'pax_arr']]
    return merged.sort_values('date').reset_index(drop=True)


def main():
    calendar = pd.read_csv(os.path.join(DATA_DIR, 'calendar.csv'), parse_dates=['date'])
    os.makedirs(OUT_DIR, exist_ok=True)

    success, skip = [], []
    for code, name in AIRPORTS.items():
        raw_path = os.path.join(RAW_DIR, f'{code}.csv')
        if not os.path.exists(raw_path):
            print(f'  [{code}] 스킵 — rawdata 없음')
            skip.append(code)
            continue

        df = preprocess(code, calendar)
        out_path = os.path.join(OUT_DIR, f'{code}.csv')
        df.to_csv(out_path, index=False, encoding='utf-8-sig')
        print(f'  [{code}] {name}: {len(df)}행, pax_dep={df["pax_dep"].sum():,} → {out_path}')
        success.append(code)

    print(f'\n완료: {len(success)}개 / 스킵: {len(skip)}개')
    if skip:
        print(f'  스킵: {skip}')

    if success:
        print(f'\n샘플 ({success[0]}):')
        s = pd.read_csv(os.path.join(OUT_DIR, f'{success[0]}.csv'))
        print(s.head(3).to_string(index=False))
        print('컬럼:', s.columns.tolist())


if __name__ == '__main__':
    main()
