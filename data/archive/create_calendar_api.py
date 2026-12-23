#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
한국천문연구원 특일정보 API를 사용한 정확한 공휴일 캘린더 생성

API: 공공데이터포털 - 한국천문연구원_특일 정보
URL: https://www.data.go.kr/data/15012690/openapi.do

필요:
1. 공공데이터포털 회원가입
2. 특일정보 API 신청 (무료)
3. 서비스 키 발급
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
import time

# ============================================================
# API 키 설정 (여기에 발급받은 키를 입력하세요)
# ============================================================
API_KEY = "YOUR_API_KEY_HERE"  # 발급받은 인증키

# API URL
BASE_URL = "http://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService/getRestDeInfo"


def fetch_holidays_for_year(year: int, api_key: str) -> list:
    """
    특정 연도의 공휴일 정보를 API로 가져오기

    Args:
        year: 연도 (예: 2024)
        api_key: API 인증키

    Returns:
        공휴일 날짜 리스트 ["2024-01-01", ...]
    """
    holidays = []

    for month in range(1, 13):
        params = {
            'serviceKey': api_key,
            'solYear': str(year),
            'solMonth': f"{month:02d}",
            '_type': 'json',
            'numOfRows': '100',
        }

        try:
            response = requests.get(BASE_URL, params=params, timeout=10)

            if response.status_code != 200:
                print(f"  Warning: Failed to fetch {year}-{month:02d} (status {response.status_code})")
                continue

            data = response.json()

            # API 응답 구조: response > body > items > item
            if 'response' not in data:
                continue

            body = data['response'].get('body', {})
            items = body.get('items', {})
            item_list = items.get('item', [])

            # item이 단일 dict인 경우 list로 변환
            if isinstance(item_list, dict):
                item_list = [item_list]

            # 공휴일 날짜 추출
            for item in item_list:
                if isinstance(item, dict) and 'locdate' in item:
                    date_str = str(item['locdate'])  # YYYYMMDD 형식
                    # YYYY-MM-DD 형식으로 변환
                    formatted = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
                    holidays.append(formatted)
                    print(f"    {formatted}: {item.get('dateName', 'Unknown')}")

            # API 호출 제한 고려
            time.sleep(0.1)

        except Exception as e:
            print(f"  Error fetching {year}-{month:02d}: {e}")
            continue

    return sorted(list(set(holidays)))


def fetch_all_holidays(start_year: int, end_year: int, api_key: str) -> list:
    """
    여러 연도의 공휴일 정보 수집

    Args:
        start_year: 시작 연도
        end_year: 종료 연도
        api_key: API 인증키

    Returns:
        모든 공휴일 날짜 리스트
    """
    all_holidays = []

    for year in range(start_year, end_year + 1):
        print(f"\n📅 Fetching holidays for {year}...")
        holidays = fetch_holidays_for_year(year, api_key)
        all_holidays.extend(holidays)
        print(f"  ✓ Found {len(holidays)} holidays")
        time.sleep(0.5)  # API 호출 간격

    return sorted(list(set(all_holidays)))


def calculate_d_to_holiday_signed(is_holiday):
    """공휴일까지 부호 있는 거리 계산"""
    holiday_indices = np.where(is_holiday == 1)[0]

    if len(holiday_indices) == 0:
        return np.zeros(len(is_holiday), dtype=int)

    d_to_holiday = np.zeros(len(is_holiday), dtype=int)

    for i in range(len(is_holiday)):
        if is_holiday[i] == 1:
            d_to_holiday[i] = 0
        else:
            distances = i - holiday_indices
            abs_distances = np.abs(distances)
            nearest_idx = np.argmin(abs_distances)
            d_to_holiday[i] = distances[nearest_idx]

    return d_to_holiday


def create_calendar(start_date="2017-01-01", end_date="2025-06-30", holidays=None):
    """캘린더 생성"""
    print(f"\nCreating calendar: {start_date} ~ {end_date}")

    # 날짜 범위 생성
    dates = pd.date_range(start=start_date, end=end_date, freq='D')

    # DataFrame 생성
    df = pd.DataFrame({'date': dates})

    # 요일 (0=월, 6=일)
    df['day_of_week'] = df['date'].dt.dayofweek

    # 주말 여부
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

    # 공휴일 여부
    if holidays:
        holiday_set = set(pd.to_datetime(holidays))
        df['is_holiday'] = df['date'].isin(holiday_set).astype(int)
    else:
        df['is_holiday'] = 0

    # 공휴일까지 거리
    df['d_to_holiday'] = calculate_d_to_holiday_signed(df['is_holiday'].values)

    return df


def main():
    print("="*60)
    print("한국천문연구원 API 기반 정확한 공휴일 캘린더 생성")
    print("="*60)

    # API 키 확인
    if API_KEY == "YOUR_API_KEY_HERE":
        print("\n⚠️  API 키가 설정되지 않았습니다!")
        print("\n다음 단계를 따라주세요:")
        print("1. https://www.data.go.kr 접속")
        print("2. 회원가입 및 로그인")
        print("3. '특일정보' 검색 후 활용신청")
        print("4. 발급받은 인증키를 이 스크립트의 API_KEY 변수에 입력")
        print("\n또는 수동으로 공휴일 정보를 입력하려면 create_calendar.py를 사용하세요.")
        return

    # 공휴일 정보 수집
    print("\n공휴일 정보 수집 중...")
    holidays = fetch_all_holidays(2017, 2025, API_KEY)

    print(f"\n✅ 총 {len(holidays)}개 공휴일 수집 완료")

    # 캘린더 생성
    df = create_calendar(holidays=holidays)

    # 통계
    print(f"\n총 날짜: {len(df)}")
    print(f"공휴일: {df['is_holiday'].sum()}일 ({df['is_holiday'].sum()/len(df)*100:.1f}%)")
    print(f"주말: {df['is_weekend'].sum()}일")
    print(f"평일: {((df['is_holiday']==0) & (df['is_weekend']==0)).sum()}일")

    # 샘플 출력
    print("\n샘플 (2024년 설날 연휴):")
    print(df[(df['date'] >= '2024-02-05') & (df['date'] <= '2024-02-15')].to_string(index=False))

    # 저장
    output_file = "calendar.csv"
    df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n✅ 저장 완료: {output_file}")

    # 공휴일 목록 저장
    holidays_df = pd.DataFrame({'holiday': holidays})
    holidays_df.to_csv("holidays_list.csv", index=False, encoding='utf-8-sig')
    print(f"✅ 공휴일 목록 저장: holidays_list.csv")


if __name__ == "__main__":
    main()
