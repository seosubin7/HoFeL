#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
항공정보포털시스템 - 한국 국내선 전체 공항 데이터 크롤러

대상 공항 (국내선 운항 전체):
- 김포(RKSS)   : 서울/김포공항  ← 국내선 최대 허브
- 제주(RKPC)   : 제주국제공항   ← 국내선 최다 노선
- 김해(RKPK)   : 부산/김해공항
- 대구(RKTN)   : 대구국제공항
- 청주(RKTU)   : 청주국제공항
- 무안(RKJB)   : 무안국제공항
- 양양(RKNB)   : 양양국제공항
- 여수(RKJY)   : 여수공항
- 광주(RKJJ)   : 광주공항
- 군산(RKJK)   : 군산공항
- 울산(RKPU)   : 울산공항
- 사천(RKPS)   : 사천공항
- 포항(RKTH)   : 포항경주공항
- 원주(RKNW)   : 원주공항

데이터 수집 기간: 2017-01-01 ~ 2024-12-31
출력: {공항코드}_demand_calendar.csv
"""

import time
import sys
import os
from datetime import datetime, timedelta
from typing import List, Dict
import pandas as pd
import requests
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException

try:
    from webdriver_manager.chrome import ChromeDriverManager
    USE_WDM = True
except:
    USE_WDM = False

# 공항 정보 (국내선 전체)
# 이미 수집된 공항은 SKIP_IF_EXISTS=True 시 건너뜀
AIRPORTS = {
    # 대형/중형 공항 (인천 RKSI 제외 — 국제선 위주, 국내선 데이터 sparse)
    'RKSS': '김포',
    'RKPC': '제주',
    'RKPK': '김해',
    'RKTN': '대구',
    'RKTU': '청주',
    'RKJB': '무안',
    'RKNB': '양양',
    # 소형 지방공항
    'RKJY': '여수',
    'RKJJ': '광주',
    'RKJK': '군산',
    'RKPU': '울산',
    'RKPS': '사천',
    'RKTH': '포항',
    'RKNW': '원주',
}

# API URL
API_URL = "https://www.airportal.go.kr/stats/transport/selectDailyStatisticsByRoute.do"
WEB_URL = "https://www.airportal.go.kr/stats/transport/dailyRoute.do"

# 날짜 범위
START_DATE = "2015-01-01"
END_DATE = "2025-12-31"


def build_driver(headless: bool = True) -> webdriver.Chrome:
    """크롬 드라이버 생성"""
    opts = Options()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1400,1000")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--lang=ko-KR")
    opts.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/122.0.0.0 Safari/537.36")
    opts.add_experimental_option("excludeSwitches", ["enable-logging"])

    if USE_WDM:
        service = Service(ChromeDriverManager().install(), log_path="NUL")
        driver = webdriver.Chrome(service=service, options=opts)
    else:
        driver = webdriver.Chrome(options=opts)

    driver.set_page_load_timeout(60)
    return driver


def fetch_airport_data_api(date: str, airport: str, airline_type: str = "D") -> pd.DataFrame:
    """
    API를 통해 공항 데이터 수집

    Args:
        date: YYYY-MM-DD 형식
        airport: 공항 코드 (예: RKJY)
        airline_type: D=국내선, I=국제선 (지방공항은 주로 국내선)

    Returns:
        DataFrame with columns: 날짜, 노선출발, 노선도착, 항공사, 운항출발, 운항도착, 여객출발, 여객도착 등
    """
    try:
        payload = {
            "searchDay": date.replace("-", ""),
            "koreaAirport": airport,
            "airlineType": airline_type,
        }

        headers = {
            "User-Agent": "Mozilla/5.0",
            "Referer": WEB_URL,
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        }

        response = requests.post(API_URL, data=payload, headers=headers, timeout=30)

        if response.status_code != 200:
            return pd.DataFrame()

        data = response.json()

        if not data or "list" not in data:
            return pd.DataFrame()

        df = pd.DataFrame(data["list"])

        if df.empty:
            return pd.DataFrame()

        # 날짜 추가
        df["date"] = pd.to_datetime(date)

        return df

    except Exception as e:
        print(f"  API Error ({date}, {airport}): {e}")
        return pd.DataFrame()


def aggregate_daily_data(df: pd.DataFrame) -> Dict:
    """
    일별 데이터를 집계

    Returns:
        dict: {
            'date': 날짜,
            '여객출발총합': 출발 여객 합계,
            '여객도착총합': 도착 여객 합계,
            '항공출발총합': 출발 항공편 합계,
            '항공도착총합': 도착 항공편 합계,
        }
    """
    if df.empty:
        return None

    result = {
        'date': df['date'].iloc[0]
    }

    # 여객 합계
    if 'psgDp' in df.columns:
        result['여객출발총합'] = pd.to_numeric(df['psgDp'], errors='coerce').sum()
    else:
        result['여객출발총합'] = 0

    if 'psgAr' in df.columns:
        result['여객도착총합'] = pd.to_numeric(df['psgAr'], errors='coerce').sum()
    else:
        result['여객도착총합'] = 0

    # 항공편 합계
    if 'fltDp' in df.columns:
        result['항공출발총합'] = pd.to_numeric(df['fltDp'], errors='coerce').sum()
    else:
        result['항공출발총합'] = 0

    if 'fltAr' in df.columns:
        result['항공도착총합'] = pd.to_numeric(df['fltAr'], errors='coerce').sum()
    else:
        result['항공도착총합'] = 0

    return result


def crawl_airport(airport_code: str, airport_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    특정 공항의 기간 데이터 수집

    Args:
        airport_code: 공항 코드 (예: RKSI)
        airport_name: 공항 이름 (예: 인천)
        start_date: 시작일 (YYYY-MM-DD)
        end_date: 종료일 (YYYY-MM-DD)

    Returns:
        DataFrame with daily aggregated data
    """
    print(f"\n{'='*60}")
    print(f"공항: {airport_name} ({airport_code})")
    print(f"기간: {start_date} ~ {end_date}")
    print(f"{'='*60}")

    # 날짜 범위 생성
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    date_range = pd.date_range(start=start, end=end, freq='D')

    all_results = []
    total_days = len(date_range)

    for idx, date in enumerate(date_range, 1):
        date_str = date.strftime('%Y-%m-%d')

        if idx % 50 == 0 or idx == 1:
            print(f"  Progress: {idx}/{total_days} ({idx/total_days*100:.1f}%) - {date_str}")

        # API로 데이터 수집
        df = fetch_airport_data_api(date_str, airport_code, airline_type="D")  # 국내선

        if df.empty:
            # 데이터 없으면 0으로 채움
            result = {
                'date': date,
                '여객출발총합': 0,
                '여객도착총합': 0,
                '항공출발총합': 0,
                '항공도착총합': 0,
            }
        else:
            result = aggregate_daily_data(df)

        if result:
            all_results.append(result)

        # Rate limiting
        time.sleep(0.1)

    # DataFrame 생성
    result_df = pd.DataFrame(all_results)

    print(f"\n✅ 수집 완료: {len(result_df)} days")
    print(f"  여객출발 합계: {result_df['여객출발총합'].sum():,.0f}")
    print(f"  여객도착 합계: {result_df['여객도착총합'].sum():,.0f}")

    return result_df


def merge_with_calendar(demand_df: pd.DataFrame, calendar_path: str = "calendar.csv") -> pd.DataFrame:
    """
    수요 데이터와 캘린더 정보 병합

    Args:
        demand_df: 수요 데이터 (date, 여객출발총합, ...)
        calendar_path: 캘린더 CSV 경로

    Returns:
        병합된 DataFrame
    """
    if not os.path.exists(calendar_path):
        print(f"⚠️  Warning: {calendar_path} not found. Skipping calendar merge.")
        return demand_df

    calendar_df = pd.read_csv(calendar_path, parse_dates=['date'])

    merged = pd.merge(demand_df, calendar_df, on='date', how='left')

    # Fill missing calendar info
    if 'day_of_week' not in merged.columns:
        merged['day_of_week'] = merged['date'].dt.dayofweek

    if 'is_holiday' not in merged.columns:
        merged['is_holiday'] = 0

    if 'd_to_holiday' not in merged.columns:
        merged['d_to_holiday'] = 0

    return merged


def main():
    """메인 실행 함수"""
    print("\n" + "="*60)
    print("항공정보포털 - 7개 지방공항 국내선 데이터 크롤러")
    print("="*60)

    # 출력 디렉토리 생성
    output_dir = "airport_data"
    os.makedirs(output_dir, exist_ok=True)

    # 각 공항별로 데이터 수집
    for airport_code, airport_name in AIRPORTS.items():
        try:
            # 데이터 수집
            demand_df = crawl_airport(airport_code, airport_name, START_DATE, END_DATE)

            if demand_df.empty:
                print(f"⚠️  {airport_name}: No data collected. Skipping.")
                continue

            # 캘린더 정보 병합
            merged_df = merge_with_calendar(demand_df)

            # 저장
            output_file = os.path.join(output_dir, f"{airport_code}_demand_calendar.csv")
            merged_df.to_csv(output_file, index=False, encoding='utf-8-sig')

            print(f"💾 Saved: {output_file}")
            print(f"   Shape: {merged_df.shape}")

        except KeyboardInterrupt:
            print("\n⚠️  Interrupted by user. Exiting...")
            sys.exit(1)

        except Exception as e:
            print(f"❌ Error for {airport_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

        # 다음 공항으로 넘어가기 전 잠시 대기
        time.sleep(1)

    print("\n" + "="*60)
    print("✅ 모든 공항 데이터 수집 완료!")
    print(f"   출력 디렉토리: {output_dir}/")
    print("="*60)


if __name__ == "__main__":
    main()
