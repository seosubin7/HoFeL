#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Airportal (항공정보포털시스템) 일자별 '노선' 지방 소형공항 데이터 크롤러
- 페이지: https://www.airportal.go.kr/stats/transport/dailyRoute.do
- 대상 공항 (7개):
    - 여수(RKJY), 광주(RKJJ), 군산(RKJK), 울산(RKPU)
    - 사천(RKPS), 포항(RKTH), 원주(RKNW)
- 기간: 2017-01-01 ~ 2024-12-31
- 출력 (공항별 개별 파일):
    - airportal_RKJY_2017-2024_utf8.csv / cp949.csv (여수)
    - airportal_RKJJ_2017-2024_utf8.csv / cp949.csv (광주)
    - airportal_RKJK_2017-2024_utf8.csv / cp949.csv (군산)
    - airportal_RKPU_2017-2024_utf8.csv / cp949.csv (울산)
    - airportal_RKPS_2017-2024_utf8.csv / cp949.csv (사천)
    - airportal_RKTH_2017-2024_utf8.csv / cp949.csv (포항)
    - airportal_RKNW_2017-2024_utf8.csv / cp949.csv (원주)
- 의존성:
    pip install -U selenium webdriver-manager pandas beautifulsoup4
"""

import time
import sys
import os
import glob
import json
from urllib import request as urlreq
from urllib.error import URLError, HTTPError
import random
import datetime as dt
from typing import List

import pandas as pd
from bs4 import BeautifulSoup as BS

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from selenium.common.exceptions import ElementClickInterceptedException, ElementNotInteractableException, StaleElementReferenceException

try:
    from webdriver_manager.chrome import ChromeDriverManager
    _USE_WDM = True
except Exception:
    _USE_WDM = False

URL = "https://www.airportal.go.kr/stats/transport/dailyRoute.do"
API_URL = "https://www.airportal.go.kr/stats/transport/selectDailyStatisticsByRoute.do"

# 대상 공항 목록 (인천 RKSI 제외 — 국제선 위주)
TARGET_AIRPORTS = {
    # "RKSS": "김포공항",  # 수집 완료
    # "RKPC": "제주공항",  # 수집 완료
    # "RKPK": "김해공항",  # 수집 완료
    # "RKTN": "대구공항",  # 수집 완료
    # "RKTU": "청주공항",  # 수집 완료
    # "RKJB": "무안공항",  # 수집 완료
    "RKNY": "양양공항",
    # "RKJY": "여수공항",  # 수집 완료
    # "RKJJ": "광주공항",  # 수집 완료
    "RKJK": "군산공항",
    "RKPU": "울산공항",
    "RKPS": "사천공항",
    "RKTH": "포항경주공항",
    "RKNW": "원주공항",
}

# 고정 12열 헤더 (멀티헤더를 단일 헤더로 평탄화)
FIXED_HEADERS_12 = [
    "노선_출발","노선_도착","항공사",
    "운항_출발","운항_도착","운항_소계",
    "여객_출발","여객_도착","여객_소계",
    "화물_출발","화물_도착","화물_소계",
]

# -------------------- 드라이버 --------------------
def build_driver(headless: bool = True) -> webdriver.Chrome:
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
    # (선택) 불필요한 크롬/드라이버 로그 숨기기 - 윈도우 전용
    opts.add_experimental_option("excludeSwitches", ["enable-logging"])
    # Download preferences for Excel export
    try:
        download_dir = os.getcwd()
        prefs = {
            "download.default_directory": download_dir,
            "download.prompt_for_download": False,
            "safebrowsing.enabled": True,
            "profile.default_content_setting_values.automatic_downloads": 1,
        }
        opts.add_experimental_option("prefs", prefs)
    except Exception:
        pass

    if _USE_WDM:
        service = Service(ChromeDriverManager().install(), log_path="NUL")
        driver = webdriver.Chrome(service=service, options=opts)
    else:
        driver = webdriver.Chrome(options=opts)

    driver.set_page_load_timeout(60)
    return driver

def maybe_switch_iframe(driver) -> None:
    """페이지가 iframe이면 내부 프레임으로 진입"""
    try:
        for f in driver.find_elements(By.TAG_NAME, "iframe"):
            src = (f.get_attribute("src") or "").lower()
            title = (f.get_attribute("title") or "").lower()
            if any(k in (src + " " + title) for k in ["stats", "route", "노선", "통계", "daily"]):
                driver.switch_to.frame(f)
                break
    except Exception:
        pass

def select_daily_stats_tab(driver) -> None:
    """Ensure the top-level tab '일자별 통계' is active."""
    for xp in [
        "//a[contains(normalize-space(.),'일자별 통계')]",
        "//button[contains(normalize-space(.),'일자별 통계')]",
        "//*[contains(@class,'tab') and contains(normalize-space(.),'일자별 통계')]",
    ]:
        elems = driver.find_elements(By.XPATH, xp)
        for e in elems:
            try:
                if not (e.is_displayed() and e.is_enabled()):
                    continue
                driver.execute_script("arguments[0].scrollIntoView({block:'center'});", e)
                try:
                    e.click(); return
                except Exception:
                    driver.execute_script("arguments[0].click();", e); return
            except Exception:
                continue

# -------------------- UI 조작 --------------------
def select_airport(driver, airport_code: str) -> None:
    """id=koreaAirportSelect에서 지정된 공항으로 설정"""
    airport_name = TARGET_AIRPORTS.get(airport_code, "")
    el = WebDriverWait(driver, 15).until(
        EC.presence_of_element_located((By.ID, "koreaAirportSelect"))
    )
    WebDriverWait(driver, 15).until(EC.visibility_of(el))
    sel = Select(el)
    try:
        sel.select_by_value(airport_code)
    except NoSuchElementException:
        # value가 다르면 텍스트 fallback
        picked = False
        for opt in sel.options:
            txt = (opt.text or "")
            val = (opt.get_attribute("value") or "")
            # 공항 이름이나 코드로 매칭
            if airport_code in val or (airport_name and airport_name.replace("공항", "") in txt):
                opt.click()
                picked = True
                break
        if not picked:
            raise
    # change 이벤트 보장
    driver.execute_script("arguments[0].dispatchEvent(new Event('change', {bubbles:true}));", el)

def select_domestic(driver) -> None:
    """Ensure '국내선' is selected in the segment toggle."""
    # Try buttons/labels containing '국내선'
    cands = []
    for xp in [
        "//button[contains(normalize-space(.),'국내선')]",
        "//label[contains(normalize-space(.),'국내선')]",
        "//*[contains(@class,'domestic') or contains(@class,'gn')][self::button or self::a]",
    ]:
        cands.extend(driver.find_elements(By.XPATH, xp))
    # De-dup while preserving order
    seen = set(); uniq = []
    for e in cands:
        try:
            key = (e.tag_name, e.get_attribute('outerHTML'))
        except Exception:
            key = id(e)
        if key in seen:
            continue
        seen.add(key); uniq.append(e)
    for e in uniq:
        try:
            if not (e.is_displayed() and e.is_enabled()):
                continue
            driver.execute_script("arguments[0].scrollIntoView({block:'center'});", e)
            try:
                e.click(); return
            except Exception:
                driver.execute_script("arguments[0].click();", e); return
        except Exception:
            continue
    # Fallback: try radio input with value for domestic
    for xp in ["//input[@type='radio' and (contains(@value,'dom') or contains(@value,'국내'))]"]:
        for r in driver.find_elements(By.XPATH, xp):
            try:
                driver.execute_script("arguments[0].click();", r); return
            except Exception:
                pass

def select_inner_route_tab(driver, select_id: str = "koreaAirportSelect") -> None:
    """Click a nearby tab labeled '노선' in the same panel as the airport select."""
    try:
        sel = driver.find_element(By.ID, select_id)
    except Exception:
        sel = None
    roots = []
    if sel is not None:
        node = sel
        try:
            for _ in range(6):
                node = node.find_element(By.XPATH, "..")
                roots.append(node)
        except Exception:
            pass
    roots.append(driver)
    tried = set()
    for root in roots:
        try:
            tabs = root.find_elements(By.XPATH, 
                ".//*[self::a or self::button or self::li or self::div][contains(normalize-space(.),'노선')]")
            for t in tabs:
                if (id(t) in tried) or not (t.is_displayed() and t.is_enabled()):
                    continue
                tried.add(id(t))
                try:
                    driver.execute_script("arguments[0].scrollIntoView({block:'center'});", t)
                except Exception:
                    pass
                try:
                    t.click(); return
                except Exception:
                    try:
                        driver.execute_script("arguments[0].click();", t); return
                    except Exception:
                        continue
        except Exception:
            continue

def find_date_inputs(driver):
    # type=date 우선
    cands = driver.find_elements(By.XPATH, "//input[@type='date']")
    if len(cands) >= 2:
        return cands[0], cands[1]
    # placeholder 기반
    cands = driver.find_elements(By.XPATH,
        "//input[contains(@placeholder,'YYYY') or contains(@placeholder,'YYYY-MM-DD') or contains(@placeholder,'날짜')]")
    if len(cands) >= 2:
        return cands[0], cands[1]
    # 라벨 근처
    try:
        s = driver.find_element(By.XPATH, "//label[contains(.,'날짜')]/following::input[1]")
        e = driver.find_element(By.XPATH, "//label[contains(.,'날짜')]/following::input[2]")
        return s, e
    except Exception:
        pass
    # 보이는 input 2개
    vis = [x for x in driver.find_elements(By.TAG_NAME, "input") if x.is_displayed()]
    if len(vis) >= 2:
        return vis[0], vis[1]
    raise RuntimeError("날짜 입력 필드를 찾지 못했습니다.")

def set_date_range(driver, ymd: dt.date):
    s, e = find_date_inputs(driver)
    val = ymd.strftime("%Y-%m-%d")
    for el in (s, e):
        driver.execute_script("""
            const el = arguments[0], val = arguments[1];
            try { el.removeAttribute('readonly'); } catch(e) {}
            el.value = val;
            el.dispatchEvent(new Event('input', {bubbles:true}));
            el.dispatchEvent(new Event('change', {bubbles:true}));
        """, el, val)
    try:
        ActionChains(driver).move_to_element(e).click().perform()
    except Exception:
        pass

def click_search(driver) -> None:
    # 텍스트 기반
    for xp in ["//*[contains(normalize-space(.),'조회')]",
               "//*[contains(normalize-space(.),'검색')]",
               "//*[contains(normalize-space(.),'Search')]"]:
        elems = driver.find_elements(By.XPATH, xp)
        for e in elems:
            if e.is_displayed() and e.is_enabled():
                e.click()
                return
    # 버튼류 전수조사
    elems = driver.find_elements(By.CSS_SELECTOR, "button,a,input[type='button'],input[type='submit']")
    for e in elems:
        label = (e.text or e.get_attribute("value") or e.get_attribute("title") or e.get_attribute("aria-label") or "").strip()
        if any(k in label for k in ["조회", "검색", "Search"]):
            if e.is_displayed() and e.is_enabled():
                e.click(); return
    raise RuntimeError("조회 버튼을 찾지 못했습니다.")

# -------------------- 로딩 안정화 & 파싱 --------------------
def wait_tblTbody_ready(driver, timeout=40, settle=1.3) -> None:
    """
    table.mb_640 > tbody#tblTbody 가 생기고, tr이 1개 이상이며,
    tbody의 innerHTML이 일정 시간(settle) 변하지 않을 때까지 대기
    """
    # Narrow to the results area only to avoid picking up other tables
    tbody = WebDriverWait(driver, timeout).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "#bx_data_list table.mb_640 tbody#tblTbody, .bx_data_list table.mb_640 tbody#tblTbody"))
    )
    WebDriverWait(driver, timeout).until(
        lambda d: len(d.find_elements(By.CSS_SELECTOR, "#bx_data_list table.mb_640 tbody#tblTbody tr, .bx_data_list table.mb_640 tbody#tblTbody tr")) >= 1
    )
    last_html = None
    stable_since = None
    end = time.time() + timeout
    while time.time() < end:
        html = tbody.get_attribute("innerHTML") or ""
        if html != last_html:
            last_html = html
            stable_since = time.time()
        else:
            if stable_since and (time.time() - stable_since) >= settle:
                return
        time.sleep(0.25)
    # 타임아웃 시에도 진행(간헐 업데이트 대비)

def parse_mb640_table(html: str) -> pd.DataFrame:
    """
    table.mb_640 > tbody#tblTbody 의 12열 데이터를 DataFrame으로 변환
    """
    soup = BS(html, "html.parser")
    # Prefer the table inside bx_data_list (id or class); fall back if needed
    tbody = soup.select_one("#bx_data_list table.mb_640 tbody#tblTbody, .bx_data_list table.mb_640 tbody#tblTbody") or \
            soup.select_one("table.mb_640 tbody#tblTbody")
    if not tbody:
        return pd.DataFrame()

    rows = []
    for tr in tbody.select("tr"):
        tds = [td.get_text(strip=True) for td in tr.find_all(["td","th"])]
        if not tds:
            continue
        # 12열로 정규화
        if len(tds) < 12:
            tds += [""] * (12 - len(tds))
        elif len(tds) > 12:
            tds = tds[:12]
        rows.append(tds)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=FIXED_HEADERS_12)
    return df

def parse_mb640_table_v2(html: str) -> pd.DataFrame:
    """
    Heuristic picker: choose the table whose headers look like daily route
    results (contains '노선','항공사','운항','여객','화물') and with a modest
    row count, then parse it into a 12-column DataFrame.
    """
    soup = BS(html, "html.parser")
    # Try to anchor by '엑셀' button: pick nearest preceding table
    try:
        excel = None
        for t in soup.find_all(True):
            txt = (t.get_text(strip=True) or "")
            if "엑셀" in txt:
                excel = t
                break
        if excel is not None:
            prev_table = excel.find_previous("table")
        else:
            prev_table = None
    except Exception:
        prev_table = None

    tables = []
    if prev_table is not None:
        tables.append(prev_table)
    # Consider all tables to avoid missing the correct one due to container mismatch
    tables.extend(soup.select("table"))

    best = None
    best_score = -1
    for tb in tables:
        heads = [th.get_text(strip=True) for th in tb.select("thead th")]
        if not heads:
            heads = [th.get_text(strip=True) for th in tb.select("tbody tr th")]
        kw = ["노선", "항공사", "운항", "여객", "화물"]
        score = sum(1 for k in kw if any(k in h for h in heads))
        rows = tb.select("tbody tr")
        row_cnt = len(rows)
        # Prefer small daily-sized tables
        if 3 <= row_cnt <= 20:
            score += 1
        # Heuristic: prefer tables whose rows mention RKJY and numbers are small (daily)
        txt_rows = [[td.get_text(strip=True) for td in r.find_all(["td","th"])] for r in rows]
        rk_rows = [r for r in txt_rows if any("RKJY" in c or "여수" in c for c in r)]
        if rk_rows:
            score += 2
            # collect numeric tokens
            import re
            nums = []
            for r in rk_rows:
                for c in r:
                    m = re.sub(r"[^0-9]", "", c)
                    if m:
                        try:
                            nums.append(int(m))
                        except Exception:
                            pass
            if nums and max(nums) < 10000:
                score += 2
        if score > best_score:
            best = tb
            best_score = score

    if best is None:
        return pd.DataFrame()

    tbody = best.select_one("tbody#tblTbody") or best.select_one("tbody")
    if not tbody:
        return pd.DataFrame()

    rows = []
    for tr in tbody.select("tr"):
        tds = [td.get_text(strip=True) for td in tr.find_all(["td","th"])]
        if not tds:
            continue
        if len(tds) < 12:
            tds += [""] * (12 - len(tds))
        elif len(tds) > 12:
            tds = tds[:12]
        rows.append(tds)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=FIXED_HEADERS_12)
    return df

def robust_click_search(driver) -> None:
    # Try text-based search buttons first
    for xp in [
        "//*[contains(normalize-space(.),'조회')]",
        "//*[contains(normalize-space(.),'Search')]",
    ]:
        for el in driver.find_elements(By.XPATH, xp):
            if not (el.is_displayed() and el.is_enabled()):
                continue
            try:
                driver.execute_script("arguments[0].scrollIntoView({block:'center'});", el)
            except Exception:
                pass
            try:
                WebDriverWait(driver, 5).until(EC.element_to_be_clickable(el))
            except Exception:
                pass
            try:
                el.click(); return
            except (ElementClickInterceptedException, ElementNotInteractableException, StaleElementReferenceException):
                try:
                    driver.execute_script("arguments[0].click();", el); return
                except Exception:
                    pass
    # Then, scan common button selectors in results container, fallback globally
    candidates = driver.find_elements(By.CSS_SELECTOR, "#bx_data_list button, #bx_data_list .btn, #bx_data_list .btn_inq, .bx_data_list button, .bx_data_list .btn, .bx_data_list .btn_inq")
    if not candidates:
        candidates = driver.find_elements(By.CSS_SELECTOR, "button,a,input[type='button'],input[type='submit']")
    for el in candidates:
        if not (el.is_displayed() and el.is_enabled()):
            continue
        label = (el.text or el.get_attribute("value") or el.get_attribute("title") or el.get_attribute("aria-label") or "").strip()
        if any(k in label for k in ["조회", "Search"]):
            try:
                driver.execute_script("arguments[0].scrollIntoView({block:'center'});", el)
            except Exception:
                pass
            try:
                WebDriverWait(driver, 5).until(EC.element_to_be_clickable(el))
            except Exception:
                pass
            try:
                el.click(); return
            except (ElementClickInterceptedException, ElementNotInteractableException, StaleElementReferenceException):
                try:
                    driver.execute_script("arguments[0].click();", el); return
                except Exception:
                    pass
    # Fallback to existing function
    click_search(driver)

def click_search_near_airport_select(driver, select_id: str = "koreaAirportSelect") -> None:
    try:
        sel = driver.find_element(By.ID, select_id)
    except Exception:
        # fallback
        return robust_click_search(driver)

    # Ascend a few ancestors to scope the search button within the same section
    container = sel
    ancestors = []
    try:
        for _ in range(6):
            container = container.find_element(By.XPATH, "..")
            ancestors.append(container)
    except Exception:
        pass

    # Within each ancestor, try to find a local '조회/Search' button
    for anc in ancestors:
        try:
            # Prefer visible and enabled
            candidates = anc.find_elements(By.XPATH, 
                ".//*[self::button or self::a or self::input][contains(normalize-space(.),'조회') or contains(@value,'조회') or contains(@title,'조회') or contains(@aria-label,'조회') or contains(normalize-space(.),'Search')]")
            for e in candidates:
                if not (e.is_displayed() and e.is_enabled()):
                    continue
                try:
                    driver.execute_script("arguments[0].scrollIntoView({block:'center'});", e)
                except Exception:
                    pass
                try:
                    WebDriverWait(driver, 5).until(EC.element_to_be_clickable(e))
                except Exception:
                    pass
                try:
                    e.click(); return
                except (ElementClickInterceptedException, ElementNotInteractableException, StaleElementReferenceException):
                    try:
                        driver.execute_script("arguments[0].click();", e); return
                    except Exception:
                        pass
        except Exception:
            continue
    # Fallback
    return robust_click_search(driver)

def find_results_container_near_select(driver, select_id: str = "koreaAirportSelect"):
    try:
        sel = driver.find_element(By.ID, select_id)
    except Exception:
        return None
    # climb ancestors and search for a results container within the same panel
    node = sel
    ancestors = []
    try:
        for _ in range(8):
            node = node.find_element(By.XPATH, "..")
            ancestors.append(node)
    except Exception:
        pass
    for anc in ancestors:
        try:
            conts = anc.find_elements(By.CSS_SELECTOR, ".bx_data_list, #bx_data_list")
            if conts:
                return conts[0]
        except Exception:
            continue
    return None

def crawl_one_day(driver, day: dt.date, airport_code: str = "RKJY") -> pd.DataFrame:
    # Try API first for exact 5-row airline-level domestic results
    api_df = fetch_via_api(day, airport=airport_code, airline_type="D")
    if not api_df.empty:
        api_df.insert(0, "공항", airport_code)
        api_df.insert(1, "날짜", day.strftime("%Y-%m-%d"))
        return api_df
    # 날짜 설정
    set_date_range(driver, day)
    # 국내선/노선 탭 보정 시도
    try:
        select_domestic(driver)
    except Exception:
        pass
    try:
        select_inner_route_tab(driver, select_id="koreaAirportSelect")
    except Exception:
        pass
    # 조회 클릭 (공항 셀렉트 근처 우선)
    click_search_near_airport_select(driver, select_id="koreaAirportSelect")
    # 해당 테이블 로딩/안정화 대기
    wait_tblTbody_ready(driver, timeout=40, settle=1.3)
    # Parse only from the results container paired with the airport select
    html = None
    try:
        near = find_results_container_near_select(driver, select_id="koreaAirportSelect")
        if near is not None:
            html = near.get_attribute("outerHTML")
    except Exception:
        pass
    if not html:
        try:
            container = driver.find_element(By.CSS_SELECTOR, "#bx_data_list, .bx_data_list")
            html = container.get_attribute("outerHTML")
        except Exception:
            html = None
    if not html:
        html = driver.page_source
    df = parse_mb640_table_v2(html)
    if df.empty:
        return df
    # Filter to target airport and domestic destinations (RKSS, RKPC)
    airport_name = TARGET_AIRPORTS.get(airport_code, "").replace("공항", "")
    try:
        cols = list(df.columns)
        route_col, dest_col = cols[0], cols[1]
        mask = df[route_col].astype(str).str.contains(rf"{airport_code}|{airport_name}", na=False)
        # Prefer domestic destinations; if none remain, keep all target airport rows
        dom_ok = df[dest_col].astype(str).str.contains(r"RKSS|RKPC|김포|제주", na=False)
        filtered = df.loc[mask & dom_ok]
        if filtered.empty:
            filtered = df.loc[mask]
        df = filtered.reset_index(drop=True)
    except Exception:
        pass

    # Fallback: if values look too large for daily stats, try Excel export
    def _looks_daily(xdf: pd.DataFrame) -> bool:
        try:
            # take numeric-ish parts and check scale
            nums = []
            for c in xdf.columns[3:]:  # skip route/dest/airline
                vals = pd.to_numeric(xdf[c].astype(str).str.replace(",", ""), errors="coerce")
                mx = pd.Series(vals).max()
                if pd.notna(mx):
                    nums.append(mx)
            return (len(xdf) <= 15) and (not nums or max(nums) < 10000)
        except Exception:
            return True

    if not _looks_daily(df):
        try:
            excel_df = _download_and_parse_excel(driver)
            if not excel_df.empty:
                df = excel_df
        except Exception:
            pass
    # Last resort: scan all tables in page_source and pick daily-scale rows for target airport
    if not _looks_daily(df):
        try:
            df2 = _extract_daily_rows_from_all_tables(driver.page_source, airport_code)
            if not df2.empty:
                df = df2
        except Exception:
            pass
    # Add airport and date; keep airline-level rows (no grouping)
    df.insert(0, "공항", airport_code)
    df.insert(1, "날짜", day.strftime("%Y-%m-%d"))
    return df

def fetch_via_api(day: dt.date, airport: str, airline_type: str = "D") -> pd.DataFrame:
    """Call the official endpoint to get daily route stats by airline.
    Returns a DataFrame with 12 columns matching FIXED_HEADERS_12 order.
    """
    ymd = day.strftime("%Y%m%d")
    payload = {
        "startDt": ymd,
        "endDt": ymd,
        "koreaAirport": airport,
        "airlineType": airline_type,  # D: Domestic, I: International
    }
    data_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json;charset=UTF-8",
        "Accept": "application/json, text/plain, */*",
        "Origin": "https://www.airportal.go.kr",
        "Referer": URL,
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122 Safari/537.36",
    }

    req = urlreq.Request(API_URL, data=data_bytes, headers=headers, method="POST")
    try:
        with urlreq.urlopen(req, timeout=30) as resp:
            if resp.status != 200:
                return pd.DataFrame()
            body = resp.read().decode("utf-8", errors="replace")
    except (URLError, HTTPError, TimeoutError, Exception):
        return pd.DataFrame()

    try:
        obj = json.loads(body)
        contents = obj.get("content") or []
        rows = []
        for it in contents:
            ap1 = (it.get("ap1") or "").strip()
            ap2 = (it.get("ap2") or "").strip()
            al = (it.get("al_ICAO") or "").strip()
            row = [
                ap1,
                ap2,
                al,
                it.get("dep_FP", ""), it.get("arr_FP", ""), it.get("total_FP", ""),
                it.get("dep_PERSON", ""), it.get("arr_PERSON", ""), it.get("total_PERSON", ""),
                it.get("dep_WEIGHT", ""), it.get("arr_WEIGHT", ""), it.get("total_WEIGHT", ""),
            ]
            rows.append(row)
        if not rows:
            return pd.DataFrame()
        try:
            df = pd.DataFrame(rows, columns=FIXED_HEADERS_12)
        except Exception:
            # Fallback columns if header constant is malformed
            df = pd.DataFrame(rows, columns=[
                "노선_출발","노선_도착","항공사",
                "운항_출발","운항_도착","운항_소계",
                "여객_출발","여객_도착","여객_소계",
                "화물_출발","화물_도착","화물_소계",
            ])
        # Ensure numeric
        for c in df.columns[3:]:
            try:
                df[c] = pd.to_numeric(pd.Series(df[c]).astype(str).str.replace(",", ""))
            except Exception:
                pass
        return df
    except Exception:
        return pd.DataFrame()

def _download_and_parse_excel(driver) -> pd.DataFrame:
    """Click the Excel download button near results and parse the downloaded file."""
    before = set()
    for ext in ("*.xlsx", "*.xls"):
        for p in glob.glob(os.path.join(os.getcwd(), ext)):
            before.add(os.path.abspath(p))

    # Find and click an element labeled '엑셀' near result containers
    clicked = False
    for xp in [
        "//a[contains(.,'엑셀')]",
        "//button[contains(.,'엑셀')]",
        "//*[contains(@class,'excel') or contains(@title,'엑셀')]",
    ]:
        for el in driver.find_elements(By.XPATH, xp):
            try:
                if not (el.is_displayed() and el.is_enabled()):
                    continue
                driver.execute_script("arguments[0].scrollIntoView({block:'center'});", el)
                try:
                    el.click(); clicked = True; break
                except Exception:
                    driver.execute_script("arguments[0].click();", el); clicked = True; break
            except Exception:
                continue
        if clicked:
            break

    if not clicked:
        return pd.DataFrame()

    # Wait for a new file to appear
    deadline = time.time() + 30
    new_file = None
    while time.time() < deadline:
        cand = None
        for ext in ("*.xlsx", "*.xls"):
            for p in glob.glob(os.path.join(os.getcwd(), ext)):
                ap = os.path.abspath(p)
                if ap not in before:
                    cand = ap
                    break
            if cand:
                break
        if cand and not os.path.exists(cand + ".crdownload"):
            new_file = cand
            break
        time.sleep(0.5)

    if not new_file:
        return pd.DataFrame()

    # Parse excel
    try:
        xdf = pd.read_excel(new_file)
    except Exception:
        return pd.DataFrame()
    # Basic cleaning and standardize to 12 columns if possible
    try:
        xdf = xdf.dropna(how="all")
    except Exception:
        pass
    # If there are more than 12 columns, trim; fewer, pad
    cols = list(xdf.columns)
    if len(cols) != 12:
        if len(cols) > 12:
            xdf = xdf.iloc[:, :12]
        else:
            for i in range(12 - len(cols)):
                xdf[f"extra_{i}"] = ""
    xdf.columns = FIXED_HEADERS_12
    return xdf

def _extract_daily_rows_from_all_tables(html: str, airport_code: str = "RKJY") -> pd.DataFrame:
    airport_name = TARGET_AIRPORTS.get(airport_code, "").replace("공항", "")
    soup = BS(html, "html.parser")
    rows = []
    import re
    for tr in soup.select("table tbody tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all(["td","th"])]
        if not cells or len(cells) < 3:
            continue
        if not any(airport_code in c or airport_name in c for c in cells):
            continue
        # numeric scale per-row
        nums = []
        for c in cells:
            s = re.sub(r"[^0-9]", "", c)
            if s:
                try:
                    nums.append(int(s))
                except Exception:
                    pass
        if nums and max(nums) >= 20000:
            # too large to be daily
            continue
        # Pad/trim to 12
        c = cells
        if len(c) < 12:
            c = c + [""] * (12 - len(c))
        elif len(c) > 12:
            c = c[:12]
        rows.append(c)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, columns=FIXED_HEADERS_12)

# -------------------- 메인 (순수 API + 병렬) --------------------
def fetch_one(args):
    """ThreadPoolExecutor용 단일 (공항, 날짜) 수집 함수"""
    airport_code, day = args
    df = fetch_via_api(day, airport=airport_code, airline_type="D")
    if not df.empty:
        df.insert(0, "공항", airport_code)
        df.insert(1, "날짜", day.strftime("%Y-%m-%d"))
    return df


def main():
    from concurrent.futures import ThreadPoolExecutor, as_completed

    start = dt.date(2015, 1, 1)
    end   = dt.date(2025, 12, 31)
    dates = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "airport_data")
    os.makedirs(out_dir, exist_ok=True)

    WORKERS = 20  # 동시 요청 수

    for airport_code, airport_name in TARGET_AIRPORTS.items():
        print(f"\n{'='*50}")
        print(f"[START] {airport_name} ({airport_code})  {len(dates)}일")
        print(f"{'='*50}")

        tasks    = [(airport_code, d) for d in dates]
        rows_dfs = []
        done     = 0

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = {pool.submit(fetch_one, t): t for t in tasks}
            for fut in as_completed(futs):
                done += 1
                try:
                    df = fut.result()
                    if not df.empty:
                        rows_dfs.append(df)
                except Exception as e:
                    _, day = futs[fut]
                    print(f"[ERROR] {airport_code} {day}: {e}", file=sys.stderr)
                if done % 500 == 0:
                    print(f"  {done}/{len(tasks)} 완료 ({len(rows_dfs)}일 데이터)")

        if not rows_dfs:
            print(f"[WARN] {airport_code}: 수집된 데이터 없음")
            continue

        out = pd.concat(rows_dfs, ignore_index=True)

        # 숫자 변환
        for col in out.columns:
            if col in ["날짜", "공항"]:
                continue
            try:
                out[col] = pd.to_numeric(out[col].astype(str).str.replace(",", ""), errors="coerce")
            except Exception:
                pass

        out = out.sort_values("날짜").reset_index(drop=True)
        out_path = os.path.join(out_dir, f"{airport_code}.csv")
        out.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"[DONE] {airport_code}: {len(out)}행 → {out_path}")

if __name__ == "__main__":
    main()
