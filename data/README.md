# 항공 데이터 수집 가이드

## 📁 파일 구조

```
data/
├── crawler_airports.py        # 7개 지방공항 크롤러 (NEW)
├── datacollect.py             # 데이터 병합 스크립트
├── fix_d_to_holiday.py        # d_to_holiday 수정 도구
├── calendar.csv               # 공휴일 캘린더
└── airport_data/              # 수집된 데이터 (생성됨)
    ├── RKJY_demand_calendar.csv  # 여수
    ├── RKJJ_demand_calendar.csv  # 광주
    ├── RKJK_demand_calendar.csv  # 군산
    ├── RKPU_demand_calendar.csv  # 울산
    ├── RKPS_demand_calendar.csv  # 사천
    ├── RKTH_demand_calendar.csv  # 포항
    └── RKNW_demand_calendar.csv  # 원주
```

## 🛫 대상 공항 (7개 지방공항)

| 공항코드 | 공항명 | 비고 |
|---------|--------|------|
| RKJY | 여수공항 | 국내선 |
| RKJJ | 광주공항 | 국내선 |
| RKJK | 군산공항 | 국내선 |
| RKPU | 울산공항 | 국내선 |
| RKPS | 사천공항 | 국내선 |
| RKTH | 포항경주공항 | 국내선 |
| RKNW | 원주공항 | 국내선 |

## 🚀 실행 방법

### 1. 필요한 패키지 설치

```bash
pip install pandas requests selenium webdriver-manager
```

### 2. 7개 공항 데이터 수집

```bash
python3 crawler_airports.py
```

**수집 정보**:
- 기간: 2017-01-01 ~ 2024-12-31 (약 2,922일)
- 데이터: 일별 여객 출발/도착, 항공편 출발/도착
- 출력: `airport_data/{공항코드}_demand_calendar.csv`

**예상 소요 시간**:
- 1개 공항: ~5분 (API 호출 제한 고려)
- 7개 공항: ~35분

### 3. 데이터 확인

```bash
ls -lh airport_data/
head airport_data/RKJY_demand_calendar.csv
```

## 📊 출력 데이터 형식

각 공항별 CSV 파일:

```csv
date,여객출발총합,여객도착총합,항공출발총합,항공도착총합,day_of_week,is_holiday,d_to_holiday
2017-01-01,1500,1400,12,11,6,1,0
2017-01-02,1200,1300,10,10,0,0,1
...
```

**컬럼 설명**:
- `date`: 날짜
- `여객출발총합`: 출발 여객 수
- `여객도착총합`: 도착 여객 수
- `항공출발총합`: 출발 항공편 수
- `항공도착총합`: 도착 항공편 수
- `day_of_week`: 요일 (0=월, 6=일)
- `is_holiday`: 공휴일 여부 (1=공휴일, 0=평일)
- `d_to_holiday`: 공휴일까지 거리 (음수=전, 양수=후)

## 🔧 문제 해결

### Q1. "No data collected" 메시지가 나옵니다
- 해당 공항에 해당 기간 데이터가 없을 수 있음
- API 응답 확인 필요
- 군산, 사천 등은 운항이 적어 데이터가 적을 수 있음

### Q2. Chrome driver 오류
```bash
# webdriver-manager 재설치
pip install --upgrade webdriver-manager
```

### Q3. API 타임아웃
- 스크립트 내 `time.sleep(0.1)` 을 더 길게 (예: `0.5`)

### Q4. d_to_holiday가 이상합니다
```bash
# d_to_holiday 재계산
python3 fix_d_to_holiday.py
# 옵션 2 선택 (Signed distance)
```

## 📝 Fed-HoPL 사용

수집한 데이터를 Fed-HoPL에서 사용하려면:

```python
# fed_hopl/main_federated.py 수정

airport_paths = {
    'yeosu': 'data/airport_data/RKJY_demand_calendar.csv',
    'gwangju': 'data/airport_data/RKJJ_demand_calendar.csv',
    'gunsan': 'data/airport_data/RKJK_demand_calendar.csv',
    'ulsan': 'data/airport_data/RKPU_demand_calendar.csv',
    'sacheon': 'data/airport_data/RKPS_demand_calendar.csv',
    'pohang': 'data/airport_data/RKTH_demand_calendar.csv',
    'wonju': 'data/airport_data/RKNW_demand_calendar.csv',
}
```

## 📌 주의사항

1. **데이터 수집 시간**: API 호출 제한이 있으므로 천천히 수집 (약 35분 소요)
2. **캘린더 정보**: `calendar.csv`가 미리 있어야 공휴일 정보가 병합됨
3. **결측치**: 운항이 없는 날은 0으로 채워짐
4. **지방공항 특성**: 여객 수가 적고 변동이 클 수 있음

## 🎯 다음 단계

1. ✅ 데이터 수집 완료
2. 데이터 품질 확인 (결측치, 이상치)
3. Fed-HoPL 실험 실행
4. 결과 분석

---

**문의**: 문제 발생 시 스크립트 출력 로그를 확인하세요.
