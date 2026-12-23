import pandas as pd

# 1. CSV 불러오기
df_demand = pd.read_csv("summary_by_date.csv", parse_dates=["날짜"])
df_calendar = pd.read_csv("calendar.csv", parse_dates=["date"])

# 2. 컬럼 이름 맞추기
df_demand.rename(columns={"날짜": "date"}, inplace=True)

# 3. 병합
df_merged = pd.merge(df_demand, df_calendar, on="date", how="inner")

# 4. '건수' 컬럼 삭제
df_merged = df_merged.drop(columns=["건수"])

# 5. 새로운 CSV 파일로 저장
df_merged.to_csv("merged_demand_calendar.csv", index=False, encoding="utf-8-sig")

print("저장 완료! '건수' 컬럼을 제외한 merged_demand_calendar.csv 파일 생성됨")