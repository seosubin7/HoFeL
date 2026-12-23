"""
Fix d_to_holiday calculation in calendar.csv

Current issue: d_to_holiday switches from negative to positive midway between holidays
Fixed logic: Calculate distance to NEAREST holiday (absolute value)
"""
import pandas as pd
import numpy as np

def calculate_d_to_holiday(df, date_col='date', holiday_col='is_holiday'):
    """
    Calculate distance to nearest holiday for each date

    Returns:
        Array of distances (always non-negative)
        - 0 on holiday
        - Positive integer for days away from nearest holiday
    """
    dates = pd.to_datetime(df[date_col])
    is_holiday = df[holiday_col].values

    # Get indices of all holidays
    holiday_indices = np.where(is_holiday == 1)[0]

    if len(holiday_indices) == 0:
        print("Warning: No holidays found in dataset!")
        return np.zeros(len(df))

    # Calculate distance to nearest holiday for each day
    d_to_holiday = np.zeros(len(df))

    for i in range(len(df)):
        if is_holiday[i] == 1:
            # On holiday: distance = 0
            d_to_holiday[i] = 0
        else:
            # Not on holiday: find nearest holiday
            distances = np.abs(holiday_indices - i)
            d_to_holiday[i] = distances.min()

    return d_to_holiday.astype(int)


def calculate_d_to_holiday_signed(df, date_col='date', holiday_col='is_holiday'):
    """
    Calculate SIGNED distance to nearest holiday

    Returns:
        Array of distances with sign indicating direction:
        - Negative: days BEFORE nearest holiday (e.g., -3 = 3 days before)
        - 0: holiday
        - Positive: days AFTER nearest holiday (e.g., +3 = 3 days after)
    """
    dates = pd.to_datetime(df[date_col])
    is_holiday = df[holiday_col].values

    holiday_indices = np.where(is_holiday == 1)[0]

    if len(holiday_indices) == 0:
        print("Warning: No holidays found in dataset!")
        return np.zeros(len(df))

    d_to_holiday = np.zeros(len(df))

    for i in range(len(df)):
        if is_holiday[i] == 1:
            d_to_holiday[i] = 0
        else:
            # Calculate distances to all holidays
            # i - holiday_indices: negative before, positive after
            distances = i - holiday_indices

            # Find nearest holiday (by absolute distance)
            abs_distances = np.abs(distances)
            nearest_idx = np.argmin(abs_distances)

            # Use signed distance to nearest holiday
            d_to_holiday[i] = distances[nearest_idx]

    return d_to_holiday.astype(int)


def main():
    print("=" * 60)
    print("Fixing d_to_holiday in calendar.csv")
    print("=" * 60)

    # Load calendar
    print("\n1. Loading calendar.csv...")
    df = pd.read_csv("calendar.csv", encoding='utf-8-sig')
    print(f"   Loaded {len(df)} rows")

    # Show current d_to_holiday issues
    print("\n2. Current d_to_holiday sample:")
    print(df[['date', 'is_holiday', 'd_to_holiday']].head(50).to_string())

    # Ask user which method to use
    print("\n" + "=" * 60)
    print("Choose d_to_holiday calculation method:")
    print("=" * 60)
    print("[1] Absolute distance (unsigned)")
    print("    Example: Holiday-3days=3, Holiday=0, Holiday+3days=3")
    print("    Best for: Gaussian kernel (distance-only)")
    print()
    print("[2] Signed distance")
    print("    Example: Holiday-3days=-3, Holiday=0, Holiday+3days=+3")
    print("    Best for: Directional awareness (before/after)")
    print()

    choice = input("Enter choice [1 or 2, default=1]: ").strip() or "1"

    # Calculate new d_to_holiday
    print("\n3. Calculating new d_to_holiday...")
    if choice == "1":
        print("   Using: Absolute distance (unsigned)")
        df['d_to_holiday'] = calculate_d_to_holiday(df)
    elif choice == "2":
        print("   Using: Signed distance")
        df['d_to_holiday'] = calculate_d_to_holiday_signed(df)
    else:
        print("   Invalid choice, using default (unsigned)")
        df['d_to_holiday'] = calculate_d_to_holiday(df)

    # Show fixed d_to_holiday
    print("\n4. Fixed d_to_holiday sample:")
    print(df[['date', 'is_holiday', 'd_to_holiday']].head(50).to_string())

    # Statistics
    print("\n5. Statistics:")
    print(f"   Min d_to_holiday: {df['d_to_holiday'].min()}")
    print(f"   Max d_to_holiday: {df['d_to_holiday'].max()}")
    print(f"   Mean d_to_holiday: {df['d_to_holiday'].mean():.2f}")
    print(f"   Holiday days: {(df['is_holiday'] == 1).sum()}")
    print(f"   Non-holiday days: {(df['is_holiday'] == 0).sum()}")

    # Save
    backup_path = "calendar_backup.csv"
    print(f"\n6. Saving backup to {backup_path}...")
    df_original = pd.read_csv("calendar.csv", encoding='utf-8-sig')
    df_original.to_csv(backup_path, index=False, encoding='utf-8-sig')

    print("7. Saving fixed calendar.csv...")
    df.to_csv("calendar.csv", index=False, encoding='utf-8-sig')

    print("\n" + "=" * 60)
    print("✅ DONE! calendar.csv has been fixed.")
    print(f"   Backup saved to: {backup_path}")
    print("=" * 60)

    # Update merged file
    print("\n8. Updating merged_demand_calendar.csv...")
    try:
        df_demand = pd.read_csv("summary_by_date.csv", parse_dates=["날짜"])
        df_demand.rename(columns={"날짜": "date"}, inplace=True)

        df_calendar = pd.read_csv("calendar.csv", parse_dates=["date"])
        df_merged = pd.merge(df_demand, df_calendar, on="date", how="inner")

        if "건수" in df_merged.columns:
            df_merged = df_merged.drop(columns=["건수"])

        df_merged.to_csv("merged_demand_calendar.csv", index=False, encoding="utf-8-sig")
        print("   ✅ merged_demand_calendar.csv updated!")
    except Exception as e:
        print(f"   ⚠️  Could not update merged file: {e}")
        print("   Run datacollect.py manually if needed.")


if __name__ == "__main__":
    main()
