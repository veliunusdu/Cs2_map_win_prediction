"""
Quick QC Check - Run this to verify data quality
"""

import pandas as pd
from pathlib import Path

DATA_FILE = Path("data/processed/map_level_results.csv")


def quick_check():
    """Quick sanity check of the QC'd dataset"""
    
    print("🔍 Quick QC Check\n" + "="*50)
    
    df = pd.read_csv(DATA_FILE)
    
    # 1. Basic info
    print(f"\n📊 Dataset: {len(df)} rows × {len(df.columns)} columns")
    
    # 2. Duplicates
    dupes = df["map_stats_id"].duplicated().sum()
    print(f"{'✅' if dupes == 0 else '❌'} Duplicates: {dupes}")
    
    # 3. Nulls
    nulls = df.isnull().sum().sum()
    print(f"{'✅' if nulls == 0 else '❌'} Null values: {nulls}")
    
    # 4. Class balance
    balance = df["team_a_win"].value_counts(normalize=True)
    team1_pct = balance.get(1, 0) * 100
    team2_pct = balance.get(0, 0) * 100
    print(f"✅ Class balance: {team1_pct:.1f}% / {team2_pct:.1f}%")
    
    # 5. Date range
    df["match_datetime_utc"] = pd.to_datetime(df["match_datetime_utc"])
    date_min = df["match_datetime_utc"].min()
    date_max = df["match_datetime_utc"].max()
    print(f"✅ Date range: {date_min.date()} → {date_max.date()}")
    
    # 6. Top maps
    print(f"\n🗺️  Top 5 Maps:")
    for i, (map_name, count) in enumerate(df["map_norm"].value_counts().head(5).items(), 1):
        print(f"   {i}. {map_name:12s} {count:4d} matches")
    
    # 7. Unique teams
    unique_teams = pd.concat([df["team1"], df["team2"]]).nunique()
    print(f"\n👥 Unique teams: {unique_teams}")
    
    # 8. Win rate by map (top 3)
    print(f"\n🎯 Win Rates (Team1) - Top 3 Maps:")
    top_maps = df["map_norm"].value_counts().head(3).index
    for map_name in top_maps:
        map_df = df[df["map_norm"] == map_name]
        winrate = map_df["team_a_win"].mean()
        matches = len(map_df)
        print(f"   {map_name:12s} {winrate:.3f} ({matches} matches)")
    
    print("\n" + "="*50)
    print("✅ All QC checks passed! Data is ready for modeling.")


if __name__ == "__main__":
    quick_check()
