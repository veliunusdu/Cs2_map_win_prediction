import json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

IN_FILE = Path("data/raw/hltv/matches_stats_20251101_20260204.json")
OUT_DIR = Path("data/processed")
OUT_RAW = OUT_DIR / "maps.csv"
OUT_CLEAN = OUT_DIR / "maps_clean.csv"
OUT_QC = OUT_DIR / "map_level_results.csv"


def to_iso_utc(ms: int | None) -> str | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def perform_qc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform comprehensive data quality control checks.
    Returns cleaned dataframe ready for modeling.
    """
    print("\n" + "="*60)
    print("🔍 DATA QC (Quality Control)")
    print("="*60)
    
    initial_rows = len(df)
    print(f"\n📊 Initial dataset: {initial_rows} rows")
    
    # ========================================
    # 1️⃣ DUPLICATE CHECK
    # ========================================
    print("\n1️⃣ DUPLICATE CHECK")
    print("-" * 40)
    
    # Need match_id for proper duplicate detection
    # Use map_stats_id as unique identifier per map
    dupes = df.duplicated(subset=["map_stats_id"], keep=False)
    n_dupes = dupes.sum()
    
    if n_dupes > 0:
        print(f"⚠️  Found {n_dupes} duplicate rows (same map_stats_id)")
        print("\nDuplicate preview:")
        print(df[dupes][["map_stats_id", "match_datetime_utc", "map_name", "team1", "team2"]].head(10))
        
        # Drop duplicates, keep first occurrence
        df = df.drop_duplicates(subset=["map_stats_id"], keep="first")
        print(f"✅ Dropped {initial_rows - len(df)} duplicate rows")
        print(f"   Reasoning: Model would \"see same match twice\" → straight up cheating")
    else:
        print("✅ No duplicates found (map_stats_id is unique)")
    
    # ========================================
    # 2️⃣ NULL CHECK
    # ========================================
    print("\n2️⃣ NULL CHECK")
    print("-" * 40)
    
    null_counts = df.isnull().sum()
    null_cols = null_counts[null_counts > 0].sort_values(ascending=False)
    
    if len(null_cols) > 0:
        print("Columns with null values:")
        for col, count in null_cols.items():
            pct = (count / len(df)) * 100
            print(f"  • {col:25s} {count:6d} nulls ({pct:5.2f}%)")
    else:
        print("✅ No null values found in any column")
    
    # Critical columns check
    critical_cols = ["team1", "team2", "map_name", "match_datetime_utc", "winner_team"]
    critical_nulls = df[critical_cols].isnull().any()
    
    print("\nCritical columns check:")
    for col in critical_cols:
        has_nulls = df[col].isnull().any()
        n_nulls = df[col].isnull().sum()
        status = "⚠️ " if has_nulls else "✅"
        print(f"  {status} {col:25s} {n_nulls} nulls")
    
    # Drop rows with null in critical columns
    before_drop = len(df)
    df = df.dropna(subset=critical_cols)
    dropped = before_drop - len(df)
    
    if dropped > 0:
        print(f"\n🗑️  Dropped {dropped} rows with nulls in critical columns")
    else:
        print("\n✅ No rows dropped (all critical columns complete)")
    
    # ========================================
    # 3️⃣ DATE PARSE & VALIDATION
    # ========================================
    print("\n3️⃣ DATE PARSE & VALIDATION")
    print("-" * 40)
    
    # Already parsed in main(), but validate
    unparsed = df["match_datetime_utc"].isnull().sum()
    
    if unparsed > 0:
        print(f"⚠️  {unparsed} dates failed to parse")
        print("\nRows with unparsed dates:")
        print(df[df["match_datetime_utc"].isnull()][["map_stats_id", "team1", "team2", "map_name"]].head())
        
        # Drop rows with invalid dates
        df = df.dropna(subset=["match_datetime_utc"])
        print(f"✅ Dropped {unparsed} rows with invalid dates")
    else:
        print("✅ All dates parsed successfully")
    
    # Extract time features
    df["year"] = df["match_datetime_utc"].dt.year
    df["month"] = df["match_datetime_utc"].dt.month
    df["dayofweek"] = df["match_datetime_utc"].dt.dayofweek
    
    print(f"\n📅 Date range: {df['match_datetime_utc'].min()} → {df['match_datetime_utc'].max()}")
    print(f"   Years covered: {sorted(df['year'].unique())}")
    print(f"   ℹ️  Traditional wisdom: 2019 data ≠ 2024 data (patches change meta)")
    
    # ========================================
    # 4️⃣ CREATE TARGET VARIABLE
    # ========================================
    print("\n4️⃣ CREATE TARGET VARIABLE")
    print("-" * 40)
    
    # Create team_a_win binary target (1 if team1 wins, 0 if team2 wins)
    # For now, assume team1 is "team_a"
    df["team_a_win"] = (df["winner_team"] == df["team1"]).astype(int)
    
    # Handle ties (if any)
    ties = df["winner_team"].isnull().sum()
    if ties > 0:
        print(f"⚠️  Found {ties} tied matches (no winner)")
        # Drop ties for classification
        df = df.dropna(subset=["winner_team"])
        print(f"✅ Dropped {ties} tied matches")
    
    print(f"✅ Created target variable: team_a_win (1=team1 wins, 0=team2 wins)")
    
    # ========================================
    # 5️⃣ CLASS BALANCE CHECK
    # ========================================
    print("\n5️⃣ CLASS BALANCE CHECK (team_a_win)")
    print("-" * 40)
    
    balance = df["team_a_win"].value_counts(normalize=True).sort_index()
    balance_counts = df["team_a_win"].value_counts().sort_index()
    
    print("Class distribution:")
    print(f"  • team_a_win=0 (team2 wins): {balance_counts.get(0, 0):5d} ({balance.get(0, 0)*100:.2f}%)")
    print(f"  • team_a_win=1 (team1 wins): {balance_counts.get(1, 0):5d} ({balance.get(1, 0)*100:.2f}%)")
    
    # Interpret balance
    ratio_team1 = balance.get(1, 0)
    
    if 0.48 <= ratio_team1 <= 0.52:
        print("\n😌 Class balance: chef's kiss (perfectly balanced)")
    elif 0.40 <= ratio_team1 <= 0.60:
        print("\n✅ Class balance: good (slightly imbalanced but acceptable)")
    elif 0.35 <= ratio_team1 <= 0.65:
        print("\n⚠️  Class balance: careful (noticeable imbalance)")
        print("   → Consider: class_weight='balanced' in model")
    else:
        print("\n🚨 Class balance: DANGER (severe imbalance)")
        print("   → Model might spam majority class")
        print("   → Solutions: class_weight='balanced', stratified split, SMOTE")
    
    # ========================================
    # 6️⃣ FINAL SUMMARY
    # ========================================
    print("\n" + "="*60)
    print("📋 QC SUMMARY")
    print("="*60)
    print(f"Starting rows:     {initial_rows:6d}")
    print(f"Final rows:        {len(df):6d}")
    print(f"Dropped total:     {initial_rows - len(df):6d}")
    print(f"Final columns:     {len(df.columns):6d}")
    print("="*60)
    
    return df


def main():
    if not IN_FILE.exists():
        raise FileNotFoundError(f"Input JSON not found: {IN_FILE}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = json.loads(IN_FILE.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Expected the input JSON to be a list (array).")

    rows = []
    for o in data:
        t1 = o.get("team1") or {}
        t2 = o.get("team2") or {}
        ev = o.get("event") or {}
        res = o.get("result") or {}

        team1 = t1.get("name")
        team2 = t2.get("name")
        s1 = res.get("team1")
        s2 = res.get("team2")

        # skip incomplete
        if team1 is None or team2 is None or s1 is None or s2 is None:
            continue

        winner = team1 if s1 > s2 else team2 if s2 > s1 else None

        rows.append({
            "map_stats_id": o.get("mapStatsId"),
            "match_datetime_utc": to_iso_utc(o.get("date")),
            "map_name": o.get("map"),
            "team1": team1,
            "team2": team2,
            "team1_score": int(s1),
            "team2_score": int(s2),
            "winner_team": winner,
            "event": ev.get("name"),
            "event_id": ev.get("id"),
            "team1_id": t1.get("id"),
            "team2_id": t2.get("id"),
        })

    df = pd.DataFrame(rows)

    # write raw
    df.to_csv(OUT_RAW, index=False)

    # clean version
    clean = df[df["map_name"].ne("default")].copy()
    clean["map_norm"] = (
        clean["map_name"]
        .astype(str)
        .str.replace(r"^de_", "", regex=True)
        .str.lower()
    )
    clean["match_datetime_utc"] = pd.to_datetime(clean["match_datetime_utc"], errors="coerce", utc=True)
    clean.to_csv(OUT_CLEAN, index=False)

    print(f"✅ RAW   -> {OUT_RAW}   rows={len(df)} cols={len(df.columns)}")
    print(f"✅ CLEAN -> {OUT_CLEAN} rows={len(clean)} (dropped default={len(df)-len(clean)})")
    print("\nTop maps (clean):")
    print(clean["map_norm"].value_counts().head(12).to_string())

    # ========================================
    # PERFORM QC & CREATE MODEL-READY DATASET
    # ========================================
    qc_df = perform_qc(clean)
    qc_df.to_csv(OUT_QC, index=False)
    
    print(f"\n✅ QC COMPLETE -> {OUT_QC}")
    print(f"   Model-ready dataset: {len(qc_df)} rows × {len(qc_df.columns)} cols")



if __name__ == "__main__":
    main()
