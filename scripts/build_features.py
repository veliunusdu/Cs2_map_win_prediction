import pandas as pd
import numpy as np
import os

# --- AYARLAR ---
SMOOTHING_C = 10
WINDOW = "90D"

def build_features():
    print(f"--- FEATURE ENGINEERING (V6 - Inference Fix) ---")
    input_path = "./data/processed/map_level_results.csv"
    output_path = "./data/processed/features_mvp.csv"
    
    if not os.path.exists(input_path):
        print(f"❌ HATA: Dosya bulunamadi -> {input_path}")
        return

    # 1. VERIYI YUKLE
    df = pd.read_csv(input_path)
    
    # 2. KOLON DUZELTME
    if "map_norm" in df.columns and "map_name" in df.columns:
        df = df.drop(columns=["map_name"])
    
    column_mapping = {
        "match_datetime_utc": "date",
        "team1": "team_a",
        "team2": "team_b",
        "team1_score": "score_a",
        "team2_score": "score_b",
        "map_norm": "map_name",
        "winner_team": "winner_name"
    }
    df = df.rename(columns=column_mapping)

    # 3. TEMIZLIK
    if "map_name" in df.columns:
        df["map_name"] = df["map_name"].astype(str).str.replace("de_", "", regex=False).str.strip()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")

    # Target
    if "team_a_win" not in df.columns:
        if "winner_name" in df.columns:
            df["team_a_win"] = np.where(df["team_a"] == df["winner_name"], 1, 0)
        else:
            print("❌ HATA: Target variable bulunamadi.")
            return

    # 4. LONG FORMAT
    t1 = df[["date", "map_name", "team_a", "team_a_win"]].copy()
    t1.columns = ["date", "map_name", "team", "won"]
    
    t2 = df[["date", "map_name", "team_b", "team_a_win"]].copy()
    t2.columns = ["date", "map_name", "team", "won"]
    t2["won"] = 1 - t2["won"]
    
    long_df = pd.concat([t1, t2], ignore_index=True).sort_values("date")

    # 5. FEATURE ENGINE
    def get_rolling_stats(subset, group_cols, window=WINDOW):
        if subset.empty: return pd.DataFrame()
        subset = subset.sort_values("date").set_index("date")
        roller = subset.groupby(group_cols)["won"].rolling(window, closed="left")
        matches = roller.count()
        wins = roller.sum()
        
        feat = pd.DataFrame()
        feat["matches_90d"] = matches.fillna(0)
        feat["winrate_90d"] = (wins.fillna(0) + (SMOOTHING_C * 0.5)) / (matches.fillna(0) + SMOOTHING_C)
        return feat.reset_index()

    print("⚙️ Istatistikler hesaplaniyor...")

    # Overall
    overall = get_rolling_stats(long_df, ["team"])
    overall = overall.rename(columns={"matches_90d": "overall_matches", "winrate_90d": "overall_winrate"})

    # Map
    map_stats = get_rolling_stats(long_df, ["team", "map_name"])
    map_stats = map_stats.rename(columns={"matches_90d": "map_matches", "winrate_90d": "map_winrate"})

    # Days Since
    long_df["last_played"] = long_df.groupby(["team", "map_name"])["date"].shift(1)
    long_df["days_since"] = (long_df["date"] - long_df["last_played"]).dt.days.fillna(365)

    # Merge
    features_long = long_df.merge(overall, on=["date", "team"], how="left")
    features_long = features_long.merge(map_stats, on=["date", "team", "map_name"], how="left")
    
    features_long["overall_matches"] = features_long["overall_matches"].fillna(0)
    features_long["map_matches"] = features_long["map_matches"].fillna(0)
    features_long["overall_winrate"] = features_long["overall_winrate"].fillna(0.5)
    features_long["map_winrate"] = features_long["map_winrate"].fillna(0.5)

    features_long = features_long.drop_duplicates(subset=["date", "team", "map_name"])

    # 6. WIDE FORMAT
    df_final = df.merge(features_long.add_prefix("t1_"), left_on=["date", "team_a", "map_name"], right_on=["t1_date", "t1_team", "t1_map_name"], how="left")
    df_final = df_final.merge(features_long.add_prefix("t2_"), left_on=["date", "team_b", "map_name"], right_on=["t2_date", "t2_team", "t2_map_name"], how="left")

    # Delta Hesaplamalari
    df_final["delta_overall_winrate"] = df_final["t1_overall_winrate"] - df_final["t2_overall_winrate"]
    df_final["delta_map_winrate"] = df_final["t1_map_winrate"] - df_final["t2_map_winrate"]
    df_final["delta_overall_matches"] = df_final["t1_overall_matches"] - df_final["t2_overall_matches"]
    df_final["delta_map_matches"] = df_final["t1_map_matches"] - df_final["t2_map_matches"]
    df_final["delta_days_since"] = df_final["t1_days_since"] - df_final["t2_days_since"]

    # --- BURAYI GUNCELLEDİK: Missing Columns Added ---
    final_cols = [
        "date", "map_name", "team_a", "team_b", "team_a_win",
        "t1_overall_winrate", "t2_overall_winrate",
        "t1_map_winrate", "t2_map_winrate",
        "t1_overall_matches", "t2_overall_matches",
        "t1_map_matches", "t2_map_matches",  # <--- EKLENEN KRITIK KOLONLAR
        "delta_overall_winrate", "delta_map_winrate",
        "delta_overall_matches", "delta_map_matches",
        "delta_days_since"
    ]
    
    output_df = df_final[[c for c in final_cols if c in df_final.columns]]
    output_df.to_csv(output_path, index=False)
    
    print(f"✅ FEATURE MATRIX HAZIR (V6): {output_path}")

if __name__ == "__main__":
    build_features()
