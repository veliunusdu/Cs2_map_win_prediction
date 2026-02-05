import pandas as pd
import numpy as np
import os

def calculate_stability():
    print("--- STABILITY & PROXY ROSTER FEATURES ---")
    input_path = "./data/processed/map_level_results.csv"
    output_path = "./data/processed/features_stability.csv"
    
    if not os.path.exists(input_path):
        print("❌ HATA: Veri dosyası yok!")
        return

    # 1. Veri Hazırlığı
    df = pd.read_csv(input_path)
    
    # Kiritik Temizlik: Varsa eski map_name i at, map_norm u kullan
    if "map_name" in df.columns:
        df = df.drop(columns=["map_name"])
        
    col_map = {
        "match_datetime_utc": "date",
        "team1": "team_a",
        "team2": "team_b",
        "winner_team": "winner_name",
        "team1_score": "score_a",
        "team2_score": "score_b",
        "map_norm": "map_name"
    }
    df = df.rename(columns=col_map)
    
    # Harita ismi temizliği (build_features ile uyum icin)
    # de_mirage -> mirage
    if "map_name" in df.columns:
        df["map_name"] = df["map_name"].astype(str).str.replace("de_", "", regex=False).str.strip()

    # Tarih standardizasyonu (UTC)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.dropna(subset=["date"]).sort_values("date")
    
    # Target ekle (Team A kazandı mı?)
    df["team_a_win"] = np.where(df["team_a"] == df["winner_name"], 1, 0)

    # 2. Long Format
    t1 = df[["date", "map_name", "team_a", "score_a", "team_a_win"]].copy()
    t1.columns = ["date", "map_name", "team", "score", "won"]
    
    t2 = df[["date", "map_name", "team_b", "score_b", "team_a_win"]].copy()
    t2.columns = ["date", "map_name", "team", "score", "won"]
    t2["won"] = 1 - t2["won"]
    
    long_df = pd.concat([t1, t2], ignore_index=True).sort_values(["team", "date"])
    
    # 3. Hesaplamalar
    print("⚙️ İstikrar metrikleri hesaplanıyor...")
    
    features_list = []
    
    for team, group in long_df.groupby("team"):
        group = group.sort_values("date")
        
        # a) Time Gap
        group["days_since_last"] = group["date"].diff().dt.days.fillna(30)
        
        # b) Volatility
        group["score_volatility"] = group["score"].rolling(window=5, closed="left").std().fillna(3)
        
        # c) Streak
        streaks = [0] * len(group)
        current_streak = 0
        wins = group["won"].values
        
        for i in range(1, len(group)):
            prev_result = wins[i-1]
            if prev_result == 1: 
                current_streak = current_streak + 1 if current_streak > 0 else 1
            else: 
                current_streak = current_streak - 1 if current_streak < 0 else -1
            streaks[i] = current_streak
            
        group["streak"] = streaks
        features_list.append(group[["date", "map_name", "team", "days_since_last", "score_volatility", "streak"]])
        
    stability_df = pd.concat(features_list)
    stability_df = stability_df.drop_duplicates(subset=["date", "team", "map_name"])
    
    # 4. Merge Back (Wide Format)
    df_final = df[["date", "team_a", "team_b", "map_name"]].copy()
    
    df_final = df_final.merge(stability_df.add_prefix("t1_"), 
                              left_on=["date", "team_a", "map_name"], 
                              right_on=["t1_date", "t1_team", "t1_map_name"], 
                              how="inner") # Veri kaybetmemek icin inner/left
                              
    df_final = df_final.merge(stability_df.add_prefix("t2_"), 
                              left_on=["date", "team_b", "map_name"], 
                              right_on=["t2_date", "t2_team", "t2_map_name"], 
                              how="inner")
                              
    # Delta
    df_final["delta_days_gap"] = df_final["t1_days_since_last"] - df_final["t2_days_since_last"]
    df_final["delta_volatility"] = df_final["t1_score_volatility"] - df_final["t2_score_volatility"]
    df_final["delta_streak"] = df_final["t1_streak"] - df_final["t2_streak"]
    
    # Save
    cols = ["date", "team_a", "team_b", "map_name", "delta_days_gap", "delta_volatility", "delta_streak"]
    df_final[cols].to_csv(output_path, index=False)
    print(f"✅ Stability özellikleri kaydedildi: {output_path} (Satır: {len(df_final)})")

if __name__ == "__main__":
    calculate_stability()
