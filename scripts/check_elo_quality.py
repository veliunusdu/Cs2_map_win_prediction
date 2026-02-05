import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def check_elo_quality():
    print("--- 🧐 ELO KALİTE KONTROL (QC) ---")
    path = "./data/processed/elo_features_final.csv"
    
    if not os.path.exists(path):
        print("❌ HATA: Elo dosyası bulunamadı.")
        return

    df = pd.read_csv(path)
    
    # Raw sonuçları yükle
    df_raw = pd.read_csv("./data/processed/map_level_results.csv")
    
    # --- FIX: Duplicate Column Temizliği ---
    df_raw = df_raw.loc[:, ~df_raw.columns.duplicated()]
    
    # Çakışma olmaması için eski map_name'i baştan silelim
    if "map_name" in df_raw.columns:
        df_raw = df_raw.drop(columns=["map_name"])
    
    # Merge Key
    col_map = {
        "match_datetime_utc": "date",
        "team1": "team_a",
        "team2": "team_b",
        "map_norm": "map_name",
        "winner_team": "winner_name"
    }
    df_raw = df_raw.rename(columns=col_map)
    
    # Rename sonrası tekrar temizlik (Garanti olsun)
    df_raw = df_raw.loc[:, ~df_raw.columns.duplicated()]

    df_raw["date"] = pd.to_datetime(df_raw["date"], utc=True)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    
    # Map name duzeltme
    if "map_name" in df_raw.columns:
        df_raw["map_name"] = df_raw["map_name"].astype(str).str.replace("de_", "", regex=False).str.strip()

    # Merge
    # df (elo featureları) ile df_raw (kazanan bilgisi) birleştir
    merged = pd.merge(df, df_raw[["date", "team_a", "team_b", "map_name", "winner_name"]], 
                      on=["date", "team_a", "team_b", "map_name"])
    
    merged["team_a_win"] = (merged["team_a"] == merged["winner_name"]).astype(int)
    
    # --- 1. TOP 10 TAKIM KONTROLÜ ---
    print("\n🏆 GÜNCEL EN GÜÇLÜ 10 TAKIM (Overall Elo):")
    latest_date = merged["date"].max()
    print(f"   (Tarih: {latest_date.date()})")
    
    last_matches = []
    processed_teams = set()
    
    # Tersten giderek her takımın son ratingini yakala
    for idx, row in merged.sort_values("date", ascending=False).iterrows():
        if row["team_a"] not in processed_teams:
            last_matches.append({"team": row["team_a"], "elo": row["elo_a_overall"]})
            processed_teams.add(row["team_a"])
        if row["team_b"] not in processed_teams:
            last_matches.append({"team": row["team_b"], "elo": row["elo_b_overall"]})
            processed_teams.add(row["team_b"])
            
    top_teams = pd.DataFrame(last_matches).sort_values("elo", ascending=False).head(10)
    print(top_teams.to_string(index=False))
    
    # --- 2. KALİBRASYON (Delta Elo vs Winrate) ---
    print("\n📊 ELO DELTA vs GERÇEK WINRATE:")
    # Elo farkını 50'şerlik dilimlere böl
    merged["delta_bucket"] = (merged["delta_elo_overall"] // 50) * 50
    
    calibration = merged.groupby("delta_bucket").agg(
        matches=("team_a_win", "count"),
        winrate=("team_a_win", "mean")
    ).reset_index()
    
    # Sadece anlamlı veri olan bucketları göster (en az 20 maç)
    calibration = calibration[calibration["matches"] > 20]
    
    print(calibration)
    
    # Basit Yorum
    # Hata almamak icin bos kontrolu
    high_diff_data = calibration[calibration["delta_bucket"] >= 200]
    zero_diff_data = calibration[(calibration["delta_bucket"] >= -25) & (calibration["delta_bucket"] <= 25)]
    
    print("\n🔍 ANALİZ:")
    if not zero_diff_data.empty:
        zero_diff = zero_diff_data["winrate"].mean()
        if 0.45 <= zero_diff <= 0.55:
            print(f"✅ Denge Kontrolü: Elo farkı 0 iken winrate {zero_diff:.2f} (Beklenen ~0.50). Başarılı.")
        else:
            print(f"⚠️ Denge Kontrolü: Elo farkı 0 iken winrate {zero_diff:.2f}. Dikkat.")
    else:
        print("⚠️ Denge Kontrolü: Veri yetersiz.")
        
    if not high_diff_data.empty:
        high_diff = high_diff_data["winrate"].mean()
        if high_diff > 0.65:
            print(f"✅ Favori Kontrolü: +200 Elo farkında winrate {high_diff:.2f} (Beklenen > 0.65). Başarılı.")
        else:
            print(f"⚠️ Favori Kontrolü: Yüksek Elo farkı yeterince win getirmiyor ({high_diff:.2f}).")
    else:
         print("⚠️ Favori Kontrolü: +200 Elo farkında yeterli maç yok.")

if __name__ == "__main__":
    check_elo_quality()
