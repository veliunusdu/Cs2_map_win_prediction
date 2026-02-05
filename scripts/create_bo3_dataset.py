import pandas as pd
import numpy as np
import os

def create_bo3_dataset():
    print("--- 📦 BO3 DATASET CREATION (From Maps) ---")
    input_path = "./data/processed/map_level_results.csv"
    output_path = "./data/processed/match_level_bo3.csv"
    
    if not os.path.exists(input_path):
        print("❌ HATA: Harita veri seti bulunamadı!")
        return

    # 1. Veriyi Yükle
    df = pd.read_csv(input_path)
    
    # Tarih formatı (Gruplama için kritik)
    df["match_datetime_utc"] = pd.to_datetime(df["match_datetime_utc"], utc=True)
    
    # "team_a_win" kolonunu oluştur (Eğer yoksa)
    # build_features aşamasında oluşturmuştuk ama raw dosya kullanıyorsak tekrar yapalım
    if "winner_team" in df.columns:
        df["team_a_win"] = (df["team1"] == df["winner_team"]).astype(int)
    
    print(f"Toplam Harita Sayısı: {len(df)}")
    
    # 2. Gruplama (Aggregation)
    # Aynı gün, aynı takımlar arasındaki maçları birleştir
    # Group Key: Date, Team1, Team2
    
    grouped = df.groupby(["match_datetime_utc", "team1", "team2"]).agg(
        total_maps=("team_a_win", "count"),      # Kaç harita oynandı?
        a_map_wins=("team_a_win", "sum"),        # A kaçını kazandı?
        maps_played=("map_norm", list)           # Hangi haritalar oynandı? (Liste)
    ).reset_index()
    
    # 3. BO3 Filtresi
    # Kural: 
    # - Toplam harita 2 ise: Skor 2-0 veya 0-2 olmalı.
    # - Toplam harita 3 ise: Skor 2-1 veya 1-2 olmalı.
    # - BO1'leri (1 harita) ve BO5'leri (4-5 harita) eliyoruz.
    
    bo3_df = grouped[grouped["total_maps"].isin([2, 3])].copy()
    
    print(f"Tespit Edilen Potansiyel Seri Sayısı: {len(grouped)}")
    print(f"Filtrelenen BO3 Sayısı: {len(bo3_df)}")
    
    # 4. Labeling (Seriyi Kim Kazandı?)
    # A takımı 2 veya daha fazla harita kazandıysa seriyi almıştır.
    bo3_df["team_a_series_win"] = (bo3_df["a_map_wins"] >= 2).astype(int)
    
    # Skor Kolonu (Görsellik için)
    # B'nin win sayısı = Total - A'nın win sayısı
    bo3_df["score_text"] = bo3_df["a_map_wins"].astype(str) + "-" + (bo3_df["total_maps"] - bo3_df["a_map_wins"]).astype(str)
    
    # Kolon İsimlerini Düzenle
    bo3_df = bo3_df.rename(columns={
        "match_datetime_utc": "date",
        "team1": "team_a",
        "team2": "team_b"
    })
    
    # 5. Kaydet
    bo3_df.to_csv(output_path, index=False)
    print(f"✅ BO3 Veri Seti Hazır: {output_path}")
    print("\n📊 Örnek Seriler:")
    print(bo3_df[["date", "team_a", "team_b", "score_text", "team_a_series_win"]].tail(5))
    
    # İstatistik
    win_rate = bo3_df["team_a_series_win"].mean()
    print(f"\nTeam A Seri Kazanma Oranı: %{win_rate*100:.1f} (Dengeli mi?)")

if __name__ == "__main__":
    create_bo3_dataset()

