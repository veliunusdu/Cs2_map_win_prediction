import pandas as pd
import numpy as np
import os

# --- AYARLAR ---
START_ELO = 1500
K_FACTOR = 20  # Her maçta maksimum puan değişimi (şimdilik sabit)

def get_expected_score(rating_a, rating_b):
    """
    Elo Beklenti Formülü:
    E_A = 1 / (1 + 10 ^ ((R_B - R_A) / 400))
    """
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

def run_elo_computation():
    print("--- 📉 ELO RATING HESAPLAMA (Day 1: Basic) ---")
    
    input_path = "./data/processed/map_level_results.csv"
    output_path = "./data/processed/elo_ratings.csv"
    
    if not os.path.exists(input_path):
        print(f"❌ HATA: Dosya bulunamadı -> {input_path}")
        return

    # 1. Veriyi Yükle
    df = pd.read_csv(input_path)
    
    # Tarih formatı ve Sıralama (Çok Kritik!)
    # Elo hesabı kronolojik olmak ZORUNDADIR.
    df["match_datetime_utc"] = pd.to_datetime(df["match_datetime_utc"], utc=True)
    df = df.sort_values("match_datetime_utc").reset_index(drop=True)
    
    # Takım İsimlerini Standartlaştır (map_name vb. gerek yok şimdilik)
    # Target (Winner) belirle
    # Veri setimizde winner_team var, team1 ve team2 var.
    
    # Rating Sözlüğü (Canlı Puan Durumu)
    # { "Natus Vincere": 1500, "FaZe": 1520, ... }
    current_ratings = {}
    
    elo_features_list = []
    
    print(f"⚙️ {len(df)} maç işleniyor...")
    
    for idx, row in df.iterrows():
        t1 = row["team1"]
        t2 = row["team2"]
        winner = row["winner_team"]
        date = row["match_datetime_utc"]
        
        # Takımların şu anki puanını çek (Yoksa 1500 başlat)
        elo_t1 = current_ratings.get(t1, START_ELO)
        elo_t2 = current_ratings.get(t2, START_ELO)
        
        # --- KAYIT (FEATURE) ---
        # Maç sonucunu işlemeden ÖNCE veriyi kaydet.
        # Bu sayede model "maç başladığı andaki" gücü bilecek.
        elo_features_list.append({
            "date": date,
            "team1": t1,
            "team2": t2,
            "map_name": row.get("map_norm", "unknown"), # Merge için lazım olabilir
            "elo_t1_before": elo_t1,
            "elo_t2_before": elo_t2,
            "elo_diff": elo_t1 - elo_t2
        })
        
        # --- GÜNCELLEME (UPDATE) ---
        # 1. Beklenen Skor
        expected_t1 = get_expected_score(elo_t1, elo_t2)
        expected_t2 = get_expected_score(elo_t2, elo_t1)
        
        # 2. Gerçek Skor (1 = Win, 0 = Loss)
        # Beraberlik CS2'de yoktur (MR12/MR15 uzatmaya gider)
        actual_t1 = 1.0 if t1 == winner else 0.0
        actual_t2 = 1.0 if t2 == winner else 0.0
        
        # 3. Yeni Puan
        new_elo_t1 = elo_t1 + K_FACTOR * (actual_t1 - expected_t1)
        new_elo_t2 = elo_t2 + K_FACTOR * (actual_t2 - expected_t2)
        
        # Sözlüğe yaz
        current_ratings[t1] = new_elo_t1
        current_ratings[t2] = new_elo_t2

    # DataFrame'e çevir ve kaydet
    elo_df = pd.DataFrame(elo_features_list)
    elo_df.to_csv(output_path, index=False)
    
    print(f"✅ Elo hesaplandı ve kaydedildi: {output_path}")
    print("\n🏆 Güncel Top 5 Takım (Simülasyon Sonu):")
    
    # Sözlüğü DataFrame yapıp sıralayalım
    ranking = pd.DataFrame(list(current_ratings.items()), columns=["Team", "Elo"])
    print(ranking.sort_values("Elo", ascending=False).head(5))

if __name__ == "__main__":
    run_elo_computation()
