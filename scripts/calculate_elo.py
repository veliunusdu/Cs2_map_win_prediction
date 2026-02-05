import pandas as pd
import numpy as np
import os

# --- AYARLAR ---
START_ELO = 1500
K_FACTOR = 30  # Mac basina maksimum puan degisimi (baz deger)

def get_mov_multiplier(score_winner, score_loser):
    """
    Margin of Victory (MoV) Çarpanı.
    13-11 biten macla 13-0 biten mac ayni etkiyi yaratmamali.
    Fark arttikca carpan artar (Logaritmik olarak, abartmadan).
    """
    diff = score_winner - score_loser
    # Basit bir carpan: Fark 2 ise ~1.0, Fark 13 ise ~1.7
    return np.log(diff + 1) * 0.6 + 0.8

def calculate_expected_score(rating_a, rating_b):
    """
    Elo Formülü: E_A = 1 / (1 + 10 ^ ((R_B - R_A) / 400))
    Takimin kazanma ihtimalini (0 ile 1 arasi) verir.
    """
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

def run_elo_calculation():
    print("--- ELO RATING HESAPLANIYOR (CS2 Modified) ---")
    input_path = "./data/processed/map_level_results.csv"
    output_path = "./data/processed/elo_history.csv"
    
    if not os.path.exists(input_path):
        print("❌ HATA: Veri dosyasi yok!")
        return

    # 1. Veriyi Yükle ve Sirala
    df = pd.read_csv(input_path)
    
    # Kolon isimlerini standardize et (build_features taki gibi)
    col_map = {
        "match_datetime_utc": "date",
        "team1": "team_a",
        "team2": "team_b",
        "team1_score": "score_a",
        "team2_score": "score_b",
        "winner_team": "winner_name"
    }
    # Eger kolonlar farkliysa rename et, degilse devam et
    df = df.rename(columns=col_map)
    
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    
    # Rating Sozlugu (Her takim 1500 ile baslar)
    elo_ratings = {}
    
    # Sonuclari saklayacagimiz liste
    elo_history = []
    
    print(f"Toplam {len(df)} maç işleniyor...")
    
    for idx, row in df.iterrows():
        t_a = row["team_a"]
        t_b = row["team_b"]
        winner = row["winner_name"]
        
        # Takimlarin o anki ratingini al (yoksa 1500)
        rating_a = elo_ratings.get(t_a, START_ELO)
        rating_b = elo_ratings.get(t_b, START_ELO)
        
        # Kayit: Mac ONCESI ratingleri kaydet (Leakage olmamasi icin)
        # Cunku model tahmin yaparken mac sonucunu bilmeyecek, mac oncesi puani bilecek.
        elo_history.append({
            "date": row["date"],
            "team_a": t_a,
            "team_b": t_b,
            "map_name": row.get("map_norm", "unknown"), # Map bazli merge icin gerekebilir
            "elo_a_before": rating_a,
            "elo_b_before": rating_b
        })
        
        # --- ELO GUNCELLEME ---
        
        # 1. Beklenen Sonuc (Probability)
        expected_a = calculate_expected_score(rating_a, rating_b)
        expected_b = calculate_expected_score(rating_b, rating_a)
        
        # 2. Gercek Sonuc (1 = Kazandi, 0 = Kaybetti)
        actual_a = 1 if winner == t_a else 0
        actual_b = 1 if winner == t_b else 0
        
        # 3. Skor Farkina Gore Carpan
        s_a = row["score_a"]
        s_b = row["score_b"]
        mov_mult = get_mov_multiplier(max(s_a, s_b), min(s_a, s_b))
        
        # 4. Yeni Rating Hesabi
        # Delta = K * MoV * (Actual - Expected)
        new_rating_a = rating_a + K_FACTOR * mov_mult * (actual_a - expected_a)
        new_rating_b = rating_b + K_FACTOR * mov_mult * (actual_b - expected_b)
        
        # Sozlugu guncelle
        elo_ratings[t_a] = new_rating_a
        elo_ratings[t_b] = new_rating_b

    # DataFrame e cevir ve Kaydet
    elo_df = pd.DataFrame(elo_history)
    elo_df.to_csv(output_path, index=False)
    
    print(f"✅ Elo tarihçesi kaydedildi: {output_path}")
    print("📊 Örnek Takım Ratingleri (Güncel):")
    
    # En yüksek ratingli 5 takimi goster
    sorted_ratings = sorted(elo_ratings.items(), key=lambda x: x[1], reverse=True)[:5]
    for team, rating in sorted_ratings:
        print(f"   {team}: {rating:.1f}")

if __name__ == "__main__":
    run_elo_calculation()
