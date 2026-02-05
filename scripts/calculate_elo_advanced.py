import pandas as pd
import numpy as np
import os

# --- AYARLAR ---
START_ELO = 1500
K_BASE = 25  # Temel K faktörü

def get_mov_multiplier(score_winner, score_loser):
    """Skor farkına göre çarpan (Margin of Victory)"""
    diff = score_winner - score_loser
    return np.log(diff + 1) * 0.5 + 0.85

def calculate_expected_score(rating_a, rating_b):
    """Kazanma ihtimali (0-1 arası)"""
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

def get_dynamic_k(stars, is_lan):
    """
    Maçın önemine göre K faktörünü ayarlar.
    Önemli maçlarda (LAN, 5 yıldız) puan değişimi daha sert olur.
    """
    k = K_BASE
    
    # 1. Tier (Yıldız) Etkisi (Varsayılan: 1 yıldız)
    # 5 yıldız -> 1.2x, 1 yıldız -> 0.8x
    if pd.isna(stars): stars = 1
    tier_weight = 0.8 + (stars * 0.1) 
    k *= tier_weight
    
    # 2. LAN Etkisi
    if is_lan:
        k *= 1.15  # LAN maçları %15 daha değerli
        
    return k

def run_elo_advanced():
    print("--- ADVANCED ELO RATING (LAN/Online + Dynamic K) ---")
    input_path = "./data/processed/map_level_results.csv"
    output_path = "./data/processed/elo_features_v2.csv"
    
    if not os.path.exists(input_path):
        print("❌ HATA: Veri dosyası yok!")
        return

    # 1. Veri Hazırlığı
    df = pd.read_csv(input_path)
    
    # Kolon eşleştirme
    col_map = {
        "match_datetime_utc": "date",
        "team1": "team_a",
        "team2": "team_b",
        "team1_score": "score_a",
        "team2_score": "score_b",
        "winner_team": "winner_name"
    }
    df = df.rename(columns=col_map)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")

    # LAN ve Stars kolonları yoksa varsayılan oluştur
    if "event_type" not in df.columns:
        # Basit mantık: Genelde veri yoksa Online varsayalım
        df["is_lan"] = False 
    else:
        df["is_lan"] = df["event_type"].astype(str).str.lower().str.contains("lan")

    if "stars" not in df.columns:
        df["stars"] = 1  # Varsayılan düşük tier

    # --- RATING SÖZLÜKLERİ ---
    ratings = {
        "overall": {},
        "lan": {},
        "online": {}
    }
    
    history = []
    
    print(f"Toplam {len(df)} maç işleniyor...")

    for idx, row in df.iterrows():
        t_a, t_b = row["team_a"], row["team_b"]
        winner = row["winner_name"]
        is_lan = row["is_lan"]
        stars = row["stars"]
        
        # 1. MAÇ ÖNCESİ DEĞERLERİ ÇEK (Leakage Önlemi)
        # ---------------------------------------------
        
        # a) Overall
        r_a_ovr = ratings["overall"].get(t_a, START_ELO)
        r_b_ovr = ratings["overall"].get(t_b, START_ELO)
        
        # b) Context Specific (LAN ise LAN rating, yoksa Overall ile başlat)
        context_key = "lan" if is_lan else "online"
        
        # Eğer takımın o context'te henüz ratingi yoksa, Overall ratingini miras al (Cold Start çözümü)
        r_a_ctx = ratings[context_key].get(t_a, r_a_ovr)
        r_b_ctx = ratings[context_key].get(t_b, r_b_ovr)
        
        # KAYIT: Bu satır için featureları sakla
        history.append({
            "date": row["date"],
            "team_a": t_a,
            "team_b": t_b,
            "map_name": row.get("map_norm", "unknown"),
            "elo_a_overall": r_a_ovr,
            "elo_b_overall": r_b_ovr,
            "elo_a_context": r_a_ctx, # O maç LAN ise LAN ratingi, Online ise Online ratingi
            "elo_b_context": r_b_ctx,
            "is_lan": is_lan
        })
        
        # 2. UPDATE İŞLEMİ (Maç Sonucu ile)
        # ---------------------------------------------
        actual_a = 1 if winner == t_a else 0
        actual_b = 1 if winner == t_b else 0
        
        # MoV
        s_a, s_b = row["score_a"], row["score_b"]
        mov = get_mov_multiplier(max(s_a, s_b), min(s_a, s_b))
        
        # Dinamik K
        k_val = get_dynamic_k(stars, is_lan)
        
        # -- Update Overall --
        exp_a_ovr = calculate_expected_score(r_a_ovr, r_b_ovr)
        new_r_a_ovr = r_a_ovr + k_val * mov * (actual_a - exp_a_ovr)
        new_r_b_ovr = r_b_ovr + k_val * mov * (actual_b - (1 - exp_a_ovr))
        
        ratings["overall"][t_a] = new_r_a_ovr
        ratings["overall"][t_b] = new_r_b_ovr
        
        # -- Update Context (Sadece oynanan tür güncellenir) --
        exp_a_ctx = calculate_expected_score(r_a_ctx, r_b_ctx)
        
        # Context için K faktörünü biraz daha agresif yapabiliriz (daha az maç olduğu için)
        k_ctx = k_val * 1.2 
        
        new_r_a_ctx = r_a_ctx + k_ctx * mov * (actual_a - exp_a_ctx)
        new_r_b_ctx = r_b_ctx + k_ctx * mov * (actual_b - (1 - exp_a_ctx))
        
        ratings[context_key][t_a] = new_r_a_ctx
        ratings[context_key][t_b] = new_r_b_ctx

    # Kaydet
    final_df = pd.DataFrame(history)
    
    # Delta Featurelarını Hesapla (Model için hazırla)
    final_df["delta_elo_overall"] = final_df["elo_a_overall"] - final_df["elo_b_overall"]
    final_df["delta_elo_context"] = final_df["elo_a_context"] - final_df["elo_b_context"]
    
    final_df.to_csv(output_path, index=False)
    print(f"✅ Gelişmiş Elo özellikleri kaydedildi: {output_path}")
    
    print("\n📊 Rating Özeti:")
    print(final_df[["elo_a_overall", "elo_a_context", "is_lan"]].tail(5))

if __name__ == "__main__":
    run_elo_advanced()
