import sys
import os
import pandas as pd

# Parent klasörü path'e ekle
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.inference_v2 import CS2PredictorAdvanced

def calculate_bo3_probability(p1, p2, p3):
    """
    BO3 Analitik Formülü
    Girdi: Team A'nın Map 1, 2, 3 kazanma olasılıkları
    Çıktı: Team A'nın seriyi kazanma olasılığı ve skor detayları
    """
    # 1. Senaryo: 2-0 Kazanmak (W-W)
    prob_2_0 = p1 * p2
    
    # 2. Senaryo: 2-1 Kazanmak
    # Yol A: W-L-W
    prob_2_1_a = p1 * (1 - p2) * p3
    # Yol B: L-W-W
    prob_2_1_b = (1 - p1) * p2 * p3
    
    prob_2_1 = prob_2_1_a + prob_2_1_b
    
    # Toplam Kazanma İhtimali
    total_win_prob = prob_2_0 + prob_2_1
    
    return {
        "series_win": total_win_prob,
        "score_2_0": prob_2_0,
        "score_2_1": prob_2_1
    }

def main():
    print("=========================================")
    print("      CS2 BO3 SERIES PREDICTOR 🎲        ")
    print("=========================================")
    
    try:
        predictor = CS2PredictorAdvanced()
    except Exception as e:
        print(f"❌ Motor yüklenemedi: {e}")
        return

    # --- INPUT ---
    # Örnek bir BO3 Senaryosu: Vitality vs FaZe
    # Haritalar genelde: Pick A, Pick B, Decider
    team_a = "Vitality"
    team_b = "FaZe"
    maps = ["mirage", "nuke", "anubis"] # 1. Map, 2. Map, 3. Map (Decider)
    
    print(f"\n⚔️  ANALİZ: {team_a} vs {team_b}")
    print(f"🗺️  Haritalar: {maps}")
    print("-" * 40)
    
    probs = []
    
    # 1. Her Harita İçin Model Tahmini Al
    for m in maps:
        res = predictor.predict(team_a, team_b, m)
        if "error" in res:
            print(f"⚠️ Hata ({m}): {res['error']}")
            return
        
        p = res["prob_a"]
        probs.append(p)
        
        # Görselleştirme
        bar = "█" * int(p * 20) + "░" * (20 - int(p * 20))
        print(f"   Map {len(probs)} ({m:<10}): %{p*100:.1f}  [{bar}]")

    p1, p2, p3 = probs
    
    # 2. BO3 Hesapla
    bo3_result = calculate_bo3_probability(p1, p2, p3)
    
    win_p = bo3_result["series_win"]
    loss_p = 1 - win_p
    
    # 3. Sonuçları Yazdır
    print("\n" + "="*40)
    print(f"🏆 SERİ TAHMİNİ")
    print("="*40)
    
    # ASCII Bar (Series)
    bar_series = "█" * int(win_p * 30) + "░" * (30 - int(win_p * 30))
    
    print(f"{team_a:>15}  vs  {team_b:<15}")
    print(f"{win_p*100:>14.1f}%      {loss_p*100:<14.1f}%")
    print(f"     [{bar_series}]")
    
    print("-" * 40)
    print("📊 Olası Skorlar:")
    print(f"   🔹 {team_a} 2-0: %{bo3_result['score_2_0']*100:.1f}")
    print(f"   🔹 {team_a} 2-1: %{bo3_result['score_2_1']*100:.1f}")
    
    # Kaybeden tarafın skorları (Simetri)
    prob_b_2_0 = (1-p1) * (1-p2)
    prob_b_2_1 = (1-p1)*p2*(1-p3) + p1*(1-p2)*(1-p3)
    
    print(f"   🔸 {team_b} 2-0: %{prob_b_2_0*100:.1f}")
    print(f"   🔸 {team_b} 2-1: %{prob_b_2_1*100:.1f}")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()

