import argparse
import sys
import os
import pandas as pd

# Parent klasoru path e ekle ki scripts.inference modulu bulunsun
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.inference import CS2Predictor

def main():
    # 1. Argumanlari Tanimla
    parser = argparse.ArgumentParser(description="CS2 Mac Tahmin Araci (AI Model)")
    
    parser.add_argument("--teamA", type=str, required=True, help="A Takımının İsmi")
    parser.add_argument("--teamB", type=str, required=True, help="B Takımının İsmi")
    parser.add_argument("--map", type=str, required=True, help="Oynanacak Harita (örn: mirage)")
    parser.add_argument("--date", type=str, default="today", help="Mac Tarihi (Opsiyonel, varsayilan: Bugün)")

    args = parser.parse_args()

    # 2. Tahmin Motorunu Baslat
    try:
        # Sessiz modda baslatmak isteyebiliriz ama simdilik loglari gorelim
        predictor = CS2Predictor()
    except Exception as e:
        print(f"❌ Motor Hatası: {e}")
        return

    # 3. Tahmin Yap
    print(f"\n🔍 Analiz: {args.teamA} vs {args.teamB} @ {args.map} ({args.date})")
    
    # Not: Su anki MVP modelimiz "date" argumanini henuz kullanmiyor (simdiki zamana gore tahmin yapiyor).
    # Ileride feature engineering kisminda "o tarihteki stats" eklenebilir.
    
    try:
        result = predictor.predict(args.teamA, args.teamB, args.map)
        
        if "error" in result:
            print(f"⛔ HATA: {result['error']}")
            sys.exit(1) # Hata kodu ile cikis
        
        # 4. Ciktiyi Susle
        p_a = result["win_prob_team_a"]
        p_b = result["win_prob_team_b"]
        
        # ASCII Bar
        bar_width = 30
        filled = int(p_a * bar_width)
        bar = "█" * filled + "░" * (bar_width - filled)
        
        print("\n" + "="*50)
        print(f"🏆 TAHMİN SONUCU")
        print("="*50)
        print(f"{args.teamA:>15}  vs  {args.teamB:<15}")
        print(f"{p_a*100:>14.1f}%      {p_b*100:<14.1f}%")
        print(f"     [{bar}]")
        print("-" * 50)
        
        winner = args.teamA if p_a > 0.5 else args.teamB
        confidence = max(p_a, p_b) * 100
        
        print(f"🎯 Favori: {winner} (Güven: %{confidence:.1f})")
        print("="*50 + "\n")

    except Exception as e:
        print(f"❌ Beklenmeyen Hata: {e}")

if __name__ == "__main__":
    main()
