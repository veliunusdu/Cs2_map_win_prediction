import pandas as pd
import os

def run_sanity_check():
    path = "./data/processed/train_matrix.csv"
    if not os.path.exists(path):
        print("❌ HATA: Matris dosyasi bulunamadi!")
        return

    df = pd.read_csv(path)
    # Son 5 maci inceleyelim
    samples = df.tail(5)

    print("\n=== SANITY CHECK: ÖRNEK 5 MAÇ ANALİZİ ===")
    print("-" * 80)
    
    for i, row in samples.iterrows():
        print(f"Tarih: {row["date"]}")
        print(f"Maç: {row["team_a"]} vs {row["team_b"]} | Harita: {row["map_name"]}")
        print(f"-> Team A Winrate (90d): %{row["t1_overall_winrate"]*100:.1f}")
        print(f"-> Team B Winrate (90d): %{row["t2_overall_winrate"]*100:.1f}")
        print(f"-> Delta Map Winrate (A-B): {row["delta_map_winrate"]:.4f}")
        print(f"-> SONUÇ: {"Team A Kazandi" if row["team_a_win"] == 1 else "Team B Kazandi"}")
        
        # MANTIK KONTROLÜ
        if row["delta_map_winrate"] > 0 and row["team_a_win"] == 1:
            print("💡 Yorum: Mantıklı. Kağıt üstünde güçlü olan (A) kazanmış.")
        elif row["delta_map_winrate"] < 0 and row["team_a_win"] == 0:
            print("💡 Yorum: Mantıklı. Kağıt üstünde güçlü olan (B) kazanmış.")
        else:
            print("⚠️ Yorum: Sürpriz veya yakın maç. Kağıt üstündeki zayıf taraf kazanmış.")
        print("-" * 80)

if __name__ == "__main__":
    run_sanity_check()
