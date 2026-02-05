import sys
import os
import pandas as pd
import numpy as np

# Parent klasörü path'e ekle
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.inference_v2 import CS2PredictorAdvanced
from scripts.predict_bo3 import calculate_bo3_probability

# CS2 Aktif Harita Havuzu (Active Duty)
MAP_POOL = ["mirage", "nuke", "vertigo", "ancient", "anubis", "inferno", "dust2"]

class VetoSimulator:
    def __init__(self):
        self.predictor = CS2PredictorAdvanced()
        
    def get_team_map_stats(self, team):
        """
        Takımın her haritadaki tahmini kazanma oranını çeker.
        (Burada modelimizi oracle gibi kullanıyoruz: Model bu haritada takıma kaç veriyor?)
        """
        stats = {}
        # Rakip olarak "Average" bir takım varmış gibi düşünebiliriz 
        # veya basitçe veri setinden takımın o haritadaki ham winrate'ini çekebiliriz.
        # Biz burada daha zekice bir şey yapalım:
        # Modelin "Kendisine Karşı" (Mirror Match) kazanma ihtimali 0.5'tir.
        # Biz modelden "Vitality vs Ortalama Takım" gibi bir skor alamadığımız için,
        # Veri setindeki "map_winrate" özelliğini doğrudan kullanacağız.
        
        # Inference motorundaki df_base'den son veriyi çekelim
        df = self.predictor.df_base
        
        row, side = self.predictor._get_latest_features(df, team, "")
        if row is None:
            return {m: 0.5 for m in MAP_POOL}
            
        # Bu satırdaki "map_winrate" o anki harita içindi.
        # Bizim tüm haritalardaki winrate'lere ihtiyacımız var.
        # Bu yüzden o takımın son 90 gündeki tüm harita istatistiklerini tarayalım.
        
        recent_matches = df[
            ((df["team_a"] == team) | (df["team_b"] == team))
        ].sort_values("date", ascending=False).head(50) # Son 50 maç
        
        for m in MAP_POOL:
            # O haritadaki maçları
            m_matches = recent_matches[recent_matches["map_name"] == m]
            if len(m_matches) > 0:
                # Basitçe son satırdaki map_winrate'i alalım
                # (Not: Bu MVP yaklaşımıdır. Daha iyisi map bazlı ayrı lookup yapmaktır)
                # Buradaki featurelarda "map_winrate" kolonu var, onu kullanabiliriz.
                # Ama map_winrate o satırdaki map için geçerli.
                # O yüzden sadece o mapin olduğu satırları filtreledik.
                last_map_row = m_matches.iloc[0]
                if last_map_row["team_a"] == team:
                    wr = last_map_row["t1_map_winrate"]
                else:
                    wr = last_map_row["t2_map_winrate"]
                stats[m] = wr
            else:
                stats[m] = 0.40 # Hiç oynamadıkları haritayı sevmiyorlar varsayalım (ceza)
                
        return stats

    def simulate_veto(self, team_a, team_b):
        print(f"\n🗳️  VETO SİMÜLASYONU: {team_a} vs {team_b}")
        
        # 1. İki takımın da harita tercihlerini (Winrate) al
        stats_a = self.get_team_map_stats(team_a)
        stats_b = self.get_team_map_stats(team_b)
        
        available_maps = MAP_POOL.copy()
        picks = [] # [Map1, Map2, Map3]
        
        # --- PHASE 1: BAN (En kötü olduklarını yasakla) ---
        # A Ban: A'nın en düşük winrate'i olan VEYA B'nin en yüksek winrate'i olan
        # Basit mantık: B'nin en iyi olduğu haritayı banla (Respect Ban)
        
        # Team A Bans
        # B'nin en yüksek winrate'ine sahip ve açık olan haritası
        ban_a = max(available_maps, key=lambda m: stats_b.get(m, 0))
        available_maps.remove(ban_a)
        print(f"   🚫 {team_a} BAN: {ban_a} (Rakibin en iyi haritası)")
        
        # Team B Bans
        # A'nın en yüksek winrate'ine sahip haritası
        ban_b = max(available_maps, key=lambda m: stats_a.get(m, 0))
        available_maps.remove(ban_b)
        print(f"   🚫 {team_b} BAN: {ban_b} (Rakibin en iyi haritası)")
        
        # --- PHASE 2: PICK (En iyileri seç) ---
        
        # Team A Picks (Kendi en iyisi)
        pick_a = max(available_maps, key=lambda m: stats_a.get(m, 0))
        available_maps.remove(pick_a)
        picks.append(pick_a)
        print(f"   ✅ {team_a} PICK: {pick_a}")
        
        # Team B Picks
        pick_b = max(available_maps, key=lambda m: stats_b.get(m, 0))
        available_maps.remove(pick_b)
        picks.append(pick_b)
        print(f"   ✅ {team_b} PICK: {pick_b}")
        
        # --- PHASE 3: SECOND BAN ---
        
        # Team A Bans again (B'nin kalanlardan en iyisini banla)
        ban_a2 = max(available_maps, key=lambda m: stats_b.get(m, 0))
        available_maps.remove(ban_a2)
        print(f"   🚫 {team_a} BAN: {ban_a2}")
        
        # Team B Bans again
        ban_b2 = max(available_maps, key=lambda m: stats_a.get(m, 0))
        available_maps.remove(ban_b2)
        print(f"   🚫 {team_b} BAN: {ban_b2}")
        
        # --- PHASE 4: DECIDER ---
        decider = available_maps[0]
        picks.append(decider)
        print(f"   ⚠️ DECIDER: {decider}")
        
        return picks

def main():
    sim = VetoSimulator()
    
    # Test
    team_a = "Vitality"
    team_b = "FaZe"
    
    # 1. Haritaları Belirle
    predicted_maps = sim.simulate_veto(team_a, team_b)
    
    print("-" * 40)
    print(f"🗺️  Tahmini Haritalar: {predicted_maps}")
    print("-" * 40)
    
    # 2. BO3 Hesapla (Önceki scriptteki mantık)
    probs = []
    print("\n🎲 Model Tahminleri:")
    for m in predicted_maps:
        res = sim.predictor.predict(team_a, team_b, m)
        p = res["prob_a"]
        probs.append(p)
        print(f"   {m:<10}: %{p*100:.1f} Vitality Win")
        
    p1, p2, p3 = probs
    bo3_res = calculate_bo3_probability(p1, p2, p3)
    
    print("\n" + "="*40)
    print(f"🏆 NİHAİ SERİ TAHMİNİ (Dynamic Maps)")
    print("="*40)
    print(f"Vitality: %{bo3_res['series_win']*100:.1f}  vs  FaZe: %{(1-bo3_res['series_win'])*100:.1f}")
    print("="*40)

if __name__ == "__main__":
    main()

