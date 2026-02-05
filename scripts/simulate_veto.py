import sys
import os
import pandas as pd
import numpy as np
from collections import Counter

# Parent path ekle
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.inference_v2 import CS2PredictorAdvanced

# CS2 Active Duty Map Pool
MAP_POOL = ["mirage", "nuke", "vertigo", "ancient", "anubis", "inferno", "dust2"]

class MonteCarloVeto:
    def __init__(self, team_a, team_b, temperature=0.2):
        self.team_a = team_a
        self.team_b = team_b
        self.temperature = temperature # Düşük = Rasyonel, Yüksek = Kaotik
        self.predictor = CS2PredictorAdvanced()
        
        # Olasılıkları bir kere hesapla (Cache)
        print(f"📊 {team_a} vs {team_b} için harita olasılıkları hesaplanıyor...")
        self.map_probs = {}
        for m in MAP_POOL:
            res = self.predictor.predict(team_a, team_b, m)
            if "error" in res:
                print(f"⚠️ Hata ({m}): {res['error']}")
                self.map_probs[m] = 0.5
            else:
                self.map_probs[m] = res["prob_a"] # A'nın kazanma ihtimali
                
    def _weighted_choice(self, options, weights):
        """Olasılıklara göre seçim yapar (Softmax-like temperature)"""
        # Temperature uygulama: weights^(1/T)
        # T -> 0 ise en yüksek olana gider (argmax)
        # T -> inf ise rastgele olur (uniform)
        
        # Negatif ağırlık koruması ve epsilon
        weights = np.array(weights)
        weights = np.clip(weights, 0.001, 0.999) 
        
        # Agirliklari guclendir
        powered_weights = weights ** (1 / self.temperature)
        normalized_weights = powered_weights / np.sum(powered_weights)
        
        return np.random.choice(options, p=normalized_weights)

    def run_one_simulation(self):
        """Tek bir BO3 Veto ve Maç simülasyonu"""
        available = MAP_POOL.copy()
        picks = [] # [Map1 (A), Map2 (B), Map3 (Decider)]
        
        # --- PHASE 1: BAN ---
        # A Ban: A kazanma ihtimali EN DÜŞÜK olanı banlamak ister.
        # Yani A için Ban Skoru = (1 - p_a). p_a düşükse skor yüksek olur.
        weights_a_ban = [(1 - self.map_probs[m]) for m in available]
        ban_a = self._weighted_choice(available, weights_a_ban)
        available.remove(ban_a)
        
        # B Ban: B, A'nın kazanma ihtimali EN YÜKSEK olanı banlamak ister.
        # B için Ban Skoru = p_a. p_a yüksekse A güçlüdür, B onu banlar.
        weights_b_ban = [self.map_probs[m] for m in available]
        ban_b = self._weighted_choice(available, weights_b_ban)
        available.remove(ban_b)
        
        # --- PHASE 2: PICK ---
        # A Pick: A kazanma ihtimali EN YÜKSEK olanı seçmek ister.
        weights_a_pick = [self.map_probs[m] for m in available]
        pick_a = self._weighted_choice(available, weights_a_pick)
        available.remove(pick_a)
        picks.append(pick_a)
        
        # B Pick: B kazanma ihtimali EN DÜŞÜK (B için yüksek) olanı seçmek ister.
        weights_b_pick = [(1 - self.map_probs[m]) for m in available]
        pick_b = self._weighted_choice(available, weights_b_pick)
        available.remove(pick_b)
        picks.append(pick_b)
        
        # --- PHASE 3: SECOND BAN ---
        # A Ban 2
        weights_a_ban2 = [(1 - self.map_probs[m]) for m in available]
        ban_a2 = self._weighted_choice(available, weights_a_ban2)
        available.remove(ban_a2)
        
        # B Ban 2
        weights_b_ban2 = [self.map_probs[m] for m in available]
        ban_b2 = self._weighted_choice(available, weights_b_ban2)
        available.remove(ban_b2)
        
        # --- PHASE 4: DECIDER ---
        decider = available[0]
        picks.append(decider)
        
        # --- MAÇ SİMÜLASYONU (Bernoulli) ---
        # Seçilen haritalarda maçı kim alacak?
        # p_a > random() ise A kazanır.
        
        score_a = 0
        score_b = 0
        
        # Map 1
        if np.random.random() < self.map_probs[picks[0]]: score_a += 1
        else: score_b += 1
            
        # Map 2
        if np.random.random() < self.map_probs[picks[1]]: score_a += 1
        else: score_b += 1
            
        # Map 3 (Gerekirse)
        if score_a < 2 and score_b < 2:
            if np.random.random() < self.map_probs[picks[2]]: score_a += 1
            else: score_b += 1
            
        return {
            "winner": self.team_a if score_a > score_b else self.team_b,
            "score": f"{score_a}-{score_b}",
            "maps": tuple(picks) # Counter için tuple lazım
        }

    def run_monte_carlo(self, n_iter=1000):
        print(f"\n🎲 Monte Carlo Simülasyonu Başlıyor ({n_iter} tekrar, Temp={self.temperature})...")
        
        results = []
        for _ in range(n_iter):
            results.append(self.run_one_simulation())
            
        # Analiz
        df_res = pd.DataFrame(results)
        
        # 1. Genel Kazanma Oranı
        a_wins = len(df_res[df_res["winner"] == self.team_a])
        win_prob = a_wins / n_iter
        
        # 2. Skor Dağılımı
        score_counts = df_res["score"].value_counts(normalize=True) * 100
        
        # 3. En Çok Oynanan Harita Setleri
        map_sets = Counter(df_res["maps"])
        top_maps = map_sets.most_common(5)
        
        return {
            "win_prob": win_prob,
            "score_dist": score_counts,
            "top_maps": top_maps,
            "raw_map_probs": self.map_probs
        }

def print_fancy_report(team_a, team_b, mc_res):
    print("\n" + "="*50)
    print(f"🧪 MONTE CARLO ANALİZ RAPORU")
    print("="*50)
    
    p = mc_res["win_prob"]
    bar = "█" * int(p * 30) + "░" * (30 - int(p * 30))
    
    print(f"\n🏆 SERİ KAZANMA İHTİMALİ")
    print(f"{team_a:>15}  vs  {team_b:<15}")
    print(f"{p*100:>14.1f}%      {(1-p)*100:<14.1f}%")
    print(f"     [{bar}]")
    
    print("\n📊 SKOR SENARYOLARI")
    scores = mc_res["score_dist"]
    # Sıralama: 2-0, 2-1, 1-2, 0-2
    for s in ["2-0", "2-1", "1-2", "0-2"]:
        if s in scores:
            val = scores[s]
            # Kim kazandıysa ona göre label
            if s.startswith("2"): label = team_a
            else: label = team_b
            # Skoru düzelt (0-2 ise label Team B 2-0 gibi gozuksun diye ugrasmiyoruz, direkt skor)
            print(f"   🔹 {label} kazanır ({s}): %{val:.1f}")

    print("\n🗺️  EN MUHTEMEL HARİTA SENARYOLARI")
    for maps, count in mc_res["top_maps"]:
        percent = (count / 10000) * 100 # n_iter 10000 varsayiyoruz
        map_str = f"{maps[0]} -> {maps[1]} -> {maps[2]}"
        print(f"   📍 %{percent:.1f}: {map_str}")
        
    print("\n💡 HAM MODEL GÜVENİ (Winrate)")
    # Sort by probability
    sorted_probs = sorted(mc_res["raw_map_probs"].items(), key=lambda x: x[1], reverse=True)
    for m, prob in sorted_probs:
        color = "🟢" if prob > 0.55 else "🔴" if prob < 0.45 else "⚪"
        print(f"   {color} {m:<10}: %{prob*100:.1f} (A)")
        
    print("="*50 + "\n")

if __name__ == "__main__":
    # Demo Çalıştırma
    # Temperature 0.2 -> Oldukça rasyonel ama %20 hata payı/esneklik var.
    sim = MonteCarloVeto("Vitality", "FaZe", temperature=0.25) 
    
    # 10.000 Maç Simüle Et
    result = sim.run_monte_carlo(n_iter=10000)
    
    print_fancy_report("Vitality", "FaZe", result)

