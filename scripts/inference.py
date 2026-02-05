import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime

class CS2Predictor:
    def __init__(self):
        print("⚙️ Tahmin motoru yükleniyor...")
        self.model_path = "./models/calibrator.pkl" # En iyi modelimiz (Platt Scaled)
        self.data_path = "./data/processed/features_mvp.csv"
        
        self._load_resources()
        
    def _load_resources(self):
        # 1. Modeli Yükle
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model dosyasi yok: {self.model_path}")
        
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)
            
        # 2. Veriyi Yükle (En son istatistikleri bulmak için)
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Veri dosyasi yok: {self.data_path}")
            
        self.df = pd.read_csv(self.data_path)
        # UTC uyumlulugu icin
        self.df["date"] = pd.to_datetime(self.df["date"], utc=True)
        
        # Takim ve Harita listesi (Validation için)
        self.valid_teams = set(self.df["team_a"].unique()) | set(self.df["team_b"].unique())
        self.valid_maps = set(self.df["map_name"].unique())
        print("✅ Sistem hazir.")

    def _get_latest_stats(self, team, map_name):
        """Bir takimin o haritadaki (ve genel) en son istatistiklerini getirir."""
        # Takimin oynadigi maclari bul (team_a veya team_b olabilir)
        # Sadece o haritadaki maclara bakalim
        team_matches = self.df[
            ((self.df["team_a"] == team) | (self.df["team_b"] == team)) & 
            (self.df["map_name"] == map_name)
        ].sort_values("date", ascending=False)
        
        if team_matches.empty:
            # O haritada hic maci yoksa, genel formuna bakalim (map verisi olmayan satirlar)
            # Bu MVP icin basitce: En son herhangi bir macini alalim
            team_matches = self.df[
                ((self.df["team_a"] == team) | (self.df["team_b"] == team))
            ].sort_values("date", ascending=False)
            
            if team_matches.empty:
                return None # Takim hic bulunamadi
        
        last_match = team_matches.iloc[0]
        
        # Eger takim team_a ise t1_ featurelarini al, team_b ise t2_ featurelarini al
        if last_match["team_a"] == team:
            return {
                "overall_winrate": last_match["t1_overall_winrate"],
                "map_winrate": last_match["t1_map_winrate"],
                "overall_matches": last_match["t1_overall_matches"],
                "map_matches": last_match["t1_map_matches"],
                "last_played": last_match["date"]
            }
        else:
            return {
                "overall_winrate": last_match["t2_overall_winrate"],
                "map_winrate": last_match["t2_map_winrate"],
                "overall_matches": last_match["t2_overall_matches"],
                "map_matches": last_match["t2_map_matches"],
                "last_played": last_match["date"]
            }

    def predict(self, team_a, team_b, map_name):
        # 1. INPUT VALIDATION
        team_a = team_a.strip()
        team_b = team_b.strip()
        map_name = map_name.lower().strip()
        
        if map_name not in self.valid_maps:
            return {"error": f"Gecersiz harita: {map_name}. Gecerli: {list(self.valid_maps)[:3]}..."}
        
        if team_a not in self.valid_teams:
            return {"error": f"Takim bulunamadi: {team_a}"}
        
        if team_b not in self.valid_teams:
            return {"error": f"Takim bulunamadi: {team_b}"}

        # 2. FEATURE ENGINEERING (ON-THE-FLY)
        stats_a = self._get_latest_stats(team_a, map_name)
        stats_b = self._get_latest_stats(team_b, map_name)
        
        # Days since icin bugunun tarihini alalim (UTC)
        # DUZELTME: Veri seti UTC oldugu icin now() da UTC olmali.
        now = pd.Timestamp.now(tz="UTC")
        
        days_since_a = (now - stats_a["last_played"]).days
        days_since_b = (now - stats_b["last_played"]).days
        
        features = pd.DataFrame([{
            "delta_overall_winrate": stats_a["overall_winrate"] - stats_b["overall_winrate"],
            "delta_map_winrate": stats_a["map_winrate"] - stats_b["map_winrate"],
            "delta_overall_matches": stats_a["overall_matches"] - stats_b["overall_matches"],
            "delta_map_matches": stats_a["map_matches"] - stats_b["map_matches"],
            "delta_days_since": days_since_a - days_since_b
        }])
        
        # 3. PREDICTION
        prob_a = self.model.predict_proba(features)[0, 1]
        
        return {
            "match": f"{team_a} vs {team_b}",
            "map": map_name,
            "win_prob_team_a": round(prob_a, 3),
            "win_prob_team_b": round(1 - prob_a, 3),
            "details": {
                "stats_a": stats_a,
                "stats_b": stats_b,
                "deltas": features.to_dict(orient="records")[0]
            }
        }

# --- DEMO KULLANIMI ---
if __name__ == "__main__":
    predictor = CS2Predictor()
    
    # Ornek 1: Gecerli Mac
    print("\n--- TEST 1: Gecerli Mac ---")
    result = predictor.predict("Vitality", "FaZe", "mirage")
    print(result)

    # Ornek 2: Hatali Harita
    print("\n--- TEST 2: Hatali Input ---")
    print(predictor.predict("Vitality", "FaZe", "de_dust222"))

