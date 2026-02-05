import pandas as pd
import numpy as np
import pickle
import os

class CS2PredictorAdvanced:
    def __init__(self):
        print("⚙️ Advanced Tahmin Motoru (Elo + Stability) Yükleniyor...")
        self.model_path = "./models/calibrator_v2.pkl"
        
        # 3 Farklı Veri Setini Yükle (Son durumları almak için)
        self.df_base = pd.read_csv("./data/processed/features_mvp.csv")
        self.df_elo = pd.read_csv("./data/processed/elo_features_final.csv")
        self.df_stab = pd.read_csv("./data/processed/features_stability.csv")
        
        # Tarih formatı
        for d in [self.df_base, self.df_elo, self.df_stab]:
            d["date"] = pd.to_datetime(d["date"], utc=True)
            
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)
            
        self.valid_teams = set(self.df_base["team_a"].unique()) | set(self.df_base["team_b"].unique())
        self.valid_maps = set(self.df_base["map_name"].unique())
        print("✅ Sistem Hazır (V2).")

    def _get_latest_features(self, df, team, prefix_col):
        """Genel yardımcı fonksiyon: Bir dataframe'den o takıma ait son satırı çeker."""
        # Takımın olduğu son maçı bul
        team_matches = df[
            (df["team_a"] == team) | (df["team_b"] == team)
        ].sort_values("date", ascending=False)
        
        if team_matches.empty: return None
        
        last_match = team_matches.iloc[0]
        
        # Takım A mı B mi?
        if last_match["team_a"] == team:
            return last_match, "a"
        else:
            return last_match, "b"

    def predict(self, team_a, team_b, map_name):
        # 1. Validation
        if team_a not in self.valid_teams or team_b not in self.valid_teams:
            return {"error": "Takım bulunamadı."}
            
        # 2. Feature Extraction (Son Durumlar)
        
        # A) Base Features (Winrate vs)
        base_a, side_a = self._get_latest_features(self.df_base, team_a, "")
        base_b, side_b = self._get_latest_features(self.df_base, team_b, "")
        
        # Not: Base featurelarin isimleri "t1_" veya "t2_" ile baslar
        # Burada basitlik icin statik degerler alacagiz veya t1/t2 logigini kuracagiz.
        # MVP'de yaptığımız gibi "t1_" prefixli değerleri alalım.
        
        def get_val(row, side, col):
            prefix = "t1_" if side == "a" else "t2_"
            return row.get(prefix + col, 0)

        # B) Elo Features
        elo_a, e_side_a = self._get_latest_features(self.df_elo, team_a, "")
        elo_b, e_side_b = self._get_latest_features(self.df_elo, team_b, "")
        
        # Elo değerleri "elo_a_overall" vb şeklinde kayıtlı, t1 prefix yok
        # Ancak _get_latest_features tüm satırı dönüyor.
        # Elo dosyasında: team_a, team_b, elo_a_overall, elo_b_overall...
        
        val_elo_a_ovr = elo_a["elo_a_overall"] if e_side_a == "a" else elo_a["elo_b_overall"]
        val_elo_a_ctx = elo_a["elo_a_context"] if e_side_a == "a" else elo_a["elo_b_context"]
        
        val_elo_b_ovr = elo_b["elo_a_overall"] if e_side_b == "a" else elo_b["elo_b_overall"]
        val_elo_b_ctx = elo_b["elo_a_context"] if e_side_b == "a" else elo_b["elo_b_context"]
        
        # C) Stability Features
        stab_a, s_side_a = self._get_latest_features(self.df_stab, team_a, "")
        stab_b, s_side_b = self._get_latest_features(self.df_stab, team_b, "")
        
        # Delta Hesapları
        # Not: Feature isimleri model eğitimindekiyle BİREBİR aynı olmalı
        
        # Base
        f_ovr_wr = get_val(base_a, side_a, "overall_winrate") - get_val(base_b, side_b, "overall_winrate")
        f_map_wr = get_val(base_a, side_a, "map_winrate") - get_val(base_b, side_b, "map_winrate")
        f_ovr_mat = get_val(base_a, side_a, "overall_matches") - get_val(base_b, side_b, "overall_matches")
        f_map_mat = get_val(base_a, side_a, "map_matches") - get_val(base_b, side_b, "map_matches")
        
        # Elo
        f_elo_ovr = val_elo_a_ovr - val_elo_b_ovr
        f_elo_ctx = val_elo_a_ctx - val_elo_b_ctx
        
        # Stability (Delta)
        # Dosyada zaten "delta_" hesaplanmış ama maç bazlı. Biz iki takımın son durumunu alıp farkı manuel hesaplamalıyız.
        # Stability dosyasında t1_streak, t2_streak var mi? Yoksa wide formatta mi?
        # Bizim train_final.py de "t1_streak" kullanmamışız, direkt mergeleyip delta almışız.
        # O yüzden feature_stability.py çıktısına bakmalıyız. Orada wide format kaydettik: t1_streak, t2_streak.
        # get_val fonksiyonu burada da çalışır.
        
        f_days = get_val(stab_a, s_side_a, "days_since_last") - get_val(stab_b, s_side_b, "days_since_last")
        f_str = get_val(stab_a, s_side_a, "streak") - get_val(stab_b, s_side_b, "streak")
        f_vol = get_val(stab_a, s_side_a, "score_volatility") - get_val(stab_b, s_side_b, "score_volatility")
        
        # Input DataFrame
        input_data = pd.DataFrame([{
            "delta_overall_winrate": f_ovr_wr,
            "delta_map_winrate": f_map_wr,
            "delta_overall_matches": f_ovr_mat,
            "delta_map_matches": f_map_mat,
            "delta_elo_overall": f_elo_ovr,
            "delta_elo_context": f_elo_ctx,
            "is_lan": False, # Varsayilan Online olsun veya UI'dan secilebilir
            "delta_days_gap": f_days,
            "delta_streak": f_str,
            "delta_volatility": f_vol
        }])
        
        # Tahmin
        prob = self.model.predict_proba(input_data)[0, 1]
        
        return {
            "match": f"{team_a} vs {team_b}",
            "prob_a": round(prob, 3),
            "prob_b": round(1 - prob, 3),
            "factors": {
                "Elo Farkı": int(f_elo_ovr),
                "Streak Farkı": int(f_str),
                "Winrate Farkı": f"{f_ovr_wr*100:.1f}%"
            }
        }

if __name__ == "__main__":
    eng = CS2PredictorAdvanced()
    print(eng.predict("Vitality", "FaZe", "mirage"))

