import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss, accuracy_score, brier_score_loss
from sklearn.calibration import CalibratedClassifierCV
import pickle
import os

def train_final_model():
    print("--- 🏆 GRAND FINAL TRAINING (All Features) ---")
    
    # 1. Dosya Yolları
    p_base = "./data/processed/features_mvp.csv"
    p_elo = "./data/processed/elo_features_final.csv"
    p_stab = "./data/processed/features_stability.csv"
    
    if not all(os.path.exists(p) for p in [p_base, p_elo, p_stab]):
        print("❌ HATA: Bazı özellik dosyaları eksik! Önce feature scriptlerini çalıştırın.")
        return

    # 2. Yükle & Merge
    print("1. Veriler birleştiriliyor (Base + Elo + Stability)...")
    df_base = pd.read_csv(p_base)
    df_elo = pd.read_csv(p_elo)
    df_stab = pd.read_csv(p_stab)
    
    # Tarih standardizasyonu
    for d in [df_base, df_elo, df_stab]:
        d["date"] = pd.to_datetime(d["date"], utc=True)
    
    # Merge keyleri
    merge_keys = ["date", "team_a", "team_b", "map_name"]
    
    # Zincirleme Merge
    df_merged = pd.merge(df_base, df_elo[merge_keys + ["delta_elo_overall", "delta_elo_context", "is_lan"]], on=merge_keys, how="inner")
    df_merged = pd.merge(df_merged, df_stab[merge_keys + ["delta_days_gap", "delta_volatility", "delta_streak"]], on=merge_keys, how="inner")
    
    print(f"   Toplam Maç: {len(df_merged)}")
    
    # 3. Feature Selection
    features = [
        # Base
        "delta_overall_winrate", "delta_map_winrate", 
        "delta_overall_matches", "delta_map_matches",
        # Elo (Quality)
        "delta_elo_overall", "delta_elo_context", "is_lan",
        # Stability (Proxy Roster)
        "delta_days_gap", "delta_streak", "delta_volatility"
    ]
    target = "team_a_win"
    
    # 4. Train/Test Split (Time Series)
    df_merged = df_merged.sort_values("date")
    split_idx = int(len(df_merged) * 0.85) # %15 Test (Son dönem)
    
    train_df = df_merged.iloc[:split_idx]
    test_df = df_merged.iloc[split_idx:]
    
    print(f"2. Eğitim: {len(train_df)} | Test: {len(test_df)}")
    
    # 5. Model Eğitimi (XGBoost)
    print("3. Model eğitiliyor (XGBoost)...")
    base_model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.03, # Biraz daha yavas ve dikkatli ogrensin
        subsample=0.7,
        colsample_bytree=0.7,
        random_state=42
    )
    
    # Platt Scaling (Kalibrasyon)
    calibrated_model = CalibratedClassifierCV(base_model, method="sigmoid", cv=3)
    calibrated_model.fit(train_df[features], train_df[target])
    
    # 6. Değerlendirme
    probs = calibrated_model.predict_proba(test_df[features])[:, 1]
    loss = log_loss(test_df[target], probs)
    acc = accuracy_score(test_df[target], (probs > 0.5).astype(int))
    brier = brier_score_loss(test_df[target], probs)
    
    print("\n" + "="*40)
    print(f"🌟 FINAL MODEL SCORES")
    print(f"   Log Loss    : {loss:.5f} (Hedef < 0.67)")
    print(f"   Accuracy    : %{acc*100:.1f}")
    print(f"   Brier Score : {brier:.5f}")
    print("="*40)
    
    # 7. Modeli Kaydet
    if not os.path.exists("./models"): os.makedirs("./models")
    pickle.dump(calibrated_model, open("./models/calibrator_v2.pkl", "wb"))
    print("💾 Model kaydedildi: ./models/calibrator_v2.pkl")
    
    # Feature Importance (Base model uzerinden bakalim, calibrated modelde direkt yok)
    base_model.fit(train_df[features], train_df[target])
    imp = pd.Series(base_model.feature_importances_, index=features).sort_values(ascending=False)
    print("\n🔍 En Önemli 5 Faktör:")
    print(imp.head(5))

if __name__ == "__main__":
    train_final_model()
