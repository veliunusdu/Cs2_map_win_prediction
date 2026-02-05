import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import log_loss, accuracy_score
from sklearn.model_selection import train_test_split
import os

def train_with_elo():
    print("--- MERGE & TRAIN (Week 5: FINAL ELO POWER) ---")
    
    path_features = "./data/processed/features_mvp.csv"
    # GÜNCELLEME: Final Elo dosyasını kullanıyoruz
    path_elo = "./data/processed/elo_features_final.csv"
    
    if not os.path.exists(path_features) or not os.path.exists(path_elo):
        print("❌ HATA: Dosyalar eksik!")
        return

    # 1. Dosyalari Yukle
    print("1. Veriler yükleniyor...")
    df_feat = pd.read_csv(path_features)
    df_elo = pd.read_csv(path_elo)
    
    # Tarih formatlarini esitle
    df_feat["date"] = pd.to_datetime(df_feat["date"], utc=True)
    df_elo["date"] = pd.to_datetime(df_elo["date"], utc=True)

    # 2. Merge (Birlestirme)
    print("2. Tablolar birlestiriliyor (Merge)...")
    
    cols_to_use = ["date", "team_a", "team_b", "map_name", "delta_elo_overall", "delta_elo_context", "is_lan"]
    
    df_final = pd.merge(
        df_feat, 
        df_elo[cols_to_use], 
        on=["date", "team_a", "team_b", "map_name"], 
        how="inner"
    )
    
    print(f"   Eşleşen Maç Sayısı: {len(df_final)}")

    # 3. Feature Listesi
    features_base = [
        "delta_overall_winrate", "delta_map_winrate", 
        "delta_overall_matches", "delta_map_matches", "delta_days_since"
    ]
    
    features_new = features_base + ["delta_elo_overall", "delta_elo_context", "is_lan"]
    target = "team_a_win"
    
    # 4. Train/Test Split (Time Series)
    df_final = df_final.sort_values("date")
    split_idx = int(len(df_final) * 0.8)
    
    train_df = df_final.iloc[:split_idx]
    test_df = df_final.iloc[split_idx:]
    
    print(f"3. Egitim Seti: {len(train_df)} | Test Seti: {len(test_df)}")
    
    # 5. Egitim ve Karsilastirma
    print("\n--- PERFORMANCE BATTLE ---")
    
    # A) BASELINE
    model_base = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
    model_base.fit(train_df[features_base], train_df[target])
    probs_base = model_base.predict_proba(test_df[features_base])[:, 1]
    loss_base = log_loss(test_df[target], probs_base)
    acc_base = accuracy_score(test_df[target], (probs_base > 0.5).astype(int))
    
    print(f"🔴 ESKİ MODEL (Elo Yok)    -> LogLoss: {loss_base:.5f} | Acc: %{acc_base*100:.1f}")

    # B) NEW MODEL (Final Elo)
    model_new = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
    model_new.fit(train_df[features_new], train_df[target])
    probs_new = model_new.predict_proba(test_df[features_new])[:, 1]
    loss_new = log_loss(test_df[target], probs_new)
    acc_new = accuracy_score(test_df[target], (probs_new > 0.5).astype(int))
    
    print(f"🟢 YENİ MODEL (+Final Elo) -> LogLoss: {loss_new:.5f} | Acc: %{acc_new*100:.1f}")
    
    # 6. Gelisim Analizi
    improvement = loss_base - loss_new
    print(f"\n🚀 İYİLEŞME: {improvement:.5f} puan")
        
    print("\n🔍 Hangi özellik daha önemli?")
    importances = pd.Series(model_new.feature_importances_, index=features_new).sort_values(ascending=False)
    print(importances.head(5))

if __name__ == "__main__":
    train_with_elo()

