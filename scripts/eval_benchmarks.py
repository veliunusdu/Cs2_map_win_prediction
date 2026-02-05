import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, classification_report
import os

def run_benchmarks():
    print("--- BENCHMARK & BASELINE EVALUATION ---")
    path = "./data/processed/train_matrix.parquet"
    
    if not os.path.exists(path):
        print("❌ HATA: train_matrix.parquet bulunamadi!")
        return

    # 1. Veriyi Yükle
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    # 2. Time-Series Split (%80 Train, %20 Test)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    print(f"📊 Veri seti: {len(df)} maç | Test seti: {len(test_df)} maç")

    # --- BASELINE 0: RULE-BASED (Sadece Delta Winrate) ---
    # Kural: Delta > 0 ise A kazanır (1), değilse B kazanır (0)
    y_test = test_df["team_a_win"]
    y_pred_rule = (test_df["delta_map_winrate"] > 0).astype(int)
    
    acc_rule = accuracy_score(y_test, y_pred_rule)
    print(f"\n[Baseline 0] Rule-Based (Delta Map Winrate > 0):")
    print(f"👉 Accuracy: %{acc_rule*100:.2f}")

    # --- BASELINE 1: LOGISTIC REGRESSION ---
    features = [
        "delta_overall_winrate", 
        "delta_map_winrate", 
        "delta_overall_matches", 
        "delta_map_matches",
        "delta_days_since"
    ]
    
    X_train = train_df[features].fillna(0)
    y_train = train_df["team_a_win"]
    X_test = test_df[features].fillna(0)
    
    model_lr = LogisticRegression(max_iter=1000)
    model_lr.fit(X_train, y_train)
    
    y_pred_lr = model_lr.predict(X_test)
    y_prob_lr = model_lr.predict_proba(X_test)[:, 1]
    
    acc_lr = accuracy_score(y_test, y_pred_lr)
    loss_lr = log_loss(y_test, y_prob_lr)
    
    print(f"\n[Baseline 1] Logistic Regression:")
    print(f"👉 Accuracy: %{acc_lr*100:.2f}")
    print(f"👉 Log Loss: {loss_lr:.4f}")

    # Katsayıları görerek hangi feature daha önemli anlayalım
    importance = pd.DataFrame({"Feature": features, "Coef": model_lr.coef_[0]})
    print("\n🔍 LR Feature Importance:")
    print(importance.sort_values(by="Coef", ascending=False))

    print("\n" + "="*30)
    if acc_lr > acc_rule:
        print(f"🚀 Logistic Regression, basit kuralı %{(acc_lr - acc_rule)*100:.2f} farkla geçti.")
    else:
        print("⚠️ Uyarı: Basit kural hala daha iyi sonuç veriyor veya çok yakınlar.")

if __name__ == "__main__":
    run_benchmarks()
