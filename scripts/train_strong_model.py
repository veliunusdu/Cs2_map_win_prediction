import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.metrics import log_loss, accuracy_score
import os

def train_strong():
    print("--- STRONG MODEL TRAINING (Overfit Check) ---")
    path = "./data/processed/train_matrix.parquet"
    
    if not os.path.exists(path):
        print("❌ HATA: Veri dosyasi yok!")
        return

    # 1. Veri Hazirligi
    df = pd.read_parquet(path).sort_values("date")
    
    features = [
        "delta_overall_winrate", "delta_map_winrate", 
        "delta_overall_matches", "delta_map_matches", "delta_days_since"
    ]
    target = "team_a_win"

    # Time-Series Split
    split_idx = int(len(df) * 0.8)
    X_train = df.iloc[:split_idx][features]
    y_train = df.iloc[:split_idx][target]
    
    X_val = df.iloc[split_idx:][features]
    y_val = df.iloc[split_idx:][target]

    print(f"🧠 Egitim: {len(X_train)} | 🧪 Dogrulama: {len(X_val)}")

    # 2. Model Tanimi (Biraz daha karmasik ama kontrollu)
    model = xgb.XGBClassifier(
        n_estimators=1000,      # Cok yuksek veriyoruz, early_stopping durduracak
        learning_rate=0.01,     # Yavas ve dikkatli ogrenme (LR 0.05 ten 0.01 e cektik)
        max_depth=4,            # Derinlik
        subsample=0.7,          # Her agacta verinin %70ini kullan (Rastgelelik = Genelleme)
        colsample_bytree=0.7,   # Her agacta featurelarin %70ini kullan
        eval_metric="logloss",
        early_stopping_rounds=50, # 50 tur boyunca iyilesme olmazsa dur
        random_state=42
    )

    # 3. Egitim (Eval Set ile)
    print("⚙️ Egitim basliyor (Early Stopping Aktif)...")
    eval_set = [(X_train, y_train), (X_val, y_val)]
    
    model.fit(
        X_train, y_train,
        eval_set=eval_set,
        verbose=False
    )

    # 4. Sonuclar
    best_iteration = model.best_iteration
    print(f"✅ Egitim {best_iteration}. turda durdu.")
    
    results = model.evals_result()
    train_loss = results["validation_0"]["logloss"]
    val_loss = results["validation_1"]["logloss"]
    
    final_val_loss = val_loss[best_iteration]
    print(f"🏆 Best Validation Log Loss: {final_val_loss:.5f}")

    # Baseline Karsilastirmasi (Dunku LR: 0.6746)
    baseline_lr = 0.6746
    if final_val_loss < baseline_lr:
        print(f"🚀 BASARI: LR Baseline gecildi! (Fark: {baseline_lr - final_val_loss:.5f})")
    else:
        print(f"⚠️ HEDEF: LR hala daha iyi. Tuning gerekiyor.")

    # 5. Overfit Check Grafigi
    plt.figure(figsize=(10, 6))
    plt.plot(train_loss, label="Train Loss", color="blue")
    plt.plot(val_loss, label="Validation Loss", color="orange")
    plt.axvline(best_iteration, color="red", linestyle="--", label="Best Iteration")
    
    plt.title("XGBoost Learning Curve (Overfit Check)")
    plt.xlabel("Iterations")
    plt.ylabel("Log Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plot_path = "./data/processed/learning_curve.png"
    plt.savefig(plot_path)
    print(f"📈 Grafik kaydedildi: {plot_path}")

if __name__ == "__main__":
    train_strong()
