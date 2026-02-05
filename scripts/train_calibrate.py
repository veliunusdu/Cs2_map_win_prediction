import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import os

def train_and_calibrate():
    print("--- XGBOOST TRAINING & CALIBRATION ---")
    path = "./data/processed/train_matrix.parquet"
    
    if not os.path.exists(path):
        print("❌ HATA: train_matrix.parquet yok!")
        return

    # 1. Veri Hazırlığı
    df = pd.read_parquet(path)
    df = df.sort_values("date")

    features = [
        "delta_overall_winrate", "delta_map_winrate", 
        "delta_overall_matches", "delta_map_matches", "delta_days_since"
    ]
    target = "team_a_win"

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]

    # 2. XGBoost Eğitimi
    print("⚙️ Model eğitiliyor...")
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,          # Overfit önlemek için sığ ağaçlar
        learning_rate=0.05,
        subsample=0.8,
        eval_metric="logloss",
        random_state=42
    )
    model.fit(X_train, y_train)

    # 3. Olasılık Tahmini
    y_prob = model.predict_proba(X_test)[:, 1]

    # 4. Metrikler
    ll = log_loss(y_test, y_prob)
    bs = brier_score_loss(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    print("\n" + "="*30)
    print("📊 MODEL PERFORMANS METRİKLERİ")
    print("="*30)
    print(f"📉 Log Loss    : {ll:.4f} (Hedef < 0.67)")
    print(f"🎯 Brier Score : {bs:.4f} (Hedef < 0.25)")
    print(f"⭐ AUC Score   : {auc:.4f} (Hedef > 0.55)")
    print("-" * 30)

    # 5. Calibration Curve Çizimi
    print("📈 Kalibrasyon eğrisi çiziliyor...")
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)

    plt.figure(figsize=(8, 8))
    plt.plot(prob_pred, prob_true, marker="o", label="XGBoost", color="blue")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Mükemmel Kalibrasyon")
    
    plt.xlabel("Tahmin Edilen Olasılık (Model Güveni)")
    plt.ylabel("Gerçekleşme Oranı (Pozitif Sınıf)")
    plt.title("Calibration Curve (Güvenilirlik Eğrisi)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_path = "./data/processed/calibration_curve.png"
    plt.savefig(save_path)
    print(f"✅ Grafik kaydedildi: {save_path}")

if __name__ == "__main__":
    train_and_calibrate()
