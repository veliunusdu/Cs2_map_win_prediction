import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import log_loss, brier_score_loss
import matplotlib.pyplot as plt
import os

def calibrate_and_report():
    print("--- CALIBRATION BATTLE: PLATT vs ISOTONIC ---")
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

    # Time-Series Split (%80 Train, %20 Test)
    split_idx = int(len(df) * 0.8)
    X_train = df.iloc[:split_idx][features]
    y_train = df.iloc[:split_idx][target]
    
    X_test = df.iloc[split_idx:][features]
    y_test = df.iloc[split_idx:][target]

    print(f"🧠 Egitim: {len(X_train)} | 🧪 Test: {len(X_test)}")

    # 2. Base Model (XGBoost - Strong Model Ayarlari)
    # CalibratedClassifierCV icinde kullanacagimiz icin fit etmiyoruz, sarmaliyoruz.
    base_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        eval_metric="logloss",
        random_state=42
    )

    # 3. Kalibrasyon Yöntemleri
    print("⚙️ Modeller eğitiliyor ve kalibre ediliyor...")
    
    # a) Uncalibrated (Saf XGBoost)
    base_model.fit(X_train, y_train)
    probs_uncalibrated = base_model.predict_proba(X_test)[:, 1]

    # b) Platt Scaling (Sigmoid)
    # cv=3: Egitim verisini 3 parcaya bolup kalibrasyonu ogrenir
    platt_model = CalibratedClassifierCV(base_model, method="sigmoid", cv=3)
    platt_model.fit(X_train, y_train)
    probs_platt = platt_model.predict_proba(X_test)[:, 1]

    # c) Isotonic Regression
    iso_model = CalibratedClassifierCV(base_model, method="isotonic", cv=3)
    iso_model.fit(X_train, y_train)
    probs_iso = iso_model.predict_proba(X_test)[:, 1]

    # 4. Sonuclar (Log Loss & Brier Score)
    print("\n" + "="*40)
    print(f"{'MODEL':<15} | {'LOG LOSS':<10} | {'BRIER SCORE':<10}")
    print("-" * 40)
    
    results = {
        "Uncalibrated": (log_loss(y_test, probs_uncalibrated), brier_score_loss(y_test, probs_uncalibrated)),
        "Platt (Sigmoid)": (log_loss(y_test, probs_platt), brier_score_loss(y_test, probs_platt)),
        "Isotonic": (log_loss(y_test, probs_iso), brier_score_loss(y_test, probs_iso))
    }

    for name, (ll, bs) in results.items():
        print(f"{name:<15} | {ll:.5f}    | {bs:.5f}")
    print("-" * 40)

    # Kazananı Belirle (En düsük Brier Score)
    winner = min(results, key=lambda k: results[k][1])
    print(f"🏆 KAZANAN YÖNTEM: {winner}")

    # 5. Güvenilirlik Raporu (Reliability Diagram verisi)
    # En iyi modelin sonuclarina bakalim
    if winner == "Isotonic":
        best_probs = probs_iso
    elif winner == "Platt (Sigmoid)":
        best_probs = probs_platt
    else:
        best_probs = probs_uncalibrated

    print("\n📊 GÜVENİLİRLİK RAPORU (Reliability Table)")
    print("Olasılık Aralığı | Gerçek Kazanma % | Maç Sayısı")
    print("-" * 50)
    
    # Tahminleri 10luk dilimlere bölelim
    bins = np.linspace(0, 1, 11)
    digitized = np.digitize(best_probs, bins)
    
    for i in range(1, 11):
        mask = digitized == i
        if np.sum(mask) > 0:
            avg_prob = np.mean(best_probs[mask])
            true_rate = np.mean(y_test[mask])
            count = np.sum(mask)
            print(f"%{int(bins[i-1]*100)}-{int(bins[i]*100)}          | %{true_rate*100:.1f}           | {count}")

    # 6. Grafik Çizimi
    plt.figure(figsize=(10, 10))
    
    # Perfect curve
    plt.plot([0, 1], [0, 1], "k:", label="Mükemmel")

    for name, probs in [("Uncalibrated", probs_uncalibrated), ("Platt", probs_platt), ("Isotonic", probs_iso)]:
        fraction_of_positives, mean_predicted_value = calibration_curve(y_test, probs, n_bins=10)
        plt.plot(mean_predicted_value, fraction_of_positives, "s-", label=f"{name}")

    plt.ylabel("Gerçek Kazanma Oranı")
    plt.xlabel("Tahmin Edilen Olasılık")
    plt.title("Calibration Curve (Platt vs Isotonic)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plot_path = "./data/processed/calibration_comparison.png"
    plt.savefig(plot_path)
    print(f"\n📈 Grafik kaydedildi: {plot_path}")

if __name__ == "__main__":
    calibrate_and_report()
