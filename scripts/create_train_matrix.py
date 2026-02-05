import pandas as pd
import numpy as np
import os

def create_matrix():
    print("--- TRAIN MATRIX OLUSTURULUYOR (Parquet + CSV) ---")
    input_path = "./data/processed/features_mvp.csv"
    output_parquet = "./data/processed/train_matrix.parquet"
    output_csv = "./data/processed/train_matrix.csv"
    
    if not os.path.exists(input_path):
        print("❌ HATA: Features dosyasi bulunamadi!")
        return

    # 1. Veriyi Oku
    df = pd.read_csv(input_path)
    
    # 2. Tarih Siralamasi (Time Series Split icin hayati onem tasir)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    
    print(f"📊 Toplam Satir: {len(df)}")
    
    # 3. Veri Tipi Optimizasyonu (Memory Reduction)
    # Float64 (buyuk) yerine Float32 (kucuk) kullanarak RAM tasarrufu yapalim
    float_cols = df.select_dtypes(include=["float64"]).columns
    for c in float_cols:
        df[c] = df[c].astype("float32")
        
    int_cols = df.select_dtypes(include=["int64"]).columns
    for c in int_cols:
        # Eger sayi kucukse int16/int8 yapabiliriz ama int32 guvenlidir
        df[c] = df[c].astype("int32")

    # 4. Final Kontrol: Target Variable var mi?
    if "team_a_win" not in df.columns:
        print("❌ KRITIK HATA: team_a_win kolonu yok!")
        return

    # 5. Kaydet (Parquet)
    try:
        df.to_parquet(output_parquet, engine="pyarrow", index=False)
        print(f"✅ PARQUET KAYDEDILDI: {output_parquet}")
    except Exception as e:
        print(f"⚠️ Parquet hatasi: {e}")
        print("Parquet kutuphanesi eksik olabilir (pip install pyarrow).")

    # 6. Kaydet (CSV - Yedek ve gozle kontrol icin)
    df.to_csv(output_csv, index=False)
    print(f"✅ CSV KAYDEDILDI: {output_csv}")

    # Onizleme
    print("\nFinal Matrix Ornegi:")
    cols_to_show = ["date", "team_a", "team_b", "delta_map_winrate", "team_a_win"]
    print(df[cols_to_show].tail())

if __name__ == "__main__":
    create_matrix()
