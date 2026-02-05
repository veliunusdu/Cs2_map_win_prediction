import pandas as pd
import xgboost as xgb

def analyze_failures():
    df = pd.read_parquet("./data/processed/train_matrix.parquet").sort_values("date")
    features = ["delta_overall_winrate", "delta_map_winrate", "delta_overall_matches", "delta_map_matches", "delta_days_since"]
    
    split_idx = int(len(df) * 0.8)
    test_df = df.iloc[split_idx:].copy()
    
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    model.fit(df.iloc[:split_idx][features], df.iloc[:split_idx]["team_a_win"])
    
    test_df["prob"] = model.predict_proba(test_df[features])[:, 1]
    test_df["error"] = abs(test_df["team_a_win"] - test_df["prob"])
    
    # En büyük hatalar (Model çok emindi ama tersi çıktı)
    failures = test_df.sort_values("error", ascending=False).head(5)
    
    print("\n--- FAILURE CASE ANALIZI (En Büyük Yanilgilar) ---")
    for _, row in failures.iterrows():
        print(f"Maç: {row['team_a']} vs {row['team_b']} | Harita: {row['map_name']}")
        print(f"Model Olasılığı: %{row['prob']*100:.1f} | Gerçek Sonuç: {row['team_a_win']}")
        print(f"Delta Map Winrate: {row['delta_map_winrate']:.4f}")
        print("-" * 50)

if __name__ == "__main__":
    analyze_failures()
