import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss
import os

def run_ablation():
    print("--- ABLATION STUDY ---")
    df = pd.read_parquet("./data/processed/train_matrix.parquet").sort_values("date")
    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

    def get_score(feature_list):
        model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
        model.fit(train_df[feature_list], train_df["team_a_win"])
        probs = model.predict_proba(test_df[feature_list])[:, 1]
        return log_loss(test_df["team_a_win"], probs)

    all_features = ["delta_overall_winrate", "delta_map_winrate", "delta_overall_matches", "delta_map_matches", "delta_days_since"]
    
    base_score = get_score(all_features)
    no_map = get_score([f for f in all_features if "map" not in f])
    no_overall = get_score([f for f in all_features if "overall" not in f])

    print(f"Full Model LogLoss: {base_score:.5f}")
    print(f"No Map Features  : {no_map:.5f} (Fark: {no_map - base_score:.5f})")
    print(f"No Overall Feat. : {no_overall:.5f} (Fark: {no_overall - base_score:.5f})")

    with open("./reports/ablation.md", "w") as f:
        f.write(f"# Ablation Study\n\n- Base Score: {base_score:.5f}\n- No Map: {no_map:.5f}\n- No Overall: {no_overall:.5f}")

if __name__ == "__main__":
    if not os.path.exists("./reports"): os.makedirs("./reports")
    run_ablation()
