import pandas as pd
import xgboost as xgb
import pickle
import os
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

def save_all():
    if not os.path.exists("./models"): os.makedirs("./models")
    df = pd.read_parquet("./data/processed/train_matrix.parquet")
    features = ["delta_overall_winrate", "delta_map_winrate", "delta_overall_matches", "delta_map_matches", "delta_days_since"]
    X, y = df[features], df["team_a_win"]

    # LogReg
    lr = LogisticRegression().fit(X, y)
    pickle.dump(lr, open("./models/logreg.pkl", "wb"))

    # GBM (XGBoost)
    gbm = xgb.XGBClassifier(n_estimators=100).fit(X, y)
    pickle.dump(gbm, open("./models/gbm.pkl", "wb"))

    # Calibrator (Platt)
    calibrator = CalibratedClassifierCV(gbm, method="sigmoid", cv=3).fit(X, y)
    pickle.dump(calibrator, open("./models/calibrator.pkl", "wb"))

    print("✅ Tüm modeller ./models/ klasörüne kaydedildi.")

if __name__ == "__main__":
    save_all()
