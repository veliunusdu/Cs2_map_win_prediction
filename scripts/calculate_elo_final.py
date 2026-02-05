import pandas as pd
import numpy as np
import os

# --- SETTINGS ---
START_ELO = 1500
K_BASE = 25
TAU = 180  # 180 days (6 months). Inactivity pulls rating back to 1500.

def get_mov_multiplier(score_winner, score_loser):
    diff = score_winner - score_loser
    return np.log(diff + 1) * 0.5 + 0.85

def calculate_expected_score(rating_a, rating_b):
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

def get_dynamic_k(stars, is_lan):
    k = K_BASE
    if pd.isna(stars): stars = 1
    tier_weight = 0.8 + (stars * 0.1) 
    k *= tier_weight
    if is_lan:
        k *= 1.15
    return k

def apply_time_decay(rating, last_date, current_date):
    """
    R_new = 1500 + (R_old - 1500) * exp(-days / TAU)
    """
    if pd.isna(last_date):
        return rating
    
    delta_days = (current_date - last_date).days
    
    if delta_days <= 0:
        return rating
        
    decay_factor = np.exp(-delta_days / TAU)
    new_rating = 1500 + (rating - 1500) * decay_factor
    
    return new_rating

def run_elo_final():
    print("--- ELO FINAL: Time Decay + LAN/Online + Dynamic K ---")
    input_path = "./data/processed/map_level_results.csv"
    output_path = "./data/processed/elo_features_final.csv"
    
    if not os.path.exists(input_path):
        print("❌ ERROR: Data file not found!")
        return

    # 1. Load Data
    df = pd.read_csv(input_path)
    
    col_map = {
        "match_datetime_utc": "date",
        "team1": "team_a",
        "team2": "team_b",
        "team1_score": "score_a",
        "team2_score": "score_b",
        "winner_team": "winner_name"
    }
    df = df.rename(columns=col_map)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")

    if "event_type" not in df.columns:
        df["is_lan"] = False 
    else:
        df["is_lan"] = df["event_type"].astype(str).str.lower().str.contains("lan")

    if "stars" not in df.columns:
        df["stars"] = 1

    # --- DICTIONARIES ---
    ratings = {
        "overall": {},
        "lan": {},
        "online": {}
    }
    
    last_played = {
        "overall": {},
        "lan": {},
        "online": {}
    }
    
    history = []
    
    print(f"Processing {len(df)} matches (Decay active)...")

    for idx, row in df.iterrows():
        t_a, t_b = row["team_a"], row["team_b"]
        current_date = row["date"]
        winner = row["winner_name"]
        is_lan = row["is_lan"]
        stars = row["stars"]
        
        # ---------------------------------------------
        # 1. APPLY TIME DECAY (Before Match!)
        # ---------------------------------------------
        
        # a) Overall Decay
        r_a_ovr = ratings["overall"].get(t_a, START_ELO)
        last_date_a = last_played["overall"].get(t_a, None)
        r_a_ovr = apply_time_decay(r_a_ovr, last_date_a, current_date)
        
        r_b_ovr = ratings["overall"].get(t_b, START_ELO)
        last_date_b = last_played["overall"].get(t_b, None)
        r_b_ovr = apply_time_decay(r_b_ovr, last_date_b, current_date)
        
        # b) Context Decay
        context_key = "lan" if is_lan else "online"
        
        r_a_ctx = ratings[context_key].get(t_a, r_a_ovr) # Inherit decayed overall if no context rating
        last_date_a_ctx = last_played[context_key].get(t_a, None)
        r_a_ctx = apply_time_decay(r_a_ctx, last_date_a_ctx, current_date)
        
        r_b_ctx = ratings[context_key].get(t_b, r_b_ovr)
        last_date_b_ctx = last_played[context_key].get(t_b, None)
        r_b_ctx = apply_time_decay(r_b_ctx, last_date_b_ctx, current_date)
        
        # ---------------------------------------------
        # 2. FEATURE RECORDING
        # ---------------------------------------------
        history.append({
            "date": row["date"],
            "team_a": t_a,
            "team_b": t_b,
            "map_name": row.get("map_norm", "unknown"),
            "elo_a_overall": r_a_ovr,
            "elo_b_overall": r_b_ovr,
            "elo_a_context": r_a_ctx,
            "elo_b_context": r_b_ctx,
            "is_lan": is_lan
        })
        
        # ---------------------------------------------
        # 3. UPDATE RATING (Using Match Result)
        # ---------------------------------------------
        actual_a = 1 if winner == t_a else 0
        actual_b = 1 if winner == t_b else 0
        
        s_a, s_b = row["score_a"], row["score_b"]
        mov = get_mov_multiplier(max(s_a, s_b), min(s_a, s_b))
        k_val = get_dynamic_k(stars, is_lan)
        
        # -- Update Overall --
        exp_a_ovr = calculate_expected_score(r_a_ovr, r_b_ovr)
        ratings["overall"][t_a] = r_a_ovr + k_val * mov * (actual_a - exp_a_ovr)
        ratings["overall"][t_b] = r_b_ovr + k_val * mov * (actual_b - (1 - exp_a_ovr))
        
        # Update dates
        last_played["overall"][t_a] = current_date
        last_played["overall"][t_b] = current_date
        
        # -- Update Context --
        exp_a_ctx = calculate_expected_score(r_a_ctx, r_b_ctx)
        k_ctx = k_val * 1.2
        ratings[context_key][t_a] = r_a_ctx + k_ctx * mov * (actual_a - exp_a_ctx)
        ratings[context_key][t_b] = r_b_ctx + k_ctx * mov * (actual_b - (1 - exp_a_ctx))
        
        last_played[context_key][t_a] = current_date
        last_played[context_key][t_b] = current_date

    # Save
    final_df = pd.DataFrame(history)
    final_df["delta_elo_overall"] = final_df["elo_a_overall"] - final_df["elo_b_overall"]
    final_df["delta_elo_context"] = final_df["elo_a_context"] - final_df["elo_b_context"]
    
    final_df.to_csv(output_path, index=False)
    print(f"✅ Final Elo features saved: {output_path}")

if __name__ == "__main__":
    run_elo_final()
