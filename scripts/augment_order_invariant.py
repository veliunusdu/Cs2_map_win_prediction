"""
Augment dataset by swapping team_a <-> team_b to remove ordering bias.
Saves output to data/processed/map_results_clean.csv

- Generates an order-invariant `match_id` if missing
- Renames `team1`/`team2` -> `team_a`/`team_b` for consistency
- Detects swappable feature pairs (team_a_* <-> team_b_*) automatically
- Adds `is_swapped` flag and `row_id` to guarantee uniqueness
"""
from pathlib import Path
import pandas as pd

IN = Path("data/processed/map_level_results.csv")
OUT = Path("data/processed/map_results_clean.csv")


def ensure_match_id_order_invariant(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["match_datetime_utc"] = pd.to_datetime(df["match_datetime_utc"], errors="coerce")

    # prefer numeric ids if available
    if all(c in df.columns for c in ("team1_id", "team2_id")):
        a = df["team1_id"].astype(str).fillna("")
        b = df["team2_id"].astype(str).fillna("")
    else:
        a = df["team1"].astype(str).str.strip().fillna("")
        b = df["team2"].astype(str).str.strip().fillna("")

    # order-invariant pair
    pair_min = a.where(a <= b, b)
    pair_max = b.where(a <= b, a)

    event = df["event_id"].astype(str).fillna("") if "event_id" in df.columns else ""

    df["match_id"] = (
        event + "__" + pair_min + "__" + pair_max + "__" +
        df["match_datetime_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S%z").fillna("")
    )
    return df


def add_order_invariant_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # rename team1/team2 to team_a/team_b for consistent swapping
    rename_map = {}
    for s1, s2 in [("team1", "team_a"), ("team2", "team_b"),
                   ("team1_id", "team_a_id"), ("team2_id", "team_b_id"),
                   ("team1_score", "team_a_score"), ("team2_score", "team_b_score")]:
        if s1 in df.columns and s2 not in df.columns:
            rename_map[s1] = s2
    if rename_map:
        df = df.rename(columns=rename_map)

    # required columns
    required = ["match_id", "map", "team_a", "team_b", "team_a_win"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for augmentation: {missing}")

    # identify swappable feature pairs team_a_* <-> team_b_*
    a_cols = [c for c in df.columns if c.startswith("team_a_")]
    swap_pairs = []
    for a in a_cols:
        b = a.replace("team_a_", "team_b_", 1)
        if b in df.columns:
            swap_pairs.append((a, b))

    # create swapped copy
    df_sw = df.copy()

    # swap team names
    df_sw["team_a"], df_sw["team_b"] = df["team_b"].values, df["team_a"].values

    # swap paired features
    for a, b in swap_pairs:
        df_sw[a], df_sw[b] = df[b].values, df[a].values

    # flip label
    df_sw["team_a_win"] = 1 - df["team_a_win"].astype(int)

    # tag
    df["is_swapped"] = 0
    df_sw["is_swapped"] = 1

    out = pd.concat([df, df_sw], ignore_index=True)
    return out


def main():
    print("Loading:", IN)
    df = pd.read_csv(IN)

    # normalize map col: prefer `map_norm` if present
    if "map_norm" in df.columns and "map" not in df.columns:
        df = df.rename(columns={"map_norm": "map"})
    elif "map_name" in df.columns and "map" not in df.columns:
        # strip de_ prefix
        df = df.rename(columns={"map_name": "map"})
        df["map"] = df["map"].astype(str).str.replace(r"^de_", "", regex=True).str.lower()

    # ensure match_id exists and is order-invariant
    df = ensure_match_id_order_invariant(df)

    # date column for user expectation
    df = df.rename(columns={"match_datetime_utc": "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # ensure target exists (compute if winner_team present)
    if "team_a_win" not in df.columns:
        if "winner_team" in df.columns and "team_a" in df.columns:
            df["team_a_win"] = (df["winner_team"] == df["team_a"]).astype(int)
        else:
            raise ValueError("No `team_a_win` or `winner_team` available to construct label")

    # rename team1/team2 to team_a/team_b if not already
    if "team_a" not in df.columns and "team1" in df.columns:
        df = df.rename(columns={"team1": "team_a", "team2": "team_b"})

    # subset to useful columns but keep extras for swapping
    # keep all columns; augmentation function will work on team_a_/team_b_ prefixes

    # run augmentation
    df_aug = add_order_invariant_rows(df)

    # row_id to ensure uniqueness
    df_aug = df_aug.copy()
    df_aug["row_id"] = (
        df_aug["match_id"].astype(str) + "_" +
        df_aug["map"].astype(str) + "_" +
        df_aug["is_swapped"].astype(str)
    )

    # sanity checks
    if not df_aug["row_id"].is_unique:
        dupes = df_aug[df_aug.duplicated(subset=["row_id"], keep=False)]["row_id"].unique()[:5]
        raise AssertionError(f"row_id is not unique, examples: {dupes}")

    # length doubled
    if len(df_aug) != 2 * len(df):
        raise AssertionError(f"Augmented length mismatch: {len(df_aug)} vs {2*len(df)}")

    print("Augmentation done. team_a_win rate (augmented):", df_aug["team_a_win"].mean())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df_aug.to_csv(OUT, index=False)
    print("Wrote augmented file:", OUT, "rows=", len(df_aug))


if __name__ == "__main__":
    main()
