
from pathlib import Path
import pandas as pd

IN = Path("data/processed/map_level_results.csv")
OUT_DIR = Path("splits")


def ensure_match_id(df: pd.DataFrame) -> pd.DataFrame:
    if "match_id" in df.columns:
        return df

    df = df.copy()
    df["match_datetime_utc"] = pd.to_datetime(df["match_datetime_utc"], errors="coerce")

    # Prefer numeric team ids if available, otherwise use team names.
    if all(c in df.columns for c in ("team1_id", "team2_id")):
        a = df["team1_id"].astype(str).fillna("")
        b = df["team2_id"].astype(str).fillna("")
    else:
        a = df["team1"].astype(str).str.strip().fillna("")
        b = df["team2"].astype(str).str.strip().fillna("")

    # make pair order-invariant by sorting the two identifiers per row
    pair_min = a.where(a <= b, b)
    pair_max = b.where(a <= b, a)

    event = df["event_id"].astype(str).fillna("") if "event_id" in df.columns else ""

    df["match_id"] = (
        event + "__" + pair_min + "__" + pair_max + "__" +
        df["match_datetime_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S%z").fillna("")
    )
    return df


def make_time_splits(df: pd.DataFrame, out_dir: str | Path = OUT_DIR, val_frac: float = 0.1, test_frac: float = 0.1):
    df = df.copy()
    df = ensure_match_id(df)

    df["match_datetime_utc"] = pd.to_datetime(df["match_datetime_utc"], errors="coerce")
    df = df.dropna(subset=["match_id", "match_datetime_utc"])  # safe

    # match-level timeline: earliest timestamp per match
    match_dates = (
        df.groupby("match_id", as_index=False)["match_datetime_utc"]
          .min()
          .sort_values("match_datetime_utc")
          .reset_index(drop=True)
    )

    n = len(match_dates)
    if n < 10:
        raise ValueError(f"Too few matches for splitting: n={n}")

    test_n = max(1, int(n * test_frac))
    val_n  = max(1, int(n * val_frac))
    train_n = n - val_n - test_n
    if train_n <= 0:
        raise ValueError("Split sizes are invalid. Reduce val/test fractions.")

    train_ids = match_dates.iloc[:train_n]["match_id"].reset_index(drop=True)
    val_ids   = match_dates.iloc[train_n:train_n + val_n]["match_id"].reset_index(drop=True)
    test_ids  = match_dates.iloc[train_n + val_n:]["match_id"].reset_index(drop=True)

    def date_range(ids):
        sub = match_dates[match_dates["match_id"].isin(ids)]
        if sub.empty:
            return None, None, 0
        return sub["match_datetime_utc"].min(), sub["match_datetime_utc"].max(), len(sub)

    train_min, train_max, train_count = date_range(train_ids)
    val_min, val_max, val_count       = date_range(val_ids)
    test_min, test_max, test_count    = date_range(test_ids)

    print("=== TIME-BASED SPLIT PLAN (match-level) ===")
    print(f"TOTAL MATCHES: {n}")
    print(f"TRAIN: {train_min.date()} -> {train_max.date()}   (matches={train_count})")
    print(f"VAL:   {val_min.date()} -> {val_max.date()}       (matches={val_count})")
    print(f"TEST:  {test_min.date()} -> {test_max.date()}     (matches={test_count})")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_ids.to_frame(name="match_id").to_csv(out / "train_match_ids.csv", index=False)
    val_ids.to_frame(name="match_id").to_csv(out / "val_match_ids.csv", index=False)
    test_ids.to_frame(name="match_id").to_csv(out / "test_match_ids.csv", index=False)

    # Also write row-level CSVs (maps) for convenience
    df[df.match_id.isin(train_ids)].to_csv(out / "train_rows.csv", index=False)
    df[df.match_id.isin(val_ids)].to_csv(out / "val_rows.csv", index=False)
    df[df.match_id.isin(test_ids)].to_csv(out / "test_rows.csv", index=False)

    return {"train": train_ids.tolist(), "val": val_ids.tolist(), "test": test_ids.tolist()}


if __name__ == "__main__":
    print("Loading dataset:", IN)
    df = pd.read_csv(IN)
    splits = make_time_splits(df, out_dir=OUT_DIR, val_frac=0.1, test_frac=0.1)
    print("Written split files to:", OUT_DIR)
