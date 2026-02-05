import json
from pathlib import Path
import pandas as pd
from datetime import datetime, timezone

IN_FILE = Path("data/raw/hltv/matches_stats_20251101_20260204.json")
OUT_FILE = Path("data/processed/maps.csv")

def to_iso(ms):
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()

def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    data = json.loads(IN_FILE.read_text(encoding="utf-8"))
    rows = []

    for o in data:
        t1 = (o.get("team1") or {})
        t2 = (o.get("team2") or {})
        ev = (o.get("event") or {})
        res = (o.get("result") or {})

        team1 = t1.get("name")
        team2 = t2.get("name")
        s1 = res.get("team1")
        s2 = res.get("team2")

        if team1 is None or team2 is None or s1 is None or s2 is None:
            continue

        winner = team1 if s1 > s2 else team2 if s2 > s1 else None

        rows.append({
            "map_stats_id": o.get("mapStatsId"),
            "match_datetime_utc": to_iso(o.get("date")),
            "map_name": o.get("map"),
            "team1": team1,
            "team2": team2,
            "team1_score": s1,
            "team2_score": s2,
            "winner_team": winner,
            "event": ev.get("name"),
            "event_id": ev.get("id"),
            "team1_id": t1.get("id"),
            "team2_id": t2.get("id"),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_FILE, index=False)

    print(f"✅ Wrote {OUT_FILE} | rows={len(df)} | cols={list(df.columns)}")
    print(df.head(5).to_string(index=False))

if __name__ == "__main__":
    main()
