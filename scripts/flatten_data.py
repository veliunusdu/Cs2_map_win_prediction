import json
import glob
import re
from pathlib import Path
import pandas as pd

IN_DIR = Path("data/raw/hltv/matches")
OUT_PATH = Path("data/processed/maps.csv")

KNOWN_MAPS = ["Ancient","Overpass","Dust2","Mirage","Inferno","Nuke","Anubis","Vertigo","Train"]

def parse_veto(text: str):
    # Example lines:
    # "1. Aurora removed Mirage"
    # "3. Aurora picked Ancient"
    # "7. Dust2 was left over"
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    veto = []
    re_pickban = re.compile(r"^(\d+)\.\s+(.+?)\s+(removed|picked)\s+(.+)$", re.I)
    re_left = re.compile(r"^(\d+)\.\s+(.+?)\s+was left over$", re.I)

    for line in lines:
        m = re_pickban.match(line)
        if m:
            order = int(m.group(1))
            team = m.group(2).strip()
            verb = m.group(3).lower()
            map_name = m.group(4).strip()
            veto.append({
                "action_order": order,
                "team": team,
                "action_type": "ban" if verb == "removed" else "pick",
                "map_name": map_name
            })
            continue
        m = re_left.match(line)
        if m:
            order = int(m.group(1))
            map_name = m.group(2).strip()
            veto.append({
                "action_order": order,
                "team": None,
                "action_type": "decider",
                "map_name": map_name
            })
    veto.sort(key=lambda x: x["action_order"])
    return veto or None

def picked_by(veto, map_name: str):
    if not veto:
        return "unknown"
    mn = map_name.lower()
    for v in veto:
        if v["action_type"] == "pick" and v["map_name"].lower() == mn:
            return v["team"]
    for v in veto:
        if v["action_type"] == "decider" and v["map_name"].lower() == mn:
            return "decider"
    return "unknown"

def extract_teams(text: str):
    # Heuristic: Team names often appear near the top; we also can infer from veto unique teams
    # We'll first try veto inference; if not, fallback to None.
    return None, None

def extract_maps_and_scores(text: str):
    """
    Heuristic parse from innerText:
    Find map name occurrences, then read next ~25 tokens and take first 2 integers as scores.
    Returns list of dicts with map_order, map_name, team1_score, team2_score
    """
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    out = []
    for mname in KNOWN_MAPS:
        if mname in lines:
            idx = lines.index(mname)
            chunk = lines[idx: idx + 30]
            nums = [x for x in chunk if re.fullmatch(r"\d+", x)]
            if len(nums) >= 2:
                out.append({
                    "map_name": mname,
                    "team1_score": int(nums[0]),
                    "team2_score": int(nums[1]),
                })
            else:
                # map not played / no score visible
                out.append({
                    "map_name": mname,
                    "team1_score": None,
                    "team2_score": None,
                })
    # Keep only first 3 unique maps (BO3)
    seen = set()
    uniq = []
    for x in out:
        if x["map_name"] not in seen:
            seen.add(x["map_name"])
            uniq.append(x)
    uniq = uniq[:3]
    for i, x in enumerate(uniq, start=1):
        x["map_order"] = i
    return uniq

def main():
    files = sorted(glob.glob(str(IN_DIR / "*.json")))
    if not files:
        raise SystemExit(f"No JSON files found in {IN_DIR}")

    rows = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            j = json.load(f)

        match_id = j.get("id") or Path(fp).stem
        url = j.get("url")
        text = j.get("text") or ""

        veto = parse_veto(text)
        # infer teams from veto if possible
        tuniq = []
        if veto:
            for v in veto:
                if v.get("team") and v["team"] not in tuniq:
                    tuniq.append(v["team"])
        team1 = tuniq[0] if len(tuniq) >= 1 else None
        team2 = tuniq[1] if len(tuniq) >= 2 else None

        maps = extract_maps_and_scores(text)

        for m in maps:
            if m["team1_score"] is None or m["team2_score"] is None:
                continue  # skip unplayed/unknown
            winner = team1 if m["team1_score"] > m["team2_score"] else team2 if m["team2_score"] > m["team1_score"] else None

            rows.append({
                "match_id": match_id,
                "url": url,
                "map_order": m["map_order"],
                "map_name": m["map_name"],
                "team1": team1,
                "team2": team2,
                "team1_score": m["team1_score"],
                "team2_score": m["team2_score"],
                "winner_team": winner,
                "picked_by": picked_by(veto, m["map_name"]),
            })

    df = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"✅ Wrote: {OUT_PATH} | rows={len(df)}")

if __name__ == "__main__":
    main()
