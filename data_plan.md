# Data Plan — CS2 Map Win Probability

## Goal
Build a map-level dataset (1 row = 1 played map result) to predict P(TeamA wins).

## Plan A (MVP): Kaggle dataset
- Source: Kaggle CS2/HLTV-style match results dataset
- Pros: fast start, easier pipeline
- Cons: may miss LAN/event details

## Plan B (Premium): HLTV extraction
- Source: HLTV match pages / stats
- Pros: richer context (event, LAN, veto)
- Cons: scraping complexity & maintenance

## Required Fields (Minimum)
- match_id
- match_date
- map_name
- team_a, team_b
- score_a, score_b (optional)
- label: team_a_win (0/1)
- context: best_of (optional), is_lan (optional)

## Data Quality Rules
- Normalize team names and map names
- Unique key: (match_id, map_name)
- No future leakage: features for a match must be computed using only past matches

## Fallback Strategy
If Plan A dataset is incomplete/unusable:
1) switch to Plan B for a smaller but cleaner dataset (MVP still possible)
2) reduce context features (LAN/event) and keep map + teams + date
