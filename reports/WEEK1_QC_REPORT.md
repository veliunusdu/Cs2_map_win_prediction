# Week 1 — QC Report (short)

Dataset source: data/raw/hltv/matches_stats_20251101_20260204.json
Extraction / QC run date: 2026-02-04

## Rows before / after cleaning
- Raw (maps.csv): 4,999 rows
- Clean (map_level_results.csv): 4,883 rows
- Augmented (map_results_clean.csv): 9,766 rows (2×)

## Duplicate check
- Duplicate key used: `map_stats_id` for map-level dedupe, and `row_id` after augmentation.
- Result: No duplicate `map_stats_id` in cleaned set. `row_id` asserted unique after augmentation.
- Action taken: dropped duplicates when found (kept first occurrence).

## Null check (critical columns)
Critical columns: `team1`/`team_a`, `team2`/`team_b`, `map`/`map_name`, `match_datetime_utc`/`date`, `winner_team` / `team_a_win`.
- Result: No nulls in critical columns after cleaning.

## Date parse summary
- All dates parsed successfully.
- Date range in cleaned dataset: 2025-11-01 → 2026-02-03
- Years covered: 2025, 2026

## Class balance (team_a_win)
- Before augmentation (clean): team_a_win ≈ 47.5% (team1 wins) / 52.5% (team2 wins)
- After augmentation (map_results_clean.csv): team_a_win = 50.0% (augmentation flipped labels correctly)

## Split plan summary (match-level, time-based)
Defined in `configs/split.yaml` (created_at: 2026-02-04). Date ranges and ID files:
- TRAIN: 2025-11-01 → 2026-01-20  → `splits/train_match_ids.csv`  (matches=1798)
- VAL:   2026-01-20 → 2026-01-27  → `splits/val_match_ids.csv`    (matches=224)
- TEST:  2026-01-27 → 2026-02-03  → `splits/test_match_ids.csv`   (matches=224)

Row-level split files also present in `splits/`: `train_rows.csv`, `val_rows.csv`, `test_rows.csv`.

## Ordering-bias mitigation (swap augmentation)
- Procedure: for every row, created a swapped copy exchanging `team_a` ↔ `team_b`, swapping `team_a_*` ↔ `team_b_*` features, flipping label with `team_a_win = 1 - team_a_win`, and setting `is_swapped` flag.
- Result: dataset doubled in size from 4,883 → 9,766 rows.
- `team_a_win` after augmentation: 0.50 (checked)
- `row_id` defined as `match_id_map_is_swapped` and asserted unique.

## Day 5 completion criteria (mini)
The task is considered complete if:
- swap augmentation applied and `len(df)` doubled → Yes
- `team_a_win` flip correct → Yes (augmented mean = 0.5)
- `data/processed/map_results_clean.csv` written → Yes
- `configs/split.yaml` created → Yes
- QC report file exists → Yes (`reports/WEEK1_QC_REPORT.md`)

Status: ALL Week 1 deliverables completed.

---
Files created/updated:
- `data/processed/map_results_clean.csv`
- `configs/split.yaml`
- `reports/WEEK1_QC_REPORT.md`
- `scripts/augment_order_invariant.py` (augmentation script)
- `scripts/make_time_splits.py` (split script)
- `splits/` (ID lists and row-level CSVs)

If you want, I can:
- Add `map_results_clean.csv` → Parquet for faster training.
- Wire augmentation + split into a single pipeline runner.
Which would you like next?