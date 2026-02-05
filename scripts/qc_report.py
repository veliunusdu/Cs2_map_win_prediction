"""
Quality Control Report Generator
Generates detailed QC visualizations and statistics
"""

import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Config
DATA_FILE = Path("data/processed/map_level_results.csv")
OUTPUT_DIR = Path("reports/figures")


def generate_qc_report():
    """Generate comprehensive QC report with visualizations"""
    
    # Load data
    print("Loading data...")
    df = pd.read_csv(DATA_FILE)
    df["match_datetime_utc"] = pd.to_datetime(df["match_datetime_utc"])
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"QC REPORT: {DATA_FILE.name}")
    print(f"{'='*60}\n")
    
    # ========================================
    # 1. CLASS BALANCE VISUALIZATION
    # ========================================
    print("1️⃣ Class Balance Analysis")
    print("-" * 40)
    
    balance = df["team_a_win"].value_counts()
    balance_pct = df["team_a_win"].value_counts(normalize=True)
    
    print(f"team_a_win=0: {balance[0]:5d} ({balance_pct[0]*100:.2f}%)")
    print(f"team_a_win=1: {balance[1]:5d} ({balance_pct[1]*100:.2f}%)")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Bar chart
    balance.sort_index().plot(kind="bar", ax=axes[0], color=["#e74c3c", "#2ecc71"])
    axes[0].set_title("Class Distribution (Counts)", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("team_a_win")
    axes[0].set_ylabel("Count")
    axes[0].set_xticklabels(["Team 2 Wins", "Team 1 Wins"], rotation=0)
    axes[0].grid(axis="y", alpha=0.3)
    
    # Pie chart
    colors = ["#e74c3c", "#2ecc71"]
    axes[1].pie(
        balance.sort_index(),
        labels=["Team 2 Wins", "Team 1 Wins"],
        autopct="%1.1f%%",
        colors=colors,
        startangle=90
    )
    axes[1].set_title("Class Balance Ratio", fontsize=14, fontweight="bold")
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "qc_class_balance.png", dpi=150, bbox_inches="tight")
    print(f"✅ Saved: {OUTPUT_DIR / 'qc_class_balance.png'}")
    plt.close()
    
    # ========================================
    # 2. TIME DISTRIBUTION
    # ========================================
    print("\n2️⃣ Time Distribution Analysis")
    print("-" * 40)
    
    # Matches per month
    df["year_month"] = df["match_datetime_utc"].dt.to_period("M")
    monthly_counts = df.groupby("year_month").size()
    
    print(f"Date range: {df['match_datetime_utc'].min()} to {df['match_datetime_utc'].max()}")
    print(f"Total months: {len(monthly_counts)}")
    print(f"Avg matches/month: {monthly_counts.mean():.1f}")
    
    fig, ax = plt.subplots(figsize=(14, 5))
    monthly_counts.plot(kind="bar", ax=ax, color="#3498db")
    ax.set_title("Matches Over Time (Monthly)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of Matches")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "qc_time_distribution.png", dpi=150, bbox_inches="tight")
    print(f"✅ Saved: {OUTPUT_DIR / 'qc_time_distribution.png'}")
    plt.close()
    
    # ========================================
    # 3. MAP DISTRIBUTION
    # ========================================
    print("\n3️⃣ Map Distribution Analysis")
    print("-" * 40)
    
    map_counts = df["map_norm"].value_counts().head(10)
    print(map_counts.to_string())
    
    fig, ax = plt.subplots(figsize=(10, 6))
    map_counts.plot(kind="barh", ax=ax, color="#9b59b6")
    ax.set_title("Top 10 Maps (Match Count)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Matches")
    ax.set_ylabel("Map")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "qc_map_distribution.png", dpi=150, bbox_inches="tight")
    print(f"✅ Saved: {OUTPUT_DIR / 'qc_map_distribution.png'}")
    plt.close()
    
    # ========================================
    # 4. TEAM1 WIN RATE BY MAP
    # ========================================
    print("\n4️⃣ Team1 Win Rate by Map")
    print("-" * 40)
    
    map_winrate = df.groupby("map_norm").agg({
        "team_a_win": ["sum", "count", "mean"]
    }).round(3)
    map_winrate.columns = ["team1_wins", "total_matches", "team1_winrate"]
    map_winrate = map_winrate.sort_values("total_matches", ascending=False).head(10)
    
    print(map_winrate.to_string())
    
    fig, ax = plt.subplots(figsize=(10, 6))
    map_winrate["team1_winrate"].plot(kind="barh", ax=ax, color="#e67e22")
    ax.axvline(x=0.5, color="red", linestyle="--", linewidth=2, alpha=0.7, label="50% (balanced)")
    ax.set_title("Team1 Win Rate by Map (Top 10)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Win Rate")
    ax.set_ylabel("Map")
    ax.set_xlim(0, 1)
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "qc_map_winrate.png", dpi=150, bbox_inches="tight")
    print(f"✅ Saved: {OUTPUT_DIR / 'qc_map_winrate.png'}")
    plt.close()
    
    # ========================================
    # 5. DATA QUALITY METRICS
    # ========================================
    print("\n5️⃣ Data Quality Metrics")
    print("-" * 40)
    
    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"\nMissing values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  ✅ No missing values")
    else:
        print(missing[missing > 0])
    
    print(f"\nDuplicates (map_stats_id): {df['map_stats_id'].duplicated().sum()}")
    print(f"Unique teams (team1): {df['team1'].nunique()}")
    print(f"Unique teams (team2): {df['team2'].nunique()}")
    print(f"Unique events: {df['event'].nunique()}")
    
    # ========================================
    # SUMMARY
    # ========================================
    print("\n" + "="*60)
    print("QC REPORT COMPLETE")
    print("="*60)
    print(f"Generated {4} visualization files in {OUTPUT_DIR}")
    print("\nData is ready for modeling ✅")


if __name__ == "__main__":
    generate_qc_report()
