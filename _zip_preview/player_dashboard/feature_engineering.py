"""
feature_engineering.py

Aggregates real per-match appearance data (goals, assists, cards, minutes —
the stats actually available in the Transfermarkt Kaggle dataset) into
per-player, per-90-minute metrics, merged with player bio/market-value info.

NOTE ON DATA REALITY:
Transfermarkt's public data does not include shot counts, tackles,
interceptions, key passes, or pass completion — those require event-level
tracking data that isn't part of this dataset. So playing-style clustering
here is built from what's genuinely available: scoring output, creativity
(assists), discipline (cards), and durability (minutes/appearances) — plus
player position, age, and market value as descriptive context.
"""

import pandas as pd
from data_loader import load_data

MIN_MINUTES_THRESHOLD = 900  # ~10 full matches, filters out small/noisy samples


def build_player_features(min_minutes: int = MIN_MINUTES_THRESHOLD,
                           active_since: str = "2023-07-01") -> pd.DataFrame:
    players, appearances, competitions = load_data()

    # Only count "recent form" appearances (default: last ~3 seasons) so
    # per-90 rates reflect current ability rather than a 15-year career blend.
    recent = appearances[appearances["date"] >= pd.Timestamp(active_since)].copy()

    agg = recent.groupby("player_id").agg(
        matches_played=("appearance_id", "count"),
        total_minutes=("minutes_played", "sum"),
        total_goals=("goals", "sum"),
        total_assists=("assists", "sum"),
        total_yellow=("yellow_cards", "sum"),
        total_red=("red_cards", "sum"),
        last_appearance=("date", "max"),
    ).reset_index()

    agg = agg[agg["total_minutes"] >= min_minutes].copy()

    agg["goals_per90"] = (agg["total_goals"] / agg["total_minutes"]) * 90
    agg["assists_per90"] = (agg["total_assists"] / agg["total_minutes"]) * 90
    agg["goal_contributions_per90"] = agg["goals_per90"] + agg["assists_per90"]
    agg["cards_per90"] = ((agg["total_yellow"] + agg["total_red"] * 2) / agg["total_minutes"]) * 90
    agg["avg_minutes_per_match"] = agg["total_minutes"] / agg["matches_played"]

    # Merge with player bio + market value
    features = players.merge(agg, on="player_id", how="inner")

    # Merge in readable league name via competition -> domestic league code
    league_lookup = competitions.rename(
        columns={"competition_id": "current_club_domestic_competition_id"}
    )[["current_club_domestic_competition_id", "league_name", "country_name"]]
    features = features.merge(league_lookup, on="current_club_domestic_competition_id", how="left")
    features["league_name"] = features["league_name"].fillna(features["current_club_domestic_competition_id"])

    features["market_value_millions"] = (features["market_value_in_eur"] / 1_000_000).round(2)

    return features


FEATURE_COLUMNS_FOR_CLUSTERING = [
    "goals_per90",
    "assists_per90",
    "goal_contributions_per90",
    "cards_per90",
    "avg_minutes_per_match",
]

if __name__ == "__main__":
    df = build_player_features()
    print(f"Feature table shape: {df.shape}")
    print(df[["name", "position", "sub_position", "league_name"] + FEATURE_COLUMNS_FOR_CLUSTERING]
          .head(10).round(2))
