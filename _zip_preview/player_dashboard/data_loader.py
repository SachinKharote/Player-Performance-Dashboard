"""
data_loader.py

Loads the REAL Kaggle "Football Data from Transfermarkt" CSVs
(https://www.kaggle.com/datasets/davidcariboo/player-scores) with pandas.

Files used (place in data/):
    players.csv         - one row per player (bio + position info)
    appearances.csv     - one row per player-per-match (goals, assists, minutes, cards)
    competitions.csv    - competition/league metadata (used to get readable league names)

Only the columns we actually need are selected via `usecols`, both to keep
memory use reasonable (appearances.csv has ~1.9M rows) and to make the loader
resilient to extra/renamed columns in future dataset versions.
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

PLAYER_COLUMNS = [
    "player_id", "name", "last_season", "position", "sub_position", "foot",
    "height_in_cm", "date_of_birth", "current_club_name",
    "current_club_domestic_competition_id", "market_value_in_eur",
    "highest_market_value_in_eur",
]

APPEARANCE_COLUMNS = [
    "appearance_id", "game_id", "player_id", "date",
    "competition_id", "yellow_cards", "red_cards", "goals", "assists",
    "minutes_played",
]

COMPETITION_COLUMNS = ["competition_id", "name", "type", "country_name"]


def _require(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Download the dataset from "
            f"https://www.kaggle.com/datasets/davidcariboo/player-scores "
            f"and place players.csv / appearances.csv / competitions.csv in the data/ folder."
        )


def load_players() -> pd.DataFrame:
    path = DATA_DIR / "players.csv"
    _require(path)
    df = pd.read_csv(path, usecols=lambda c: c in PLAYER_COLUMNS)

    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
    df["age"] = ((pd.Timestamp.today() - df["date_of_birth"]).dt.days // 365)
    df["age"] = df["age"].fillna(df["age"].median()).astype(int)

    df["market_value_in_eur"] = pd.to_numeric(df["market_value_in_eur"], errors="coerce").fillna(0)
    df["position"] = df["position"].fillna("Unknown")
    df["sub_position"] = df["sub_position"].fillna(df["position"])
    df = df.drop_duplicates(subset="player_id")
    return df


def load_appearances() -> pd.DataFrame:
    path = DATA_DIR / "appearances.csv"
    _require(path)
    df = pd.read_csv(path, usecols=lambda c: c in APPEARANCE_COLUMNS)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    numeric_cols = ["yellow_cards", "red_cards", "goals", "assists", "minutes_played"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)

    return df


def load_competitions() -> pd.DataFrame:
    path = DATA_DIR / "competitions.csv"
    _require(path)
    df = pd.read_csv(path, usecols=lambda c: c in COMPETITION_COLUMNS)
    df = df.rename(columns={"name": "league_name"})
    return df


def load_data():
    """Convenience function: load players, appearances, and competitions at once."""
    return load_players(), load_appearances(), load_competitions()


if __name__ == "__main__":
    players, appearances, competitions = load_data()
    print("players.csv loaded:", players.shape)
    print(players.head())
    print("\nappearances.csv loaded:", appearances.shape)
    print(appearances.head())
    print("\ncompetitions.csv loaded:", competitions.shape)
