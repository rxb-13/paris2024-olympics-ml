import ast
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
GAMES_START = pd.Timestamp("2024-07-26")


def _csv(name):
    return pd.read_csv(DATA / f"{name}.csv")


def _first(value):
    """'['Athletics', 'Swimming']' -> 'Athletics'"""
    try:
        items = ast.literal_eval(value)
        return items[0] if items else None
    except Exception:
        return value


def load_athletes():
    df = _csv("athletes")
    df["birth_date"] = pd.to_datetime(df["birth_date"], errors="coerce")
    df["age"] = ((GAMES_START - df["birth_date"]).dt.days / 365.25).round(1)
    df["discipline"] = df["disciplines"].apply(_first)
    for col in ["height", "weight"]:
        df[col] = df[col].where(df[col] > 0)  # 0 means missing
    return df


def load_medallists():
    df = _csv("medallists")
    df["medal_date"] = pd.to_datetime(df["medal_date"], errors="coerce")
    return df


def load_medals_total():
    return _csv("medals_total")


def load_schedules():
    df = _csv("schedules")
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    df["end_date"] = pd.to_datetime(df["end_date"], errors="coerce")
    return df


def load_venues():
    return _csv("venues")


def load_nocs():
    return _csv("nocs")


def build_ml_table():
    """One row per athlete with a 0/1 label: did they win a medal?"""
    athletes = load_athletes()
    athletes = athletes[athletes["function"] == "Athlete"].copy()
    medallists = load_medallists()
    won = set(medallists["code_athlete"].dropna().astype(int))
    athletes["won_medal"] = athletes["code"].isin(won).astype(int)
    cols = ["code", "name", "gender", "country_code", "discipline",
            "age", "height", "weight", "won_medal"]
    return athletes[cols]

def load_teams():
    return _csv("teams")


def build_team_table():
    """One row per team with a 0/1 label: did the team win a medal?"""
    teams = load_teams()
    teams = teams[teams["current"].astype(str).str.lower() == "true"].copy()
    medallists = load_medallists()
    won = set(medallists["code_team"].dropna().astype(str))
    teams["won_medal"] = teams["code"].astype(str).isin(won).astype(int)
    cols = ["code", "team", "team_gender", "country_code", "discipline",
            "num_athletes", "num_coaches", "won_medal"]
    return teams[cols]

if __name__ == "__main__":
    t = build_ml_table()
    print(t.shape)
    print(t["won_medal"].value_counts())
    print(t.isna().sum())



