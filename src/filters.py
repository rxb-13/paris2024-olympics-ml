from __future__ import annotations

import ast
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from src.data_utils import _csv, load_athletes, load_medallists

MEDAL_TYPES = ["Gold", "Silver", "Bronze"]


# --------------------------------------------------------------------------- helpers
def as_list(value) -> list[str]:
    
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    if not isinstance(value, str) or not value.strip():
        return []
    text = value.strip()
    try:
        items = ast.literal_eval(text)
        return [str(v) for v in items] if isinstance(items, (list, tuple)) else [str(items)]
    except Exception:
        pass
    inner = text[1:-1] if text.startswith("[") and text.endswith("]") else text
    if "'" not in inner and '"' not in inner:
        parts = inner.split(",")
    else:
        parts = re.split(r"""['"]\s*,\s*['"]""", inner)
    return [p.strip().strip("'\"").strip() for p in parts if p.strip().strip("'\"").strip()]


def norm_gender(value) -> str:
    s = str(value).strip().lower()
    if s in ("m", "male", "man", "men"):
        return "Male"
    if s in ("f", "w", "female", "woman", "women"):
        return "Female"
    return "Other"


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


# --------------------------------------------------------------------------- data
@dataclass(frozen=True)
class Data:
    athletes: pd.DataFrame        # one row per athlete (function == "Athlete")
    athlete_sports: pd.DataFrame  # code, sport (one row per athlete and discipline)
    medals: pd.DataFrame          # one row per medal (team medals counted once)
    athlete_medals: pd.DataFrame  # one row per athlete and medal (team members each get one)
    events: pd.DataFrame


@lru_cache(maxsize=1)
def get_data() -> Data:
    ath = load_athletes()
    ath = ath[ath["function"] == "Athlete"].copy()
    ath["sports"] = ath["disciplines"].apply(as_list)
    ath["main_sport"] = ath["sports"].apply(lambda s: s[0] if s else "Unknown")
    ath["events_list"] = ath["events"].apply(as_list)
    ath["gender_std"] = ath["gender"].apply(norm_gender)
    ath["name_search"] = ath["name"].fillna("").apply(lambda s: strip_accents(s).lower())
    ath["country"] = ath["country"].fillna(ath["country_code"])

    asp = (ath[["code", "sports"]].explode("sports")
           .rename(columns={"sports": "sport"}).dropna(subset=["sport"]))

    med = load_medallists()
    med["medal"] = med["medal_type"].astype(str).str.replace(" Medal", "", regex=False).str.strip()
    med = med[med["medal"].isin(MEDAL_TYPES)].copy()
    holder = med["code_team"].where(med["code_team"].notna(), med["code_athlete"])
    med["medal_key"] = holder.astype(str)
    medals = med.drop_duplicates(["discipline", "event", "medal", "medal_key"]).reset_index(drop=True)

    am = med.dropna(subset=["code_athlete"]).copy()
    am["code_athlete"] = am["code_athlete"].astype(int)

    return Data(athletes=ath.reset_index(drop=True), athlete_sports=asp.reset_index(drop=True),
                medals=medals, athlete_medals=am.reset_index(drop=True), events=_csv("events"))


# --------------------------------------------------------------------------- filter options
def country_choices() -> list[tuple[str, str]]:
    """[(label, NOC code), ...] for the country dropdown."""
    a = get_data().athletes[["country_code", "country"]].drop_duplicates("country_code")
    rows = [(f"{c} ({k})", k) for k, c in zip(a["country_code"], a["country"])]
    return sorted(rows)


def sport_choices() -> list[str]:
    return sorted(get_data().athlete_sports["sport"].unique())


# --------------------------------------------------------------------------- the filter
@dataclass(frozen=True)
class Filtered:
    athletes: pd.DataFrame
    athlete_sports: pd.DataFrame
    medals: pd.DataFrame
    athlete_medals: pd.DataFrame
    events: pd.DataFrame
    medal_types: tuple

    @property
    def n_athletes(self) -> int:
        return len(self.athletes)

    @property
    def n_countries(self) -> int:
        return int(self.athletes["country_code"].nunique())

    @property
    def n_sports(self) -> int:
        return int(self.athlete_sports["sport"].nunique())

    @property
    def n_medals(self) -> int:
        return len(self.medals)

    @property
    def n_events(self) -> int:
        return len(self.events)


def apply_filters(countries=None, sports=None, medal_types=None) -> Filtered:
    """Apply the three global filters. None / empty list means "no restriction",
    except medal_types: None = all three, [] = no medal type ticked (no medals)."""
    d = get_data()
    countries = list(countries or [])
    sports = list(sports or [])
    mt = list(MEDAL_TYPES if medal_types is None else medal_types)

    ath, asp, medals, am, events = d.athletes, d.athlete_sports, d.medals, d.athlete_medals, d.events

    if countries:
        ath = ath[ath["country_code"].isin(countries)]
        medals = medals[medals["country_code"].isin(countries)]
        am = am[am["country_code"].isin(countries)]
    if sports:
        keep = asp.loc[asp["sport"].isin(sports), "code"]
        ath = ath[ath["code"].isin(keep)]
        medals = medals[medals["discipline"].isin(sports)]
        am = am[am["discipline"].isin(sports)]
        events = events[events["sport"].isin(sports)]

    medals = medals[medals["medal"].isin(mt)]
    am = am[am["medal"].isin(mt)]
    if set(mt) != set(MEDAL_TYPES):
        ath = ath[ath["code"].isin(am["code_athlete"])]

    asp = asp[asp["code"].isin(ath["code"])]
    if sports:
        asp = asp[asp["sport"].isin(sports)]

    return Filtered(athletes=ath, athlete_sports=asp, medals=medals, athlete_medals=am,
                    events=events, medal_types=tuple(mt))


# --------------------------------------------------------------------------- self-check
if __name__ == "__main__":
    d = get_data()
    f = apply_filters()
    print("== unfiltered KPIs ==")
    print(f"athletes {f.n_athletes:,} | countries {f.n_countries} | sports {f.n_sports} | "
          f"medals {f.n_medals} | events {f.n_events}")

    total = _csv("medals_total")
    print("\n== medal count check (my dedupe vs medals_total.csv) ==")
    mine = f.medals["medal"].value_counts().to_dict()
    print("mine  :", {k: mine.get(k, 0) for k in MEDAL_TYPES}, "total", f.n_medals)
    print("theirs:", {"Gold": int(total["Gold Medal"].sum()), "Silver": int(total["Silver Medal"].sum()),
                      "Bronze": int(total["Bronze Medal"].sum())}, "total", int(total["Total"].sum()))

    # which countries differ from the official-looking table?
    cols = {"Gold Medal": "Gold", "Silver Medal": "Silver", "Bronze Medal": "Bronze"}
    theirs_c = total.set_index("country_code")[list(cols)].rename(columns=cols)
    mine_c = (f.medals.groupby(["country_code", "medal"]).size().unstack(fill_value=0)
              .reindex(columns=MEDAL_TYPES, fill_value=0))
    idx = theirs_c.index.union(mine_c.index)
    diff = (mine_c.reindex(idx, fill_value=0) - theirs_c.reindex(idx, fill_value=0)).astype(int)
    diff = diff[(diff != 0).any(axis=1)]
    print("\ncountries where my count differs from medals_total.csv (mine minus theirs):")
    print(diff.to_string() if len(diff) else "  none")

    a, m, e = set(d.athlete_sports["sport"]), set(d.medals["discipline"]), set(d.events["sport"])
    print("\n== sport names that do not match across files ==")
    def show(label, names):
        names = sorted(names)
        print(f"{label}: {names[:15]}" + (f" ... (+{len(names) - 15} more)" if len(names) > 15 else ""))

    show("in athletes but not in medallists", a - m)
    show("in medallists but not in athletes", m - a)
    show("in events but not in athletes    ", e - a)

    print("\n== a filtered example: FRA + Swimming ==")
    g = apply_filters(["FRA"], ["Swimming"], ["Gold", "Silver"])
    print(f"athletes {g.n_athletes} | medals {g.n_medals} | events {g.n_events}")
