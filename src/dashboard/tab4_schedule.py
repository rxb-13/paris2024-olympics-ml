from __future__ import annotations

from functools import lru_cache

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.charts import ACCENT, MEDAL_COLORS, empty_fig, style
from src.data_utils import _csv
from src.filters import as_list

# venues.csv has no coordinates, so approximate ones (lat, lon) are listed here.
COORDS = {
    "Aquatics Centre": (48.9241, 2.3568),
    "Bercy Arena": (48.8387, 2.3788),
    "Bordeaux Stadium": (44.8975, -0.5618),
    "Champ de Mars Arena": (48.8530, 2.3010),
    "Château de Versailles": (48.8049, 2.1204),
    "Chateauroux Shooting Centre": (46.8560, 1.7240),
    "Eiffel Tower Stadium": (48.8553, 2.2955),
    "Elancourt Hill": (48.7848, 1.9874),
    "Geoffroy-Guichard Stadium": (45.4608, 4.3903),
    "Grand Palais": (48.8661, 2.3125),
    "Hôtel de Ville": (48.8566, 2.3522),
    "Invalides": (48.8560, 2.3126),
    "La Beaujoire Stadium": (47.2560, -1.5253),
    "La Concorde": (48.8656, 2.3212),
    "Le Bourget Sport Climbing Venue": (48.9411, 2.4288),
    "Golf National": (48.7530, 2.0750),
    "Lyon Stadium": (45.7653, 4.9822),
    "Marseille Marina": (43.2744, 5.3716),
    "Marseille Stadium": (43.2699, 5.3959),
    "Nice Stadium": (43.7052, 7.1925),
    "North Paris Arena": (48.9719, 2.5183),
    "Parc des Princes": (48.8414, 2.2530),
    "Paris La Defense Arena": (48.8956, 2.2290),
    "Pierre Mauroy Stadium": (50.6119, 3.1305),
    "Pont Alexandre III": (48.8637, 2.3135),
    "Porte de La Chapelle Arena": (48.8984, 2.3598),
    "Stade Roland-Garros": (48.8470, 2.2490),
    "Saint-Quentin-en-Yvelines BMX Stadium": (48.7835, 2.0370),
    "Saint-Quentin-en-Yvelines Velodrome": (48.7872, 2.0350),
    "South Paris Arena": (48.8321, 2.2878),
    "Stade de France": (48.9245, 2.3601),
    "Teahupo'o, Tahiti": (-17.8470, -149.2616),
    "Trocadéro": (48.8616, 2.2893),
    "Vaires-sur-Marne Nautical Stadium": (48.8620, 2.6340),
    "Yves-du-Manoir Stadium": (48.9310, 2.2490),
}
TAHITI = "Teahupo'o, Tahiti"
AREAS = {  # name: (centre, zoom)
    "Paris region": (dict(lat=48.86, lon=2.30), 9.0),
    "France": (dict(lat=46.7, lon=2.5), 4.6),
}

# Plotly renamed its map functions in version 5.24; support both.
_SCATTER = getattr(px, "scatter_map", None) or px.scatter_mapbox
_STYLE_KEY = "map_style" if hasattr(px, "scatter_map") else "mapbox_style"


@lru_cache(maxsize=1)
def _load():
    s = _csv("schedules")
    s["discipline"] = s["discipline"].astype(str).str.strip()
    s["venue"] = s["venue"].astype(str).str.strip()
    # keep the local clock time: the first 19 characters, without the UTC offset
    s["start_dt"] = pd.to_datetime(s["start_date"].astype(str).str[:19], errors="coerce")
    s["end_dt"] = pd.to_datetime(s["end_date"].astype(str).str[:19], errors="coerce")
    s["day_dt"] = pd.to_datetime(s["day"], errors="coerce")
    s["is_medal"] = pd.to_numeric(s["event_medal"], errors="coerce").fillna(0) > 0
    s = s.dropna(subset=["start_dt", "end_dt", "day_dt"]).reset_index(drop=True)

    v = _csv("venues")
    v["venue"] = v["venue"].astype(str).str.strip()
    v["sport_list"] = v["sports"].apply(lambda x: [i.strip() for i in as_list(x)])
    v["lat"] = v["venue"].map(lambda n: COORDS.get(n, (None, None))[0])
    v["lon"] = v["venue"].map(lambda n: COORDS.get(n, (None, None))[1])
    return s, v


def _select(sports):
    s, v = _load()
    sports = [x.strip() for x in (sports or [])]
    if sports:
        s = s[s["discipline"].isin(sports)]
    return s, v


def _venue_stats(s, v):
    g = s.groupby("venue").agg(sessions=("venue", "size"), first=("day_dt", "min"),
                               last=("day_dt", "max"))
    out = v.merge(g, left_on="venue", right_index=True, how="left")
    out["sessions"] = out["sessions"].fillna(0).astype(int)
    out["sports_txt"] = out["sport_list"].apply(", ".join)
    out["dates"] = [f"{a:%d %b} to {b:%d %b}" if pd.notna(a) else "n/a"
                    for a, b in zip(out["first"], out["last"])]
    return out


# --------------------------------------------------------------------------- charts
def sessions_per_day(s) -> go.Figure:
    if s.empty:
        return empty_fig("No sessions for this selection")
    d = (s.assign(kind=s["is_medal"].map({True: "Medal session", False: "Other session"}))
          .groupby(["day_dt", "kind"]).size().reset_index(name="sessions"))
    fig = px.bar(d, x="day_dt", y="sessions", color="kind", barmode="stack",
                 color_discrete_map={"Medal session": MEDAL_COLORS["Gold"], "Other session": "#9DB7DD"},
                 category_orders={"kind": ["Other session", "Medal session"]},
                 labels={"day_dt": "", "sessions": "Sessions", "kind": ""})
    fig.update_xaxes(tickformat="%d %b")
    return style(fig, "Sessions per day (medal sessions in gold)", height=380)


def discipline_timeline(s) -> go.Figure:
    if s.empty:
        return empty_fig("No sessions for this selection")
    g = (s.groupby("discipline")
          .agg(start=("start_dt", "min"), end=("end_dt", "max"),
               sessions=("discipline", "size"), medal_sessions=("is_medal", "sum"))
          .reset_index().sort_values("start"))
    fig = px.timeline(g, x_start="start", x_end="end", y="discipline", color="medal_sessions",
                      color_continuous_scale="Blues",
                      hover_data={"sessions": True, "medal_sessions": True},
                      labels={"discipline": "", "medal_sessions": "Medal sessions"})
    fig.update_yaxes(autorange="reversed", categoryorder="array",
                     categoryarray=g["discipline"].tolist())
    fig.update_xaxes(tickformat="%d %b", title=None)
    return style(fig, "When each sport is played (colour = number of medal sessions)",
                 height=max(380, 20 * len(g) + 140))


def venue_map(out, area) -> go.Figure:
    d = out.dropna(subset=["lat", "lon"])
    d = d[d["venue"] != TAHITI].copy()
    if area == "Paris region":
        d = d[d["lat"].between(48.6, 49.1) & d["lon"].between(1.8, 2.7)]
    if d.empty:
        return empty_fig("No venue for this selection in this area", height=560)
    d["bubble"] = d["sessions"].clip(lower=5)
    center, zoom = AREAS.get(area, AREAS["Paris region"])
    fig = _SCATTER(d, lat="lat", lon="lon", size="bubble", hover_name="venue",
                   hover_data={"sports_txt": True, "sessions": True, "dates": True,
                               "lat": False, "lon": False, "bubble": False},
                   labels={"sports_txt": "Sports", "sessions": "Sessions", "dates": "Dates"},
                   color_discrete_sequence=[ACCENT], size_max=26, zoom=zoom, center=center)
    fig.update_layout(**{_STYLE_KEY: "open-street-map"})
    return style(fig, "Paris 2024 venues (bubble size = number of sessions)", height=560)


def venue_table(out) -> pd.DataFrame:
    t = out.sort_values(["sessions", "venue"], ascending=[False, True])
    return t[["venue", "sports_txt", "sessions", "dates"]].rename(
        columns={"venue": "Venue", "sports_txt": "Sports", "sessions": "Sessions", "dates": "Dates"})


# --------------------------------------------------------------------------- layout
def update(countries, sports, medal_types, area):
    """Only the sport filter applies: the schedule has no countries or medal winners."""
    s, v = _select(sports)
    out = _venue_stats(s, v)
    if sports:
        out = out[out["sessions"] > 0]
    return sessions_per_day(s), discipline_timeline(s), venue_map(out, area), venue_table(out)


def build(filters):
    gr.Markdown("### Schedule and venues\n"
                "The sport filter applies here; the country and medal filters do not.")
    bars = gr.Plot(show_label=False)
    gantt = gr.Plot(show_label=False)
    gr.Markdown("### Where it happens")
    area = gr.Radio(list(AREAS), value="Paris region", label="Map area")
    world = gr.Plot(show_label=False)
    gr.Markdown("Teahupo'o (surfing, Tahiti) is too far away to appear on the map.")
    table = gr.Dataframe(interactive=False, wrap=True, label="Venues")

    inputs = [*filters, area]
    outputs = [bars, gantt, world, table]
    area.change(update, inputs, outputs, show_progress="hidden")
    return [(update, inputs, outputs)]


if __name__ == "__main__":
    s, v = _load()
    print("sessions:", len(s), "| days:", s["day_dt"].nunique(), "| sports:", s["discipline"].nunique(),
          "| medal sessions:", int(s["is_medal"].sum()))
    out = _venue_stats(s, v)
    print("venues:", len(v), "| without coordinates:", list(v.loc[v["lat"].isna(), "venue"]))
    print("venues with no session in schedules.csv:", list(out.loc[out["sessions"] == 0, "venue"]))
    print("venue names in schedules but not in venues.csv:", sorted(set(s["venue"]) - set(v["venue"]))[:15])
    from src.filters import sport_choices
    print("sports in athletes but not in schedules:", sorted(set(sport_choices()) - set(s["discipline"])))