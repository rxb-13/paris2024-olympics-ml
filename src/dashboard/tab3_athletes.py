"""Tab 3: athlete search, profile card, age violin / box plots and gender charts."""
import html

import gradio as gr
import plotly.express as px
import plotly.graph_objects as go

from src.charts import ACCENT, GENDER_COLORS, MEDAL_COLORS, empty_fig, style
from src.filters import apply_filters, get_data

AVATAR_COLORS = ["#2E6FBD", "#E8871E", "#2A9D8F", "#8E5BB5", "#C44569", "#5B8C2A", "#B5651D", "#3D5A80"]
MUTED = "color:var(--body-text-color-subdued);"
GENDER_ORDER = ["Female", "Male", "Other"]
MAX_RESULTS = 100


# --------------------------------------------------------------------------- profile card
def _initials(name: str) -> str:
    parts = [p for p in str(name).split() if p]
    if not parts:
        return "?"
    return (parts[0][0] + parts[-1][0]).upper() if len(parts) > 1 else parts[0][:2].upper()


def _avatar(name: str, country_code: str) -> str:
    colour = AVATAR_COLORS[sum(map(ord, str(country_code))) % len(AVATAR_COLORS)]
    return (f'<div style="width:92px;height:92px;border-radius:50%;background:{colour};color:white;'
            f'display:flex;align-items:center;justify-content:center;font-size:32px;font-weight:700;'
            f'flex:none;">{html.escape(_initials(name))}</div>')


def _val(v, unit: str = "") -> str:
    if v is None or (isinstance(v, float) and v != v) or v == "":
        return "–"
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return html.escape(f"{v}{unit}")


def _field(label: str, value: str) -> str:
    return (f'<div><div style="font-size:12px;{MUTED}">{label}</div>'
            f'<div style="font-size:15px;color:var(--body-text-color);">{value}</div></div>')


def athlete_card(code) -> str:
    box = ("background:var(--block-background-fill);border:1px solid var(--border-color-primary);"
           "border-radius:14px;padding:20px;")
    if not code:
        return f'<div style="{box}{MUTED}">Search for an athlete above to see the profile card.</div>'
    d = get_data()
    row = d.athletes[d.athletes["code"] == int(code)]
    if row.empty:
        return f'<div style="{box}{MUTED}">Athlete not found.</div>'
    r = row.iloc[0]

    events = r["events_list"]
    events_txt = ", ".join(events[:4]) + (f" (+{len(events) - 4} more)" if len(events) > 4 else "")
    coach = r["coach"] if isinstance(r["coach"], str) and r["coach"].strip() else None

    medals = d.athlete_medals[d.athlete_medals["code_athlete"] == int(code)]
    if medals.empty:
        medal_html = f'<span style="{MUTED}">No medal</span>'
    else:
        medal_html = "".join(
            f'<div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
            f'background:{MEDAL_COLORS[m.medal]};margin-right:8px;"></span>'
            f'<b>{m.medal}</b> · {html.escape(str(m.event))}</div>'
            for m in medals.itertuples())

    fields = "".join([
        _field("Country (NOC)", f'{_val(r["country"])} ({_val(r["country_code"])})'),
        _field("Gender", _val(r["gender"])),
        _field("Age at the Games", _val(r["age"])),
        _field("Height", _val(r["height"], " cm")),
        _field("Weight", _val(r["weight"], " kg")),
        _field("Coach", _val(coach)),
        _field("Disciplines", _val(", ".join(r["sports"]))),
        _field("Events", _val(events_txt)),
        _field("Birth place", _val(r["birth_place"])),
        _field("Medals", medal_html),
    ])
    return (f'<div style="{box}display:flex;gap:20px;align-items:flex-start;flex-wrap:wrap;">'
            f'{_avatar(r["name"], r["country_code"])}'
            f'<div style="flex:1;min-width:260px;">'
            f'<div style="font-size:24px;font-weight:700;color:var(--body-text-color);margin-bottom:12px;">'
            f'{html.escape(str(r["name"]))}</div>'
            f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px 20px;">'
            f"{fields}</div></div></div>")


# --------------------------------------------------------------------------- search
def search(query, countries, sports, medal_types):
    """Refresh the dropdown with athletes matching the name search AND the global filters."""
    from src.filters import strip_accents
    f = apply_filters(countries, sports, medal_types)
    a = f.athletes
    q = strip_accents((query or "").strip()).lower()
    if q:
        a = a[a["name_search"].str.contains(q, regex=False, na=False)]
    medallist_codes = set(get_data().athlete_medals["code_athlete"])
    a = (a.assign(_medal=a["code"].isin(medallist_codes))
          .sort_values(["_medal", "name"], ascending=[False, True]).head(MAX_RESULTS))
    choices = [(f'{n} · {c} · {s}', str(code))
               for n, c, s, code in zip(a["name"], a["country_code"], a["main_sport"], a["code"])]
    return gr.Dropdown(choices=choices, value=choices[0][1] if choices else None)


# --------------------------------------------------------------------------- charts
def _ages(f):
    return f.athletes.dropna(subset=["age"])


def age_violin(f) -> go.Figure:
    df = _ages(f)
    if df.empty:
        return empty_fig("No athletes for this selection")
    order = [g for g in GENDER_ORDER if g in set(df["gender_std"])]
    fig = px.violin(df, x="gender_std", y="age", color="gender_std", box=True, points=False,
                    color_discrete_map=GENDER_COLORS, category_orders={"gender_std": order},
                    labels={"gender_std": "", "age": "Age at the start of the Games (years)"})
    fig.update_layout(showlegend=False)
    return style(fig, "Age distribution by gender")


def age_by_sport(f) -> go.Figure:
    df = _ages(f)
    m = f.athlete_sports.merge(df[["code", "age"]], on="code")
    if m.empty:
        return empty_fig("No athletes for this selection")
    top = m.groupby("sport").size().nlargest(10).index.tolist()
    fig = px.box(m[m["sport"].isin(top)], x="sport", y="age", category_orders={"sport": top},
                 color_discrete_sequence=[ACCENT],
                 labels={"sport": "", "age": "Age (years)"})
    fig.update_xaxes(tickangle=-30)
    return style(fig, "Age by sport (10 largest)")


def gender_donut(f) -> go.Figure:
    counts = f.athletes["gender_std"].value_counts()
    labels = [g for g in GENDER_ORDER if counts.get(g, 0) > 0]
    if not labels:
        return empty_fig("No athletes for this selection")
    fig = go.Figure(go.Pie(
        labels=labels, values=[int(counts[g]) for g in labels], hole=0.58, sort=False,
        marker=dict(colors=[GENDER_COLORS[g] for g in labels], line=dict(color="white", width=2)),
        textinfo="label+percent", hovertemplate="%{label}: %{value:,} athletes<extra></extra>"))
    fig.add_annotation(text=f"<b>{int(counts.sum()):,}</b><br>athletes", x=0.5, y=0.5,
                       showarrow=False, font=dict(size=18))
    fig.update_layout(showlegend=False)
    return style(fig, "Gender distribution")


def gender_by_sport(f) -> go.Figure:
    m = f.athlete_sports.merge(f.athletes[["code", "gender_std"]], on="code")
    if m.empty:
        return empty_fig("No athletes for this selection")
    top = m.groupby("sport").size().nlargest(12).index.tolist()
    cnt = m[m["sport"].isin(top)].groupby(["sport", "gender_std"]).size().reset_index(name="athletes")
    fig = px.bar(cnt, y="sport", x="athletes", color="gender_std", orientation="h",
                 color_discrete_map=GENDER_COLORS,
                 category_orders={"gender_std": GENDER_ORDER},
                 labels={"sport": "", "athletes": "Share of athletes (%)", "gender_std": ""})
    fig.update_layout(barmode="stack", barnorm="percent")  # 100% stacked: share, not counts
    fig.update_yaxes(categoryorder="array", categoryarray=top, autorange="reversed")
    fig.update_xaxes(title=None, ticksuffix="%")  # share of athletes; no title, it would hit the legend
    return style(fig, "Gender share by sport (12 largest)")


def update_charts(countries, sports, medal_types):
    f = apply_filters(countries, sports, medal_types)
    return age_violin(f), age_by_sport(f), gender_donut(f), gender_by_sport(f)


# --------------------------------------------------------------------------- layout
def build(filters):
    gr.Markdown("### Athlete profile")
    with gr.Row():
        search_box = gr.Textbox(label="Search athlete by name", placeholder="e.g. Marchand, Biles, Duplantis",
                                scale=2)
        athlete_dd = gr.Dropdown(label=f"Matching athletes (up to {MAX_RESULTS}, medallists first)",
                                 choices=[], filterable=True, scale=3)
    card = gr.HTML(athlete_card(None))

    gr.Markdown("### Athlete statistics")
    with gr.Row():
        violin = gr.Plot(show_label=False)
        box = gr.Plot(show_label=False)
    with gr.Row():
        donut = gr.Plot(show_label=False)
        by_sport = gr.Plot(show_label=False)

    # local events of this tab
    search_box.change(search, [search_box, *filters], athlete_dd, trigger_mode="always_last",
                      show_progress="hidden")
    athlete_dd.change(athlete_card, athlete_dd, card, show_progress="hidden")

    # (fn, inputs, outputs): app.py runs these on load and on every global-filter change
    return [(update_charts, list(filters), [violin, box, donut, by_sport]),
            (search, [search_box, *filters], [athlete_dd])]
