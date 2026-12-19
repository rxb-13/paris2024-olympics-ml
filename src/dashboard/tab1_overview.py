"""Tab 1: Overview and high-level KPIs (KPI cards, medal donut, Top 10 standings)."""
import gradio as gr
import plotly.graph_objects as go

from src.charts import MEDAL_COLORS, empty_fig, style
from src.filters import MEDAL_TYPES, apply_filters

CARD = ("background:var(--block-background-fill);border:1px solid var(--border-color-primary);"
        "border-radius:12px;padding:16px 18px;")


def kpi_html(f) -> str:
    items = [("Athletes", f.n_athletes), ("Countries", f.n_countries), ("Sports", f.n_sports),
             ("Medals", f.n_medals), ("Events", f.n_events)]
    cards = "".join(
        f'<div style="{CARD}">'
        f'<div style="font-size:30px;font-weight:700;line-height:1.1;color:var(--body-text-color);">{v:,}</div>'
        f'<div style="font-size:13px;margin-top:4px;color:var(--body-text-color-subdued);">{label}</div>'
        f"</div>"
        for label, v in items)
    note = ""
    if set(f.medal_types) != set(MEDAL_TYPES):
        note = ('<div style="font-size:12px;margin-top:8px;color:var(--body-text-color-subdued);">'
                "Medal filter is active: athletes are limited to medallists of the ticked medal types.</div>")
    return (f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;">'
            f"{cards}</div>{note}")


def medal_donut(f) -> go.Figure:
    counts = f.medals["medal"].value_counts()
    labels = [m for m in MEDAL_TYPES if counts.get(m, 0) > 0]
    if not labels:
        return empty_fig("No medals for this selection")
    values = [int(counts[m]) for m in labels]
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.58, sort=False,
        marker=dict(colors=[MEDAL_COLORS[m] for m in labels], line=dict(color="white", width=2)),
        textinfo="label+value", hovertemplate="%{label}: %{value} (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{sum(values):,}</b><br>medals", x=0.5, y=0.5, showarrow=False,
                       font=dict(size=18))
    fig.update_layout(showlegend=False)
    return style(fig, "Medal distribution")


def top10_bar(f) -> go.Figure:
    if f.medals.empty:
        return empty_fig("No medals for this selection")
    t = (f.medals.groupby(["country_code", "country", "medal"]).size()
         .unstack("medal", fill_value=0).reset_index())
    for m in MEDAL_TYPES:
        if m not in t.columns:
            t[m] = 0
    t["Total"] = t[MEDAL_TYPES].sum(axis=1)
    # Official order: gold first, then silver, then bronze.
    t = t.sort_values(["Gold", "Silver", "Bronze", "Total"], ascending=False).head(10)

    fig = go.Figure()
    for m in MEDAL_TYPES:
        fig.add_bar(y=t["country"], x=t[m], name=m, orientation="h", marker_color=MEDAL_COLORS[m],
                    hovertemplate="%{y}: %{x} " + m.lower() + "<extra></extra>")
    for country, total in zip(t["country"], t["Total"]):
        fig.add_annotation(x=total, y=country, text=f"<b>{int(total)}</b>", showarrow=False,
                           xanchor="left", xshift=6)
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(rangemode="tozero")  # no axis title: it would collide with the legend
    return style(fig, "Top 10 by medals (gold first)")


def update(countries, sports, medal_types):
    f = apply_filters(countries, sports, medal_types)
    return kpi_html(f), medal_donut(f), top10_bar(f)


def build(filters):
    kpis = gr.HTML()
    with gr.Row():
        donut = gr.Plot(show_label=False)
        bar = gr.Plot(show_label=False)
    return [(update, list(filters), [kpis, donut, bar])]
