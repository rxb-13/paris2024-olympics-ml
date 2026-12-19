"""Shared look and feel for every Plotly chart in the dashboard.

Tab-specific figures live in src/dashboard/tabN_*.py. Put anything that more than
one tab needs (colours, base layout, an empty-state figure) here.
"""
import plotly.graph_objects as go

# Medal colours are semantic (gold is gold), so they are labelled directly on the charts too.
MEDAL_COLORS = {"Gold": "#C9A227", "Silver": "#9AA0A6", "Bronze": "#B87333"}
# Orange / blue stay distinguishable for the common kinds of colour blindness.
GENDER_COLORS = {"Female": "#E8871E", "Male": "#2E6FBD", "Other": "#8E8E93"}
ACCENT = "#2E6FBD"


def _has_legend(fig):
    if fig.layout.showlegend is False:
        return False
    return sum(1 for t in fig.data if t.showlegend is not False) > 1


def style(fig: go.Figure, title: str | None = None, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title=dict(text=title, x=0.02, xanchor="left", font=dict(size=16)) if title else None,
        height=height,
        margin=dict(l=10, r=10, t=56 if title else 20,
                    b=90 if _has_legend(fig) else 10),
        font=dict(size=13),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5,
                    traceorder="normal"),
    )
    return fig


def empty_fig(message: str = "No data for this selection", height: int = 380) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=15, color="#777"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, height=height)
