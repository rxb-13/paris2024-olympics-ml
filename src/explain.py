from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import shap

from src.charts import style

TOP = 8
TOWARDS, AWAY = "#2E6FBD", "#E8871E"
NUMERIC = ("num_athletes", "num_coaches")
_CACHE: dict = {}


def _dense(x):
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def _medal_class(values):
    """SHAP values of the 'medal' class as a 2-D array."""
    if isinstance(values, list):
        return np.asarray(values[-1])
    values = np.asarray(values)
    return values[:, :, -1] if values.ndim == 3 else values


def _explainer(est):
    if id(est) not in _CACHE:
        _CACHE[id(est)] = shap.TreeExplainer(est)
    return _CACHE[id(est)]


GENDERS = {"M": "men", "W": "women", "X": "mixed", "O": "open"}


def _label(name, x):
    if name in NUMERIC:
        return f"{'Team size' if name == 'num_athletes' else 'Coaches'} = {x:g}"
    for prefix, kind in (("country_code_", "Country"), ("discipline_", "Sport"),
                         ("team_gender_", "Team gender")):
        if name.startswith(prefix):
            value = name[len(prefix):]
            if value == "infrequent_sklearn":
                value = "rare country group"
            elif kind == "Team gender":
                value = GENDERS.get(value, value)
            return f"{kind}: {value}" if x else f"{kind}: not {value}"
    return name if x else f"not {name}"


def explain_prediction(pipeline, row) -> go.Figure:
    pre, est = pipeline[:-1], pipeline[-1]
    X = _dense(pre.transform(row))
    names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
    values = _medal_class(_explainer(est).shap_values(X))[0]

    top = np.argsort(-np.abs(values))[:TOP]
    top = top[np.argsort(np.abs(values[top]))]  # biggest bar at the top of the chart
    fig = go.Figure(go.Bar(
        x=values[top], y=[_label(names[i], X[0, i]) for i in top], orientation="h",
        marker_color=[TOWARDS if values[i] > 0 else AWAY for i in top],
        hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    fig.update_xaxes(title="Push on the model score: right = towards a medal, left = away", zeroline=True)
    fig.update_layout(showlegend=False)
    return style(fig, "Why this prediction? Top features for this team", height=360)