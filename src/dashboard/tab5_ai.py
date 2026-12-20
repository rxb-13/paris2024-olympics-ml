from __future__ import annotations

import html
import importlib
import time
from functools import lru_cache

import gradio as gr
import pandas as pd

from src.charts import empty_fig
from src.data_utils import build_team_table
from src.features import FEATURES, NUM
from src.filters import country_choices
from src.model_loader import load_model

GENDER_LABELS = {"M": "Men", "W": "Women", "X": "Mixed", "O": "Open"}
BOX = ("background:var(--block-background-fill);border:1px solid var(--border-color-primary);"
       "border-radius:12px;padding:16px 18px;")
MUTED = "color:var(--body-text-color-subdued);"


# --------------------------------------------------------------------------- options from the data
@lru_cache(maxsize=1)
def _options() -> dict:
    t = build_team_table()
    names = dict(country_choices())  # label -> code
    code_to_label = {code: label for label, code in names.items()}
    countries = sorted({(code_to_label.get(c, str(c)), c) for c in t["country_code"].dropna().unique()})
    return {
        "genders": [(GENDER_LABELS.get(g, str(g)), g) for g in sorted(t["team_gender"].dropna().unique(), key=lambda g: "MWXO".find(str(g)))],
        "disciplines": sorted(t["discipline"].dropna().unique()),
        "countries": countries,
        "pairs": set(zip(t["country_code"], t["discipline"])),
        "base_rate": float(t["won_medal"].mean()),
        "n_teams": len(t),
        "ranges": {c: (int(t[c].min()), int(t[c].max()), int(t[c].median())) for c in NUM},
    }


def _optional(module: str, name: str):
    """A teammate's function if it exists yet, else None (never crashes the tab)."""
    try:
        return getattr(importlib.import_module(module), name, None)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- prediction
def _verdict_html(score, thr, source, version, pair_seen, base_rate) -> str:
    likely = score >= thr
    head = "Likely to win a medal" if likely else "Unlikely to win a medal"
    mark = "▲" if likely else "▼"
    notes = [
        f"The score <b>{score:.1%}</b> is {'above' if likely else 'below'} the decision threshold "
        f"<b>{thr:.0%}</b> (the cut-off with the best F1 score in cross-validation).",
        f"In the Paris 2024 data, <b>{base_rate:.0%}</b> of teams won a medal.",
        "The model is trained with class weights, so read the score as a ranking, not as a literal chance.",
    ]
    if not pair_seen:
        notes.append("<b>Note:</b> no team from this country entered this discipline in the data, "
                     "so the score relies on country and discipline effects learned separately.")
    src = f"Model: {html.escape(source)}" + (f" · version {html.escape(str(version))}" if version else "")
    return (f'<div style="{BOX}">'
            f'<div style="font-size:22px;font-weight:700;color:var(--body-text-color);">{mark} {head}</div>'
            f'<div style="font-size:15px;margin:6px 0 10px;color:var(--body-text-color);">'
            f'Medal score: <b>{score:.1%}</b></div>'
            f'<ul style="margin:0 0 10px 18px;padding:0;font-size:13px;{MUTED}">'
            + "".join(f"<li>{n}</li>" for n in notes) + "</ul>"
            f'<div style="font-size:12px;{MUTED}">{src}</div></div>')


def _message(text: str) -> str:
    return f'<div style="{BOX}{MUTED}">{html.escape(text)}</div>'


def predict(gender, discipline, country, n_athletes, n_coaches):
    if not gender or not discipline or not country:
        return None, _message("Choose a team gender, a discipline and a country, then press Predict."), \
            empty_fig("Make a prediction to see the explanation"), None
    t_start = time.perf_counter()
    try:
        model = load_model()
    except Exception as e:  # noqa: BLE001
        return None, _message(f"The model could not be loaded: {e}"), empty_fig("No model loaded"), None

    row = pd.DataFrame([{"team_gender": gender, "discipline": discipline, "country_code": country,
                         "num_athletes": float(n_athletes), "num_coaches": float(n_coaches)}])[FEATURES]
    score = float(model.pipeline.predict_proba(row)[0, 1])
    latency_ms = (time.perf_counter() - t_start) * 1000
    opts = _options()
    label = "medal" if score >= model.threshold else "no medal"
    verdict = _verdict_html(score, model.threshold, model.source, model.version,
                            (country, discipline) in opts["pairs"], opts["base_rate"])

    # teammate hook: SHAP explanation
    explain = _optional("src.explain", "explain_prediction")
    if explain is None:
        fig = empty_fig("SHAP explanation: not connected yet (src/explain.py)")
    else:
        try:
            fig = explain(model.pipeline, row)
        except Exception as e:  # noqa: BLE001
            fig = empty_fig(f"Explanation failed: {type(e).__name__}")

    # teammate hook: log the prediction to W&B
    pred_id = None
    log = _optional("src.monitoring", "log_prediction")
    if log is not None:
        try:
            pred_id = log(row.iloc[0].to_dict(), score, label, latency_ms)
        except Exception as e:  # noqa: BLE001
            print("log_prediction failed:", e)

    return {"Medal": score, "No medal": 1 - score}, verdict, fig, {"id": pred_id, "logged": log is not None}


def send_feedback(state, thumbs_up: bool) -> str:
    if not state:
        return "Make a prediction first, then rate it."
    fn = _optional("src.monitoring", "log_feedback")
    if fn is None:
        return "Feedback logging is not connected yet (src/monitoring.py)."
    try:
        fn(state.get("id"), thumbs_up)
    except Exception as e:  # noqa: BLE001
        return f"Feedback could not be logged: {type(e).__name__}"
    return "Thanks, your feedback was recorded."


# --------------------------------------------------------------------------- layout
def build(filters=None):
    o = _options()
    lo_a, hi_a, mid_a = o["ranges"]["num_athletes"]
    lo_c, hi_c, mid_c = o["ranges"]["num_coaches"]

    gr.Markdown("### Dream Team medal predictor\n"
                f"Describe a team and the model estimates whether it wins a medal. It was trained on "
                f"{o['n_teams']:,} Paris 2024 teams. It is the tuned Gradient Boosting model "
                "registered in W&B (alias `production`); the app loads an exported copy of it. "
                "The global filters do not apply here.")
    with gr.Row():
        with gr.Column(scale=1):
            gender = gr.Radio(o["genders"], value=o["genders"][0][1], label="Team gender")
            discipline = gr.Dropdown(o["disciplines"], value=None, label="Discipline", filterable=True)
            country = gr.Dropdown(o["countries"], value=None, label="Country (NOC)", filterable=True)
            n_athletes = gr.Slider(lo_a, hi_a, value=mid_a, step=1, label="Number of athletes in the team")
            n_coaches = gr.Slider(lo_c, hi_c, value=mid_c, step=1, label="Number of coaches")
            go = gr.Button("Predict", variant="primary")
        with gr.Column(scale=1):
            label = gr.Label(label="Medal score", num_top_classes=2)
            verdict = gr.HTML(_message("Choose a team and press Predict."))
    explanation = gr.Plot(label="Why this prediction? (SHAP)", show_label=True)
    with gr.Row():
        up = gr.Button("👍 Useful", size="sm")
        down = gr.Button("👎 Not useful", size="sm")
        fb_status = gr.Markdown()
    state = gr.State(None)

    inputs = [gender, discipline, country, n_athletes, n_coaches]
    go.click(predict, inputs, [label, verdict, explanation, state])
    up.click(lambda s: send_feedback(s, True), state, fb_status)
    down.click(lambda s: send_feedback(s, False), state, fb_status)
    return []  # nothing to refresh when the global filters change
