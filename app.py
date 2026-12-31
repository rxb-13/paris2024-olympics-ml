import gradio as gr
import os

from src.dashboard import tab1_overview, tab2_countries, tab3_athletes, tab4_schedule,tab5_ai
from src.filters import MEDAL_TYPES, country_choices, sport_choices

with gr.Blocks(title="Paris 2024 Olympics Explorer") as demo:
    gr.Markdown("# Paris 2024 Olympics Explorer\n"
                "Pick countries, sports and medal types: every tab updates.")

    with gr.Row():
        f_country = gr.Dropdown(choices=country_choices(), multiselect=True, value=[],
                                label="Country (NOC)", info="Empty = all countries", scale=2)
        f_sport = gr.Dropdown(choices=sport_choices(), multiselect=True, value=[],
                              label="Sport", info="Empty = all sports", scale=2)
        f_medal = gr.CheckboxGroup(choices=MEDAL_TYPES, value=MEDAL_TYPES, label="Medal type", scale=1)

    filters = [f_country, f_sport, f_medal]
    wiring = []

    with gr.Tabs():
        with gr.Tab("Overview"):
            wiring += tab1_overview.build(filters)
        with gr.Tab("Global & continental"):
            wiring += tab2_countries.build(filters)
        with gr.Tab("Athletes"):
            wiring += tab3_athletes.build(filters)
        with gr.Tab("Arena & schedule"):
            wiring += tab4_schedule.build(filters)
        with gr.Tab("AI predictor"):
            wiring += tab5_ai.build(filters)

    # One wiring loop for every tab: run on page load and whenever a global filter changes.
    for fn, inputs, outputs in wiring:
        demo.load(fn, inputs, outputs)
        for f in filters:
            f.change(fn, inputs, outputs, show_progress="hidden", trigger_mode="always_last")

if __name__ == "__main__":
    try:
        from src.model_loader import load_model
        load_model()
    except Exception as e:
        print("model warm-up failed:", e)
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
    )
