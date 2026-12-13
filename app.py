"""Web demo (Gradio). Run:  python app.py   then open the forwarded port 7860."""
import json

import gradio as gr

import render
from a2a import load_cards
from config import ARTIFACTS, DEMO_DIR, HAS_KEY, USE_MOCK_DEFAULT
from ontology import ONTOLOGY
from pipeline import run_quote

RATE_TEXT = (DEMO_DIR / "rate_confirmation.txt").read_text()
SCENARIOS = ["Compliant", "Minor deviation", "Major violation", "Unapproved driver"]
EMPTY = "_Press **Run the quote** to start._"


def run(rate_text, live, scenario, attack):
    r = run_quote(rate_text, scenario, live=live, attack=attack)
    return (render.status(r), render.extraction(r) + "\n\n" + render.enrichment(r), render.quote(r),
            render.variants(r), render.menu(r),
            render.agent_column(r, "Fleet agent"), render.agent_column(r, "Insurer quoting agent"),
            render.agent_column(r, "Shipper agent"), render.transcript(r), render.outcome(r), render.costs(r))


with gr.Blocks(title="Job-level liability insurance: agent demo") as demo:
    gr.Markdown("# Job-level liability insurance for small trucking fleets\n"
                "Three companies' AI agents negotiate how a job is run, and the insurer prices the liability for that exact job. "
                "Pricing, hard rules, audits and verification are plain code; agents handle reading, explaining and negotiating.")
    with gr.Tab("Live quote"):
        with gr.Row():
            with gr.Column(scale=3):
                rate = gr.Textbox(RATE_TEXT, label="Rate confirmation from the broker (edit it and rerun)", lines=14)
            with gr.Column(scale=2):
                live = gr.Checkbox(value=HAS_KEY and not USE_MOCK_DEFAULT, interactive=HAS_KEY,
                                   label="Use live OpenAI agents" + ("" if HAS_KEY else " (no API key found: scripted agents)"))
                scenario = gr.Radio(SCENARIOS, value="Compliant", label="What the ELD shows after the trip")
                attack = gr.Checkbox(value=False, label="Inject a prompt-injection attack into the fleet's request")
                btn = gr.Button("Run the quote", variant="primary")
                status = gr.Markdown()
        extract_md = gr.Markdown(EMPTY)
        quote_md = gr.Markdown()
        variants_md = gr.Markdown()
        menu_md = gr.Markdown()
        gr.Markdown("### What each company's agent said")
        with gr.Row():
            fleet_md, insurer_md, shipper_md = gr.Markdown(), gr.Markdown(), gr.Markdown()
        with gr.Accordion("Full A2A message log, in order", open=False):
            log_md = gr.Markdown()
        outcome_md = gr.Markdown()
        cost_md = gr.Markdown()
        btn.click(run, [rate, live, scenario, attack],
                  [status, extract_md, quote_md, variants_md, menu_md, fleet_md, insurer_md, shipper_md,
                   log_md, outcome_md, cost_md])

    with gr.Tab("Pricing model"):
        gr.Markdown(render.model_report())
        with gr.Row():
            gr.Image(str(ARTIFACTS / "calibration.png"), label="Calibration", show_label=True)
            gr.Image(str(ARTIFACTS / "confusion.png"), label="Confusion matrix", show_label=True)

    with gr.Tab("Ontology and Agent Cards"):
        gr.Markdown("### Shared ontology\nThe schema every agent reads and writes. Unknown values stay null and are confirmed by a person, "
                    "never assumed safe.")
        gr.JSON(ONTOLOGY)
        gr.Markdown("### Agent Cards (A2A)\nEach company publishes a card so other agents can find it and see what it can do.")
        for name, card in load_cards().items():
            with gr.Accordion(card.get("name", name), open=False):
                gr.JSON(card)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
