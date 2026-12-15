"""Web demo: read a disaster report, ask for a photo only when it helps, then check the photo.

Usage, from the repository folder with the project venv (PowerShell or cmd):
    .venv\Scripts\python.exe app\app.py
Loading takes about 30 seconds; then the page opens in the browser at http://127.0.0.1:7860.
The first start also downloads CLIP (about 600 MB). Press Ctrl+C in the terminal to stop it.

CLIP runs on the CPU, where one report takes about 20 to 80 ms. A laptop GPU that has gone to
sleep between two reports needs about half a second to wake up, so it is not used by default;
set ASKPHOTO_DEVICE=cuda to use it anyway. On a Hugging Face ZeroGPU Space, CLIP also runs on the
CPU, so that visitors do not use up their small daily GPU quota; with ASKPHOTO_DEVICE=cuda, a
shared GPU is lent to each report instead. This is a research demo. It must not be used for real
emergencies.
"""

# Printed before the slow imports, so the terminal does not look stuck while the models load.
print("AskPhoto demo: starting. Loading the models takes about 30 seconds "
      "(the first start also downloads CLIP, about 600 MB).", flush=True)

import warnings

# Known, harmless warnings from the libraries; hidden so that the terminal stays readable.
warnings.filterwarnings("ignore", message=".*clean_up_tokenization_spaces")
warnings.filterwarnings("ignore", message=".*not compiled with flash attention")
warnings.filterwarnings("ignore", message=r"The '\w+' parameter in the Blocks constructor will be removed")
warnings.filterwarnings("ignore", message="Setting 'api_name=False' in event listeners will be removed")

import html
import os
import sys
import time
from functools import partial
from pathlib import Path

# Use the askphoto package next to this folder, so that a plain copy of the repository (such as
# the Hugging Face Space) works without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# On a Hugging Face ZeroGPU Space, a GPU exists only inside functions marked with spaces.GPU.
# The spaces package is imported before PyTorch, as ZeroGPU asks.
ON_ZEROGPU = os.environ.get("SPACES_ZERO_GPU", "").lower() in {"1", "true"}
if ON_ZEROGPU:
    import spaces

import gradio as gr
from PIL import Image

from askphoto.corruptions import clip_view
from askphoto.data import clean_text
from askphoto.demo import assess_photo, assess_text, load_demo_model
from askphoto.features import embed_image_batch, embed_texts, load_clip
from askphoto.quality import sharpness
from views import CHART_SCRIPT, VIEW_CSS, load_results, problem_view, results_view

DEVICE = os.environ.get("ASKPHOTO_DEVICE", "cpu")
USE_ZEROGPU = ON_ZEROGPU and DEVICE == "cuda"
DEVICE_NAME = "shared GPU (ZeroGPU)" if USE_ZEROGPU else ("GPU" if DEVICE == "cuda" else "CPU")
BUNDLE = load_demo_model()
CLIP_MODEL, PROCESSOR = load_clip(DEVICE)


def gpu(function):
    """Lend a ZeroGPU GPU to the function while it runs, if the Space uses one; else change nothing."""
    return spaces.GPU(duration=10)(function) if USE_ZEROGPU else function


if ON_ZEROGPU and not USE_ZEROGPU:
    @spaces.GPU(duration=10)
    def unused_gpu_task() -> None:
        """A ZeroGPU Space must have a GPU function. CLIP runs on the CPU, so this one is never called."""


def warm_up() -> None:
    """Run every model once at start, so that the first report is as fast as the next ones."""
    text_X = embed_texts(["warm up"], CLIP_MODEL, PROCESSOR, DEVICE)
    image_X = embed_image_batch([Image.new("RGB", (224, 224))], CLIP_MODEL, PROCESSOR, DEVICE)
    assess_photo(BUNDLE, text_X, assess_text(BUNDLE, text_X)["text_probs"], image_X, [100.0])


if not USE_ZEROGPU:   # on ZeroGPU there is no GPU outside the marked functions
    warm_up()
print(f"AskPhoto demo: models loaded on the {DEVICE_NAME}.", flush=True)

TEAMS = {
    "affected_individuals": "Affected people: injured, dead, missing or found",
    "infrastructure_and_utility_damage": "Damage to buildings, roads, utilities or vehicles",
    "not_humanitarian": "Not a humanitarian report",
    "other_relevant_information": "Other relevant information",
    "rescue_volunteering_or_donation_effort": "Rescue, volunteering or donations",
}

# Written for the demo; they are not taken from the dataset. The first two are clear, so no photo
# is needed; the last three are not, so the system asks for one.
EXAMPLES = [
    "Volunteers are collecting water and blankets at the community centre until 6 pm",
    "The bridge on Route 9 has collapsed and the road is closed to all traffic",
    "Hurricane update from our street tonight",
    "Our neighbourhood after last night's storm",
    "Many families lost their homes, donations of food and clothes are needed",
]

# Sample photos for trying the checks: public-domain photos and versions damaged on purpose
# (app/samples/CREDITS.md). Dataset photos are not shared, because they belong to their authors.
SAMPLE_PHOTO_DIR = Path(__file__).resolve().parent / "samples"
SAMPLE_PHOTOS = sorted(str(p) for p in SAMPLE_PHOTO_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

# The guided demo: five scenarios in the order of the story, each run with one click.
# (button label, report, sample photo or None, what to notice)
SCENARIOS = [
    ("Clear report: no photo needed", EXAMPLES[0], None,
     "The text is clear, so the reporter is not asked for a photo."),
    ("Unclear report: the photo decides", EXAMPLES[2], "1_storm_damage.jpg",
     "From the text alone the team is unsure; the photo moves the report to the damage team."),
    ("Blurred photo: quality check", EXAMPLES[2], "2_blurred.png",
     "The photo is too blurred to trust, so the text decides and the reporter is asked again."),
    ("Wrong photo: match check", EXAMPLES[2], "4_unrelated.jpg",
     "The photo shows something else, so it is not used."),
    ("Text and photo disagree: warning", EXAMPLES[4], "1_storm_damage.jpg",
     "The text points to affected people and the photo to damage, so the operator is asked to check."),
]
SCENARIOS = [s for s in SCENARIOS if s[2] is None or (SAMPLE_PHOTO_DIR / s[2]).exists()]

# ---------------------------------------------------------------------------------------------
# Look and feel: a triage console in uniform navy on form-paper grey. Hi-vis amber is kept for
# one thing only, the request for a photo. Barlow is based on road and traffic signs.
# ---------------------------------------------------------------------------------------------

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Semi+Condensed:wght@600;700&display=swap">
<script>{CHART}</script>
""".replace("{CHART}", CHART_SCRIPT)

THEME = gr.themes.Base(
    font=["Barlow", "ui-sans-serif", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_sm,
).set(
    body_background_fill="#EEF2F6",
    body_background_fill_dark="#0C1422",
    body_text_color="#17233B",
    body_text_color_dark="#E6ECF3",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#141F33",
    block_border_color="#D3DAE3",
    block_border_color_dark="#26344D",
    block_shadow="none",
    block_label_text_color="#56657A",
    block_label_text_color_dark="#94A3B8",
    input_background_fill="#FFFFFF",
    input_background_fill_dark="#0F192B",
    input_border_color="#C3CCD7",
    input_border_color_dark="#2C3B55",
    input_border_color_focus="#17233B",
    input_border_color_focus_dark="#E6ECF3",
    button_border_width="1px",
    button_primary_border_color="#17233B",
    button_primary_border_color_dark="#E6ECF3",
    button_primary_background_fill="#17233B",
    button_primary_background_fill_hover="#24365A",
    button_primary_background_fill_dark="#E6ECF3",
    button_primary_background_fill_hover_dark="#FFFFFF",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_dark="#17233B",
    button_secondary_background_fill="#FFFFFF",
    button_secondary_background_fill_hover="#E4EAF1",
    button_secondary_background_fill_dark="#141F33",
    button_secondary_background_fill_hover_dark="#1E2B44",
    button_secondary_border_color="#17233B",
    button_secondary_border_color_dark="#E6ECF3",
    button_secondary_text_color="#17233B",
    button_secondary_text_color_dark="#E6ECF3",
)

CSS = """
.gradio-container {
  --navy: #17233B; --ink: #17233B; --muted: #56657A; --panel: #FFFFFF; --rule: #D3DAE3;
  --track: #E3E8EE; --amber: #F5B700; --pass: #1E7B4F; --stop: #B42318;
  max-width: none !important; padding: 0 !important;
  font-variant-numeric: tabular-nums;
}
.dark .gradio-container, .gradio-container.dark {
  --ink: #E6ECF3; --muted: #94A3B8; --panel: #141F33; --rule: #26344D; --track: #24324A;
  --pass: #4CC38A; --stop: #F0796E;
}
footer { display: none !important; }
.gradio-container main.app { max-width: none !important; padding: 0 !important; }
.cond { font-family: "Barlow Semi Condensed", "Barlow", sans-serif; }

/* App bar */
#appbar { margin: 0; }
.appbar {
  background: var(--navy); color: #FFFFFF; border-bottom: 1px solid #0E1830;
  display: flex; align-items: center; justify-content: space-between; gap: 1rem;
  padding: 0.85rem max(1.5rem, calc((100% - 1400px) / 2 + 1.75rem));
}
.brand { display: flex; align-items: center; gap: 0.8rem; min-width: 0; }
.mark { position: relative; flex: none; width: 30px; height: 30px; border-radius: 7px; background: var(--amber); }
.mark::before { content: ""; position: absolute; left: 7px; top: 9px; width: 16px; height: 14px; border-radius: 3px; background: var(--navy); }
.mark::after { content: ""; position: absolute; left: 11px; top: 12px; width: 8px; height: 8px; border-radius: 50%; background: var(--amber); }
.brand .name { color: #FFFFFF !important; font-family: "Barlow Semi Condensed", sans-serif; font-weight: 700; font-size: 1.35rem; letter-spacing: 0.01em; }
.brand .rule { width: 1px; height: 1.4rem; background: rgba(255,255,255,0.25); }
.brand .title { color: #C9D3E0 !important; font-size: 1rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pill { flex: none; border: 1px solid rgba(245,183,0,0.7); color: #F5D46B; border-radius: 999px; padding: 0.2rem 0.75rem; font-size: 0.875rem; }

/* Workspace */
#workspace { max-width: 1400px; margin: 0 auto; padding: 1.5rem 1.75rem 2.5rem; gap: 1.5rem; align-items: flex-start; }
#report-panel, #photo-panel { background: var(--panel) !important; border: 1px solid var(--rule) !important; border-radius: 10px !important; padding: 1.1rem 1.1rem 1.2rem !important; gap: 0.75rem !important; }
#photo-panel { margin-top: 1.25rem; }
#scenarios { max-width: 1400px; width: 100%; box-sizing: border-box; margin: 1.5rem auto -0.25rem; padding: 0 1.75rem !important; gap: 0.6rem !important; }
#scenario-row { gap: 0.75rem !important; flex-wrap: wrap; }
.gradio-container button.scenario {
  justify-content: flex-start !important; text-align: left !important; white-space: normal !important;
  font-weight: 600 !important; font-size: 0.9375rem !important; line-height: 1.3 !important; min-height: 3.4rem !important;
  padding: 0.65rem 0.85rem !important; border: 1px solid var(--rule) !important; background: var(--panel) !important; color: var(--ink) !important;
}
.gradio-container button.scenario:hover { border-color: var(--ink) !important; background: var(--track) !important; }
.scenario-note { display: grid; gap: 0.2rem; margin-bottom: 1.25rem; padding: 0.8rem 1.1rem; border: 1px solid var(--rule); border-left: 5px solid var(--amber); border-radius: 10px; background: var(--panel); color: var(--ink); }
.scenario-note .step { color: var(--muted); font-size: 0.8125rem; text-transform: uppercase; letter-spacing: 0.06em; }
.scenario-note .next { color: var(--muted); font-size: 0.875rem; }
#photo-panel [data-testid="image"], #photo-panel .image-container { border: 1.5px dashed var(--rule); border-radius: 8px; }
.panel-head h2 { font-family: "Barlow Semi Condensed", sans-serif; font-weight: 700; font-size: 1.3rem; margin: 0; color: var(--ink); }
.panel-head p { margin: 0.15rem 0 0; color: var(--muted); font-size: 0.9375rem; line-height: 1.4; }
.sub { margin: 0.35rem 0 -0.25rem; color: var(--muted); font-size: 0.9375rem; }
.gradio-container textarea { font-size: 1rem !important; line-height: 1.45 !important; }
.gradio-container button.example {
  justify-content: flex-start !important; text-align: left !important; white-space: normal !important;
  font-weight: 400 !important; font-size: 0.9375rem !important; line-height: 1.35 !important; min-height: 0 !important; padding: 0.6rem 0.75rem !important;
  border: 1px solid var(--rule) !important; background: transparent !important; color: var(--ink) !important;
}
.gradio-container button.example:hover { border-color: var(--ink) !important; background: var(--track) !important; }

/* Decision column */
#decision { color: var(--ink); }
.decision { display: grid; gap: 1.25rem; }
.tiles { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 1.25rem; }
.tile { border-radius: 10px; padding: 1.1rem 1.25rem 1.15rem; background: var(--panel); border: 1px solid var(--rule); }
.tile h2 { font-family: "Barlow Semi Condensed", sans-serif; font-weight: 700; font-size: 1.9rem; line-height: 1.05; margin: 0; }
.tile p { margin: 0.35rem 0 0; }
.tile .note { font-size: 0.9375rem; color: var(--muted); }
.photo.ask { background: var(--amber); border-color: var(--amber); color: #17233B; }
.photo.ask h2, .photo.ask p, .photo.ask .legend, .photo.ask .meter { color: #17233B !important; }
.photo.ask .note { color: #3A3A1E !important; }
.photo.clear { border-left: 6px solid var(--pass); }
.idle h2 { color: var(--muted); }
.meter { position: relative; height: 8px; border-radius: 4px; margin: 1rem 0 0.4rem; background: color-mix(in srgb, currentColor 16%, transparent); }
.meter .fill { position: absolute; inset: 0 auto 0 0; border-radius: 4px; background: currentColor; }
.meter .notch { position: absolute; top: -5px; bottom: -5px; width: 3px; margin-left: -1px; border-radius: 2px; background: currentColor; }
.legend { display: flex; justify-content: space-between; gap: 1rem; font-size: 0.875rem; }
.route .kicker { margin: 0 0 0.3rem; color: var(--muted); font-size: 0.9375rem; }
.route h2 { font-size: clamp(1.6rem, 2.6vw, 2.25rem); max-width: 26ch; }
.bar { height: 8px; border-radius: 4px; margin-top: 0.9rem; background: var(--track); }
.bar span { display: block; height: 100%; border-radius: 4px; background: var(--ink); }
.route .changed { margin-top: 0.6rem; font-size: 0.9375rem; }
@media (prefers-reduced-motion: no-preference) {
  .photo.ask { animation: arrive 220ms ease-out; }
  @keyframes arrive { from { transform: scale(0.985); opacity: 0.6; } to { transform: none; opacity: 1; } }
}

/* Decision trace */
.trace { background: var(--panel); border: 1px solid var(--rule); border-radius: 10px; padding: 1.1rem 1.25rem 0.4rem; }
.trace > h3 { font-family: "Barlow Semi Condensed", sans-serif; font-weight: 700; font-size: 1.3rem; margin: 0 0 0.9rem; }
.steps { list-style: none; margin: 0; padding: 0; }
.steps > li { position: relative; display: grid; grid-template-columns: 2rem minmax(0, 1fr); gap: 0.9rem; padding-bottom: 1.15rem; }
.steps > li:not(:last-child)::before { content: ""; position: absolute; left: calc(1rem - 1px); top: 2.1rem; bottom: 0.2rem; width: 2px; background: var(--rule); }
.dot { width: 2rem; height: 2rem; border-radius: 50%; display: grid; place-items: center; font-family: "Barlow Semi Condensed", sans-serif; font-weight: 700; border: 2px solid var(--rule); color: var(--muted); background: var(--panel); }
.done .dot { background: var(--ink); border-color: var(--ink); color: var(--panel); }
.needed .dot { background: var(--amber); border-color: var(--amber); color: #17233B; }
.skipped .dot { border-style: dashed; }
.steps h4 { margin: 0.25rem 0 0; font-size: 1.05rem; font-weight: 600; }
.status { display: inline-block; margin-left: 0.45rem; padding: 0.05rem 0.55rem; border-radius: 999px; font-size: 0.8125rem; font-weight: 500; vertical-align: 1px; }
.status.ok { background: color-mix(in srgb, var(--pass) 14%, transparent); color: var(--pass); }
.status.needed { background: var(--amber); color: #17233B; }
.status.wait { border: 1px solid var(--rule); color: var(--muted); }
.steps p { margin: 0.3rem 0 0; color: var(--muted); max-width: 70ch; line-height: 1.45; }
.quote { margin: 0.45rem 0 0; padding: 0.5rem 0.75rem; border-left: 3px solid var(--rule); color: var(--ink); font-style: italic; max-width: 70ch; }
.ranks { list-style: none; margin: 0.7rem 0 0; padding: 0; display: grid; gap: 0.4rem; max-width: 560px; }
.ranks li { display: grid; grid-template-columns: minmax(0, 1fr) 7rem 3rem; gap: 0.75rem; align-items: center; font-size: 0.9375rem; }
.ranks .track { height: 6px; border-radius: 3px; background: var(--track); }
.ranks .track i { display: block; height: 100%; border-radius: 3px; background: var(--ink); }
.ranks .val { text-align: right; color: var(--muted); }
.checks { list-style: none; margin: 0.6rem 0 0; padding: 0; display: grid; gap: 0.5rem; }
.checks li { display: flex; gap: 0.6rem; align-items: flex-start; }
.badge { flex: none; width: 1.35rem; height: 1.35rem; border-radius: 50%; display: grid; place-items: center; font-weight: 700; font-size: 0.8rem; color: #FFFFFF; margin-top: 0.05rem; }
.pass .badge { background: var(--pass); }
.fail .badge { background: var(--stop); }
.warn .badge { background: var(--amber); color: #17233B; }
.verdict { margin-top: 0.6rem !important; color: var(--ink) !important; font-weight: 600; }
.ms { margin-left: 0.4rem; color: var(--muted); font-size: 0.8125rem; font-weight: 400; font-variant-numeric: tabular-nums; }
.timing { margin: 0 0 0.9rem; padding-top: 0.75rem; border-top: 1px solid var(--rule); color: var(--muted); font-size: 0.875rem; }
.visually-hidden { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }

@media (max-width: 900px) {
  .tiles { grid-template-columns: minmax(0, 1fr); }
  .brand .rule, .brand .title { display: none; }
  #workspace { padding: 1rem; }
  .ranks li { grid-template-columns: minmax(0, 1fr) 3rem; row-gap: 0.3rem; }
  .ranks .track { grid-column: 1 / -1; grid-row: 2; }
}
"""

APPBAR = """
<header class="appbar">
  <div class="brand">
    <span class="mark" aria-hidden="true"></span>
    <span class="name">AskPhoto</span>
    <span class="rule" aria-hidden="true"></span>
    <span class="title">Ask for a photo only when it helps</span>
  </div>
  <span class="pill">Research demo, not for real emergencies</span>
</header>
"""


def panel_head(title: str, text: str) -> str:
    return f'<div class="panel-head"><h2>{title}</h2><p>{text}</p></div>'


# ---------------------------------------------------------------------------------------------
# The decision column: two result tiles and the trace of how the decision was made
# ---------------------------------------------------------------------------------------------

def meter(score: float, threshold: float) -> str:
    return (f'<div class="meter" aria-hidden="true"><span class="fill" style="width:{score:.0%}"></span>'
            f'<span class="notch" style="left:{threshold:.0%}"></span></div>'
            f'<div class="legend"><span>Score {score:.2f}</span><span>Asks from {threshold:.2f}</span></div>')


def photo_tile(ask=None, score=0.0, threshold=0.0, note="") -> str:
    if ask is None:
        return ('<section class="tile photo idle"><h2>Photo</h2>'
                '<p class="note">The system decides here whether to ask for a photo.</p></section>')
    if ask:
        title, text, state = "Photo needed", "A photo is likely to change the team.", "ask"
    else:
        title, text, state = "No photo needed", "The text is clear enough to choose the team.", "clear"
    extra = f'<p class="note">{note}</p>' if note else ""
    return (f'<section class="tile photo {state}"><h2>{title}</h2><p>{text}</p>'
            f'{meter(score, threshold)}{extra}</section>')


def route_tile(probs=None, how="", text_probs=None) -> str:
    if probs is None:
        return ('<section class="tile route idle"><p class="kicker">Route to</p><h2>No team yet</h2>'
                '<p class="note">Write a report or pick an example to see where it goes.</p></section>')
    classes = BUNDLE["classes"]
    top = int(probs.argmax())
    changed = ""
    if text_probs is not None and int(text_probs.argmax()) != top:
        changed = (f'<p class="changed">The photo changed the team. From the text alone it was '
                   f'<strong>{TEAMS[classes[int(text_probs.argmax())]]}</strong>.</p>')
    return (f'<section class="tile route"><p class="kicker">Route to</p><h2>{TEAMS[classes[top]]}</h2>'
            f'<div class="bar" aria-hidden="true"><span style="width:{probs[top]:.0%}"></span></div>'
            f'<p class="note">{probs[top]:.0%} sure, {how}.</p>{changed}</section>')


def ranks(probs) -> str:
    classes = BUNDLE["classes"]
    rows = "".join(
        f'<li><span>{TEAMS[classes[i]]}</span><span class="track"><i style="width:{probs[i]:.0%}"></i></span>'
        f'<span class="val">{probs[i]:.0%}</span></li>'
        for i in probs.argsort()[::-1][:3])
    return f'<ul class="ranks" aria-label="Most likely teams from the text">{rows}</ul>'


def check_row(state: str, text: str) -> str:
    symbol, word = {"pass": ("✓", "Passed"), "fail": ("✕", "Failed"), "warn": ("!", "Warning")}[state]
    return (f'<li class="{state}"><span class="badge" aria-hidden="true">{symbol}</span>'
            f'<span><span class="visually-hidden">{word}: </span>{text}</span></li>')


def checks_list(result) -> str:
    rows = [
        check_row("pass", "<strong>Sharp enough.</strong>") if result["quality_ok"][0] else
        check_row("fail", "<strong>Too blurred or too noisy.</strong> Ask the reporter for a new photo."),
        check_row("pass", f"<strong>Fits the text</strong> (similarity {result['match'][0]:.2f}).")
        if result["match_ok"][0] else
        check_row("fail", f"<strong>Seems to show something else</strong> "
                          f"(similarity {result['match'][0]:.2f}). Ask the reporter to check the photo."),
        check_row("warn", "<strong>Text and photo point to different teams.</strong> Check this report by hand.")
        if result["flagged"][0] else check_row("pass", "<strong>Text and photo agree.</strong>"),
    ]
    verdict = ("The photo is used for the decision." if result["use"][0]
               else "The photo is not used, so the team comes from the text.")
    return f'<ul class="checks">{"".join(rows)}</ul><p class="verdict">{verdict}</p>'


def ms(value: float) -> str:
    return f"{value:.1f} ms" if value < 10 else f"{value:.0f} ms"


def step(number: int, state: str, title: str, status: str, body: str, took: float | None = None) -> str:
    kind = {"done": "ok", "needed": "needed"}.get(state, "wait")
    badge = f' <span class="status {kind}">{status}</span>' if status else ""
    timing = f'<span class="ms">{ms(took)}</span>' if took is not None else ""
    return (f'<li class="{state}"><span class="dot" aria-hidden="true">{number}</span>'
            f'<div><h4>{title}{badge}{timing}</h4>{body}</div></li>')


def trace(text=None, text_probs=None, ask=None, score=0.0, threshold=0.0, photo=("idle", ""), times=None) -> str:
    """The three steps of the decision; times holds how long each step took, in milliseconds."""
    times = times or {}
    if text is None:
        steps = [
            step(1, "pending", "Read the text", "",
                 "<p>A text model reads the report and ranks the five teams.</p>"),
            step(2, "pending", "Decide on a photo", "",
                 "<p>A learned policy predicts whether a photo would change the team. "
                 "It asks for about 30% of reports.</p>"),
            step(3, "pending", "Check the photo", "",
                 "<p>A photo is checked for sharpness, for fit with the text, and for conflicts "
                 "before it is used.</p>"),
        ]
    else:
        short = text if len(text) <= 180 else text[:177] + "..."
        steps = [step(1, "done", "Read the text", "done",
                      f'<p class="quote">{html.escape(short)}</p>{ranks(text_probs)}', times.get("text"))]
        if ask:
            steps.append(step(2, "needed", "Decide on a photo", "photo needed",
                              f"<p>Score {score:.2f} is above the threshold of {threshold:.2f}, "
                              f"so a photo is requested.</p>", times.get("decide")))
        else:
            steps.append(step(2, "done", "Decide on a photo", "no photo needed",
                              f"<p>Score {score:.2f} is below the threshold of {threshold:.2f}, "
                              f"so the text decides alone.</p>", times.get("decide")))
        state, body = photo
        status = {"done": "done", "skipped": "no photo", "pending": "waiting"}[state]
        photo_time = times["photo"] + times["check"] if "photo" in times else None
        steps.append(step(3, state, "Check the photo", status, body, photo_time))
    footer = ""
    if times:
        parts = [f"text {ms(times['text'])}", f"decision {ms(times['decide'])}"]
        if "photo" in times:
            parts += [f"photo {ms(times['photo'])}", f"checks and team {ms(times['check'])}"]
        footer = (f'<p class="timing">Time for this report on the {DEVICE_NAME}: '
                  f'{ms(sum(times.values()))} ({", ".join(parts)}).</p>')
    return (f'<section class="trace"><h3>How the decision was made</h3><ol class="steps">{"".join(steps)}</ol>'
            f'{footer}</section>')


def board(*parts: str) -> str:
    return f'<div class="decision" role="status" aria-live="polite">{"".join(parts)}</div>'


IDLE = board(f'<div class="tiles">{photo_tile()}{route_tile()}</div>', trace())


# ---------------------------------------------------------------------------------------------
# The two steps
# ---------------------------------------------------------------------------------------------

def require_text(text: str) -> None:
    if not text or not text.strip():
        raise gr.Error("Write a report first, or pick one of the examples.")


def embed_report(text: str):
    return embed_texts([clean_text(text)], CLIP_MODEL, PROCESSOR, DEVICE)


def timed(function, *args):
    """The result of function(*args) and how long it took, in milliseconds."""
    start = time.perf_counter()
    result = function(*args)
    return result, 1000 * (time.perf_counter() - start)


def read_report(text: str) -> str:
    """Step 1: decide from the text alone."""
    require_text(text)
    return decide_from_text(text)


@gpu
def decide_from_text(text: str) -> str:
    text_X, text_ms = timed(embed_report, text)
    result, decide_ms = timed(assess_text, BUNDLE, text_X)
    ask, score, threshold = bool(result["ask"][0]), float(result["score"][0]), BUNDLE["ask_threshold"]
    probs = result["text_probs"][0]
    waiting = ("<p>Add a photo in the Photo panel and press <strong>Check the photo</strong>.</p>" if ask else
               "<p>Not needed. You can still add a photo to see what the checks say.</p>")
    return board(
        f'<div class="tiles">{photo_tile(ask, score, threshold)}{route_tile(probs, "from the text only")}</div>',
        trace(text, probs, ask, score, threshold, ("pending", waiting), {"text": text_ms, "decide": decide_ms}),
    )


def pick_example(text: str):
    """Fill the report box with an example and read it, in one step."""
    return text, read_report(text)


def run_scenario(number: int):
    """Run one scenario of the guided demo: fill in its report and photo, decide, and say what to notice."""
    label, text, photo_name, notice = SCENARIOS[number]
    if photo_name is None:
        photo, page = None, read_report(text)
    else:
        photo = Image.open(SAMPLE_PHOTO_DIR / photo_name)
        page = check_photo(text, photo)
    following = (f'<span class="next">Next: {SCENARIOS[number + 1][0]}</span>'
                 if number + 1 < len(SCENARIOS) else '<span class="next">That was the last scenario.</span>')
    note = (f'<div class="scenario-note" role="note" lang="en"><span class="step">Scenario {number + 1} of {len(SCENARIOS)}'
            f'</span><strong>{label}.</strong><span>{notice}</span>{following}</div>')
    return text, photo, note + page


def check_photo(text: str, photo) -> str:
    """Step 2: check the photo, if there is one, and make the final decision."""
    require_text(text)
    return decide_with_photo(text, photo)


@gpu
def decide_with_photo(text: str, photo) -> str:
    text_X, text_ms = timed(embed_report, text)
    text_result, decide_ms = timed(assess_text, BUNDLE, text_X)
    ask, score, threshold = bool(text_result["ask"][0]), float(text_result["score"][0]), BUNDLE["ask_threshold"]
    text_probs = text_result["text_probs"]
    times = {"text": text_ms, "decide": decide_ms}
    if photo is None:
        body = "<p>No photo was added, so the team comes from the text.</p>"
        return board(
            f'<div class="tiles">{photo_tile(ask, score, threshold)}'
            f'{route_tile(text_probs[0], "from the text only")}</div>',
            trace(text, text_probs[0], ask, score, threshold, ("skipped", body), times),
        )
    start = time.perf_counter()
    view = clip_view(photo)
    view_sharpness = sharpness(view)
    image_X = embed_image_batch([view], CLIP_MODEL, PROCESSOR, DEVICE)
    times["photo"] = 1000 * (time.perf_counter() - start)
    result, times["check"] = timed(assess_photo, BUNDLE, text_X, text_probs, image_X, [view_sharpness])
    used = bool(result["use"][0])
    note = "Photo received and used." if used else "Photo received but not used."
    how = "with the photo" if used else "from the text only"
    return board(
        f'<div class="tiles">{photo_tile(ask, score, threshold, note)}'
        f'{route_tile(result["probs"][0], how, text_probs[0])}</div>',
        trace(text, text_probs[0], ask, score, threshold, ("done", checks_list(result)), times),
    )


RESULTS = load_results()

with gr.Blocks(title="AskPhoto: ask for a photo only when it helps", theme=THEME, css=CSS + VIEW_CSS,
               head=HEAD, analytics_enabled=False) as demo:
    gr.HTML(APPBAR, elem_id="appbar", padding=False)
    with gr.Tabs(elem_id="views", selected="console"):
        with gr.Tab("1 · The problem", id="problem"):
            gr.HTML(problem_view(), padding=False)
        with gr.Tab("2 · Try it", id="console"):
            with gr.Column(elem_id="scenarios"):
                gr.HTML(panel_head("Guided demo", "Five scenarios in the order of the story. Each one fills in a "
                                   "report and a photo and runs the system."), padding=False)
                with gr.Row(elem_id="scenario-row"):
                    scenario_buttons = [gr.Button(f"{number} · {label}", elem_classes="scenario", min_width=170)
                                        for number, (label, *_) in enumerate(SCENARIOS, start=1)]
            with gr.Row(elem_id="workspace", equal_height=False):
                with gr.Column(scale=4, min_width=320):
                    with gr.Column(elem_id="report-panel"):
                        gr.HTML(panel_head("New report", "Write what is happening and where."), padding=False)
                        report = gr.Textbox(show_label=False, container=False, lines=4,
                                            placeholder="For example: the road to the hospital is flooded")
                        read_button = gr.Button("Read the report", variant="primary")
                        gr.HTML('<p class="sub">Or try an example: two clear reports, then three unclear ones</p>',
                                padding=False)
                        example_buttons = [gr.Button(text, elem_classes="example") for text in EXAMPLES]
                    with gr.Column(elem_id="photo-panel"):
                        gr.HTML(panel_head("Photo", "Optional. Add one when the system asks, or to test the checks."),
                                padding=False)
                        photo = gr.Image(show_label=False, container=False, type="pil", height=220,
                                         sources=["upload", "clipboard"])
                        samples = (gr.Examples(SAMPLE_PHOTOS, inputs=photo, label="Sample photos")
                                   if SAMPLE_PHOTOS else None)
                        if SAMPLE_PHOTOS:
                            gr.HTML('<p class="sub">Try <em>Hurricane update from our street tonight</em> with the '
                                    'first photo, then with the blurred or the unrelated one.</p>', padding=False)
                        photo_button = gr.Button("Check the photo", variant="secondary")
                with gr.Column(scale=7, min_width=360):
                    decision = gr.HTML(IDLE, elem_id="decision", padding=False)
        with gr.Tab("3 · Results", id="results"):
            gr.HTML(results_view(RESULTS), padding=False)

    read_button.click(read_report, inputs=report, outputs=decision)
    report.submit(read_report, inputs=report, outputs=decision)
    for button, text in zip(example_buttons, EXAMPLES):
        button.click(partial(pick_example, text), outputs=[report, decision], api_name=False)
    photo_button.click(check_photo, inputs=[report, photo], outputs=decision)
    for number, button in enumerate(scenario_buttons):
        button.click(partial(run_scenario, number), outputs=[report, photo, decision], api_name=False)
    if samples is not None:
        samples.load_input_event.then(check_photo, inputs=[report, photo], outputs=decision)


if __name__ == "__main__":
    print("AskPhoto demo: ready. The page opens in your browser; its address is shown below. "
          "Press Ctrl+C here to stop the demo.", flush=True)
    demo.launch(inbrowser=True, allowed_paths=[str(SAMPLE_PHOTO_DIR)])
