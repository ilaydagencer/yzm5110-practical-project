"""Web demo: read a disaster report, ask for a photo only when it helps, then check the photo.

Usage, from the repository folder with the project venv:
    python app/app.py
Then open http://127.0.0.1:7860 in a browser. The first start downloads CLIP (about 600 MB).
This is a research demo. It must not be used for real emergencies.
"""

import gradio as gr
import torch

from askphoto.corruptions import clip_view
from askphoto.data import clean_text
from askphoto.demo import assess_photo, assess_text, load_demo_model
from askphoto.features import embed_image_batch, embed_texts, load_clip
from askphoto.quality import sharpness

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BUNDLE = load_demo_model()
CLIP_MODEL, PROCESSOR = load_clip(DEVICE)

TEAMS = {
    "affected_individuals": "Affected people (injured, dead, missing or found)",
    "infrastructure_and_utility_damage": "Damage to buildings, roads, utilities or vehicles",
    "not_humanitarian": "Not a humanitarian report",
    "other_relevant_information": "Other relevant information",
    "rescue_volunteering_or_donation_effort": "Rescue, volunteering or donations",
}

# Written for the demo; they are not taken from the dataset.
EXAMPLES = [
    "Two people are trapped on the third floor of a collapsed building on Main Street, please send help",
    "The bridge on Route 9 has collapsed and the road is closed to all traffic",
    "Volunteers are collecting water and blankets at the community centre until 6 pm",
    "Look at this, it is really bad here",
    "Praying for everyone in the path of the storm tonight",
]

INTRO = """# Ask for a photo only when it helps

The system reads a disaster report and decides which team should handle it. It asks for a photo
only when the photo is likely to change that decision, and it checks every photo before using it.

**How to use it**
1. Write a report, or click one of the example reports, and press **1. Read the report**.
2. *Optional:* add a photo and press **2. Check the photo and decide**. Without a photo, the
   decision from the text stays.

*Research demo for the YZM5110 course. It must not be used for real emergencies.*
"""


def team_probabilities(probs) -> dict:
    return {TEAMS[name]: float(p) for name, p in zip(BUNDLE["classes"], probs)}


def embed_report(text: str):
    if not text or not text.strip():
        raise gr.Error("Please write a report first, or click one of the example reports.")
    return embed_texts([clean_text(text)], CLIP_MODEL, PROCESSOR, DEVICE)


def read_report(text: str):
    """Step 1: decide from the text alone. Returns the request, two team results and a hint."""
    text_X = embed_report(text)
    result = assess_text(BUNDLE, text_X)
    score, threshold = float(result["score"][0]), BUNDLE["ask_threshold"]
    if result["ask"][0]:
        message = ("### 📷 Please send a photo\n"
                   "A photo is likely to change the decision for this report.")
        hint = ("Add a photo on the left and press **2. Check the photo and decide**. "
                "Until then, the final decision comes from the text.")
    else:
        message = ("### ✅ No photo needed\n"
                   "The text is clear enough; a photo would probably not change the decision.")
        hint = ("The final decision comes from the text. You can still add a photo and press "
                "**2. Check the photo and decide** to see what the photo checks say.")
    message += (f"\n\nPhoto-request score: **{score:.2f}** "
                f"(a photo is asked when the score is at least {threshold:.2f}, about 30% of reports).")
    teams = team_probabilities(result["text_probs"][0])
    return message, teams, hint, teams


def check_photo(text: str, photo):
    """Step 2: check the photo, if there is one, and make the final decision."""
    text_X = embed_report(text)
    text_probs = assess_text(BUNDLE, text_X)["text_probs"]
    if photo is None:
        return ("No photo was added, so the final decision comes from the text only.",
                team_probabilities(text_probs[0]))
    view = clip_view(photo)
    image_X = embed_image_batch([view], CLIP_MODEL, PROCESSOR, DEVICE)
    result = assess_photo(BUNDLE, text_X, text_probs, image_X, [sharpness(view)])
    lines = [
        "### Photo checks",
        "- **Quality:** " + ("✅ sharp enough" if result["quality_ok"][0]
                             else "❌ too blurred or too noisy; ask the reporter for a new photo"),
        "- **Match with the text:** " + (f"✅ the photo fits the text (similarity {result['match'][0]:.2f})"
                                         if result["match_ok"][0] else
                                         f"❌ the photo seems to be about something else "
                                         f"(similarity {result['match'][0]:.2f})"),
        "- **Conflict:** " + ("⚠️ the text and the photo point to different teams; please check"
                              if result["flagged"][0] else "✅ no conflict found"),
        "",
        "**The final decision uses the photo.**" if result["use"][0]
        else "**The photo was not used; the final decision comes from the text only.**",
    ]
    return "\n".join(lines), team_probabilities(result["probs"][0])


with gr.Blocks(title="Ask for a photo only when it helps", analytics_enabled=False) as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column():
            report = gr.Textbox(label="Report", lines=3, placeholder="What is happening, and where?")
            read_button = gr.Button("1. Read the report", variant="primary")
            examples = gr.Examples(EXAMPLES, inputs=report, label="Example reports (click one)")
            photo = gr.Image(label="Photo (optional)", type="pil", sources=["upload", "clipboard"])
            photo_button = gr.Button("2. Check the photo and decide")
        with gr.Column():
            request = gr.Markdown("*Press **1. Read the report** to start.*")
            text_decision = gr.Label(label="Team from the text only", num_top_classes=3)
            checks = gr.Markdown()
            final_decision = gr.Label(label="Final decision", num_top_classes=3)
    step_one = [request, text_decision, checks, final_decision]
    read_button.click(read_report, inputs=report, outputs=step_one)
    examples.load_input_event.then(read_report, inputs=report, outputs=step_one)
    photo_button.click(check_photo, inputs=[report, photo], outputs=[checks, final_decision])


if __name__ == "__main__":
    demo.launch()
