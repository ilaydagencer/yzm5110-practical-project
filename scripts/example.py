"""A small runnable example: the demo system on a few reports, without the dataset.

    python scripts/example.py
    python scripts/example.py "The road to the hospital is flooded" path/to/photo.jpg

Without arguments it runs the five scenarios of the guided demo. It loads the saved system
(models/askphoto_demo.joblib, 133 KB) and CLIP (downloaded on the first run, about 600 MB) and
prints, for each report, whether a photo is asked for, what the checks say and which team the
report goes to. It runs on the CPU in a few seconds and needs no GPU.
"""
import argparse
from pathlib import Path

from PIL import Image

from askphoto.corruptions import clip_view
from askphoto.data import clean_text
from askphoto.demo import assess_photo, assess_text, load_demo_model
from askphoto.features import embed_image_batch, embed_texts, load_clip
from askphoto.quality import sharpness

SAMPLES = Path(__file__).resolve().parents[1] / "app" / "samples"
UNCLEAR = "Hurricane update from our street tonight"
SCENARIOS = [  # the guided demo of app/app.py
    ("Volunteers are collecting water and blankets at the community centre until 6 pm", None),
    (UNCLEAR, SAMPLES / "1_storm_damage.jpg"),
    (UNCLEAR, SAMPLES / "2_blurred.png"),
    (UNCLEAR, SAMPLES / "4_unrelated.jpg"),
    ("Many families lost their homes, donations of food and clothes are needed", SAMPLES / "1_storm_damage.jpg"),
]
TEAMS = {
    "affected_individuals": "Affected people",
    "infrastructure_and_utility_damage": "Damage to buildings, roads, utilities or vehicles",
    "not_humanitarian": "Not a humanitarian report",
    "other_relevant_information": "Other relevant information",
    "rescue_volunteering_or_donation_effort": "Rescue, volunteering or donations",
}


def team(bundle, probs) -> str:
    best = int(probs.argmax())
    return f"{TEAMS[bundle['classes'][best]]} ({probs[best]:.0%})"


def run(bundle, model, processor, text: str, photo_path) -> None:
    text_X = embed_texts([clean_text(text)], model, processor, "cpu")
    decision = assess_text(bundle, text_X)
    text_probs = decision["text_probs"]
    asked = bool(decision["ask"][0])
    print(f'Report: "{text}"')
    print(f"  photo score {decision['score'][0]:.2f} (asks from {bundle['ask_threshold']:.2f}): "
          + ("photo needed" if asked else "no photo needed"))
    print(f"  team from the text: {team(bundle, text_probs[0])}")
    if photo_path is None:
        return
    view = clip_view(Image.open(photo_path))
    image_X = embed_image_batch([view], model, processor, "cpu")
    checks = assess_photo(bundle, text_X, text_probs, image_X, [sharpness(view)])
    print(f"  photo {Path(photo_path).name}: quality {'passes' if checks['quality_ok'][0] else 'fails'}, "
          f"match {'passes' if checks['match_ok'][0] else 'fails'} (similarity {checks['match'][0]:.2f}), "
          f"conflict warning {'yes' if checks['flagged'][0] else 'no'}")
    if checks["use"][0]:
        print(f"  team with the photo: {team(bundle, checks['probs'][0])}")
    else:
        print("  the photo is not used: the team comes from the text and the reporter is asked again")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", nargs="?", help="a report to read; without it, the guided scenarios run")
    parser.add_argument("photo", nargs="?", help="an optional photo for the report")
    args = parser.parse_args()
    bundle = load_demo_model()
    model, processor = load_clip("cpu")
    cases = [(args.report, args.photo)] if args.report else SCENARIOS
    for text, photo in cases:
        run(bundle, model, processor, text, photo)
        print()


if __name__ == "__main__":
    main()
