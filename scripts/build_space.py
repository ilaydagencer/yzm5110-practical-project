"""Build the folder of the demo's Hugging Face Space from this repository.

The Space is a plain copy of the files the demo needs (its code, the askphoto
package, the small model file, the sample photos, the results it shows and the
licences), with a Space card (README.md with the settings Hugging Face reads) and
a requirements file for a ZeroGPU Space. Rebuild the folder after every
change to the demo, then upload its contents to the Space (README, "Demo").

Usage, from the repository folder with the project venv:
    python scripts/build_space.py              writes space/ (git-ignored)
    python scripts/build_space.py --to DIR     writes DIR instead
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/ilaydagencer/yzm5110-practical-project"

FILES = ["app/app.py", "app/views.py", "LICENSE", "DATA_LICENSE.md", "models/askphoto_demo.joblib",
         "results/policies_test.csv", "results/main_test.csv", "results/criteria_test.csv",
         "results/error_stages_test.csv", "results/robustness_test.csv", "results/latency.csv",
         "results/resources.json"]
FOLDERS = ["app/samples", "src/askphoto"]

# A free account can host a Gradio Space only on ZeroGPU, which needs PyTorch 2.8 or newer; the
# experiments used 2.3.1. Gradio is installed by the Space itself, in the version named in the card.
REQUIREMENTS = """torch==2.8.0
transformers==4.44.2
huggingface_hub==0.36.2
numpy==1.26.4
pandas==2.2.3
scikit-learn==1.5.2
pillow==10.4.0
"""

CARD_HEAD = """---
title: AskPhoto
emoji: 📷
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 5.50.0
python_version: "3.10"
app_file: app/app.py
pinned: false
license: cc-by-nc-sa-4.0
short_description: Ask for a photo only when it helps a disaster report
---
"""


def card() -> str:
    """The Space card, with the headline results read from the committed test results."""
    main = pd.read_csv(REPO_ROOT / "results" / "main_test.csv")
    criteria = pd.read_csv(REPO_ROOT / "results" / "criteria_test.csv").set_index("criterion")
    resources = json.loads((REPO_ROOT / "results" / "resources.json").read_text(encoding="utf-8"))

    def f1(policy: str, budget: float) -> float:
        return float(main.loc[(main["policy"] == policy) & (main["budget"].round(3) == budget), "macro_f1"].iloc[0])

    megabytes = resources["photo data"]["MB sent per 1000 reports"]
    return CARD_HEAD + f"""
# AskPhoto: ask for a photo only when it helps

During a disaster, people send short text reports, and an operator has to route each one to a
response team. A photo often settles the decision, but asking every reporter for one costs time,
mobile data and battery, and gives operators many more images to check. AskPhoto reads the text
first, asks for a photo only when the photo is likely to change the team, and checks every photo
before it is used.

- **1 · The problem:** the use case and how the system works.
- **2 · Try it:** write a report or pick an example; add a photo when the system asks for one.
- **3 · Results:** the results of the single test run on CrisisMMD.

On the held-out test reports, asking for 30% of the photos keeps {criteria.loc[2, "value"]:.0%} of
the benefit of asking for every photo (macro-F1 {f1("learned", 0.3):.3f} against
{f1("always", 1.0):.3f}), with {megabytes["learned"]:.0f} MB instead of {megabytes["always"]:.0f} MB
of photo data per 1,000 reports.

The code, the experiment log and the one-command reproduction of every result are on GitHub:
<{GITHUB}>. This Space is built from that repository with `python scripts/build_space.py`.
CLIP runs on the Space's CPU, so trying the demo does not use any ZeroGPU quota. This is a research
demo for the YZM5110 Multimodal Learning course and must not be used in a real emergency.

**Licences.** The code is MIT. The model file and the results are derived from CrisisMMD and
follow CC BY-NC-SA 4.0. The sample photos are in the public domain (`app/samples/CREDITS.md`).
"""


def build(target: Path) -> list[Path]:
    """Write the Space folder and return the files in it."""
    if target.resolve() in (REPO_ROOT, *REPO_ROOT.parents):
        raise SystemExit(f"Refusing to write the Space into {target}.")
    if target.exists() and any(target.iterdir()):
        readme = target / "README.md"
        if not (readme.exists() and readme.read_text(encoding="utf-8").startswith(CARD_HEAD[:20])):
            raise SystemExit(f"{target} exists and is not a Space folder made by this script.")
        for child in target.iterdir():   # empty the folder but keep it, as it may be open elsewhere
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    for name in FILES:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / name, target / name)
    for folder in FOLDERS:
        shutil.copytree(REPO_ROOT / folder, target / folder,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (target / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8", newline="\n")
    (target / "README.md").write_text(card(), encoding="utf-8", newline="\n")
    return sorted(path for path in target.rglob("*") if path.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--to", type=Path, default=REPO_ROOT / "space", help="folder to write")
    args = parser.parse_args()
    files = build(args.to)
    size = sum(path.stat().st_size for path in files)
    print(f"Wrote {len(files)} files ({size / 2**20:.1f} MB) to {args.to}:")
    for path in files:
        print(f"  {path.relative_to(args.to).as_posix()}")


if __name__ == "__main__":
    main()
