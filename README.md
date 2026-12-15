# Ask for a photo only when it helps

[![tests](https://github.com/ilaydagencer/yzm5110-practical-project/actions/workflows/tests.yml/badge.svg)](https://github.com/ilaydagencer/yzm5110-practical-project/actions/workflows/tests.yml)

YZM5110 Multimodal Learning, practical project. İlayda Gençer.

**Live demo:** <https://huggingface.co/spaces/ilaydagencer/askphoto>

**Report:** [report/Gencer_YZM5110_Practical.pdf](report/Gencer_YZM5110_Practical.pdf)

**Status:** the system is finished and was tested once on the held-out test split on
13 December 2026. Due on 23 December 2026.

## Problem

During a disaster, people send short text reports such as "two people trapped on the third
floor" or "the situation is terrible, please help". A triage system routes each report to a
response team. A photo often makes this decision easier. Asking every reporter for a photo,
however, costs time, mobile data and battery, can be unsafe, and gives operators many more
images to check.

This project builds a small text + image system that reads the text first and asks for a photo
only when the photo is likely to change the decision. When a photo arrives, the system checks
whether it is sharp enough and whether it matches the text, and warns the operator when the text
and the photo point to different teams.

## Results

Measured once, on the 970 test reports whose text and photo labels agree
([docs/PROTOCOL.md](docs/PROTOCOL.md); runs R023 and R024 in the experiment log).

| System | Photos asked for | Macro-F1 [95% interval] |
|---|---|---|
| Text only (never ask) | 0% | 0.713 [0.665, 0.753] |
| Ask at random | 30% | 0.744 [0.700, 0.782] |
| Image only | 100% | 0.783 [0.736, 0.825] |
| Ask when the text is unsure | 30% | 0.804 [0.752, 0.849] |
| **AskPhoto (learned policy)** | **30%** | **0.820 [0.770, 0.866]** |
| Every photo (text + image) | 100% | 0.828 [0.779, 0.871] |
| Every photo, late fusion | 100% | 0.833 [0.782, 0.876] |

All five success criteria, fixed before the test, are met:

1. AskPhoto beats asking at random: +0.076 macro-F1 [0.040, 0.113].
2. It keeps 93% of the benefit of asking for every photo (target: at least 50%).
3. Against asking where the text is unsure: +0.016 [0.002, 0.035] (no target).
4. A missing photo never makes the result worse than text only.
5. The conflict warning separates natural conflicts with AUROC 0.80 [0.78, 0.82] (target: at least 0.70).

Per 1,000 reports, AskPhoto asks for 300 photos and 27 MB of photo data instead of 1,000 and
96 MB, and sends about as many reports to the wrong team as asking for every photo (131 against
130). The conclusions hold without the 7% of test reports whose photo is a near copy of a train
photo. Every table, and every pair's predictions, are in [results/](results).

## Components

- Unimodal baselines: text only and image only.
- A fused text + image classifier.
- Photo-request policies: never, always, random, text uncertainty, and a learned policy.
- Tests with missing, corrupted and conflicting photos.
- Checks on a photo that arrives: quality, match with the text, and a conflict warning.
- A Gradio demo with runnable instructions.

Each component is added in its own commit. The tags `v0.1` to `v1.0` mark the milestones.

## Setup

Tested on Windows 11 with Python 3.10 and an NVIDIA RTX 3050 Ti Laptop GPU (4 GB). Run these
commands in PowerShell from the repository folder:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts\check_env.py
.\.venv\Scripts\python.exe -m pytest
```

On a computer without an NVIDIA GPU, install PyTorch from
`https://download.pytorch.org/whl/cpu` instead. `requirements.lock.txt` lists the exact versions
of every installed package on the author's laptop.

## Quick example (no dataset needed)

After the setup, this runs the system on the five scenarios of the guided demo in a few seconds on
the CPU. The first run downloads CLIP (about 600 MB).

```powershell
.\.venv\Scripts\python.exe scripts\example.py
.\.venv\Scripts\python.exe scripts\example.py "The road to the hospital is flooded" app\samples\1_storm_damage.jpg
```

For each report it prints whether a photo is asked for, what the checks say and the team:

```text
Report: "Hurricane update from our street tonight"
  photo score 0.87 (asks from 0.48): photo needed
  team from the text: Other relevant information (47%)
  photo 1_storm_damage.jpg: quality passes, match passes (similarity 0.25), conflict warning no
  team with the photo: Damage to buildings, roads, utilities or vehicles (99%)
```

## Data

The experiments use CrisisMMD v2.0 (Alam, Ofli and Imran, 2018), released under CC BY-NC-SA 4.0.
The images and tweet texts are **not** stored in this repository. See
[DATA_LICENSE.md](DATA_LICENSE.md).

To download the data (about 1.9 GB, 18,082 images) into the git-ignored `data/crisismmd/`
folder and check it against [checksums/crisismmd_v2.json](checksums/crisismmd_v2.json):

```powershell
.\.venv\Scripts\python.exe scripts\download_data.py
```

The download is pinned to one revision of the official Hugging Face copy. If any file is missing
or different, the check fails.

## Reproduce the results

One command runs every step on dev, from the data check to the demo model:

```powershell
.\.venv\Scripts\python.exe scripts\reproduce.py
```

Once the data is on disk, this takes about 6 minutes on the author's laptop; the first run also
computes the CLIP embeddings (about 20 more minutes). At the end it lists every result file that
differs from the version in Git. The single test run is `scripts\reproduce.py --split test`
([docs/PROTOCOL.md](docs/PROTOCOL.md)), and `results/predictions_<split>.csv` keeps every pair's
predictions.

### Settings and seeds

There are no separate configuration files; every setting is a named constant in the code:

- classifiers: `REGULARISATION` and `C_GRID` in `src/askphoto/models.py`;
- the share of reports asked in the main results: `MAIN_BUDGET` in `src/askphoto/policies.py`;
- the photo checks: `QUALITY_TAIL`, `MATCH_TAIL` and `FLAG_FALSE_ALARMS` in `src/askphoto/robustness.py`;
- damaged photos: `src/askphoto/corruptions.py`; repeated photos: `PHOTO_COSINE` in `src/askphoto/overlap.py`;
- repeats: `RANDOM_SEEDS` (20) and `RESAMPLES` (1,000 bootstrap resamples) in the scripts, and
  `SEEDS` (20) in `scripts/evaluate_robustness.py`.

The logistic regressions have no random start, so retraining gives the same models.

### Resources and external services

- **Hardware.** The full evaluation needs about 2.5 GB of disk for the data, the embeddings and
  CLIP, plus the Python packages. A GPU is optional: embedding all pairs with CLIP took 14 minutes
  on the author's laptop GPU and takes much longer on a CPU. The example and the demo run on a CPU
  with under 2 GB of RAM.
- **External services.** The data and CLIP are downloaded from the Hugging Face Hub at fixed
  revisions (`REVISION` in `scripts/download_data.py`, `MODEL_REVISION` in
  `src/askphoto/features.py`), and PyTorch from its own package index. The live demo runs on
  Hugging Face Spaces. No paid API is used.
- **Limits of reproducibility.** If a pinned revision is removed from the Hub, the download fails
  instead of changing silently, and the checksums catch any changed file. CLIP embeddings computed
  on another GPU or on a CPU can differ in the last digits, which can move a result slightly. The
  Space depends on the hardware and Python packages that Hugging Face offers; it uses PyTorch
  2.8.0, while the experiments used 2.3.1.

## Demo

The demo runs without the dataset. The trained models and the limits of the photo checks are in
`models/askphoto_demo.joblib` (133 KB), which is derived from CrisisMMD and follows
CC BY-NC-SA 4.0. The first start downloads CLIP (about 600 MB). CLIP runs on the CPU, which takes
about 40 ms per report and 170 ms with a photo on the author's laptop; set the environment
variable `ASKPHOTO_DEVICE=cuda` to use a GPU instead.

```powershell
.\.venv\Scripts\python.exe app\app.py
```

The command works in PowerShell and in cmd. The terminal shows the progress; after about 30
seconds the page opens in the browser at <http://127.0.0.1:7860>. Press Ctrl+C in the terminal to
stop the demo.

The page has three views:

1. **The problem:** who the system is for, what goes wrong without it, and how it works.
2. **Try it:** a guided demo runs five scenarios with one click each: a clear report, an unclear
   one that the photo decides, a blurred photo, a wrong photo and a conflict. Or write a report,
   or click an example, and press **Read the report**. The page shows
   whether a photo is needed, which team should handle the report, how the decision was made and
   how long each step took. Optionally, add a photo and press **Check the photo**. The photo is
   used only if it is sharp enough and fits the text; a conflict between the text and the photo
   is shown as a warning.
3. **Results:** the results of the single test run, in the words of the use case; a slider shows
   what AskPhoto gives when it asks for more or fewer photos.

The sample photos are in the public domain ([app/samples/CREDITS.md](app/samples/CREDITS.md)).

### Hugging Face Space

The demo runs as a Hugging Face Space: <https://huggingface.co/spaces/ilaydagencer/askphoto>.
This command copies everything the Space needs into
the git-ignored `space/` folder (about 0.8 MB): the demo, the `askphoto` package, the model file,
the test results it shows, the sample photos and a Space card.

```powershell
.\.venv\Scripts\python.exe scripts\build_space.py
```

Upload the contents of `space/` to a Gradio Space on ZeroGPU hardware, the only Gradio hardware a
free account can host. CLIP still runs on the Space's CPU, so visitors use none of their small daily
ZeroGPU quota.

`scripts\export_demo_model.py` rebuilds the model file from the data. This is a research demo and
must not be used in a real emergency.

## Report

The report follows the structure of the course's project description and covers the six items of
the evaluation package; a table on its first page says where each requirement is answered. Every
number in it is read from `results/`, and the figures are drawn from the same
files. To rebuild it with Python 3.10 (the PDF step needs Microsoft Word on Windows):

```powershell
py -3.10 -m pip install -r report\requirements.txt
py -3.10 report\make_figures.py
py -3.10 report\build_report.py
py -3.10 report\export_pdf.py
```

## Relation to the research project

This project is separate from my YZM5110 research project
([ilaydagencer/yzm5110-robust-selfmm](https://github.com/ilaydagencer/yzm5110-robust-selfmm)).
It uses different data, models, code and research questions. Anything reused from the research
project, such as findings or working practices, is listed and cited in [REUSE.md](REUSE.md) and
does not count as a new contribution here.

## Project records

- [docs/PROTOCOL.md](docs/PROTOCOL.md): what will be measured on the test split, fixed in advance.
- [docs/DESIGN_NOTES.md](docs/DESIGN_NOTES.md): the main decisions and why they were made.
- [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md): every run.
- [REUSE.md](REUSE.md): what is reused and what is new.

## Licence

The code is released under the MIT licence ([LICENSE](LICENSE)). The data, and files derived from
it, follow CC BY-NC-SA 4.0 ([DATA_LICENSE.md](DATA_LICENSE.md)).
