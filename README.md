# Ask for a photo only when it helps

[![tests](https://github.com/ilaydagencer/yzm5110-practical-project/actions/workflows/tests.yml/badge.svg)](https://github.com/ilaydagencer/yzm5110-practical-project/actions/workflows/tests.yml)

YZM5110 Multimodal Learning, practical project. İlayda Gençer.

**Status:** work in progress. Started on 29 November 2026; due on 23 December 2026.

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

## Planned components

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

## Demo

The demo runs without the dataset. The trained models and the limits of the photo checks are in
`models/askphoto_demo.joblib` (133 KB), which is derived from CrisisMMD and follows
CC BY-NC-SA 4.0. The first start downloads CLIP (about 600 MB); a GPU is used if there is one.

```powershell
.\.venv\Scripts\python.exe app\app.py
```

The command works in PowerShell and in cmd. The terminal shows the progress; after about 30
seconds the page opens in the browser at <http://127.0.0.1:7860>. Press Ctrl+C in the terminal to
stop the demo.

1. Write a report, or click an example, and press **Read the report**. The page shows whether a
   photo is needed, which team should handle the report, and how the decision was made.
2. Optionally, add a photo and press **Check the photo**. The photo is used only if it is sharp
   enough and fits the text; a conflict between the text and the photo is shown as a warning.

`scripts\export_demo_model.py` rebuilds the model file from the data. This is a research demo and
must not be used in a real emergency.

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
