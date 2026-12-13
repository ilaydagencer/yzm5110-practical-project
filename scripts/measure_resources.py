"""Measure the resources the system needs: time, tokens, photo data and memory.

The demo system (models/askphoto_demo.joblib) handles a sample of dev reports
one at a time, as in the demo, first on the CPU and then on the GPU if there is
one. Every stage is timed on its own:
    read the text      CLIP text embedding of the report
    decide             text-only model and policy: ask for the photo or not
    photo              open the photo file, make the 224 x 224 view, measure its
                       sharpness, CLIP image embedding
    check and decide   the three checks and the text + image model
The time per report is then given for Never (no photo), the learned policy (a
photo only for the reports it asks) and Always (every photo).

On all agreeing dev reports it also counts the CLIP tokens of the texts and the
photos, the size of the photo files, the share of requested photos that fail the
checks (the reporter is asked again), the memory used and the size of the models.

Resource use does not depend on the labels, so dev inputs are used. Timings
change a little from run to run and from computer to computer.

Writes results/latency.csv and results/resources.json.

Usage, from the repository folder with the project venv:
    python scripts/measure_resources.py
    python scripts/measure_resources.py --reports 30    a quick run
"""

import argparse
import json
import platform
import time
from datetime import date

import numpy as np
import pandas as pd
import torch
import transformers
from PIL import Image

from askphoto.corruptions import clip_view
from askphoto.data import load_pairs
from askphoto.demo import DEMO_MODEL_FILE, assess_photo, assess_text, load_demo_model
from askphoto.features import embed_image_batch, embed_texts, load_clip
from askphoto.models import feature_matrix, load_features
from askphoto.paths import CRISISMMD_DIR, RESULTS_DIR, corrupted_features_file
from askphoto.policies import train_system
from askphoto.quality import sharpness
from askphoto.resources import latency_summary, peak_ram_mb, visual_tokens

STAGES = ["read the text", "decide", "photo", "check and decide"]
WARM_UP = 5
PER = 1000   # reports, for the totals


def time_reports(reports, bundle, device: str):
    """Handle every report one at a time; return the time of each stage in ms and the CLIP model."""
    model, processor = load_clip(device)

    def handle(text, path) -> dict:
        marks = [time.perf_counter()]
        text_X = embed_texts([text], model, processor, device)
        marks.append(time.perf_counter())
        decision = assess_text(bundle, text_X)
        marks.append(time.perf_counter())
        view = clip_view(Image.open(CRISISMMD_DIR / path))
        view_sharpness = sharpness(view)
        image_X = embed_image_batch([view], model, processor, device)
        marks.append(time.perf_counter())
        assess_photo(bundle, text_X, decision["text_probs"], image_X, [view_sharpness])
        marks.append(time.perf_counter())
        return {**{stage: 1000 * (end - start) for stage, start, end in zip(STAGES, marks, marks[1:])},
                "asked": bool(decision["ask"][0])}

    for text, path in reports[:WARM_UP]:
        handle(text, path)
    return pd.DataFrame([handle(text, path) for text, path in reports]), model, processor


def latency_rows(times: pd.DataFrame, device: str) -> list[dict]:
    text_part = times["read the text"] + times["decide"]
    photo_part = times["photo"] + times["check and decide"]
    per_report = {"per report: never": text_part,
                  "per report: learned": text_part + photo_part * times["asked"],
                  "per report: always": text_part + photo_part}
    columns = {**{stage: times[stage] for stage in STAGES}, **per_report}
    return [{"device": device, "stage": stage, "reports": len(times), **latency_summary(values)}
            for stage, values in columns.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports", type=int, default=300, help="dev reports to time on each device")
    args = parser.parse_args()
    transformers.logging.set_verbosity_error()

    pairs = load_pairs("humanitarian")
    dev = pairs[(pairs["split"] == "dev") & pairs["agree"]].sort_values("image_id").reset_index(drop=True)
    sample = dev.sample(n=min(args.reports, len(dev)), random_state=0).sort_values("image_id")
    reports = list(zip(sample["text"], sample["image_path"]))
    bundle = load_demo_model()

    # CPU first, so that the peak memory of a CPU-only run is read before the GPU is used.
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    latency, memory, asked_among_timed = [], {}, None
    for device in devices:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        times, model, processor = time_reports(reports, bundle, device)
        latency += latency_rows(times, device)
        asked_among_timed = round(float(times["asked"].mean()), 4)
        if device == "cpu":
            memory["peak RAM of a CPU-only run (MB)"] = round(peak_ram_mb() or float("nan"))
        else:
            memory["peak GPU memory (MB)"] = round(torch.cuda.max_memory_allocated() / 2**20)
            memory["peak RAM with the GPU too (MB)"] = round(peak_ram_mb() or float("nan"))
    latency = pd.DataFrame(latency)
    RESULTS_DIR.mkdir(exist_ok=True)
    latency.to_csv(RESULTS_DIR / "latency.csv", index=False, lineterminator="\n")

    # Tokens: CLIP reads at most 77 text tokens; ViT-B/32 cuts a 224 x 224 photo into 7 x 7 patches.
    text_tokens = np.array([len(ids) for ids in processor.tokenizer(list(dev["text"]))["input_ids"]])
    vision = model.config.vision_config
    photo_tokens = visual_tokens(vision.image_size, vision.patch_size)

    # Which dev photos the demo system asks for, and how many of them fail the checks.
    features = load_features()
    text_X, image_X = feature_matrix(dev, features, "text"), feature_matrix(dev, features, "image")
    decision = assess_text(bundle, text_X)
    asked = decision["ask"]
    corrupted = np.load(corrupted_features_file("dev"))
    assert list(corrupted["image_id"]) == list(dev["image_id"]), "run extract_corrupted_features.py again"
    passes = assess_photo(bundle, text_X, decision["text_probs"], image_X, corrupted["sharpness"][0])["use"]
    photo_kb = np.array([(CRISISMMD_DIR / path).stat().st_size for path in dev["image_path"]]) / 1024

    start = time.perf_counter()
    train_system(pairs[(pairs["split"] == "train") & pairs["agree"]], features)
    training_seconds = time.perf_counter() - start
    clip_parameters = sum(p.numel() for p in model.parameters())
    extraction = json.loads((RESULTS_DIR / "feature_extraction.json").read_text(encoding="utf-8"))

    def per_reports(asked_share: float) -> dict:
        return {"text tokens": round(PER * text_tokens.mean()),
                "photo tokens": round(PER * asked_share * photo_tokens),
                "photos": round(PER * asked_share)}

    resources = {
        "measured": {"date": date.today().isoformat(), "inputs": f"agreeing dev reports ({len(dev)})",
                     "timed reports per device": len(reports),
                     "share of the timed reports asked for a photo": asked_among_timed,
                     "system": DEMO_MODEL_FILE.name},
        "hardware and software": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu": platform.processor(), "cpu threads used by PyTorch": torch.get_num_threads(),
            "os": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "transformers": transformers.__version__},
        "tokens": {
            "text tokens per report": {"mean": round(float(text_tokens.mean()), 1),
                                       "p50": int(np.percentile(text_tokens, 50)),
                                       "p95": int(np.percentile(text_tokens, 95)),
                                       "max": int(text_tokens.max()),
                                       "share cut at 77": round(float((text_tokens > 77).mean()), 4)},
            "tokens per photo": photo_tokens,
            f"per {PER} reports": {"never": per_reports(0.0), "learned": per_reports(float(asked.mean())),
                                   "always": per_reports(1.0)}},
        "photo data": {
            "photo file size (KB)": {"mean": round(float(photo_kb.mean()), 1),
                                     "p50": round(float(np.percentile(photo_kb, 50)), 1),
                                     "p95": round(float(np.percentile(photo_kb, 95)), 1)},
            f"MB sent per {PER} reports": {
                "never": 0.0,
                "learned": round(float(photo_kb[asked].sum() / len(dev) * PER / 1024), 1),
                "always": round(float(photo_kb.mean() * PER / 1024), 1)}},
        "photo requests": {
            "share of reports asked (learned)": round(float(asked.mean()), 4),
            "share of requested photos that fail the checks": round(float((~passes[asked]).mean()), 4),
            f"reporters asked again per {PER} reports": round(PER * float((asked & ~passes).mean()))},
        "memory and size": {
            **memory,
            "CLIP parameters (millions)": round(clip_parameters / 1e6, 1),
            "CLIP weights, 32-bit (MB)": round(clip_parameters * 4 / 2**20),
            "demo model file (KB)": round(DEMO_MODEL_FILE.stat().st_size / 1024)},
        "one-off costs": {
            "CLIP embeddings of all pairs (s)": extraction["seconds"],
            "pairs embedded": extraction["pairs"],
            "embedding device": extraction["device"],
            "training the whole system on the CPU (s)": round(training_seconds, 1)},
    }
    (RESULTS_DIR / "resources.json").write_text(json.dumps(resources, indent=2) + "\n", encoding="utf-8",
                                                newline="\n")
    print(latency.to_string(index=False))
    print()
    print(json.dumps(resources, indent=2))


if __name__ == "__main__":
    main()
