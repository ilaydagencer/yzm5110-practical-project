"""Compute CLIP embeddings of damaged photos for one split (docs/PROTOCOL.md).

Every agreeing humanitarian pair of the split is embedded in 13 versions: the
clean CLIP view ("none") and four kinds of damage at three strengths, such as
"blur_2". The brightness and sharpness of every version are saved too, for the
photo quality check.

Output (git-ignored): data/features/clip_vit_b32_corrupted_<split>.npz, with
    image_id    one id per pair
    versions    the 13 version names
    image       embeddings, shape (versions, pairs, 512)
    brightness  shape (versions, pairs)
    sharpness   shape (versions, pairs)
A summary goes to results/corrupted_features_<split>.json.

Usage, from the repository folder with the project venv:
    python scripts/extract_corrupted_features.py --split dev
    python scripts/extract_corrupted_features.py --split dev --limit 64   quick check, nothing is saved
"""

import argparse
import json
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from askphoto.corruptions import KINDS, STRENGTHS, clip_view, corrupt
from askphoto.data import load_pairs
from askphoto.features import embed_image_batch, load_clip
from askphoto.models import load_features
from askphoto.paths import CRISISMMD_DIR, FEATURES_FILE, RESULTS_DIR
from askphoto.quality import brightness, sharpness

BATCH_SIZE = 64
VERSIONS = [("none", None, None)] + [(f"{kind}_{strength}", kind, strength)
                                     for kind in KINDS for strength in STRENGTHS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--limit", type=int, help="only use the first N pairs and save nothing")
    args = parser.parse_args()

    pairs = load_pairs("humanitarian")
    pairs = pairs[pairs["agree"] & (pairs["split"] == args.split)]
    pairs = pairs.sort_values("image_id").reset_index(drop=True)
    if args.limit:
        pairs = pairs.head(args.limit)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_clip(device)
    image = np.zeros((len(VERSIONS), len(pairs), 512), dtype=np.float32)
    bright = np.zeros((len(VERSIONS), len(pairs)), dtype=np.float32)
    sharp = np.zeros((len(VERSIONS), len(pairs)), dtype=np.float32)

    start_time = time.time()
    for start in tqdm(range(0, len(pairs), BATCH_SIZE), desc=args.split):
        paths = pairs["image_path"].iloc[start:start + BATCH_SIZE]
        views = [clip_view(Image.open(CRISISMMD_DIR / path)) for path in paths]
        rows = slice(start, start + len(views))
        for v, (_, kind, strength) in enumerate(VERSIONS):
            photos = views if kind is None else [corrupt(view, kind, strength, seed=start + i)
                                                 for i, view in enumerate(views)]
            image[v, rows] = embed_image_batch(photos, model, processor, device)
            bright[v, rows] = [brightness(photo) for photo in photos]
            sharp[v, rows] = [sharpness(photo) for photo in photos]
    seconds = time.time() - start_time

    # Sanity check: "none" should match the embeddings of the original photos (cosine close to 1).
    clean = load_features()
    clean_image = clean["image"][[clean["index"][image_id] for image_id in pairs["image_id"]]]
    summary = {
        "split": args.split,
        "pairs": len(pairs),
        "seconds": round(seconds, 1),
        "versions": {
            name: {
                "mean_cosine_to_original": round(float((image[v] * clean_image).sum(axis=1).mean()), 4),
                "mean_brightness": round(float(bright[v].mean()), 1),
                "median_sharpness": round(float(np.median(sharp[v])), 1),
            }
            for v, (name, _, _) in enumerate(VERSIONS)
        },
    }
    print(json.dumps(summary, indent=2))

    if args.limit:
        print("Quick check only: nothing was saved.")
        return
    out_file = FEATURES_FILE.parent / f"clip_vit_b32_corrupted_{args.split}.npz"
    np.savez(out_file, image_id=pairs["image_id"].to_numpy(dtype=str),
             versions=np.array([name for name, _, _ in VERSIONS]),
             image=image, brightness=bright, sharpness=sharp)
    report_file = RESULTS_DIR / f"corrupted_features_{args.split}.json"
    report_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved {out_file} and {report_file}")


if __name__ == "__main__":
    main()
