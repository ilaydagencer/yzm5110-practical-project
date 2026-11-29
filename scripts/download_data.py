"""Download CrisisMMD v2.0 from its official Hugging Face copy and check it.

The files go to data/crisismmd/, which is git-ignored. The download is pinned
to one revision of the dataset, so everyone gets exactly the same files.

Usage, from the repository folder with the project venv:
    python scripts/download_data.py                  download, then check
    python scripts/download_data.py --check          only check the files
    python scripts/download_data.py --write-expected record the expected summary
"""

import argparse
import json
import sys
import time

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from askphoto.checksums import summarise_folder
from askphoto.paths import CHECKSUMS_DIR, CRISISMMD_DIR

REPO_ID = "QCRI/CrisisMMD"
REVISION = "10a5626ba112ab9c50369c473a2062bcf205d708"  # dataset commit used in this project
EXPECTED_FILE = CHECKSUMS_DIR / "crisismmd_v2.json"
MAX_ATTEMPTS = 10
WAIT_SECONDS = 300


def download() -> None:
    """Download all files, waiting and trying again if Hugging Face limits the requests.

    The dataset has 18,082 separate image files. Without a Hugging Face login the
    server may answer "429 Too Many Requests" part of the way through. Files that
    are already on disk are skipped on the next attempt, so the download continues
    where it stopped.
    """
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            snapshot_download(repo_id=REPO_ID, repo_type="dataset", revision=REVISION,
                              local_dir=CRISISMMD_DIR, max_workers=4)
            return
        except (HfHubHTTPError, LocalEntryNotFoundError) as error:
            if attempt == MAX_ATTEMPTS:
                raise
            print(f"Attempt {attempt} stopped ({type(error).__name__}). "
                  f"Waiting {WAIT_SECONDS // 60} minutes before continuing ...", flush=True)
            time.sleep(WAIT_SECONDS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="do not download, only check")
    parser.add_argument("--write-expected", action="store_true",
                        help="save the summary of the current files as the expected one")
    args = parser.parse_args()

    if not args.check:
        print(f"Downloading {REPO_ID} at revision {REVISION[:7]} to {CRISISMMD_DIR} ...", flush=True)
        download()

    print("Computing the summary of the downloaded files ...")
    summary = {"repo_id": REPO_ID, "revision": REVISION, **summarise_folder(CRISISMMD_DIR)}
    print(json.dumps(summary, indent=2))

    if args.write_expected:
        CHECKSUMS_DIR.mkdir(exist_ok=True)
        EXPECTED_FILE.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved the expected summary to {EXPECTED_FILE}")
        return 0

    expected = json.loads(EXPECTED_FILE.read_text(encoding="utf-8"))
    if summary == expected:
        print("Check passed: the files match the expected summary.")
        return 0
    print("Check FAILED: the files differ from the expected summary.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
