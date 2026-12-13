"""Reproduce every result of the project with one command.

    python scripts/reproduce.py                 the dev results, the resource measures and the demo model
    python scripts/reproduce.py --split test    the test results: the single test run (docs/PROTOCOL.md)

Each step runs one script of scripts/, in order. The data is downloaded if it is
missing and always checked against its checksums. Two slow steps are skipped when
their output is already on disk: the CLIP embeddings (about 14 minutes on a
laptop GPU) and the embeddings of the damaged photos (about 5 minutes per split);
--from-scratch runs them again.

At the end, the result files that differ from the versions in Git are listed.
The resource measures (results/latency.csv, results/resources.json) always
differ a little, because they are timings.

The test run needs a clean working tree, so that the commit written in the
experiment log is exactly the code that ran.
"""

import argparse
import os
import subprocess
import sys
import time

from askphoto.paths import CRISISMMD_DIR, FEATURES_FILE, REPO_ROOT, corrupted_features_file

SCRIPTS = REPO_ROOT / "scripts"
TIMINGS = {"results/latency.csv", "results/resources.json"}


def git(*args: str) -> str | None:
    """Output of a git command in the repository, or None if git is not available."""
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def code_changes(porcelain: str) -> list[str]:
    """Lines of `git status --porcelain` for files outside results/: changes to the code or the docs."""
    return [line for line in porcelain.splitlines() if not line[3:].startswith("results/")]


def steps(split: str, from_scratch: bool) -> list[tuple[str, list[str], bool]]:
    """(what it does, script and arguments, skip it) for every step."""
    if CRISISMMD_DIR.exists():
        data = ("check the data against its checksums", ["download_data.py", "--check"], False)
    else:
        data = ("download and check the data", ["download_data.py"], False)
    dev_steps = [
        ("data summary", ["describe_data.py"], False),
        ("CLIP embeddings of every pair", ["extract_features.py"], FEATURES_FILE.exists()),
        ("damaged dev photos", ["extract_corrupted_features.py", "--split", "dev"],
         corrupted_features_file("dev").exists()),
        ("regularisation, chosen on train (D12)", ["choose_regularisation.py"], False),
        ("designs of the learned policy (D13)", ["compare_policy_designs.py"], False),
        ("baselines", ["train_baselines.py"], False),
        ("photo-request policies", ["evaluate_policies.py"], False),
        ("robustness tests", ["evaluate_robustness.py"], False),
        ("intervals and criteria", ["evaluate_criteria.py"], False),
        ("errors by stage and every pair's predictions", ["analyse_errors.py"], False),
        ("time, tokens, photo data and memory", ["measure_resources.py"], False),
        ("demo model", ["export_demo_model.py"], False),
    ]
    test_steps = [
        ("damaged test photos", ["extract_corrupted_features.py", "--split", "test"],
         corrupted_features_file("test").exists()),
        ("photo-request policies", ["evaluate_policies.py", "--split", "test"], False),
        ("robustness tests", ["evaluate_robustness.py", "--split", "test"], False),
        ("intervals and criteria", ["evaluate_criteria.py", "--split", "test"], False),
        ("errors by stage and every pair's predictions", ["analyse_errors.py", "--split", "test"], False),
    ]
    chosen = dev_steps if split == "dev" else test_steps
    if from_scratch:
        chosen = [(name, command, False) for name, command, _ in chosen]
    return [data] + chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--from-scratch", action="store_true", help="also run the slow steps again")
    args = parser.parse_args()

    commit = (git("rev-parse", "--short", "HEAD") or "unknown").strip()
    if args.split == "test":
        porcelain = git("status", "--porcelain")
        if porcelain is None:
            print("Git is not available, so the working tree cannot be checked.")
        changed = code_changes(porcelain or "")
        if changed:
            print("The test run needs a clean working tree. Commit or remove these changes first:")
            print("\n".join(changed))
            return 1
    print(f"Reproducing the {args.split} results on commit {commit}.\n", flush=True)

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}
    durations = []
    for name, command, skip in steps(args.split, args.from_scratch):
        if skip:
            print(f"--- {name}: skipped, the output is already on disk\n", flush=True)
            durations.append((name, "skipped"))
            continue
        print(f"--- {name}: python scripts/{' '.join(command)}", flush=True)
        start = time.perf_counter()
        result = subprocess.run([sys.executable, "-W", "ignore", str(SCRIPTS / command[0]), *command[1:]],
                                cwd=REPO_ROOT, env=env)
        seconds = time.perf_counter() - start
        durations.append((name, f"{seconds:.0f} s"))
        if result.returncode != 0:
            print(f"\nStopped: {command[0]} failed after {seconds:.0f} s.")
            return result.returncode
        print(flush=True)

    print(f"Done on commit {commit}. Time per step:")
    for name, duration in durations:
        print(f"  {duration:>8}  {name}")
    status = git("status", "--porcelain", "--untracked-files=all", "--", "results", "models")
    if status is None:
        print("\nGit is not available, so the results were not compared with the committed versions.")
        return 0
    changed = [line[3:] for line in status.splitlines()]
    differing = sorted(path for path in changed if path not in TIMINGS)
    if differing:
        print("\nThese result files differ from the versions in Git, or are new:")
        print("\n".join(f"  {path}" for path in differing))
    else:
        print("\nEvery result file matches the version in Git (timings excepted).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
