"""Summarise a folder of files so that a download can be checked later.

The summary has three numbers: how many files there are, their total size,
and one SHA-256 hash computed over the hashes of all files. If a single file
is missing, added or changed, the combined hash changes.
"""

import hashlib
from pathlib import Path


def sha256_of_file(path: Path) -> str:
    """Return the SHA-256 hash of one file, reading it in 1 MB pieces."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(piece)
    return digest.hexdigest()


def summarise_folder(root: Path) -> dict:
    """Count, total size and combined SHA-256 of all files under root.

    Files inside hidden folders or with hidden names (starting with ".")
    are skipped; the download tool keeps its own cache there.
    """
    lines = []
    total_bytes = 0
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or any(part.startswith(".") for part in relative.parts):
            continue
        lines.append(f"{sha256_of_file(path)}  {relative.as_posix()}")
        total_bytes += path.stat().st_size
    combined = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return {"files": len(lines), "bytes": total_bytes, "combined_sha256": combined}
