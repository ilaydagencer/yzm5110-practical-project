import hashlib

from askphoto.checksums import sha256_of_file, summarise_folder


def test_sha256_of_file_matches_hashlib(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"hello")
    assert sha256_of_file(path) == hashlib.sha256(b"hello").hexdigest()


def test_summary_counts_files_and_bytes_and_skips_hidden(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"abc")
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "b.jpg").write_bytes(b"12345")
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache" / "ignored.txt").write_bytes(b"not counted")

    summary = summarise_folder(tmp_path)

    assert summary["files"] == 2
    assert summary["bytes"] == 8


def test_summary_changes_when_one_file_changes(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"abc")
    before = summarise_folder(tmp_path)["combined_sha256"]
    (tmp_path / "a.txt").write_bytes(b"abd")
    after = summarise_folder(tmp_path)["combined_sha256"]
    assert before != after
