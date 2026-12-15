import importlib.util

import pytest

from askphoto.paths import REPO_ROOT

spec = importlib.util.spec_from_file_location("build_space", REPO_ROOT / "scripts" / "build_space.py")
build_space = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_space)


def test_the_space_folder_has_everything_the_demo_needs(tmp_path):
    space = tmp_path / "space"
    files = {path.relative_to(space).as_posix() for path in build_space.build(space)}

    assert {"app/app.py", "app/views.py", "src/askphoto/demo.py", "models/askphoto_demo.joblib",
            "results/main_test.csv", "requirements.txt", "README.md"} <= files
    assert any(name.startswith("app/samples/") for name in files)
    assert "sdk: gradio" in (space / "README.md").read_text(encoding="utf-8")
    assert "torch==2.8" in (space / "requirements.txt").read_text(encoding="utf-8")   # ZeroGPU


def test_the_build_does_not_overwrite_a_folder_it_did_not_make(tmp_path):
    (tmp_path / "notes.txt").write_text("keep me", encoding="utf-8")

    with pytest.raises(SystemExit):
        build_space.build(tmp_path)
    assert (tmp_path / "notes.txt").exists()
