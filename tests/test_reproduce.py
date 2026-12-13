import importlib.util

from askphoto.paths import REPO_ROOT

spec = importlib.util.spec_from_file_location("reproduce", REPO_ROOT / "scripts" / "reproduce.py")
reproduce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduce)


def test_only_changes_outside_results_block_the_test_run():
    porcelain = " M scripts/evaluate_policies.py\n?? results/main_test.csv\n M results/main_dev.csv\n?? notes.md\n"

    assert reproduce.code_changes(porcelain) == [" M scripts/evaluate_policies.py", "?? notes.md"]


def test_the_test_run_only_scores_the_test_split_after_checking_the_data():
    data_check, *scored = reproduce.steps("test", from_scratch=True)

    assert data_check[1][0] == "download_data.py"
    assert [command[-2:] for _, command, _ in scored] == [["--split", "test"]] * len(scored)
    assert [command[0] for _, command, _ in scored] == [
        "extract_corrupted_features.py", "evaluate_policies.py", "evaluate_robustness.py",
        "evaluate_criteria.py", "analyse_errors.py"]


def test_the_dev_run_never_touches_the_test_split():
    for _, command, _ in reproduce.steps("dev", from_scratch=True):
        assert "test" not in command
