import importlib.util
import json

from askphoto.paths import REPO_ROOT

spec = importlib.util.spec_from_file_location("views", REPO_ROOT / "app" / "views.py")
views = importlib.util.module_from_spec(spec)
spec.loader.exec_module(views)


def test_the_results_view_says_so_when_the_results_are_missing(tmp_path):
    assert views.load_results(tmp_path) is None
    assert "scripts/reproduce.py --split test" in views.results_view(None)


def test_the_problem_view_shows_the_five_steps():
    page = views.problem_view()

    assert page.count('<span class="n">') == 5
    assert "CrisisMMD" in page


def test_the_chart_draws_every_policy_and_carries_its_values_for_the_tooltip():
    results = views.load_results()   # the committed results of the single test run
    if results is None:
        return
    chart = views.curve_svg(results)

    assert chart.count("<polyline") == len(views.SERIES)
    series = json.loads(chart.split("data-series='")[1].split("'")[0])
    assert [s["name"] for s in series] == [name for _, name, _ in views.SERIES]
    assert series[0]["values"][6] == round(results["learned"][0], 4)   # AskPhoto at 30%


def test_the_slider_starts_at_30_percent_and_explains_values_above_100_percent():
    results = views.load_results()
    if results is None:
        return
    control = views.share_control(results)

    assert 'type="range"' in control and 'value="6"' in control   # 0%, 5%, ..., 30% is the 7th step
    assert views.share_readout(results, 0.3)["photos"] == "300"
    assert "Above 100%" in views.share_readout(results, 0.5)["others"]   # AskPhoto beats every photo at 50%
