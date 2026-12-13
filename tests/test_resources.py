import pytest

from askphoto.resources import latency_summary, peak_ram_mb, visual_tokens


def test_latency_summary_gives_the_median_and_the_95th_percentile():
    summary = latency_summary(range(1, 101))   # 1 ms to 100 ms

    assert summary["p50_ms"] == pytest.approx(50.5)
    assert summary["p95_ms"] == pytest.approx(95.05)
    assert summary["mean_ms"] == pytest.approx(50.5)


def test_clip_vit_b32_makes_50_tokens_from_a_224_pixel_image():
    assert visual_tokens(224, 32) == 7 * 7 + 1


def test_peak_memory_is_a_positive_number_or_unknown():
    peak = peak_ram_mb()

    assert peak is None or peak > 1
