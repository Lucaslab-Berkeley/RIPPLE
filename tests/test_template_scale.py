"""Tests of the template scale's line, its file and its fit, on analytic scores."""

import numpy as np
import pytest

from ripple.core.template_scale import (
    ScaleScores,
    TemplateScale,
    fit_template_scale,
    stretch_matrices,
)

SCALES = np.linspace(-2.5, 2.5, 21)
EXPOSURE = np.arange(1.0, 50.0, 4.0)


def _movie(n, line, seed, noise=0.0):
    """Scores that peak, in each group, where the line says, with equal noise."""
    rng = np.random.default_rng(seed)
    share = np.exp(-EXPOSURE / 20)
    share /= share.sum()
    peak = line[0] + line[1] * EXPOSURE
    amplitude = rng.uniform(8, 14, (n, 1, 1))
    curve = np.exp(-((SCALES[None] - peak[:, None]) ** 2) / (2 * 2.0**2))
    correlation = amplitude * share[None, :, None] * curve[None]
    wobble = rng.normal(size=(n, len(share), 3)) @ np.stack(
        [SCALES**p for p in (0, 1, 2)]
    )
    correlation = correlation + noise * np.sqrt(share)[None, :, None] * wobble / 3
    return ScaleScores(SCALES, correlation, EXPOSURE)


@pytest.mark.parametrize("n", [48, 49])
def test_stretching_moves_features_about_the_centre(n):
    x = np.arange(n) - n // 2

    def signal(at):
        return np.exp(-((at - 9.0) ** 2) / 8) + 0.5 * np.exp(-((at + 6.0) ** 2) / 8)

    matrices = stretch_matrices(n, np.array([0.0, 3.0, -2.0])).double().numpy()
    for matrix, factor in zip(matrices, (1.0, 1.03, 0.98), strict=True):
        assert np.allclose(matrix @ signal(x), signal(factor * x), atol=2e-4)
    # a positive scale is a smaller particle: the peak at +9 moves inwards
    fine = matrices[1] @ signal(x)
    assert (fine * x)[x > 4].sum() / fine[x > 4].sum() < 9.0


def test_scores_interpolate_the_grid():
    movie = _movie(5, (0.3, -0.03), 0)
    flat = np.full(len(EXPOSURE), SCALES[7])
    share = np.exp(-EXPOSURE / 20) / np.exp(-EXPOSURE / 20).sum()
    peak = 0.3 - 0.03 * EXPOSURE
    expected = (share * np.exp(-((SCALES[7] - peak) ** 2) / 8)).sum()
    ratio = movie.score(flat) / movie.unscaled
    zero = (share * np.exp(-(peak**2) / 8)).sum()
    assert np.allclose(ratio, expected / zero)
    assert np.allclose(movie.score(flat * 0 + 99), movie.score(flat * 0 + 2.5))


@pytest.mark.parametrize("n_movies", [4, 1])
def test_line_is_recovered_and_checked_on_particles_left_out(n_movies):
    line = (0.4, -0.035)
    movies = {f"m{i}": _movie(40, line, i, noise=0.05) for i in range(n_movies)}
    scale, gains = fit_template_scale(movies)
    check = scale.held_out
    assert abs(scale.slope - line[1]) < 4 * check["slope_se"] < 0.02
    assert abs(scale.intercept - line[0]) < 4 * check["intercept_se"] < 0.3
    assert check["left_out"] == ("movie" if n_movies == 4 else "particles")
    assert check["particles"] == 40 * n_movies == sum(len(g) for g in gains.values())
    assert check["gain_percent"] > 5 * check["gain_percent_se"] > 0
    assert scale.exposure_range == (1.0, 49.0)


def test_no_change_of_size_gives_no_line():
    movies = {f"m{i}": _movie(40, (0.0, 0.0), i, noise=0.05) for i in range(3)}
    scale, _ = fit_template_scale(movies)
    assert np.abs(scale.percent([1.0, 49.0])).max() < 0.15
    assert scale.held_out["gain_percent"] < 0.1


def test_file_round_trips(tmp_path):
    scale = TemplateScale(0.25, -0.03, (0.5, 49.5), {"particles": 3}, {"program": "x"})
    scale.to_json(tmp_path / "s.json")
    assert TemplateScale.from_json(tmp_path / "s.json") == scale
    assert np.allclose(scale.percent([0.0, 50.0]), [0.25, -1.25])
    (tmp_path / "s.json").write_text('{"format": "other"}')
    with pytest.raises(ValueError, match="not a template scale file"):
        TemplateScale.from_json(tmp_path / "s.json")
