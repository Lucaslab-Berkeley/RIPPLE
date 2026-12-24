"""Tests of the depth motion model, its file and its fit, on analytic score maps."""

import json

import numpy as np
import pytest

from ripple.core.depth_motion import (
    CorrelationMaps,
    DepthMotion,
    centred_basis,
    curve_agreement,
    exposure_knots,
    fit_depth_motion,
    natural_spline_matrix,
)

G = 16
START, END = 3.0 * np.arange(G), 3.0 * np.arange(G) + 3.0
MIDDLE = (START + END) / 2
WEIGHT = np.exp(-MIDDLE / 15) / np.exp(-MIDDLE / 15).sum()
KNOTS = exposure_knots(MIDDLE[0], MIDDLE[-1], 6)
SPACING = 0.5


def _centred(curve):
    return curve - (WEIGHT[:, None] * curve).sum(0)


def _truth(gradient_scale=1.0):
    """A shift (A) and a gradient (A per A) that decay with exposure, centred."""
    decay = 1 - np.exp(-MIDDLE / 8)
    shift = np.stack([1.5 * decay, -0.8 * decay], 1)
    gradient = gradient_scale * np.stack([-0.002 * decay, 0.008 * decay], 1)
    return _centred(shift), _centred(gradient)


def _maps(shift, gradient, defocus, noise=0.25, seed=0, offset_sd=0.5):
    """Gaussian score peaks where each particle is in each group, plus noise."""
    rng = np.random.default_rng(seed)
    n = len(defocus)
    grid = np.arange(-20, 21) * SPACING
    offset = rng.normal(0, offset_sd, (n, 1, 2))
    depth = defocus - defocus.mean()
    centre = offset + shift[None] + depth[:, None, None] * gradient[None]
    r2 = (grid[None, None, :, None] - centre[..., 0, None, None]) ** 2 + (
        grid[None, None, None, :] - centre[..., 1, None, None]
    ) ** 2
    signal = 12 * WEIGHT[None, :, None, None] * np.exp(-r2 / (2 * 2.0**2))
    # noise as smooth as the peaks, with unit variance in the sum over groups
    white = rng.normal(size=(n, G, len(grid), len(grid)))
    f = np.fft.fftfreq(len(grid), SPACING)
    smooth = np.exp(-2 * np.pi**2 * (f[:, None] ** 2 + f[None] ** 2) * 2.0)
    white = np.fft.ifft2(np.fft.fft2(white) * smooth).real
    white *= np.sqrt(WEIGHT)[None, :, None, None] / white.std()
    return CorrelationMaps((signal + noise * white).astype(np.float32), SPACING)


def _fit(maps, defocus, **kwargs):
    return fit_depth_motion(maps, defocus, START, END, WEIGHT, KNOTS, **kwargs)


def test_knots_get_denser_early():
    knots = exposure_knots(0.5, 49.5, 9, 1.5)
    assert knots[0] == 0.5 and np.isclose(knots[-1], 49.5)
    steps = np.diff(knots)
    assert np.allclose(steps[1:] / steps[:-1], 1.5)
    with pytest.raises(ValueError):
        exposure_knots(1.0, 1.0)


def test_spline_matrix_reproduces_lines_and_extends_them():
    knots = np.array([1.0, 2.0, 5.0, 9.0])
    x = np.array([-3.0, 1.0, 4.0, 9.0, 20.0])
    matrix = natural_spline_matrix(knots, x)
    assert np.allclose(matrix.sum(1), 1)
    assert np.allclose(matrix @ (2 * knots + 1), 2 * x + 1)


def test_basis_curves_are_centred_and_orthonormal():
    spline = natural_spline_matrix(KNOTS, MIDDLE)
    curves = spline @ centred_basis(spline, WEIGHT)
    assert curves.shape == (G, len(KNOTS) - 1)
    assert np.allclose(WEIGHT @ curves, 0, atol=1e-12)
    assert np.allclose(curves.T @ curves, np.eye(curves.shape[1]))


def test_map_derivatives_match_finite_differences():
    shift, gradient = _truth()
    maps = _maps(shift, gradient, np.linspace(-300, 300, 5))
    rows = np.arange(5)
    at = np.random.default_rng(1).uniform(-4, 4, (5, G, 2))
    _, grad, hess = maps.evaluate(rows, at)
    h = 1e-4
    for axis in (0, 1):
        step = h * np.eye(2)[axis]
        up, down = maps.evaluate(rows, at + step), maps.evaluate(rows, at - step)
        assert np.allclose((up[0] - down[0]) / (2 * h), grad[..., axis], atol=1e-5)
        assert np.allclose((up[1] - down[1]) / (2 * h), hess[..., axis], atol=1e-4)
    # at a sample the interpolation returns the sample
    node = np.zeros((5, G, 2)) + SPACING * np.array([3, -4])
    assert np.allclose(maps.evaluate(rows, node)[0], maps.values[:, :, 23, 16], 1e-4)


def test_fit_recovers_shift_and_gradient():
    defocus = 9000 + np.random.default_rng(5).uniform(-500, 500, 80)
    shift, gradient = _truth()
    motion, details = _fit(_maps(shift, gradient, defocus), defocus)
    assert np.isclose(motion.reference_defocus, defocus.mean())
    scale = np.sqrt((WEIGHT[:, None] * gradient**2).sum())
    error = np.sqrt((WEIGHT[:, None] * (motion.gradient - gradient) ** 2).sum())
    assert error < 0.1 * scale
    assert np.sqrt((WEIGHT[:, None] * (motion.shift - shift) ** 2).sum()) < 0.1
    # centred, so no depth moves as a whole
    assert np.allclose(WEIGHT @ motion.shift, 0, atol=1e-9)
    assert np.allclose(WEIGHT @ motion.gradient, 0, atol=1e-12)
    check = motion.held_out
    assert check["gain_percent"] > 5 * check["gain_percent_se"] > 0
    assert check["gradient_agreement_of_halves"] > 0.95
    assert np.bincount(details["half"]).tolist() == [40, 40]
    assert details["clamped"] == 0


def test_fit_finds_nothing_when_nothing_moves():
    defocus = 9000 + np.random.default_rng(6).uniform(-500, 500, 80)
    still = np.zeros((G, 2))
    motion, _ = _fit(_maps(still, still, defocus), defocus)
    _, moving = _truth()
    rms = np.sqrt((WEIGHT[:, None] * motion.gradient**2).sum())
    assert rms < 0.05 * np.sqrt((WEIGHT[:, None] * moving**2).sum())
    assert abs(motion.held_out["gain_percent"]) < 0.5
    assert motion.held_out["gain_percent"] < 2 * motion.held_out["gain_percent_se"]


def test_a_constant_gradient_is_left_to_the_particles_positions():
    """A tilt that does not change only moves the particles: it must fit as zero."""
    defocus = 9000 + np.random.default_rng(7).uniform(-150, 150, 60)
    still = np.zeros((G, 2))
    constant = still + np.array([0.004, 0.0])
    motion, _ = _fit(_maps(still, constant, defocus), defocus)
    assert np.abs(motion.gradient).max() < 0.1 * 0.004


def test_same_defocus_is_refused():
    maps = _maps(np.zeros((G, 2)), np.zeros((G, 2)), np.full(8, 9000.0))
    with pytest.raises(ValueError, match="same defocus"):
        _fit(maps, np.full(8, 9000.0))


def _example():
    shift, gradient = np.stack([KNOTS, -KNOTS], 1) / 10, np.stack([KNOTS**0, KNOTS], 1)
    spline = natural_spline_matrix(KNOTS, MIDDLE)
    return DepthMotion(
        START, END, spline @ shift, spline @ gradient * 1e-3, WEIGHT, 9000.0, KNOTS,
        shift, gradient * 1e-3, {"particles": 3}, {"movie": "a"},
    )  # fmt: skip


def test_file_round_trips(tmp_path):
    motion = _example()
    motion.to_json(tmp_path / "m.json")
    back = DepthMotion.from_json(tmp_path / "m.json")
    for name, value in vars(motion).items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(getattr(back, name), value), name
        else:
            assert getattr(back, name) == value, name
    data = json.loads((tmp_path / "m.json").read_text())
    assert data["gradient_x"] == motion.gradient[:, 1].tolist()  # (y, x) order
    assert "p + displacement" in data["conventions"]["displacement"]
    data["format"] = "other"
    (tmp_path / "m.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not a depth motion file"):
        DepthMotion.from_json(tmp_path / "m.json")


def test_displacement_at_a_defocus_and_other_frames():
    motion = _example()
    u = motion.displacement([9000.0, 9100.0])
    assert u.shape == (2, G, 2)
    assert np.allclose(u[0], motion.shift)
    assert np.allclose(u[1] - u[0], 100 * motion.gradient)
    # the splines at the file's own exposures give the file's own rows
    assert np.allclose(motion.displacement(9100.0, MIDDLE), u[1:])
    fine = np.linspace(0.5, 47.5, 48)
    weight = np.exp(-fine / 9)
    centred = motion.displacement([8800.0, 9100.0], fine, weight)
    assert np.allclose(np.einsum("f,mfc->mc", weight, centred), 0, atol=1e-9)
    moved = motion.displacement([8800.0, 9100.0], fine) - centred
    assert np.allclose(moved, moved[:, :1])  # centring only removes a constant


def test_curve_agreement():
    _, gradient = _truth()
    assert np.isclose(curve_agreement(gradient, 2 * gradient, WEIGHT), 1)
    assert np.isclose(curve_agreement(gradient, -gradient, WEIGHT), -1)
    assert curve_agreement(gradient, 0 * gradient, WEIGHT) == 0
