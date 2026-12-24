# pylint: disable=duplicate-code
r"""The particles' apparent size against the exposure.

A particle's image can change size a little as the exposure accumulates, so that no
single template fits every frame. Here the size is measured against the template, for a
whole data set at once: one straight line in exposure::

    scale(e) = intercept + slope * e        (percent)

Conventions (also written into the file)
----------------------------------------
The particle's image at ``r``, from the particle's own centre, is the template's
projection at ``(1 + scale / 100) r``. So a positive scale is a particle that looks
*smaller* than the template, and a negative slope a particle that grows. This is the
convention of the anisotropic magnification matrix of a Leopard-EM particle table: the
scaled template is the one projected with ``(1 + scale / 100) * mag_matrix``.

The scale belongs to the template. It must not be applied to the micrograph as a
magnification, which would also move the particles.

The fit
-------
Each particle's pose, defocus, position and motion are fixed. Its score in the sum is
the sum over frame groups of its correlation with the template, at a scale for each
group. The line maximises the mean over particles of this score, relative to its value
at zero scale.

Scaling a template also changes its strength and how it falls off with frequency, which
radiation damage and the frame weights change too. So the template at every scale is
given the unscaled template's power in each ring of frequencies. The scale is then set
by the pattern alone, whether or not the weights match the damage, and each frame group
keeps its share of the sum.
"""

from __future__ import annotations

# torch.fft functions are callable; pylint cannot tell
# pylint: disable=not-callable
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from ripple.core.particle_pieces import (
    particle_template_filter,
    real_projections,
    rfft_grid_bins,
)

FORMAT = "ripple_template_scale"
VERSION = 1
CONVENTIONS = {
    "scale": (
        "percent, scale(e) = intercept + slope * e; the particle's image at r from its "
        "own centre is the template's projection at (1 + scale / 100) r, so a positive "
        "scale is a particle that looks smaller than the template"
    ),
    "use": (
        "project the template with (1 + scale / 100) * mag_matrix; do not apply it to "
        "the micrograph, which would move the particles"
    ),
    "exposure": "e-/A^2, including any pre-exposure",
}
N_FOLDS = 10  # random parts of the particles, when there are too few movies


@dataclass
class TemplateScale:
    """The particles' size against the exposure, for a data set (module docstring).

    Attributes
    ----------
    intercept, slope : float
        ``scale(e) = intercept + slope * e``, percent and percent per e-/A^2.
    exposure_range : tuple[float, float]
        Exposures measured, e-/A^2.
    held_out : dict
        The change in score of particles that were not fitted.
    provenance : dict
        How the file was made.
    """

    intercept: float
    slope: float
    exposure_range: tuple[float, float]
    held_out: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def percent(self, exposure: Any) -> np.ndarray:
        """The scale at `exposure`, percent."""
        return np.asarray(self.intercept + self.slope * np.asarray(exposure, float))

    def to_json(self, path: str | Path) -> None:
        """Write the file (plain JSON; the conventions are written with it)."""
        data = {
            "format": FORMAT,
            "version": VERSION,
            "conventions": CONVENTIONS,
            "intercept": self.intercept,
            "slope": self.slope,
            "exposure_range": list(self.exposure_range),
            "held_out": self.held_out,
            "provenance": self.provenance,
        }
        Path(path).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> TemplateScale:
        """Read a file written by :meth:`to_json`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"{path} is not a template scale file")
        if data["version"] > VERSION:
            raise ValueError(f"{path} has version {data['version']}, newer than this")
        low, high = data["exposure_range"]
        return cls(
            intercept=float(data["intercept"]),
            slope=float(data["slope"]),
            exposure_range=(float(low), float(high)),
            held_out=data.get("held_out", {}),
            provenance=data.get("provenance", {}),
        )


class ScaleScores:
    """One movie's scores against the template's scale, per frame group.

    Parameters
    ----------
    scales : np.ndarray
        ``(m,)`` increasing scales, percent.
    correlation : np.ndarray
        ``(n, g, m)`` correlation of each particle and group with the template at each
        scale.
    exposure : np.ndarray
        ``(g,)`` mid exposure of each group, e-/A^2.
    """

    def __init__(
        self, scales: np.ndarray, correlation: np.ndarray, exposure: np.ndarray
    ) -> None:
        self.exposure = np.asarray(exposure, float)
        self.limits = float(scales[0]), float(scales[-1])
        self._scales = np.asarray(scales, float)
        # cubic interpolation in the scale: (4, m - 1, n, g) polynomial coefficients
        self._coefficients = CubicSpline(scales, np.moveaxis(correlation, 2, 0)).c
        self.unscaled = self.score(np.zeros(len(self.exposure)))

    @property
    def n_particles(self) -> int:
        """Number of particles."""
        return int(self._coefficients.shape[2])

    def score(self, scale: np.ndarray) -> np.ndarray:
        """``(n,)`` scores in the sum with a scale for each group, percent.

        Scales are clamped to the range measured.
        """
        s = np.clip(scale, *self.limits)
        i = np.clip(np.searchsorted(self._scales, s) - 1, 0, len(self._scales) - 2)
        powers = (s - self._scales[i]) ** np.arange(3, -1, -1)[:, None]
        # the two index arrays put the groups first: (g, 4, n)
        pieces = self._coefficients[:, i, :, np.arange(len(s))]
        return np.asarray(np.einsum("pg,gpn->n", powers, pieces))

    def gain(self, line: np.ndarray) -> np.ndarray:
        """``(n,)`` relative change in score with the line ``(intercept, slope)``."""
        return self.score(line[0] + line[1] * self.exposure) / self.unscaled - 1


def stretch_matrices(
    n: int, scales: np.ndarray, device: torch.device | str | None = None
) -> torch.Tensor:
    """Matrices that resample a signal of `n` samples about its centre, ``n // 2``.

    Parameters
    ----------
    n : int
        Number of samples.
    scales : np.ndarray
        ``(m,)`` scales, percent.
    device : torch.device | str | None
        Device of the result.

    Returns
    -------
    torch.Tensor
        ``(m, n, n)``; ``(r[j] @ f)[i]`` is ``f`` at ``(1 + scales[j] / 100) x_i``,
        ``x_i = i - n // 2``, exactly for a signal below the Nyquist frequency that
        vanishes at the ends.
    """
    x = np.arange(n) - n // 2
    stretched = (1 + np.asarray(scales, float) / 100)[:, None] * x[None]
    t = stretched[:, :, None] - x[None, None]
    # sum of cos(2 pi k t / n) over the integers |k| < n / 2
    terms = 2 * ((n - 1) // 2) + 1
    below = np.sin(np.pi * t / n)
    whole = np.abs(below) < 1e-9
    kernel = np.sin(np.pi * terms * t / n) / np.where(whole, 1.0, below)
    kernel = np.where(whole, float(terms), kernel) / n
    return torch.as_tensor(kernel, dtype=torch.float32, device=device)


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
def scale_scores(
    groups: torch.Tensor,
    kwargs: dict[str, Any],
    positions: np.ndarray,
    rows: np.ndarray,
    displacement: np.ndarray,
    exposure: np.ndarray,
    scales: np.ndarray,
    pixel_size: float,
    device: torch.device | str,
) -> ScaleScores:
    """Score every particle against its template at a range of scales.

    Parameters
    ----------
    groups : torch.Tensor
        ``(g, h, w)`` whitened group sums.
    kwargs : dict
        Leopard-EM's backend inputs for the particles.
    positions : np.ndarray
        ``(n, 2)`` integer (y, x) top-left template positions.
    rows : np.ndarray
        ``(p,)`` the particles to score; their boxes must be inside the image.
    displacement : np.ndarray
        ``(p, g, 2)`` where each particle is in each group, relative to its position,
        Angstroms (y, x).
    exposure : np.ndarray
        ``(g,)`` mid exposure of each group.
    scales : np.ndarray
        ``(m,)`` scales, percent.
    pixel_size : float
        Pixel size of `groups`, Angstroms.
    device : torch.device | str
        Compute device.

    Returns
    -------
    ScaleScores
    """
    n = kwargs["projective_filters"].shape[-2]
    n_rings = math.ceil(n * math.sqrt(0.5)) + 1  # one sample wide, to the corner
    rings, weight, ky, kx = rfft_grid_bins(
        n, (np.arange(n_rings + 1) - 0.5) / n, device
    )
    rings = rings.flatten()
    pixels = torch.as_tensor(
        displacement / pixel_size, dtype=torch.float32, device=device
    )
    stretch = stretch_matrices(n, np.concatenate([[0.0], scales]), device)
    correlation = np.empty((len(rows), groups.shape[0], len(scales)))
    for i, row in enumerate(rows):
        y, x = positions[row]
        box = groups[:, y : y + n, x : x + n].to(device, torch.float32)
        dy, dx = pixels[i, :, 0, None], pixels[i, :, 1, None]
        phase_y = torch.exp(2j * math.pi * dy * ky[None] / n)
        phase_x = torch.exp(2j * math.pi * dx * kx[None] / n)
        dft = torch.fft.rfft2(box) * phase_y[:, :, None] * phase_x[:, None] * weight
        template_filter, rotation = particle_template_filter(kwargs, int(row), device)
        plain = real_projections(kwargs, rotation, torch.ones_like(template_filter))
        stretched = stretch @ plain[0] @ stretch.mT  # the first is unscaled
        projection = (torch.fft.rfft2(stretched) * template_filter).flatten(1)
        projection[:, 0] = 0
        power = torch.zeros(len(stretch), n_rings, device=device).index_add_(
            1, rings, projection.abs() ** 2 * weight.flatten()
        )
        match = torch.sqrt(power[:1] / power[1:].clamp(min=1e-30))
        projection = projection[1:] * match[:, rings]
        correlation[i] = (dft.flatten(1) @ projection.conj().T).real.cpu().numpy()
    return ScaleScores(scales, correlation / n**2, exposure)


def _fit_line(parts: list[tuple[ScaleScores, np.ndarray]]) -> np.ndarray:
    """The line ``(intercept, slope)`` that maximises the particles' mean gain."""
    start = min(float(s.exposure[0]) for s, _ in parts)
    end = max(float(s.exposure[-1]) for s, _ in parts)
    middle, half = (start + end) / 2, max((end - start) / 2, 1e-9)

    def line(p: np.ndarray) -> np.ndarray:
        """From the scales at the middle and, less that, at the end."""
        return np.array([p[0] - p[1] * middle / half, p[1] / half])

    def loss(p: np.ndarray) -> float:
        gains = [s.gain(line(p))[keep] for s, keep in parts]
        return -float(np.concatenate(gains).mean())

    # the loss is smooth: a coarse grid finds the basin, a simplex the minimum
    limit = min(s.limits[1] for s, _ in parts)
    grid = np.linspace(-0.6 * limit, 0.6 * limit, 5)
    best = min(((a, b) for a in grid for b in grid), key=lambda p: loss(np.array(p)))
    simplex = np.array(best) + np.array([[0, 0], [0.3, 0], [0, 0.3]])
    options = {"xatol": 1e-4, "fatol": 1e-9, "initial_simplex": simplex}
    return line(minimize(loss, np.array(best), method="Nelder-Mead", options=options).x)


def fit_template_scale(
    movies: dict[str, ScaleScores], seed: int = 0
) -> tuple[TemplateScale, dict[str, np.ndarray]]:
    """Fit one line for all the movies, and check it on particles left out.

    With at least 3 movies, each is left out in turn and scored with the line fitted
    on the others. With fewer, random tenths of the particles are. The spread of
    these lines gives the line's standard errors (jackknife).

    Parameters
    ----------
    movies : dict[str, ScaleScores]
        Each movie's scores.
    seed : int
        Seed of the random tenths.

    Returns
    -------
    tuple[TemplateScale, dict[str, np.ndarray]]
        The line (its ``held_out`` filled in), and each movie's particles' held-out
        gains.
    """
    names = list(movies)
    if len(names) >= 3:
        left_out = "movie"
        folds = {
            name: np.full(movies[name].n_particles, i) for i, name in enumerate(names)
        }
    else:
        left_out = "particles"
        total = sum(movies[name].n_particles for name in names)
        labels = np.random.default_rng(seed).permutation(total) % min(N_FOLDS, total)
        ends = np.cumsum([movies[name].n_particles for name in names])[:-1]
        folds = dict(zip(names, np.split(labels, ends), strict=True))
    n_folds = 1 + max(int(f.max()) for f in folds.values())

    def fit(leave_out: int | None) -> np.ndarray:
        parts = [(movies[name], folds[name] != leave_out) for name in names]
        return _fit_line([(s, keep) for s, keep in parts if keep.any()])

    full = fit(None)
    lines = np.stack([fit(j) for j in range(n_folds)])
    gains = {}
    for name in names:
        gains[name] = np.empty(movies[name].n_particles)
        for j in np.unique(folds[name]):
            rows = folds[name] == j
            gains[name][rows] = movies[name].gain(lines[j])[rows]
    gain = np.concatenate(list(gains.values()))
    spread = np.sqrt((n_folds - 1) * lines.var(0))
    fitted = np.concatenate([movies[name].gain(full) for name in names])
    held_out = {
        "particles": len(gain),
        "movies": len(names),
        "left_out": left_out,
        "gain_percent": float(100 * gain.mean()),
        "gain_percent_se": float(100 * gain.std(ddof=1) / np.sqrt(len(gain))),
        "movies_improved": int(sum(g.mean() > 0 for g in gains.values())),
        "fitted_gain_percent": float(100 * fitted.mean()),
        "intercept_se": float(spread[0]),
        "slope_se": float(spread[1]),
    }
    exposures = np.concatenate([movies[name].exposure for name in names])
    scale = TemplateScale(
        intercept=float(full[0]),
        slope=float(full[1]),
        exposure_range=(float(exposures.min()), float(exposures.max())),
        held_out=held_out,
    )
    return scale, gains
