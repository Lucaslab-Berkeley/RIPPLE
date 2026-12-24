r"""Motion that depends on a particle's depth, fitted on particles of known pose.

Frame alignment gives every particle at an image position the same shift. A specimen
that tilts under the beam also moves its particles by an amount proportional to their
depth, which no field over the image can represent. In frame (or frame group) ``f`` of
an already aligned movie, a particle at defocus ``D`` is displaced by::

    u_f(D) = shift_f + gradient_f * (D - reference_defocus)

Conventions (also written into every file)
------------------------------------------
* Displacements are where the particle *is* in that frame, relative to its position in
  the sum, in Angstroms: a particle at ``p`` in the sum is at ``p + u_f`` in frame
  ``f``. This is the sign of RIPPLE's deformation fields. To correct a frame, move its
  content by ``-u_f``: ``corrected(p) = frame(p + u_f)``.
* Two-component quantities are in ``(y, x)`` order; y is the slow image axis (rows).
* Depth is defocus: ``D = (defocus_u + defocus_v) / 2 + relative defocus`` in
  Angstroms, positive for underfocus, as in a Leopard-EM particle table. ``D`` is
  absolute, and ``reference_defocus`` is the mean of the particles fitted.
* ``gradient`` is dimensionless, Angstroms of displacement per Angstrom of defocus: the
  tangent of the tilt since the frame at which it is zero.

What the fit cannot see
-----------------------
A constant added to ``shift`` or ``gradient`` over all frames moves every particle to
another fixed position, which cannot be told from the particles' own positions. Both
curves are therefore centred: their mean over frames, weighted by each frame's share of
the sum, is zero. So for every defocus the corrected sum does not move as a whole.

The fit
-------
``shift`` and ``gradient`` are natural cubic splines of the exposure, with knots denser
early, where the motion is fast: the number of parameters does not depend on the number
of frames. They maximise the particles' summed correlation with their template
projections at fixed pose and defocus, each particle's own position being free. The
correlation of every particle and frame group near the particle is held as a small map
(:class:`CorrelationMaps`), so each Newton step is cheap.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import spline_filter1d

FORMAT = "ripple_depth_motion"
VERSION = 1
CONVENTIONS = {
    "displacement": (
        "displacement(defocus) = shift + gradient * (defocus - reference_defocus); a "
        "particle at p in the sum is at p + displacement in the frame, so the "
        "corrected frame is frame(p + displacement)"
    ),
    "shift": "Angstrom, y (rows) and x (columns)",
    "gradient": "Angstrom of displacement per Angstrom of defocus, y and x",
    "defocus": (
        "absolute, Angstrom, underfocus positive: (defocus_u + defocus_v) / 2 plus "
        "the relative defocus"
    ),
    "exposure": "e-/A^2, including any pre-exposure",
    "weight": (
        "share of each row in the sum's weight; shift and gradient have zero mean "
        "under these weights"
    ),
}


# ------------------------------------------------------------------ curves of exposure
def exposure_knots(
    first: float, last: float, n_knots: int = 9, ratio: float = 1.5
) -> np.ndarray:
    """Knots from `first` to `last`, each interval `ratio` times the one before.

    Parameters
    ----------
    first, last : float
        Exposure of the first and last knot.
    n_knots : int
        Number of knots (at least 2).
    ratio : float
        Ratio of successive intervals; 1 gives even knots.

    Returns
    -------
    np.ndarray
        ``(n_knots,)`` increasing exposures.
    """
    if n_knots < 2 or not last > first:
        raise ValueError("need at least 2 knots and last > first")
    steps = float(ratio) ** np.arange(n_knots - 1)
    return first + (last - first) * np.r_[0.0, np.cumsum(steps)] / steps.sum()


def natural_spline_matrix(knots: np.ndarray, exposure: np.ndarray) -> np.ndarray:
    """Matrix from values at `knots` to a natural cubic spline's values at `exposure`.

    Outside the knots the spline continues as a straight line.

    Parameters
    ----------
    knots : np.ndarray
        ``(k,)`` increasing knots.
    exposure : np.ndarray
        ``(m,)`` exposures.

    Returns
    -------
    np.ndarray
        ``(m, k)``; each row sums to 1.
    """
    knots = np.asarray(knots, float)
    x = np.atleast_1d(np.asarray(exposure, float))
    spline = CubicSpline(knots, np.eye(len(knots)), bc_type="natural")
    inside = np.clip(x, knots[0], knots[-1])
    return np.asarray(spline(inside) + (x - inside)[:, None] * spline(inside, 1))


def centred_basis(
    spline: np.ndarray, weight: np.ndarray, tolerance: float = 1e-2
) -> np.ndarray:
    """Knot values of an orthonormal basis of the spline curves with zero mean.

    Parameters
    ----------
    spline : np.ndarray
        ``(m, k)`` :func:`natural_spline_matrix` at the frame groups.
    weight : np.ndarray
        ``(m,)`` the groups' weights, summing to 1.
    tolerance : float
        Directions whose singular value is below this fraction of the largest are
        dropped: curves the frame grouping cannot see.

    Returns
    -------
    np.ndarray
        ``(k, r)`` matrix ``c``: the columns of ``spline @ c`` are orthonormal and
        have zero weighted mean.
    """
    k = spline.shape[1]
    # the rows of `spline` sum to 1, so subtracting a curve's mean from its knot
    # values subtracts it from the curve
    centre = np.eye(k) - np.ones((k, 1)) @ (np.asarray(weight)[None, :] @ spline)
    _, s, vt = np.linalg.svd(spline @ centre, full_matrices=False)
    keep = s > tolerance * s[0]
    return np.asarray(centre @ vt[keep].T / s[keep])


# --------------------------------------------------------------------------- the result
@dataclass
class DepthMotion:  # pylint: disable=too-many-instance-attributes
    """Fitted depth-dependent motion of one movie (see the module docstring).

    Attributes
    ----------
    exposure_start, exposure_end : np.ndarray
        ``(g,)`` exposure of each frame group, e-/A^2.
    shift : np.ndarray
        ``(g, 2)`` displacement (y, x) at ``reference_defocus``, Angstroms.
    gradient : np.ndarray
        ``(g, 2)`` displacement (y, x) per Angstrom of defocus.
    weight : np.ndarray
        ``(g,)`` the groups' shares of the sum, summing to 1.
    reference_defocus : float
        Absolute defocus at which the displacement is ``shift``, Angstroms.
    knot_exposure : np.ndarray
        ``(k,)`` knots of the natural cubic splines.
    knot_shift, knot_gradient : np.ndarray
        ``(k, 2)`` the splines' values at the knots.
    held_out : dict
        The change in score of particles that were not fitted.
    provenance : dict
        How the file was made.
    """

    exposure_start: np.ndarray
    exposure_end: np.ndarray
    shift: np.ndarray
    gradient: np.ndarray
    weight: np.ndarray
    reference_defocus: float
    knot_exposure: np.ndarray
    knot_shift: np.ndarray
    knot_gradient: np.ndarray
    held_out: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def exposure(self) -> np.ndarray:
        """``(g,)`` mid exposure of each group."""
        return np.asarray((self.exposure_start + self.exposure_end) / 2)

    @property
    def tilt_degrees(self) -> np.ndarray:
        """``(g,)`` tilt since the first group, degrees."""
        change = np.linalg.norm(self.gradient - self.gradient[:1], axis=1)
        return np.asarray(np.degrees(np.arctan(change)))

    def check_exposure(self, start: float, end: float) -> None:
        """Refuse a movie exposed outside the range the motion was fitted on.

        Parameters
        ----------
        start, end : float
            The movie's exposure before its first and after its last frame, e-/A^2.
        """
        first, last = float(self.exposure_start[0]), float(self.exposure_end[-1])
        slack = 0.01 * (last - first)
        if start < first - slack or end > last + slack:
            raise ValueError(
                f"the movie's exposure, {start:g} to {end:g} e-/A^2, is outside the "
                f"depth motion's, {first:g} to {last:g}"
            )

    def displacement(
        self,
        defocus: Any,
        exposure: Any = None,
        weight: Any = None,
    ) -> np.ndarray:
        """Displacement of particles at `defocus`, in Angstroms.

        Parameters
        ----------
        defocus : array-like
            ``(m,)`` absolute defocus, Angstroms.
        exposure : array-like | None
            ``(f,)`` mid exposures of other frames; the splines are evaluated there.
            None uses the file's own groups.
        weight : array-like | None
            ``(f,)`` those frames' shares of their sum. If given, each depth's
            displacement is centred again under them.

        Returns
        -------
        np.ndarray
            ``(m, f, 2)`` displacement (y, x): a particle at ``p`` in the sum is at
            ``p + displacement`` in the frame.
        """
        if exposure is None:
            shift, gradient = self.shift, self.gradient
        else:
            spline = natural_spline_matrix(self.knot_exposure, np.asarray(exposure))
            shift, gradient = spline @ self.knot_shift, spline @ self.knot_gradient
        depth = np.atleast_1d(np.asarray(defocus, float)) - self.reference_defocus
        out = shift[None] + depth[:, None, None] * gradient[None]
        if weight is not None:
            w = np.asarray(weight, float)
            out = out - np.einsum("f,mfc->mc", w / w.sum(), out)[:, None]
        return np.asarray(out)

    def to_json(self, path: str | Path) -> None:
        """Write the file (plain JSON; the conventions are written with it)."""
        data = {
            "format": FORMAT,
            "version": VERSION,
            "conventions": CONVENTIONS,
            "reference_defocus": float(self.reference_defocus),
            "exposure_start": self.exposure_start.tolist(),
            "exposure_end": self.exposure_end.tolist(),
            "weight": self.weight.tolist(),
            "shift_y": self.shift[:, 0].tolist(),
            "shift_x": self.shift[:, 1].tolist(),
            "gradient_y": self.gradient[:, 0].tolist(),
            "gradient_x": self.gradient[:, 1].tolist(),
            "spline": {
                "kind": "natural cubic in exposure, linear outside the knots",
                "exposure": self.knot_exposure.tolist(),
                "shift_y": self.knot_shift[:, 0].tolist(),
                "shift_x": self.knot_shift[:, 1].tolist(),
                "gradient_y": self.knot_gradient[:, 0].tolist(),
                "gradient_x": self.knot_gradient[:, 1].tolist(),
            },
            "held_out": self.held_out,
            "provenance": self.provenance,
        }
        Path(path).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> DepthMotion:
        """Read a file written by :meth:`to_json`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"{path} is not a depth motion file")
        if data["version"] > VERSION:
            raise ValueError(f"{path} has version {data['version']}, newer than this")

        def pair(source: dict[str, Any], name: str) -> np.ndarray:
            return np.stack(
                [np.asarray(source[f"{name}_{axis}"], float) for axis in "yx"], 1
            )

        spline = data["spline"]
        return cls(
            exposure_start=np.asarray(data["exposure_start"], float),
            exposure_end=np.asarray(data["exposure_end"], float),
            shift=pair(data, "shift"),
            gradient=pair(data, "gradient"),
            weight=np.asarray(data["weight"], float),
            reference_defocus=float(data["reference_defocus"]),
            knot_exposure=np.asarray(spline["exposure"], float),
            knot_shift=pair(spline, "shift"),
            knot_gradient=pair(spline, "gradient"),
            held_out=data.get("held_out", {}),
            provenance=data.get("provenance", {}),
        )


# --------------------------------------------------------------- the particles' scores
def _bspline_weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cubic B-spline weights of the 4 nodes around ``t`` in [0, 1], and derivatives."""
    s = 1 - t
    value = np.stack(
        [
            s**3 / 6,
            2 / 3 - t**2 * (2 - t) / 2,
            2 / 3 - s**2 * (2 - s) / 2,
            t**3 / 6,
        ],
        -1,
    )
    first = np.stack(
        [-(s**2) / 2, t * (3 * t - 4) / 2, -s * (3 * s - 4) / 2, t**2 / 2], -1
    )
    second = np.stack([s, 3 * t - 2, 3 * s - 2, t], -1)
    return value, first, second


@dataclass
class CorrelationMaps:
    """Each particle's correlation with its template, per frame group, near its place.

    Attributes
    ----------
    values : np.ndarray
        ``(n, g, m, m)`` correlation against the particle's displacement (y, x) from
        its position in the table, in units of the noise standard deviation of the
        particle's score in the sum. Odd ``m``; zero displacement is the centre.
    spacing : float
        Displacement between samples, Angstroms.
    """

    values: np.ndarray
    spacing: float

    def __post_init__(self) -> None:
        """Compute the interpolating cubic B-spline's coefficients."""
        coefficients = np.asarray(self.values, np.float64)
        for axis in (-2, -1):
            coefficients = spline_filter1d(coefficients, 3, axis=axis, mode="mirror")
        self._coefficients = coefficients

    @property
    def reach(self) -> float:
        """Largest displacement evaluated, Angstroms (two samples inside the edge)."""
        return float((self.values.shape[-1] // 2 - 2) * self.spacing)

    def evaluate(  # pylint: disable=too-many-locals
        self, rows: np.ndarray, displacement: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score, gradient and Hessian at a displacement of each particle and group.

        Parameters
        ----------
        rows : np.ndarray
            ``(p,)`` particle indices.
        displacement : np.ndarray
            ``(p, g, 2)`` displacements (y, x), Angstroms; clamped to :attr:`reach`.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            ``(p, g)``, ``(p, g, 2)`` and ``(p, g, 2, 2)``, per Angstrom.
        """
        half = self.values.shape[-1] // 2
        limit = half - 2
        x = np.clip(np.asarray(displacement) / self.spacing, -limit, limit) + half
        node = np.minimum(np.floor(x).astype(int), 2 * half - 2)
        weights = [_bspline_weights((x - node)[..., axis]) for axis in (0, 1)]
        around = np.arange(-1, 3)
        particle = np.asarray(rows)[:, None, None, None]
        group = np.arange(self.values.shape[1])[None, :, None, None]
        c = self._coefficients[
            particle,
            group,
            node[..., 0, None, None] + around[:, None],
            node[..., 1, None, None] + around[None, :],
        ]

        def contract(dy: int, dx: int) -> np.ndarray:
            return np.asarray(
                np.einsum("pgyx,pgy,pgx->pg", c, weights[0][dy], weights[1][dx])
            )

        h = self.spacing
        cross = contract(1, 1) / h**2
        gradient = np.stack([contract(1, 0), contract(0, 1)], -1) / h
        hessian = np.stack(
            [
                np.stack([contract(2, 0) / h**2, cross], -1),
                np.stack([cross, contract(0, 2) / h**2], -1),
            ],
            -2,
        )
        return contract(0, 0), gradient, hessian

    def peak(  # pylint: disable=too-many-locals
        self, rows: np.ndarray, displacement: np.ndarray, radius: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each particle's best summed score near a given motion.

        Parameters
        ----------
        rows : np.ndarray
            ``(p,)`` particle indices.
        displacement : np.ndarray
            ``(p, g, 2)`` the motion, Angstroms.
        radius : float
            The particle's own offset is searched within this of zero, Angstroms.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(p,)`` the score at the peak and ``(p, 2)`` the offset (y, x).
        """
        steps = max(1, round(radius / self.spacing))
        grid = np.arange(-steps, steps + 1) * self.spacing
        total = np.stack(
            [
                self.evaluate(rows, displacement + np.array([dy, dx]))[0].sum(1)
                for dy in grid
                for dx in grid
            ],
            1,
        )
        best = total.argmax(1)
        offset = np.stack([grid[best // len(grid)], grid[best % len(grid)]], 1)
        score = total.max(1)
        for _ in range(4):  # Newton steps from the best sample
            _, g, h = self.evaluate(rows, displacement + offset[:, None])
            g, h = g.sum(1), h.sum(1)
            ok = (h[:, 0, 0] < 0) & (np.linalg.det(h) > 0)
            step = np.zeros_like(offset)
            step[ok] = -np.linalg.solve(h[ok], g[ok][..., None])[..., 0]
            trial = offset + np.clip(step, -self.spacing, self.spacing)
            value = self.evaluate(rows, displacement + trial[:, None])[0].sum(1)
            better = value > score
            offset[better], score[better] = trial[better], value[better]
        return score, offset


# ------------------------------------------------------------------------------ the fit
@dataclass
class CurveFit:
    """Curves fitted to a set of particles.

    Attributes
    ----------
    knot_shift, knot_gradient : np.ndarray
        ``(k, 2)`` values at the knots, Angstroms and Angstroms per Angstrom.
    offset : np.ndarray
        ``(p, 2)`` the particles' own offsets, Angstroms.
    score : list[float]
        The particles' mean score after each accepted step (the first: the start).
    clamped : float
        Fraction of particle displacements beyond the correlation maps' reach.
    """

    knot_shift: np.ndarray
    knot_gradient: np.ndarray
    offset: np.ndarray
    score: list[float]
    clamped: float


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
# pylint: disable=too-many-statements
def fit_curves(
    maps: CorrelationMaps,
    rows: np.ndarray,
    depth: np.ndarray,
    spline: np.ndarray,
    weight: np.ndarray,
    ridge: float = 0.05,
    search_radius: float = 2.0,
    max_iterations: int = 30,
) -> CurveFit:
    """Fit the shift and gradient curves to the particles `rows`.

    Damped Newton steps on the summed score, with the exact gradient and Hessian of
    the interpolated correlation maps. The particles' offsets only couple to the
    curves, so they are eliminated from each step.

    Parameters
    ----------
    maps : CorrelationMaps
        The correlation maps.
    rows : np.ndarray
        ``(p,)`` the particles to fit.
    depth : np.ndarray
        ``(n,)`` every particle's defocus minus the reference, Angstroms.
    spline : np.ndarray
        ``(g, k)`` :func:`natural_spline_matrix` at the groups.
    weight : np.ndarray
        ``(g,)`` the groups' weights.
    ridge : float
        Shrinkage of both curves towards zero, as a fraction of the data's median
        curvature per group. It keeps curves the particles barely determine finite.
    search_radius : float
        The particles start at their best offset within this radius, Angstroms. It is
        also the standard deviation of a weak prior on the offsets, which keeps a
        weak particle from leaving for a distant noise peak.
    max_iterations : int
        Accepted steps at most.

    Returns
    -------
    CurveFit
    """
    rows = np.asarray(rows)
    # the gradient is solved in units that give it the size of the shift
    unit = float(np.sqrt(np.mean(depth[rows] ** 2))) or 1.0
    z = depth[rows] / unit
    basis = centred_basis(spline, weight)
    curve = spline @ basis  # (g, r)
    r, g, p = basis.shape[1], spline.shape[0], len(rows)
    # displacement = offset + sum_m curve[g, m] (a[m] + z a[r + m]); axis kept apart
    design = np.concatenate([curve, curve], 1)  # (g, 2r)
    lever = np.repeat(np.stack([np.ones(p), z], 1), r, axis=1)  # (p, 2r)

    def move(a: np.ndarray, d: np.ndarray) -> np.ndarray:
        return np.asarray(d[:, None] + np.einsum("gm,pm,mc->pgc", design, lever, a))

    a = np.zeros((2 * r, 2))
    d = maps.peak(rows, np.zeros((p, g, 2)), search_radius)[1]
    value, grad, hess = maps.evaluate(rows, move(a, d))
    curvature = -np.einsum("pgcc->g", hess) / 2
    curvature_z = -np.einsum("p,pgcc->g", z**2, hess) / 2
    prior = ridge * np.repeat(
        [max(np.median(curvature), 0.0), max(np.median(curvature_z), 0.0)], r
    )

    def penalty(a_: np.ndarray, d_: np.ndarray) -> float:
        return float(
            0.5 * (prior[:, None] * a_**2).sum()
            + 0.5 * (d_**2).sum() / search_radius**2
        )

    def step(damping: float) -> tuple[np.ndarray, np.ndarray] | None:
        """The damped Newton step, or None if the damped matrix is not positive."""
        m = 2 * r
        jac = design[None] * lever[:, None]  # (p, g, 2r)
        aa = -np.einsum("pgm,pgcd,pgn->mcnd", jac, hess, jac)
        aa = aa.reshape((2 * m, 2 * m))
        ab = -np.einsum("pgm,pgcd->pmcd", jac, hess).reshape((p, 2 * m, 2))
        bb = -hess.sum(1) + np.eye(2) / search_radius**2
        aa += np.diag(np.repeat(prior, 2))
        ga = np.einsum("pgm,pgc->mc", jac, grad) - prior[:, None] * a
        gb = grad.sum(1) - d / search_radius**2
        da = np.abs(np.diagonal(aa))
        aa = aa + np.diag(damping * np.maximum(da, 1e-3 * da.max()))
        # a particle off its peak may have an indefinite Hessian: use |eigenvalues|
        ev, vec = np.linalg.eigh(bb)
        ev = np.maximum(np.abs(ev), 1e-3 * np.abs(ev).max()) * (1 + damping)
        inv = np.einsum("pcm,pm,pdm->pcd", vec, 1 / ev, vec)
        schur = aa - np.einsum("pmc,pcd,pnd->mn", ab, inv, ab)
        rhs = ga.reshape(-1) - np.einsum("pmc,pcd,pd->m", ab, inv, gb)
        try:
            chol = np.linalg.cholesky(schur)
        except np.linalg.LinAlgError:
            return None
        sa = np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
        sb = np.einsum("pcd,pd->pc", inv, gb - np.einsum("pmc,m->pc", ab, sa))
        return sa.reshape(m, 2), sb

    objective = float(value.sum()) - penalty(a, d)
    history = [float(value.sum()) / p]
    damping, rejected = 1e-2, 0
    while len(history) <= max_iterations and rejected < 12:
        gained = -np.inf
        proposal = step(damping)
        if proposal is not None:
            trial = a + proposal[0], d + proposal[1]
            scores = maps.evaluate(rows, move(*trial))
            gained = float(scores[0].sum()) - penalty(*trial) - objective
        if proposal is None or gained <= 0:
            damping, rejected = damping * 5, rejected + 1
            continue
        (a, d), (value, grad, hess) = trial, scores
        objective += gained
        history.append(float(value.sum()) / p)
        damping, rejected = max(damping / 5, 1e-6), 0
        if gained < 1e-7 * abs(objective):
            break
    return CurveFit(
        knot_shift=basis @ a[:r],
        knot_gradient=basis @ a[r:] / unit,
        offset=d,
        score=history,
        clamped=float(np.mean(np.abs(move(a, d)) > maps.reach)),
    )


def curve_agreement(first: np.ndarray, second: np.ndarray, weight: np.ndarray) -> float:
    """Weighted correlation of two ``(g, 2)`` curves with zero weighted mean."""
    w = np.asarray(weight)[:, None]
    norm = np.sqrt((w * first**2).sum() * (w * second**2).sum())
    return float((w * first * second).sum() / norm) if norm > 0 else 0.0


def fit_depth_motion(
    maps: CorrelationMaps,
    defocus: np.ndarray,
    exposure_start: np.ndarray,
    exposure_end: np.ndarray,
    weight: np.ndarray,
    knots: np.ndarray,
    ridge: float = 0.05,
    search_radius: float = 2.0,
    seed: int = 0,
) -> tuple[DepthMotion, dict[str, Any]]:
    """Fit a movie's depth-dependent motion, and score it on held-out particles.

    The curves in the result are fitted on every particle. The held-out check fits
    them again on each random half of the particles and scores the other half: each
    particle's best score within `search_radius` of its place, with the motion and
    without it. The noise level is the same for both, so the change is in the signal.

    Parameters
    ----------
    maps : CorrelationMaps
        The particles' correlation maps.
    defocus : np.ndarray
        ``(n,)`` the particles' absolute defocus, Angstroms.
    exposure_start, exposure_end : np.ndarray
        ``(g,)`` exposure of each frame group.
    weight : np.ndarray
        ``(g,)`` the groups' shares of the sum.
    knots : np.ndarray
        ``(k,)`` knots of the splines, in exposure.
    ridge : float
        See :func:`fit_curves`.
    search_radius : float
        How far a particle may be from its place in the table, Angstroms.
    seed : int
        Seed of the random halves.

    Returns
    -------
    tuple[DepthMotion, dict[str, Any]]
        The motion (its ``held_out`` filled in), and per-particle diagnostics:
        ``score_before``, ``score_held_out``, ``score_fitted`` and ``half``.
    """
    n = len(defocus)
    if n < 4:
        raise ValueError(f"{n} particles are too few to fit and hold out halves")
    if np.ptp(defocus) < 1.0:
        raise ValueError(
            "every particle has the same defocus, so their depths are unknown: refine "
            "each particle's defocus first"
        )
    weight = np.asarray(weight, float) / np.sum(weight)
    exposure = (np.asarray(exposure_start) + np.asarray(exposure_end)) / 2
    spline = natural_spline_matrix(knots, exposure)
    reference = float(np.mean(defocus))
    depth = np.asarray(defocus, float) - reference

    def fit(rows: np.ndarray) -> CurveFit:
        return fit_curves(
            maps, rows, depth, spline, weight, ridge, search_radius=search_radius
        )

    def scores(rows: np.ndarray, curves: CurveFit | None) -> np.ndarray:
        motion = np.zeros((len(rows), len(weight), 2))
        if curves is not None:
            motion = (spline @ curves.knot_shift)[None] + depth[rows, None, None] * (
                spline @ curves.knot_gradient
            )[None]
        return maps.peak(rows, motion, search_radius)[0]

    everyone = np.arange(n)
    full = fit(everyone)
    before, fitted = scores(everyone, None), scores(everyone, full)
    order = np.random.default_rng(seed).permutation(n)
    half = np.zeros(n, int)
    half[order[1::2]] = 1
    held_out = np.zeros(n)
    halves = [fit(np.nonzero(half == h)[0]) for h in (0, 1)]
    for h in (0, 1):
        test = np.nonzero(half == 1 - h)[0]
        held_out[test] = scores(test, halves[h])
    gain = held_out / before - 1
    gradients = [spline @ c.knot_gradient for c in halves]
    summary = {
        "particles": n,
        "mean_score_before": float(before.mean()),
        "mean_score_after": float(held_out.mean()),
        "gain_percent": float(100 * gain.mean()),
        "gain_percent_se": float(100 * gain.std(ddof=1) / np.sqrt(n)),
        "fitted_gain_percent": float(100 * (fitted / before - 1).mean()),
        "gradient_agreement_of_halves": curve_agreement(
            gradients[0], gradients[1], weight
        ),
    }
    motion = DepthMotion(
        exposure_start=np.asarray(exposure_start, float),
        exposure_end=np.asarray(exposure_end, float),
        shift=spline @ full.knot_shift,
        gradient=spline @ full.knot_gradient,
        weight=weight,
        reference_defocus=reference,
        knot_exposure=np.asarray(knots, float),
        knot_shift=full.knot_shift,
        knot_gradient=full.knot_gradient,
        held_out=summary,
    )
    details = {
        "score_before": before,
        "score_held_out": held_out,
        "score_fitted": fitted,
        "half": half,
        "offset": full.offset,
        "iterations": len(full.score) - 1,
        "clamped": full.clamped,
    }
    return motion, details
