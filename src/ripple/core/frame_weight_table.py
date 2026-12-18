"""Per-frame B-factor tables, the default curve, and template envelope files.

RIPPLE weights movie frames with RELION's per-frame model (Scheres, 2014)

    w_f(k) = exp(B_f k^2 / 4 + C_f)

with k the spatial frequency in 1/A, B_f each frame's B-factor and C_f its log
scale. The calculations (weighting a movie's frames, the matched template envelope)
are in torch-fourier-filter (:mod:`torch_fourier_filter.dose_weight` and
:func:`torch_fourier_filter.envelopes.matched_envelope`); this module holds where the
per-frame values come from and how they are stored:

* :class:`FrameWeightTable`: B and C per frame, indexed by exposure rather than
  frame number, so a table can be carried to another fractionation
  (:meth:`FrameWeightTable.resample`). Saved as JSON.
* :func:`default_frame_bfactors`: the default curve (``ripple/data``), for any
  exposure range and no particles.
* Template envelope files: the radial envelope a template needs to match a sum
  weighted with a table, as a CSV curve (:func:`write_envelope_csv`) that ttsim3d
  applies to a simulated template.
"""

from __future__ import annotations

import functools
import json
import math
import warnings
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.interpolate import (
    PchipInterpolator,  # type: ignore[import-untyped, unused-ignore]
)

_DEFAULT_CURVE = Path(
    str(files("ripple").joinpath("data", "default_frame_bfactors.json"))
)
_TABLE_SCHEMA = "ripple/frame-weight-table/1"

# The radial envelope files RIPPLE writes for ttsim3d: frequencies 0 to 1 / A (the
# Nyquist frequency of a 0.5 A template), every 0.001 / A
ENVELOPE_MAX_FREQUENCY = 1.0
ENVELOPE_N_SAMPLES = 1001
ENVELOPE_CSV_HEADER = "frequency,envelope"


def frame_exposures(
    n_frames: int, pre_exposure: float = 0.0, dose_per_frame: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Start and end exposure of each frame for equal fractions, in e-/A^2.

    Parameters
    ----------
    n_frames : int
        Number of frames.
    pre_exposure : float, optional
        Exposure before the first frame. Default is 0.0.
    dose_per_frame : float, optional
        Exposure per frame. Default is 1.0.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(start, end)``, each of shape ``(n_frames,)``, float64.
    """
    start = pre_exposure + dose_per_frame * torch.arange(n_frames, dtype=torch.float64)
    return start, start + dose_per_frame


def _vector(x: Any, name: str) -> torch.Tensor:
    t = torch.as_tensor(
        np.asarray(x, dtype=np.float64) if not isinstance(x, torch.Tensor) else x
    )
    t = t.detach().to("cpu", torch.float64).reshape(-1)
    if not torch.isfinite(t).all():
        raise ValueError(f"{name} must be finite")
    return t


@dataclass
class FrameWeightTable:  # pylint: disable=too-many-instance-attributes
    """Per-frame B-factor and log scale, indexed by exposure.

    Only differences between frames matter: the weights are normalised at each
    frequency, so a B or C common to all frames cancels.

    Attributes
    ----------
    exposure_start, exposure_end : torch.Tensor
        ``(n_frames,)`` exposure at the start and end of each frame, in e-/A^2.
    bfactor : torch.Tensor
        ``(n_frames,)`` per-frame B-factor B_f, in A^2 (negative: high resolution
        fades).
    log_scale : torch.Tensor
        ``(n_frames,)`` per-frame log scale C_f.
    voltage : float | None
        Acceleration voltage in kV, recorded for provenance (the weights do not use
        it).
    source : str
        Where the table came from, e.g. ``"default"`` or ``"estimated"``.
    provenance : dict
        Free-form details: particles and micrographs used, fit diagnostics, errors.
    """

    exposure_start: torch.Tensor
    exposure_end: torch.Tensor
    bfactor: torch.Tensor
    log_scale: torch.Tensor
    voltage: float | None = None
    source: str = "estimated"
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Store the per-frame values as float64 CPU vectors and check them."""
        self.exposure_start = _vector(self.exposure_start, "exposure_start")
        self.exposure_end = _vector(self.exposure_end, "exposure_end")
        self.bfactor = _vector(self.bfactor, "bfactor")
        self.log_scale = _vector(self.log_scale, "log_scale")
        n = self.exposure_start.numel()
        if n == 0:
            raise ValueError("a frame weight table needs at least one frame")
        for name in ("exposure_end", "bfactor", "log_scale"):
            if getattr(self, name).numel() != n:
                raise ValueError(
                    f"{name} has {getattr(self, name).numel()} values for {n} frames"
                )
        if (self.exposure_end <= self.exposure_start).any():
            raise ValueError("every frame needs exposure_end > exposure_start")

    @property
    def n_frames(self) -> int:
        """Number of frames."""
        return int(self.exposure_start.numel())

    @property
    def exposure_mid(self) -> torch.Tensor:
        """Exposure at the middle of each frame."""
        return 0.5 * (self.exposure_start + self.exposure_end)

    def log_amplitudes(self, frequency: torch.Tensor) -> torch.Tensor:
        """``B_f k^2 / 4 + C_f``, ``(n_frames, *frequency.shape)``; k in 1/A."""
        k2 = frequency**2
        shape = (self.n_frames,) + (1,) * frequency.ndim
        b = self.bfactor.to(frequency.device, k2.dtype).reshape(shape)
        c = self.log_scale.to(frequency.device, k2.dtype).reshape(shape)
        return b * k2[None] / 4 + c

    def resample(self, exposure_start: Any, exposure_end: Any) -> FrameWeightTable:
        """The table at other frames (another fractionation of the same exposure).

        B and C are interpolated linearly in each frame's mid exposure, and held at
        the end values outside the table's range.

        Parameters
        ----------
        exposure_start, exposure_end : array-like
            ``(n_frames,)`` exposure at the start and end of each new frame.

        Returns
        -------
        FrameWeightTable
            The table at the new frames.
        """
        start = _vector(exposure_start, "exposure_start")
        end = _vector(exposure_end, "exposure_end")
        mid = (0.5 * (start + end)).numpy()
        x = self.exposure_mid.numpy()
        return FrameWeightTable(
            exposure_start=start,
            exposure_end=end,
            bfactor=torch.as_tensor(np.interp(mid, x, self.bfactor.numpy())),
            log_scale=torch.as_tensor(np.interp(mid, x, self.log_scale.numpy())),
            voltage=self.voltage,
            source=self.source,
            provenance={**self.provenance, "resampled_from_frames": self.n_frames},
        )

    def to_dict(self) -> dict:
        """JSON-ready dictionary."""
        return {
            "schema": _TABLE_SCHEMA,
            "source": self.source,
            "voltage": self.voltage,
            "exposure_start": self.exposure_start.tolist(),
            "exposure_end": self.exposure_end.tolist(),
            "bfactor": self.bfactor.tolist(),
            "log_scale": self.log_scale.tolist(),
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, d: dict) -> FrameWeightTable:
        """Inverse of :meth:`to_dict`."""
        return cls(
            exposure_start=d["exposure_start"],
            exposure_end=d["exposure_end"],
            bfactor=d["bfactor"],
            log_scale=d["log_scale"],
            voltage=d.get("voltage"),
            source=d.get("source", "estimated"),
            provenance=d.get("provenance", {}),
        )

    def to_json(self, path: str | Path) -> None:
        """Write the table as JSON."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> FrameWeightTable:
        """Read a table written by :meth:`to_json`."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@functools.lru_cache(maxsize=1)
def _default_curve() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    d = json.loads(_DEFAULT_CURVE.read_text(encoding="utf-8"))
    return (
        np.asarray(d["knots_exposure"], float),
        np.asarray(d["bfactor"], float),
        np.asarray(d["log_scale"], float),
        d.get("provenance", {}),
    )


def _monotone_curve(
    knots: np.ndarray, values: np.ndarray, exposure: np.ndarray
) -> np.ndarray:
    """PCHIP through the knots; linear past the last knot; held at 0 below 0."""
    f = PchipInterpolator(knots, values, extrapolate=False)
    x = np.clip(exposure, knots[0], None)
    inside = f(np.clip(x, knots[0], knots[-1]))
    slope = (values[-1] - values[-2]) / (knots[-1] - knots[-2])
    out = np.where(x > knots[-1], values[-1] + slope * (x - knots[-1]), inside)
    return np.asarray(out, dtype=np.float64)


def default_bfactor_curve(exposure: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """The default per-frame B-factor and log scale at the given exposures (e-/A^2).

    Parameters
    ----------
    exposure : array-like
        Exposure in e-/A^2 (physical; there is no voltage factor).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(bfactor, log_scale)``, float64, shaped like ``exposure``.
    """
    knots, b, c, _ = _default_curve()
    x = np.asarray(exposure, float)
    if np.any(x > knots[-1] + 1e-9):
        warnings.warn(
            f"exposure up to {x.max():.1f} e-/A^2 is past the default curve's "
            f"fitted range (0-{knots[-1]:g}); it is extended linearly",
            stacklevel=2,
        )
    return (
        torch.as_tensor(_monotone_curve(knots, b, x), dtype=torch.float64),
        torch.as_tensor(_monotone_curve(knots, c, x), dtype=torch.float64),
    )


def default_frame_bfactors(
    exposure_start: Any, exposure_end: Any, voltage: float | None = None
) -> FrameWeightTable:
    """The default frame weight table for the given frames.

    Each frame takes the default curve at its mid exposure. The curve
    (``ripple/data/default_frame_bfactors.json``) was fitted on yeast ribosome LSU in
    situ (300 kV) and single-particle microtubules (200 kV). It is a starting point
    for any dataset, and the fallback when no particles are available. ``voltage``
    is only recorded: one curve in physical exposure fitted both 200 and 300 kV.

    Parameters
    ----------
    exposure_start, exposure_end : array-like
        ``(n_frames,)`` exposure at the start and end of each frame, in e-/A^2.
    voltage : float, optional
        Acceleration voltage in kV, for provenance.

    Returns
    -------
    FrameWeightTable
        The default table at these frames.
    """
    start = _vector(exposure_start, "exposure_start")
    end = _vector(exposure_end, "exposure_end")
    bfactor, log_scale = default_bfactor_curve((0.5 * (start + end)).numpy())
    return FrameWeightTable(
        exposure_start=start,
        exposure_end=end,
        bfactor=bfactor,
        log_scale=log_scale,
        voltage=voltage,
        source="default",
        provenance={"default_curve": _default_curve()[3]},
    )


def template_frame_table(
    dose_start: float,
    dose_end: float,
    table: FrameWeightTable | None = None,
    dose_per_frame: float = 1.0,
) -> FrameWeightTable:
    """Frame weights over a template's dose range, about `dose_per_frame` apart.

    The template envelope is the matched envelope of a sum over these frames:
    ``round((dose_end - dose_start) / dose_per_frame)`` equal fractions (at least
    one) of ``[dose_start, dose_end]``.

    Parameters
    ----------
    dose_start, dose_end : float
        The exposure range of the sums the template will be searched against, in
        e-/A^2.
    table : FrameWeightTable, optional
        The sums' frame weights, resampled onto these frames. Default: the default
        curve.
    dose_per_frame : float, optional
        Exposure per frame, in e-/A^2. Default is 1.0.

    Returns
    -------
    FrameWeightTable
        One row per frame.
    """
    if dose_end <= dose_start:
        raise ValueError(f"dose_end ({dose_end}) must exceed dose_start ({dose_start})")
    n = max(1, round((dose_end - dose_start) / dose_per_frame))
    start, end = frame_exposures(n, dose_start, (dose_end - dose_start) / n)
    if table is None:
        return default_frame_bfactors(start, end)
    return table.resample(start, end)


def matched_envelope(frequency: torch.Tensor, table: FrameWeightTable) -> torch.Tensor:
    """The signal envelope of a sum weighted with `table`, 1 at k = 0.

    See :func:`torch_fourier_filter.envelopes.matched_envelope`.

    Parameters
    ----------
    frequency : torch.Tensor
        Spatial frequencies in 1/A, any shape.
    table : FrameWeightTable
        The frame weights of the sum.

    Returns
    -------
    torch.Tensor
        The envelope, shaped like ``frequency``.
    """
    # pylint: disable-next=import-outside-toplevel,cyclic-import
    from ripple.core.dose_weighting import require_frame_bfactors

    require_frame_bfactors()
    # pylint: disable-next=import-outside-toplevel
    from torch_fourier_filter.envelopes import matched_envelope as _matched_envelope

    return _matched_envelope(  # type: ignore[no-any-return, unused-ignore]
        frequency, table.bfactor, table.log_scale
    )


def envelope_frequencies(
    max_frequency: float = ENVELOPE_MAX_FREQUENCY, n_samples: int = ENVELOPE_N_SAMPLES
) -> torch.Tensor:
    """Frequencies (1/A) at which RIPPLE writes a template envelope file."""
    return torch.linspace(0, max_frequency, n_samples, dtype=torch.float64)


def write_envelope_csv(
    path: str | Path,
    frequency: Any,
    envelope: Any,
    comments: dict[str, Any] | None = None,
) -> None:
    """Write a radial envelope curve as CSV, the format ttsim3d applies.

    ``#`` comment lines (one per entry of `comments`, as ``# key: json value``),
    then the header ``frequency,envelope`` and one row per frequency: frequency in
    1/A, increasing from 0, and the envelope's (non-negative) value there.

    Parameters
    ----------
    path : str | Path
        Output path.
    frequency, envelope : array-like
        ``(n,)`` frequencies in 1/A and the envelope at them.
    comments : dict[str, Any], optional
        Provenance, written as comment lines.
    """
    k = np.asarray(frequency, dtype=np.float64).reshape(-1)
    e = np.asarray(envelope, dtype=np.float64).reshape(-1)
    _check_envelope(k, e, str(path))
    lines = [f"# {key}: {json.dumps(value)}" for key, value in (comments or {}).items()]
    lines.append(ENVELOPE_CSV_HEADER)
    lines += [f"{ki:.6g},{ei:.9g}" for ki, ei in zip(k, e, strict=True)]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_envelope_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a radial envelope curve written by :func:`write_envelope_csv`.

    Parameters
    ----------
    path : str | Path
        The CSV file.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(frequency, envelope)``, float64.
    """
    rows = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not rows or rows[0].replace(" ", "") != ENVELOPE_CSV_HEADER:
        raise ValueError(f"{path}: the first row must be {ENVELOPE_CSV_HEADER!r}")
    values = np.array([[float(v) for v in row.split(",")] for row in rows[1:]])
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"{path}: every row needs a frequency and an envelope value")
    k, e = values[:, 0], values[:, 1]
    _check_envelope(k, e, str(path))
    return k, e


def _check_envelope(k: np.ndarray, e: np.ndarray, name: str) -> None:
    if k.size < 2 or k.size != e.size:
        raise ValueError(f"{name}: needs at least two (frequency, envelope) pairs")
    if not (np.isfinite(k).all() and np.isfinite(e).all()):
        raise ValueError(f"{name}: frequencies and values must be finite")
    if not math.isclose(float(k[0]), 0.0, abs_tol=1e-12) or (np.diff(k) <= 0).any():
        raise ValueError(f"{name}: frequencies must start at 0 and increase")
    if (e < 0).any():
        raise ValueError(f"{name}: envelope values must not be negative")


def envelope_curve_at(path: str | Path, frequency: Any) -> np.ndarray:
    """An envelope file's curve at `frequency` (1/A), held past its last frequency.

    Parameters
    ----------
    path : str | Path
        A file written by :func:`write_envelope_csv` (or any curve in that format).
    frequency : array-like
        Frequencies in 1/A.

    Returns
    -------
    np.ndarray
        The envelope, linearly interpolated, shaped like `frequency`.
    """
    k, e = read_envelope_csv(path)
    return np.asarray(np.interp(np.asarray(frequency, float), k, e))
