"""Choice of per-frame dose weights for a movie sum.

A sum is dose weighted in one of three ways, chosen by a single string:

* ``"gg"``: Grant & Grigorieff (2015) critical-exposure weights, normalised at each
  frequency by ``sqrt(sum_f w_f^2)``. This is the code path RIPPLE has always used,
  and it is unchanged.
* ``"default"``: RELION's per-frame model ``w_f(k) = exp(B_f k^2 / 4 + C_f)``, with
  B_f and C_f taken from RIPPLE's default curve in cumulative exposure
  (:func:`ripple.core.frame_weight_table.default_frame_bfactors`). The weights are
  normalised in the same way as G&G's.
* a path to a :class:`~ripple.core.frame_weight_table.FrameWeightTable` JSON file,
  for example the output of RIPPLE's ``estimate_frame_weights`` program. The table
  is indexed by exposure, so it is resampled onto the movie's frames.

The weights themselves are computed by ``torch_fourier_filter.dose_weight``, whose
functions take per-frame B-factors and log scales in place of G&G's model.
"""

from __future__ import annotations

import inspect
import os

import torch
from torch_fourier_filter.dose_weight import dose_weight_frame_chunk

from ripple.core.frame_weight_table import (
    FrameWeightTable,
    default_frame_bfactors,
    frame_exposures,
)

DOSE_WEIGHTING_GG = "gg"
DOSE_WEIGHTING_DEFAULT = "default"
DOSE_WEIGHTING_MODES = (DOSE_WEIGHTING_GG, DOSE_WEIGHTING_DEFAULT)


def frame_bfactors_supported() -> bool:
    """Whether torch-fourier-filter's dose weighting takes per-frame B-factors.

    The G&G path does not need them, so RIPPLE still runs with a torch-fourier-filter
    that predates them.

    Returns
    -------
    bool
        True if the installed torch-fourier-filter has them.
    """
    # pylint: disable-next=fixme
    # TODO: pin the torch-fourier-filter release that contains teamtomo/teamtomo#203
    # (per-frame B-factors) in pyproject.toml once it is published, and drop this.
    return "frame_bfactors" in inspect.signature(dose_weight_frame_chunk).parameters


def require_frame_bfactors() -> None:
    """Check that torch-fourier-filter's dose weighting takes per-frame B-factors.

    Raises
    ------
    ImportError
        If the installed torch-fourier-filter predates them.
    """
    if not frame_bfactors_supported():
        raise ImportError(
            "per-frame B-factor weights need a torch-fourier-filter whose dose "
            "weighting takes frame_bfactors (teamtomo/teamtomo#203); only "
            "dose_weighting 'gg' works with the installed version"
        )


def frame_bfactor_kwargs(
    frame_weights: FrameWeightTable | None,
) -> dict[str, torch.Tensor]:
    """Keyword arguments that select `frame_weights` in torch-fourier-filter.

    Parameters
    ----------
    frame_weights : FrameWeightTable | None
        One row per frame, or None for the G&G weights.

    Returns
    -------
    dict[str, torch.Tensor]
        ``frame_bfactors`` and ``frame_log_scales`` for torch-fourier-filter's
        ``dose_weight_movie``, ``dose_weight_normalization_grid`` and
        ``dose_weight_frame_chunk``; empty for G&G.

    Raises
    ------
    ImportError
        If `frame_weights` is given and the installed torch-fourier-filter does not
        take per-frame B-factors.
    """
    if frame_weights is None:
        return {}
    require_frame_bfactors()
    return {
        "frame_bfactors": frame_weights.bfactor,
        "frame_log_scales": frame_weights.log_scale,
    }


def validate_dose_weighting(value: str) -> str:
    """Check a ``dose_weighting`` value: ``"gg"``, ``"default"`` or a table path.

    Parameters
    ----------
    value : str
        The configured value.

    Returns
    -------
    str
        ``value``, lower-cased if it names a mode.

    Raises
    ------
    ValueError
        If `value` is neither a mode nor a path to an existing ``.json`` file.
    """
    if value.lower() in DOSE_WEIGHTING_MODES:
        return value.lower()
    if not value.lower().endswith(".json"):
        raise ValueError(
            f"dose_weighting must be one of {DOSE_WEIGHTING_MODES} or a path to a "
            f"frame weight table (.json), got {value!r}"
        )
    if not os.path.isfile(value):
        raise ValueError(f"dose_weighting table {value!r} does not exist")
    return value


def movie_frame_weight_table(
    dose_weighting: str,
    n_frames: int,
    pre_exposure: float,
    fluence_per_frame: float,
    voltage: float,
) -> FrameWeightTable | None:
    """The frame weight table for a movie, or None for the G&G weights.

    Parameters
    ----------
    dose_weighting : str
        ``"gg"``, ``"default"`` or a path to a ``FrameWeightTable`` JSON file.
    n_frames : int
        Number of frames in the movie.
    pre_exposure : float
        Exposure before the first frame, in e-/A^2.
    fluence_per_frame : float
        Exposure per frame, in e-/A^2.
    voltage : float
        Acceleration voltage in kV. Only recorded in the table: the default curve
        is in physical exposure and fitted both 200 and 300 kV data.

    Returns
    -------
    FrameWeightTable | None
        None for ``"gg"`` (callers keep the existing G&G code path); otherwise a
        table with one row per frame, frame ``i`` covering the exposure
        ``pre_exposure + fluence_per_frame * [i, i + 1]``.
    """
    mode = validate_dose_weighting(dose_weighting)
    if mode == DOSE_WEIGHTING_GG:
        return None
    start, end = frame_exposures(n_frames, pre_exposure, fluence_per_frame)
    if mode == DOSE_WEIGHTING_DEFAULT:
        return default_frame_bfactors(start, end, voltage)
    return FrameWeightTable.from_json(dose_weighting).resample(start, end)


def gg_frame_weights(
    frequency: torch.Tensor,
    n_frames: int,
    pre_exposure: float,
    fluence_per_frame: float,
    voltage: float,
) -> torch.Tensor:
    """RIPPLE's normalised G&G weights at the given frequencies.

    The same weights as ``torch_fourier_filter.dose_weight``'s G&G path, which
    RIPPLE's ``gg`` sums use: ``exp(-D_f / (2 Ne(k)))`` with D_f the exposure at
    the end of frame f (divided by 0.8 at 200 kV and 0.64 at 100 kV), normalised by
    ``sqrt(sum_f w_f(k)^2)``.

    Parameters
    ----------
    frequency : torch.Tensor
        ``(n_freq,)`` spatial frequencies in 1/A.
    n_frames : int
        Number of frames.
    pre_exposure : float
        Exposure before the first frame, in e-/A^2.
    fluence_per_frame : float
        Exposure per frame, in e-/A^2.
    voltage : float
        Acceleration voltage in kV.

    Returns
    -------
    torch.Tensor
        ``(n_frames, n_freq)`` weights, float64.
    """
    # pylint: disable=import-outside-toplevel
    from torch_fourier_filter.dose_weight import critical_exposure

    k = torch.as_tensor(frequency, dtype=torch.float64)
    doses = pre_exposure + fluence_per_frame * (
        torch.arange(n_frames, dtype=torch.float64) + 1
    )
    if abs(voltage - 200) <= 2:
        doses = doses / 0.8
    elif abs(voltage - 100) <= 2:
        doses = doses / 0.64
    ne = critical_exposure(k).clamp(min=1e-10)
    w = torch.exp(-doses[:, None] / (2 * ne[None, :]))
    return w / torch.sqrt((w**2).sum(0, keepdim=True)).clamp(min=1e-300)
