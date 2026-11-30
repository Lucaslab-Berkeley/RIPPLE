"""Frame times, and a deformation field's motion at any time in the exposure.

Frame-time convention
---------------------
``torch_motion_correction.correct_motion`` evaluates a deformation field for frame
``i`` of an ``n``-frame movie at the normalised time ``t_i = i / (n - 1)`` (it uses
``torch.linspace(0, 1, n)``). So ``t = 0`` is the first frame and ``t = 1`` the last.
A frame integrates an interval of the exposure, and RIPPLE takes ``t_i`` as the time
of frame ``i``'s centre: with frames of ``g`` EER frames each, frame ``i`` covers EER
frames ``[i g, (i + 1) g)`` and ``t_i`` is EER frame ``(i + 1/2) g``. ``t = 0`` is
therefore half a frame after the start of the exposure, not its start. The same ``t``
means a different time for movies with different numbers of frames, so a field
estimated on ``n`` frames cannot be applied to a movie of another frame count by
evaluating it at ``j / (m - 1)``: it has to be re-timed (:func:`retime_field`).

Fields with more time knots than frames
---------------------------------------
The optimiser only evaluates the field at the ``n`` frame times. A Catmull-Rom (or
B-spline) value depends on the 4 knots around it, so with more time knots than frames
(e.g. one knot per EER frame) only the knots next to a frame time are ever fitted;
the others keep their starting values (zero, or the initial field's global motion).
Between frame times such a field has (almost) no local motion.
:func:`rebuild_between_frames` replaces it with one Catmull-Rom knot per frame, at the
frame times: the same values at the frame times (to ~1e-4 A, the float32 rounding of
the spline grid's time axis), interpolated between them.
"""

import einops
import torch
from torch_motion_correction import DeformationField


def _evaluate(field: DeformationField, t: torch.Tensor) -> torch.Tensor:
    """Evaluate `field` at times `t` on its own spatial knot grid.

    Parameters
    ----------
    field : DeformationField
        The field, ``(2, nt, nh, nw)``.
    t : torch.Tensor
        ``(m,)`` normalised times, clamped to [0, 1] by the spline grid.

    Returns
    -------
    torch.Tensor
        ``(2, m, nh, nw)`` shifts in Angstroms, detached.
    """
    _, nh, nw = field.resolution
    device = field.device
    y = torch.linspace(0, 1, steps=nh, device=device)
    x = torch.linspace(0, 1, steps=nw, device=device)
    tt, yy, xx = torch.meshgrid(
        t.to(device=device, dtype=torch.float32), y, x, indexing="ij"
    )
    tyx = einops.rearrange([tt, yy, xx], "tyx m nh nw -> m nh nw tyx")
    with torch.no_grad():
        values = field(tyx)
    return einops.rearrange(values.detach(), "m nh nw yx -> yx m nh nw").contiguous()


def field_at_frames(field: DeformationField, n_frames: int) -> torch.Tensor:
    """The field at the frame times ``t_i = i / (n_frames - 1)`` of an n-frame movie.

    These are the values ``correct_motion`` uses for an ``n_frames``-frame movie.

    Parameters
    ----------
    field : DeformationField
        The field.
    n_frames : int
        Number of frames.

    Returns
    -------
    torch.Tensor
        ``(2, n_frames, nh, nw)`` shifts in Angstroms at the field's spatial knots.
    """
    t = torch.linspace(0, 1, steps=n_frames, device=field.device)
    return _evaluate(field, t)


def rebuild_between_frames(field: DeformationField, n_frames: int) -> DeformationField:
    """Make a field estimated on `n_frames` frames valid between its frame times.

    A field with more time knots than frames is replaced by a Catmull-Rom field with
    one knot per frame, at the frame times (see the module docstring): it has the same
    values at the frame times (to ~1e-4 A) and interpolates them in between. A
    field with at most one knot per frame has all its knots fitted, and is returned
    unchanged.

    Parameters
    ----------
    field : DeformationField
        The field, as estimated.
    n_frames : int
        Number of frames of the movie it was estimated on.

    Returns
    -------
    DeformationField
        `field` itself, or the rebuilt Catmull-Rom field ``(2, n_frames, nh, nw)``.
    """
    if field.resolution[0] <= n_frames:
        return field
    return DeformationField(field_at_frames(field, n_frames), grid_type="catmull_rom")


def frame_positions(
    n_frames: int, frame_length: float, alignment_frame_length: float
) -> torch.Tensor:
    """Centres of a movie's frames, in units of another grouping's frames.

    Both groupings start at the start of the exposure. Frame ``k`` of length
    `frame_length` (e.g. in EER frames) is centred at ``(k + 1/2) frame_length``;
    in the other grouping, whose frame ``i`` is centred at ``(i + 1/2)
    alignment_frame_length``, that is position ``(k + 1/2) frame_length /
    alignment_frame_length - 1/2``. Integer positions are frame centres.

    Parameters
    ----------
    n_frames : int
        Number of frames.
    frame_length : float
        Length of each frame (any unit: EER frames, exposure).
    alignment_frame_length : float
        Length of each frame of the other grouping, in the same unit.

    Returns
    -------
    torch.Tensor
        ``(n_frames,)`` float64 positions.
    """
    centres = (torch.arange(n_frames, dtype=torch.float64) + 0.5) * frame_length
    return centres / alignment_frame_length - 0.5


def retime_field(
    field: DeformationField, n_frames: int, positions: torch.Tensor
) -> DeformationField:
    """A field for a movie whose frames are at `positions` of the field's own frames.

    `field` was estimated on an `n_frames`-frame movie; position ``u`` is the time
    of that movie's frame ``u`` (fractional ``u`` between frames; see
    :func:`frame_positions`). The returned Catmull-Rom field has one knot per entry
    of `positions`, at the frame times of a ``len(positions)``-frame movie, so
    ``correct_motion`` applies to frame ``k`` the motion at ``positions[k]``.

    Within ``[0, n_frames - 1]`` the motion is that of the field made valid between
    frames (:func:`rebuild_between_frames`). Before the first frame time and after
    the last (the first and last half frames of the exposure), it is extrapolated
    linearly from the first two and last two frame times.

    Parameters
    ----------
    field : DeformationField
        The field saved by an alignment run on `n_frames` frames.
    n_frames : int
        Number of frames of that alignment.
    positions : torch.Tensor
        ``(m,)`` times of the new movie's frames, in the alignment's frames.

    Returns
    -------
    DeformationField
        Catmull-Rom field ``(2, m, nh, nw)``.
    """
    positions = torch.as_tensor(positions, dtype=torch.float64).cpu()
    source = rebuild_between_frames(field, n_frames)
    if n_frames == 1:
        values = field_at_frames(source, 1).expand(-1, len(positions), -1, -1)
        return DeformationField(values.contiguous(), grid_type="catmull_rom")

    last = n_frames - 1
    values = _evaluate(source, (positions / last).clamp(0, 1).float())
    ends = _evaluate(source, torch.tensor([0, 1, last - 1, last]) / last)
    shape = (1, -1, 1, 1)
    before = positions < 0
    if before.any():
        u = positions[before].float().to(values.device).reshape(shape)
        values[:, before.to(values.device)] = ends[:, :1] + u * (
            ends[:, 1:2] - ends[:, :1]
        )
    after = positions > last
    if after.any():
        u = (positions[after] - last).float().to(values.device).reshape(shape)
        values[:, after.to(values.device)] = ends[:, 3:] + u * (
            ends[:, 3:] - ends[:, 2:3]
        )
    return DeformationField(values, grid_type="catmull_rom")
