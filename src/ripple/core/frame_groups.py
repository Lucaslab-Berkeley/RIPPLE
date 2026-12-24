"""Weighted sums of groups of frames, and each particle's correlation with them.

A dose-weighted sum is ``sum_f w_f(k) F_f(k)``. Splitting the frames into consecutive
groups splits the sum into parts that add up to it, each with the weights the frames
have in the whole sum. A particle's score in the sum is then the sum of its scores in
the groups, and a motion that changes from group to group can be fitted to them
(:mod:`ripple.core.depth_motion`).
"""

from __future__ import annotations

# torch.fft functions are callable; pylint cannot tell
# pylint: disable=not-callable
import math
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from ripple.core.depth_motion import CorrelationMaps
from ripple.core.dose_weighting import gg_frame_weights, movie_frame_weight_table
from ripple.core.generate_image import fourier_crop_movie, fourier_crop_shape
from ripple.core.particle_pieces import (
    particle_template_filter,
    rfft_grid_bins,
    template_projections,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

# frequencies at which weight curves are tabulated before interpolation onto a grid
N_CURVE_SAMPLES = 2048


def group_bounds(n_frames: int, frames_per_group: float) -> np.ndarray:
    """Split `n_frames` into consecutive groups of about `frames_per_group` frames.

    Parameters
    ----------
    n_frames : int
        Number of frames.
    frames_per_group : float
        Wanted size; every frame is used, so sizes may differ by one frame.

    Returns
    -------
    np.ndarray
        ``(g + 1,)`` bounds: group ``j`` is frames ``[bounds[j], bounds[j + 1])``.
    """
    n_groups = min(n_frames, max(1, round(n_frames / frames_per_group)))
    return np.round(np.linspace(0, n_frames, n_groups + 1)).astype(int)


class FrameWeightCurves:
    """The weights of a dose-weighted sum, ``w_f(k) / sqrt(sum_f w_f(k)^2)``.

    Parameters
    ----------
    dose_weighting : str
        ``gg``, ``default`` or a frame weight table, as ``output_config`` takes.
    n_frames : int
        Number of frames.
    pre_exposure, fluence_per_frame : float
        Exposure before the first frame, and per frame, e-/A^2.
    voltage : float
        Acceleration voltage, kV.
    pixel_size : float
        Pixel size of the frames, Angstroms.
    """

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        dose_weighting: str,
        n_frames: int,
        pre_exposure: float,
        fluence_per_frame: float,
        voltage: float,
        pixel_size: float,
    ) -> None:
        self.n_frames = n_frames
        self.pixel_size = pixel_size
        # up to the corner of the spectrum
        self._k_max = math.sqrt(0.5) / pixel_size
        k = torch.linspace(0, self._k_max, N_CURVE_SAMPLES, dtype=torch.float64)
        table = movie_frame_weight_table(
            dose_weighting, n_frames, pre_exposure, fluence_per_frame, voltage
        )
        if table is None:
            weights = gg_frame_weights(
                k, n_frames, pre_exposure, fluence_per_frame, voltage
            )
        else:
            log_weights = table.log_amplitudes(k)
            weights = torch.exp(
                log_weights - torch.logsumexp(2 * log_weights, 0, keepdim=True) / 2
            )
        self.weights = weights  # (n_frames, N_CURVE_SAMPLES)

    def _on(self, curve: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Linear interpolation of ``(..., N_CURVE_SAMPLES)`` curves at ``k`` (1/A)."""
        x = (k.double() / self._k_max * (N_CURVE_SAMPLES - 1)).clamp(
            0, N_CURVE_SAMPLES - 1
        )
        low = x.long().clamp(max=N_CURVE_SAMPLES - 2)
        t = x - low
        curve = curve.to(k.device)
        return (curve[..., low] * (1 - t) + curve[..., low + 1] * t).float()

    def frame(self, index: int, k: torch.Tensor) -> torch.Tensor:
        """Frame `index`'s weights at spatial frequencies `k` (1/A)."""
        return self._on(self.weights[index], k)

    def noise_shares(self, bounds: np.ndarray, k: torch.Tensor) -> torch.Tensor:
        """Each group's share of the sum's shot noise, ``(g, *k.shape)``.

        Equal exposures have equal shot noise, so a group's share is the sum of its
        frames' squared weights. The shares add up to 1 at every frequency.
        """
        power = self.weights**2
        groups = [power[a:b].sum(0) for a, b in pairwise(bounds)]
        return self._on(torch.stack(groups), k)

    def band_shares(self, resolutions: tuple[float, float] = (10.0, 3.5)) -> np.ndarray:
        """Each frame's share of the sum over a band of resolutions, summing to 1.

        The squared weights, averaged evenly over the band's area in Fourier space
        (clipped to the Nyquist frequency). With weights matched to the signal this is
        each frame's share of the signal in the sum.
        """
        low, high = 1 / max(resolutions), 1 / min(resolutions)
        high = min(high, 0.5 / self.pixel_size)
        low = min(low, high / 2)
        k = torch.linspace(low, high, 200, dtype=torch.float64)
        shares = (self._on(self.weights**2, k).double() * k).sum(1).numpy()
        return np.asarray(shares / shares.sum())


def frequency_grid(
    shape: tuple[int, int], device: torch.device | str | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``ky (h, 1)`` and ``kx (1, w // 2 + 1)`` of an rfft grid, cycles / px."""
    ky = torch.fft.fftfreq(shape[0], device=device)[:, None]
    kx = torch.fft.rfftfreq(shape[1], device=device)[None, :]
    return ky, kx


def weighted_frame_dfts(
    frames: torch.Tensor,
    curves: FrameWeightCurves,
    device: torch.device | str,
    super_resolution_factor: int = 1,
) -> Iterator[tuple[int, torch.Tensor]]:
    """Each frame's index and transform, times its weight in the sum.

    Parameters
    ----------
    frames : torch.Tensor
        ``(n_frames, h, w)`` aligned frames, on any device.
    curves : FrameWeightCurves
        The weights of the whole sum.
    device : torch.device | str
        Compute device.
    super_resolution_factor : int
        Fourier-crop each frame by this factor first. ``curves.pixel_size`` is the
        cropped pixel size (:func:`~ripple.core.generate_image.fourier_crop_shape`).

    Yields
    ------
    tuple[int, torch.Tensor]
        ``(index, (h, w // 2 + 1))``.
    """
    if frames.shape[0] != curves.n_frames:
        raise ValueError(f"{frames.shape[0]} frames, but {curves.n_frames} weights")
    factor = super_resolution_factor
    pixel_size = curves.pixel_size / factor
    shape, _ = fourier_crop_shape(
        (frames.shape[-2], frames.shape[-1]), pixel_size, factor
    )
    ky, kx = frequency_grid(shape, device)
    k = torch.sqrt(ky**2 + kx**2) / curves.pixel_size
    for f in range(frames.shape[0]):
        frame = frames[f].to(device, torch.float32)
        if factor > 1:
            frame = fourier_crop_movie(frame[None], pixel_size, factor)[0][0]
        yield f, torch.fft.rfft2(frame) * curves.frame(f, k)


def weighted_group_sums(
    frames: torch.Tensor,
    curves: FrameWeightCurves,
    bounds: np.ndarray,
    device: torch.device | str,
    super_resolution_factor: int = 1,
) -> torch.Tensor:
    """Dose-weighted sum of each group of frames; together they add up to the sum.

    Parameters
    ----------
    frames : torch.Tensor
        ``(n_frames, h, w)`` aligned frames, on any device.
    curves : FrameWeightCurves
        The weights of the whole sum.
    bounds : np.ndarray
        ``(g + 1,)`` from :func:`group_bounds`.
    device : torch.device | str
        Compute device.
    super_resolution_factor : int
        As in :func:`weighted_frame_dfts`.

    Returns
    -------
    torch.Tensor
        ``(g, h, w)`` float32, on `frames`' device.
    """
    shape, _ = fourier_crop_shape(
        (frames.shape[-2], frames.shape[-1]),
        curves.pixel_size / super_resolution_factor,
        super_resolution_factor,
    )
    out = torch.empty((len(bounds) - 1, *shape), device=frames.device)
    group, total = 0, torch.zeros((), device=device)
    for f, dft in weighted_frame_dfts(frames, curves, device, super_resolution_factor):
        total = total + dft
        if f + 1 == bounds[group + 1]:
            out[group] = torch.fft.irfft2(total, s=shape).to(frames.device)
            group, total = group + 1, torch.zeros((), device=device)
    return out


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
def depth_corrected_sums(
    frames: torch.Tensor,
    curves: FrameWeightCurves,
    displacement: np.ndarray,
    device: torch.device | str,
    super_resolution_factor: int = 1,
) -> torch.Tensor:
    """Dose-weighted sums with every frame moved back by a given displacement.

    Parameters
    ----------
    frames : torch.Tensor
        ``(n_frames, h, w)`` aligned frames, on any device.
    curves : FrameWeightCurves
        The weights of the sum.
    displacement : np.ndarray
        ``(m, n_frames, 2)`` where a particle at each of `m` depths is in each frame,
        relative to the sum, Angstroms (y, x)
        (:meth:`~ripple.core.depth_motion.DepthMotion.displacement`).
    device : torch.device | str
        Compute device.
    super_resolution_factor : int
        As in :func:`weighted_group_sums`.

    Returns
    -------
    torch.Tensor
        ``(m, h, w)`` float32 on the CPU, one sum per depth.
    """
    if displacement.shape[1] != frames.shape[0]:
        raise ValueError(
            f"displacements for {displacement.shape[1]} frames, not {frames.shape[0]}"
        )
    shape, _ = fourier_crop_shape(
        (frames.shape[-2], frames.shape[-1]),
        curves.pixel_size / super_resolution_factor,
        super_resolution_factor,
    )
    ky, kx = frequency_grid(shape, device)
    pixels = torch.as_tensor(displacement / curves.pixel_size, dtype=torch.float32)
    total = torch.zeros(
        (len(displacement), shape[0], shape[1] // 2 + 1),
        dtype=torch.complex64,
        device=device,
    )
    for f, dft in weighted_frame_dfts(frames, curves, device, super_resolution_factor):
        for m, (dy, dx) in enumerate(pixels[:, f].tolist()):
            # frame(p + u): multiply the transform by exp(+2 pi i k.u)
            phase_y = torch.exp(2j * math.pi * ky * dy)
            phase_x = torch.exp(2j * math.pi * kx * dx)
            total[m] += dft * phase_y * phase_x
    return torch.stack([torch.fft.irfft2(t, s=shape).cpu() for t in total])


def particle_boxes_inside(
    positions: np.ndarray, box: int, shape: tuple[int, int]
) -> np.ndarray:
    """Rows whose ``box x box`` region from its top-left (y, x) is in the image."""
    y, x = positions[:, 0], positions[:, 1]
    inside = (y >= 0) & (x >= 0) & (y + box <= shape[0]) & (x + box <= shape[1])
    return np.nonzero(inside)[0]


def _noise_sd(correlation: torch.Tensor) -> float:
    """Spread of a box's correlation map away from its centre (at index 0, 0)."""
    n = correlation.shape[-1]
    d = torch.fft.fftfreq(n, device=correlation.device) * n
    r2 = d[:, None] ** 2 + d[None, :] ** 2
    away = correlation[(r2 > (n / 8) ** 2) & (r2 < (n / 2) ** 2)]
    return float(away.double().std())


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
def correlation_maps(
    groups: torch.Tensor,
    kwargs: dict[str, Any],
    positions: np.ndarray,
    template_size: int,
    pixel_size: float,
    reach: float,
    device: torch.device | str,
) -> tuple[CorrelationMaps, np.ndarray]:
    """Every particle's correlation with every frame group around its position.

    The template side is Leopard-EM's (projection, CTF, whitening), as in
    :mod:`ripple.core.particle_pieces`. The correlation is sampled every half pixel,
    exactly (from its Fourier series), and is in units of its own noise: the standard
    deviation of the summed correlation away from the particle.

    Parameters
    ----------
    groups : torch.Tensor
        ``(g, h, w)`` whitened group sums.
    kwargs : dict
        Leopard-EM's backend inputs for the particles.
    positions : np.ndarray
        ``(n, 2)`` integer (y, x) top-left template positions.
    template_size : int
        Template box size (square).
    pixel_size : float
        Pixel size of `groups`, Angstroms.
    reach : float
        Largest displacement needed, Angstroms.
    device : torch.device | str
        Compute device.

    Returns
    -------
    tuple[CorrelationMaps, np.ndarray]
        The maps, and the rows of `positions` they are for (boxes inside the image).
    """
    n = template_size
    rows = particle_boxes_inside(positions, n, (groups.shape[-2], groups.shape[-1]))
    half = 2 * math.ceil(reach / pixel_size) + 2  # samples, half a pixel apart
    if half >= n // 2:
        raise ValueError(
            f"a displacement of {reach} A does not fit in a box of {n} pixels"
        )
    _, weight, ky, kx = rfft_grid_bins(n, np.array([0.0, 1.0]), device)
    offsets = torch.arange(-half, half + 1, device=device) / 2
    phase_y = torch.exp(2j * math.pi * offsets[:, None] * ky[None, :] / n)
    phase_x = torch.exp(2j * math.pi * kx[:, None] * offsets[None, :] / n)
    phase_y, phase_x = phase_y.to(torch.complex64), phase_x.to(torch.complex64)
    values = np.empty(
        (len(rows), groups.shape[0], len(offsets), len(offsets)), np.float32
    )
    for j, i in enumerate(rows):
        y, x = positions[i]
        box = groups[:, y : y + n, x : x + n].to(device, torch.float32)
        template_filter, rotation = particle_template_filter(kwargs, int(i), device)
        projection = template_projections(kwargs, rotation, template_filter, n)[0]
        product = torch.fft.rfft2(box) * projection.conj()
        sd = _noise_sd(torch.fft.irfft2(product.sum(0), s=(n, n)))
        maps = phase_y @ (product * weight) @ phase_x
        values[j] = (maps.real / (n**2 * sd)).cpu().numpy()
    return CorrelationMaps(values, pixel_size / 2), rows
