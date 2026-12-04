"""Per-pixel weights that restrict the alignment loss to part of the field of view."""

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt


def loss_mask_weights(
    mask: torch.Tensor | np.ndarray,
    erosion_percent: float,
) -> torch.Tensor:
    """Turn a (height, width) mask into alignment-loss weights (0 or 1).

    The mask (values > 0.5 are inside) is shrunk by ``erosion_percent`` of its
    radius, taken as the radius of a disc with the same area (for a round beam, the
    beam radius; for an ellipse, the geometric mean of its semi-axes; robust to
    notches such as contamination at the beam edge). Shrinking by p % of the radius
    reduces the mask's diameter by p %. Pixels more than that distance from the
    nearest outside pixel get weight 1, all others 0. The frame border is not an
    edge.

    Parameters
    ----------
    mask : torch.Tensor | np.ndarray
        (height, width) mask; values > 0.5 are inside.
    erosion_percent : float
        Percentage of the mask's radius to remove, in [0, 100).

    Returns
    -------
    torch.Tensor
        float32 (height, width) weights on the CPU.
    """
    if not 0 <= erosion_percent < 100:
        raise ValueError(f"erosion_percent must be in [0, 100), got {erosion_percent}")
    inside = torch.as_tensor(mask).detach().cpu().numpy() > 0.5
    if erosion_percent == 0 or inside.all() or not inside.any():
        return torch.from_numpy(inside.astype(np.float32))
    depth = distance_transform_edt(inside)  # px to the nearest outside pixel
    radius = float(np.sqrt(inside.sum() / np.pi))
    return torch.from_numpy(
        (depth > erosion_percent / 100.0 * radius).astype(np.float32)
    )


def beam_edge_extent(
    frame_sum: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray,
    pixel_size: float,
    frequency_range: tuple[float, float] = (300.0, 10.0),
    b_factor: float = 500.0,
    n_sectors: int = 36,
    threshold: float = 4.0,
    max_distance: float = 600.0,
    null_range: tuple[float, float] = (700.0, 1300.0),
    working_pixel_size: float = 2.0,
) -> np.ndarray:
    """How far the static beam edge reaches inside a mask, per angular sector.

    The edge of a DeCo-LACE beam (a dark ring and its fringes) is fixed on the camera,
    so it is sharp in the plain (unaligned) frame sum. The sum is band-passed like the
    alignment, and in each angular sector (about the mask's centroid) the signed
    band-passed intensity is averaged in 10 A bins of distance inside the mask edge.
    Averaging along the arc cancels the specimen's texture but not the edge, which is
    coherent along it. The noise of those averages is measured further inside
    (``null_range``); the edge's extent is the largest distance, up to
    ``max_distance``, whose average exceeds ``threshold`` times that noise.

    Parameters
    ----------
    frame_sum : torch.Tensor | np.ndarray
        (height, width) sum of the movie's frames, before alignment.
    mask : torch.Tensor | np.ndarray
        (height, width) beam mask; values > 0.5 are inside.
    pixel_size : float
        Pixel size of `frame_sum`, in Angstroms.
    frequency_range : tuple[float, float]
        Band (Angstroms, low to high resolution) the sum is filtered to, as in the
        alignment. Default (300, 10).
    b_factor : float
        B-factor of the alignment filter, A^2. Default 500.
    n_sectors : int
        Number of angular sectors. Default 36.
    threshold : float
        Detection threshold in units of the noise of the bin averages. Default 4.
    max_distance : float
        Largest edge extent looked for, in Angstroms. Default 600.
    null_range : tuple[float, float]
        Distances inside the edge (Angstroms) used to measure the noise. Default
        (700, 1300).
    working_pixel_size : float
        The sum is binned to about this pixel size first, in Angstroms. Default 2.

    Returns
    -------
    np.ndarray
        (n_sectors,) edge extent in Angstroms; NaN where a sector has too few pixels.
    """
    image = np.asarray(torch.as_tensor(frame_sum).detach().cpu(), dtype=np.float32)
    inside = np.asarray(torch.as_tensor(mask).detach().cpu()) > 0.5
    b = max(1, round(working_pixel_size / pixel_size))
    h, w = image.shape[0] // b * b, image.shape[1] // b * b
    image = image[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3))
    inside = inside[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3)) > 0.5
    px = pixel_size * b
    extents = np.full(n_sectors, np.nan)
    if not inside.any() or inside.all():
        return extents
    spectrum = np.fft.rfft2(image - image[inside].mean())
    k = (
        np.sqrt(
            np.fft.fftfreq(image.shape[0])[:, None] ** 2
            + np.fft.rfftfreq(image.shape[1])[None] ** 2
        )
        / px
    )
    band = (k > 1.0 / frequency_range[0]) & (k < 1.0 / frequency_range[1])
    filtered = np.fft.irfft2(
        spectrum * band * np.exp(-b_factor * k**2 / 4.0), s=image.shape
    )
    depth = distance_transform_edt(inside) * px
    rows, cols = np.nonzero(inside)
    cy, cx = rows.mean(), cols.mean()
    yy, xx = np.indices(inside.shape)
    angle = (np.arctan2(yy - cy, xx - cx) + np.pi) / (2.0 * np.pi)
    sector = (angle * n_sectors).astype(int) % n_sectors
    edges = np.arange(0.0, null_range[1] + 10.0, 10.0)
    centres = edges[:-1] + 5.0
    for s in range(n_sectors):
        sel = inside & (sector == s) & (depth < null_range[1])
        if sel.sum() < 500:
            continue
        idx = np.digitize(depth[sel], edges) - 1
        values = filtered[sel]
        counts = np.bincount(idx, minlength=len(centres))[: len(centres)]
        sums = np.bincount(idx, values, minlength=len(centres))[: len(centres)]
        means = np.where(counts > 20, sums / np.maximum(counts, 1), np.nan)
        null = means[(centres > null_range[0]) & (centres < null_range[1])]
        null = null[np.isfinite(null)]
        if len(null) < 10:
            continue
        noise = 1.4826 * float(np.median(np.abs(null - np.median(null))))
        z = np.abs(np.nan_to_num(means, nan=0.0)) / max(noise, 1e-12)
        above = np.nonzero((z > threshold) & (centres < max_distance))[0]
        extents[s] = edges[above[-1] + 1] if len(above) else 0.0
    return extents


def auto_loss_mask_weights(
    mask: torch.Tensor | np.ndarray,
    frame_sum: torch.Tensor | np.ndarray,
    pixel_size: float,
    frequency_range: tuple[float, float] = (300.0, 10.0),
    b_factor: float = 500.0,
    margin: float = 50.0,
    max_percent: float = 20.0,
    n_sectors: int = 36,
    fallback_percent: float = 10.0,
) -> tuple[torch.Tensor, dict]:
    """Loss-mask weights with an erosion read from the movie, direction by direction.

    In each angular sector the mask is shrunk by the beam edge's extent there
    (:func:`beam_edge_extent`) plus `margin`, at most `max_percent` of the mask's
    equal-area radius. Sectors where the extent cannot be measured take the median of
    the others. If it cannot be measured in any direction (e.g. a mask too small for
    the reference band 700-1300 A inside its edge), the whole mask is shrunk by
    `fallback_percent` instead. A loosely fitted mask (e.g. an ellipse that misses the
    edge in some directions) and edge contamination are handled locally.

    Parameters
    ----------
    mask : torch.Tensor | np.ndarray
        (height, width) full beam mask; values > 0.5 are inside.
    frame_sum : torch.Tensor | np.ndarray
        (height, width) sum of the movie's frames, before alignment.
    pixel_size : float
        Pixel size, in Angstroms.
    frequency_range : tuple[float, float]
        Alignment band, Angstroms. Default (300, 10).
    b_factor : float
        Alignment B-factor, A^2. Default 500.
    margin : float
        Added to the measured extent, Angstroms; covers the motion and the filter's
        spread. Default 50.
    max_percent : float
        Largest erosion, in percent of the equal-area radius. Default 20.
    n_sectors : int
        Number of angular sectors. Default 36.
    fallback_percent : float
        Erosion, in percent of the equal-area radius, used when the edge cannot be
        measured in any direction. Default 10.

    Returns
    -------
    tuple[torch.Tensor, dict]
        float32 (height, width) weights (0 or 1) on the CPU, and a summary with the
        per-sector edge extent and erosion (Angstroms), the median erosion in
        percent of the radius, and whether the fallback was used.
    """
    inside = np.asarray(torch.as_tensor(mask).detach().cpu()) > 0.5
    if inside.all() or not inside.any():
        return torch.from_numpy(inside.astype(np.float32)), {
            "erosion_A": [],
            "fallback": False,
        }
    extent = beam_edge_extent(
        frame_sum, inside, pixel_size, frequency_range, b_factor, n_sectors=n_sectors
    )
    radius_a = float(np.sqrt(inside.sum() / np.pi)) * pixel_size
    fallback = not np.isfinite(extent).any()
    if fallback:
        erosion = np.full(n_sectors, fallback_percent / 100.0 * radius_a)
    else:
        filled = np.where(np.isfinite(extent), extent, np.nanmedian(extent))
        erosion = np.minimum(filled + margin, max_percent / 100.0 * radius_a)
    depth = distance_transform_edt(inside) * pixel_size
    rows, cols = np.nonzero(inside)
    cy, cx = rows.mean(), cols.mean()
    yy, xx = np.indices(inside.shape)
    angle = (np.arctan2(yy - cy, xx - cx) + np.pi) / (2.0 * np.pi)
    sector = (angle * n_sectors).astype(int) % n_sectors
    weights = (depth > erosion[sector]).astype(np.float32)
    info = {
        "edge_extent_A": [None if not np.isfinite(e) else float(e) for e in extent],
        "erosion_A": erosion.tolist(),
        "median_erosion_percent": float(100.0 * np.median(erosion) / radius_a),
        "fallback": fallback,
    }
    return torch.from_numpy(weights), info
