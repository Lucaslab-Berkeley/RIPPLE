"""Functions for preparing a movie for alignment."""

from typing import Literal

import torch
import torch.nn.functional as F

from ripple.core.crop_bounds import CropBounds, crop_movie

# Number of frames transferred to `device` and corrected at a time
DEFAULT_PREP_CHUNK_SIZE = 8

# How hot pixels are found (see `prepare_movie`)
HotPixelMode = Literal["sum", "per_frame", "off"]
DEFAULT_HOT_PIXEL_MODE: HotPixelMode = "sum"
DEFAULT_HOT_PIXEL_THRESHOLD = 10.0

# Median absolute deviation to standard deviation, for normally distributed data
_MAD_TO_STD = 1.4826

# 3x3 kernel that averages the 8-neighborhood of a pixel (center excluded)
_NEIGHBOR_AVERAGE_KERNEL = (
    torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]) / 8.0
)


# pylint: disable=too-many-locals,too-many-arguments,too-many-positional-arguments,too-many-branches
def prepare_movie(
    movie: torch.Tensor,
    gain_map: torch.Tensor | None,
    dark_map: torch.Tensor | None,
    gain_flip: int,
    gain_rot: int,
    multiply_gain: bool = True,
    mask: torch.Tensor | None = None,
    mask_fill_noise: bool = False,
    device: torch.device | str | None = None,
    storage_device: torch.device | str | None = None,
    chunk_size: int = DEFAULT_PREP_CHUNK_SIZE,
    crop_bounds: CropBounds | None = None,
    hot_pixel_mode: HotPixelMode = DEFAULT_HOT_PIXEL_MODE,
    hot_pixel_threshold: float = DEFAULT_HOT_PIXEL_THRESHOLD,
) -> torch.Tensor:
    """Prepare the movie for alignment.

    Each chunk of frames is cast to float32, dark-subtracted, gain-corrected
    (``(raw - dark) * gain``, or ``(raw - dark) / gain`` if `multiply_gain` is False),
    hot-pixel filtered, masked, and set to zero mean. `movie` itself is never
    modified.

    Parameters
    ----------
    movie: torch.Tensor
        The movie to prepare. May have any real dtype (e.g. integer counts).
    gain_map: Optional[torch.Tensor]
        The gain map to apply to the movie. If None, the gain map will be
        initialized to zero.
    dark_map: Optional[torch.Tensor]
        The dark map to apply to the movie. If None, the dark map will be
        initialized to zero.
    gain_flip: int
        Flip applied to gain and dark reference maps after any rotation (0 = none,
        1 = flipY, 2 = flipX).
    gain_rot: int
        Rotation applied to gain and dark reference maps (0-3, CCW quarter turns).
    multiply_gain: bool = True
        Whether to multiply the movie by the gain map or divide the movie by the
        gain map.
    mask: torch.Tensor | None
        Mask with shape (height, width) applied uniformly to every frame (e.g. a beam
        aperture or defect mask). If None, no masking is applied and `mask_fill_noise`
        has no effect.
    mask_fill_noise: bool
        If True (and `mask` is provided), pixels where `mask == 0` are replaced with
        per-frame Poisson noise instead of being zeroed out. Ignored if `mask` is None.
    device: torch.device | str | None
        Device each chunk's gain/dark/hot-pixel/mask compute runs on. If None, uses
        `movie`'s current device.
    storage_device: torch.device | str | None
        Device the returned `prepared` movie is stored on. If None, defaults to
        `device` (or `movie`'s device if `device` is also None).
    chunk_size: int
        Number of frames to transfer/correct at a time.
    crop_bounds: CropBounds | None
        Inclusive ``(min_y, max_y, min_x, max_x)`` crop bounds applied to `movie`,
        `gain_map`, `dark_map`, and `mask` after any gain/dark reference flip/rotation.
        If None, no cropping is applied.
    hot_pixel_mode: Literal["sum", "per_frame", "off"]
        How hot pixels are found.

        - ``"sum"`` (default): once, on the gain/dark-corrected sum of all frames,
          with :func:`find_persistent_hot_pixels`; :func:`replace_hot_pixels` then
          replaces the same pixels in every frame. Hot pixels persist, so they
          stand out in the sum, while a frame's real counts do not. Safe at any
          fractionation, and the counts it removes do not depend on it.
        - ``"per_frame"``: the previous behaviour, :func:`remove_hot_pixels` on each
          frame. Its threshold scales with the sd of a single frame, which for
          sparse frames (well under 1 count per pixel) is a few counts, so it
          removes real electrons.
        - ``"off"``: no hot-pixel correction.
    hot_pixel_threshold: float
        Number of noise standard deviations beyond which a pixel is flagged.
        Default is 10.

    Returns
    -------
    torch.Tensor
    The prepared movie.

    Raises
    ------
    ValueError
        If `hot_pixel_mode` is not one of ``"sum"``, ``"per_frame"``, or ``"off"``.
    """
    if hot_pixel_mode not in ("sum", "per_frame", "off"):
        raise ValueError(
            "hot_pixel_mode must be 'sum', 'per_frame', or 'off', "
            f"got {hot_pixel_mode!r}"
        )
    prep_gain_flip = gain_flip
    prep_gain_rot = gain_rot
    if gain_flip != 0 or gain_rot != 0:
        if gain_map is not None:
            gain_map = transform_reference_map(gain_map, gain_flip, gain_rot)
        if dark_map is not None:
            dark_map = transform_reference_map(dark_map, gain_flip, gain_rot)
        prep_gain_flip = 0
        prep_gain_rot = 0

    if crop_bounds is not None:
        movie = crop_movie(movie, crop_bounds)
        if gain_map is not None:
            gain_map = crop_movie(gain_map, crop_bounds)
        if dark_map is not None:
            dark_map = crop_movie(dark_map, crop_bounds)
        if mask is not None:
            mask = crop_movie(mask, crop_bounds)

    compute_device = torch.device(device) if device is not None else movie.device
    target_device = (
        torch.device(storage_device) if storage_device is not None else compute_device
    )

    n_frames = movie.shape[0]
    chunk_size = max(1, min(chunk_size, n_frames))

    hot_pixel_mask = None
    if hot_pixel_mode == "sum":
        hot_pixel_mask = find_persistent_hot_pixels(
            movie,
            gain_map,
            dark_map,
            multiply_gain=multiply_gain,
            threshold=hot_pixel_threshold,
            chunk_size=chunk_size,
        ).to(compute_device)
        if not bool(hot_pixel_mask.any()):
            hot_pixel_mask = None

    prepared = torch.empty(movie.shape, dtype=torch.float32, device=target_device)

    # Iterate over each chunk of frames. The raw movie may hold integer counts; each
    # chunk is cast to float32 here, so the whole movie never is.
    for start in range(0, n_frames, chunk_size):
        end = min(start + chunk_size, n_frames)
        chunk = movie[start:end].to(device=compute_device, dtype=torch.float32)
        # Dark is an additive offset of the raw counts, so subtract it before gain
        chunk = apply_dark(chunk, dark_map)
        chunk = apply_gain(
            chunk, gain_map, prep_gain_flip, prep_gain_rot, multiply_gain
        )
        if hot_pixel_mode == "per_frame":
            chunk = remove_hot_pixels(chunk, threshold=hot_pixel_threshold)
        elif hot_pixel_mask is not None:
            chunk = replace_hot_pixels(chunk, hot_pixel_mask)
        chunk = apply_mask(chunk, mask, fill_noise=mask_fill_noise)
        frame_means = torch.mean(chunk, dim=(1, 2), keepdim=True)
        # Out-of-place: `chunk` may still alias the caller's `movie` when it was
        # already float32 on `compute_device` and no step above copied it.
        chunk = chunk - frame_means
        prepared[start:end] = chunk.to(target_device)

    return prepared


def transform_reference_map(
    reference_map: torch.Tensor,
    gain_flip: int,
    gain_rot: int,
) -> torch.Tensor:
    """Rotate and then flip a gain or dark reference to align it with the movie grid.

    Parameters
    ----------
    reference_map : torch.Tensor
        2-D reference map with shape ``(height, width)`` (gain or dark).
    gain_flip : int
        Flip to apply after the rotation: 0 = none, 1 = flipY, 2 = flipX. The same
        as MotionCor2's ``-FlipGain`` and RELION's ``--gain_flip``.
    gain_rot : int
        Rotation to apply first: 0 = none, 1 = 90°, 2 = 180°, 3 = 270°,
        counter-clockwise as displayed in IMOD (y up). The same as MotionCor2's
        ``-RotGain`` and RELION's ``--gain_rot``.

    Returns
    -------
    torch.Tensor
        Transformed reference map, same dtype/device as the input.
    """
    if gain_rot != 0:
        reference_map = torch.rot90(reference_map, k=-gain_rot)

    if gain_flip == 1:
        reference_map = reference_map.flip(0)  # flipY
    elif gain_flip == 2:
        reference_map = reference_map.flip(1)  # flipX

    return reference_map


def apply_gain(
    movie: torch.Tensor,
    gain_map: torch.Tensor | None,
    gain_flip: int,
    gain_rot: int,
    multiply_gain: bool = True,
) -> torch.Tensor:
    """
    Apply the gain map to the movie.

    Parameters
    ----------
    movie : torch.Tensor
        The movie to apply the gain map to.
    gain_map : torch.Tensor | None
        The gain map to apply to the movie. If None, returns the movie unchanged.
    gain_flip : int
        The flip to apply to the gain map, after any rotation (see
        :func:`transform_reference_map`).
        0: no flip
        1: flipY
        2: flipX
    gain_rot : int
        The counter-clockwise rotation to apply to the gain map.
        0: no rotation
        1: 90 degrees
        2: 180 degrees
        3: 270 degrees
    multiply_gain : bool
        Whether to multiply the movie by the gain map or divide the movie by the
        gain map.

    Returns
    -------
    torch.Tensor
        The movie with the gain map applied, or the original movie if gain_map is None.
    """
    if gain_map is None:
        return movie

    gain_map = gain_map.to(device=movie.device, dtype=movie.dtype)
    gain_map = transform_reference_map(gain_map, gain_flip, gain_rot)

    if multiply_gain:
        return movie * gain_map
    return movie / gain_map


def apply_dark(
    movie: torch.Tensor,
    dark_map: torch.Tensor | None,
) -> torch.Tensor:
    """
    Apply the dark map to the movie.

    Parameters
    ----------
    movie : torch.Tensor
        The movie to apply the dark map to.
    dark_map : torch.Tensor | None
        The dark map to apply to the movie. If None, returns the movie unchanged.

    Returns
    -------
    torch.Tensor
        The movie with the dark map applied, or the original movie if dark_map is None.
    """
    if dark_map is None:
        return movie
    return movie - dark_map.to(device=movie.device, dtype=movie.dtype)


def remove_hot_pixels(movie: torch.Tensor, threshold: float = 10.0) -> torch.Tensor:
    """Remove hot pixels from movie frames.

    Does so by replacing pixels that are more than `threshold` standard deviations
    above/below the mean (computed from the central 50% of each frame) with the average
    of their 8 neighboring pixels. Replacement vectorized into a single conv2d call.

    Args:
        movie: torch.Tensor
            Movie array with shape (n_frames, height, width)
        threshold: float
           Number of standard deviations above/below mean to consider as hot pixel

    Returns
    -------
        torch.Tensor
        The movie with hot pixels replaced.
    """
    _, height, width = movie.shape

    # Compute mean/std from the central 50% of each frame
    central = movie[:, height // 4 : 3 * height // 4, width // 4 : 3 * width // 4]
    frame_mean = torch.mean(central, dim=(1, 2), keepdim=True)
    frame_std = torch.std(central, dim=(1, 2), keepdim=True)

    hot_pixel_mask = (movie - frame_mean).abs() > threshold * frame_std
    if not bool(hot_pixel_mask.any()):
        return movie

    kernel = _NEIGHBOR_AVERAGE_KERNEL.to(device=movie.device, dtype=movie.dtype)
    neighbor_average = F.conv2d(  # pylint: disable=not-callable
        movie.unsqueeze(1), kernel.view(1, 1, 3, 3), padding=1
    ).squeeze(1)

    return torch.where(hot_pixel_mask, neighbor_average, movie)


def find_persistent_hot_pixels(
    movie: torch.Tensor,
    gain_map: torch.Tensor | None = None,
    dark_map: torch.Tensor | None = None,
    multiply_gain: bool = True,
    threshold: float = DEFAULT_HOT_PIXEL_THRESHOLD,
    chunk_size: int = DEFAULT_PREP_CHUNK_SIZE,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Find hot pixels on the gain/dark-corrected sum of all frames.

    A hot pixel fires in frame after frame, so its excess grows with the number of
    frames, while a pixel where a few real electrons landed in one frame does not stand
    out in the sum. Detecting once on the sum therefore catches the same hot pixels
    however finely the movie is fractionated, and never flags a frame's real counts.

    Parameters
    ----------
    movie : torch.Tensor
        Raw movie with shape (n_frames, height, width). It is summed on its own device
        in chunks of `chunk_size` frames, so a large movie kept on the CPU is never
        copied whole.
    gain_map : torch.Tensor | None
        Gain map, already flipped/rotated (and cropped) to the movie's grid. Gain is
        per pixel, so applying it to the sum equals summing gain-corrected frames.
    dark_map : torch.Tensor | None
        Dark map on the movie's grid, subtracted once per frame.
    multiply_gain : bool
        Whether the gain map multiplies (True) or divides (False) the movie.
    threshold : float
        Passed to :func:`detect_hot_pixels`. Default is 10.
    chunk_size : int
        Number of frames summed at a time.
    device : torch.device | str | None
        Device the detection runs on. If None, the movie's device.

    Returns
    -------
    torch.Tensor
        Boolean mask with shape (height, width), True at hot pixels.
    """
    n_frames = movie.shape[0]
    total = torch.zeros(movie.shape[-2:], dtype=torch.float32, device=movie.device)
    for start in range(0, n_frames, max(1, chunk_size)):
        total += torch.sum(
            movie[start : start + chunk_size], dim=0, dtype=torch.float32
        )

    if device is not None:
        total = total.to(device)
    # Dark is an additive offset of the raw counts, subtracted before the gain as in
    # prepare_movie: sum_f (raw_f - dark) * gain = (sum_f raw_f - n dark) * gain
    if dark_map is not None:
        total = total - n_frames * dark_map.to(device=total.device, dtype=total.dtype)
    total = apply_gain(total[None], gain_map, 0, 0, multiply_gain)[0]

    return detect_hot_pixels(total, threshold=threshold)


def detect_hot_pixels(
    image: torch.Tensor, threshold: float = DEFAULT_HOT_PIXEL_THRESHOLD
) -> torch.Tensor:
    """Flag pixels that differ from their neighbourhood by more than `threshold` sd.

    Each pixel is compared with the median of the 5 x 5 window around it, so smooth
    specimen contrast and edges (ice, vacuum, beam edges) cancel, and a very hot pixel
    does not drag its neighbours over the threshold. The noise sd is estimated
    robustly from the median absolute deviation of that residual over the central
    half of the image, the same region the per-frame filter uses.

    Parameters
    ----------
    image : torch.Tensor
        2-D image with shape (height, width), e.g. the sum of a movie's frames.
    threshold : float
        Number of noise standard deviations, above or below the local median, beyond
        which a pixel is flagged. Default is 10.

    Returns
    -------
    torch.Tensor
        Boolean mask with the shape of `image`, True at flagged pixels.

    Raises
    ------
    ValueError
        If `image` is not 2-D.
    """
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {tuple(image.shape)}")
    image = image.to(torch.float32)
    residual = image - _local_median(image)

    height, width = residual.shape
    central = residual[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4]
    central = central.flatten()
    center = central.median()
    noise_sd = _MAD_TO_STD * (central - center).abs().median()
    if not bool(noise_sd > 0):
        noise_sd = central.std()
    if not bool(noise_sd > 0):
        return torch.zeros_like(image, dtype=torch.bool)

    return (residual - center).abs() > threshold * noise_sd


def replace_hot_pixels(
    movie: torch.Tensor, hot_pixel_mask: torch.Tensor
) -> torch.Tensor:
    """Replace the masked pixels of every frame with their unmasked neighbours' mean.

    Neighbours that are themselves masked are left out of the average, so a cluster
    of hot pixels does not leak into its own replacement. A masked pixel whose 8
    neighbours are all masked takes the frame's mean over unmasked pixels.

    Parameters
    ----------
    movie : torch.Tensor
        Movie with shape (n_frames, height, width).
    hot_pixel_mask : torch.Tensor
        Boolean mask with shape (height, width), True at pixels to replace.

    Returns
    -------
    torch.Tensor
        The movie with masked pixels replaced.

    Raises
    ------
    ValueError
        If the mask's shape does not match the movie's per-frame shape.
    """
    if hot_pixel_mask.shape != movie.shape[-2:]:
        raise ValueError(
            f"hot_pixel_mask shape {tuple(hot_pixel_mask.shape)} does not match "
            f"movie's per-frame shape {tuple(movie.shape[-2:])}"
        )
    hot_pixel_mask = hot_pixel_mask.to(device=movie.device, dtype=torch.bool)
    valid = (~hot_pixel_mask).to(movie.dtype)

    kernel = (_NEIGHBOR_AVERAGE_KERNEL * 8.0).to(device=movie.device, dtype=movie.dtype)
    kernel = kernel.view(1, 1, 3, 3)
    neighbor_sum = F.conv2d((movie * valid).unsqueeze(1), kernel, padding=1).squeeze(1)
    neighbor_count = F.conv2d(valid[None, None], kernel, padding=1)[0, 0]
    neighbor_average = neighbor_sum / neighbor_count.clamp(min=1.0)

    isolated = hot_pixel_mask & (neighbor_count == 0)
    if bool(isolated.any()):
        n_valid = valid.sum().clamp(min=1.0)
        frame_mean = (movie * valid).sum(dim=(-2, -1), keepdim=True) / n_valid
        neighbor_average = torch.where(isolated, frame_mean, neighbor_average)

    return torch.where(hot_pixel_mask, neighbor_average, movie)


def _local_median(image: torch.Tensor, size: int = 5, rows: int = 256) -> torch.Tensor:
    """Median of the `size` x `size` window around each pixel (edges replicated)."""
    pad = size // 2
    padded = F.pad(image[None, None], (pad, pad, pad, pad), mode="replicate")[0, 0]
    height, width = image.shape
    out = torch.empty_like(image)
    for top in range(0, height, rows):
        bottom = min(top + rows, height)
        strip = padded[top : bottom + 2 * pad]
        windows = strip.unfold(0, size, 1).unfold(1, size, 1)
        windows = windows.reshape(bottom - top, width, size * size)
        out[top:bottom] = windows.median(dim=-1).values
    return out


def apply_mask(
    movie: torch.Tensor,
    mask: torch.Tensor | None,
    fill_noise: bool = False,
) -> torch.Tensor:
    """Apply a (height, width) mask uniformly to every frame of the movie.

    Parameters
    ----------
    movie : torch.Tensor
        Movie tensor with shape (n_frames, height, width).
    mask : torch.Tensor | None
        Mask with shape (height, width) to apply to every frame. If None,
        returns the movie unchanged (`fill_noise` has no effect without a mask).
    fill_noise : bool
        If True, replace pixels where `mask == 0` with per-frame Poisson noise
        instead of multiplying the movie by `mask`. The Poisson rate is the frame's
        mean over pixels where `mask > 0`. Ignored if `mask` is None.

    Returns
    -------
    torch.Tensor
        The masked (or noise-filled) movie, or the original movie if mask is None.

    Raises
    ------
    ValueError
        If mask's shape does not match the movie's per-frame (height, width) shape.
    """
    if mask is None:
        return movie
    if mask.shape != movie.shape[-2:]:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} does not match movie's per-frame "
            f"shape {tuple(movie.shape[-2:])}"
        )
    mask = mask.to(device=movie.device, dtype=movie.dtype)

    if not fill_noise:
        return movie * mask
    return _fill_masked_noise(movie, mask)


def _fill_masked_noise(movie: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Replace pixels where `mask == 0` with per-frame Poisson noise.

    Each frame's Poisson rate is its mean over the pixels where `mask > 0`, or over
    the whole frame if the mask has no such pixels.
    """
    inside = mask > 0
    n_inside = int(inside.sum())
    if n_inside > 0:
        inside_sum = torch.sum(
            torch.where(inside, movie, 0.0), dim=(1, 2), keepdim=True
        )
        frame_mean = inside_sum / n_inside
    else:
        frame_mean = torch.mean(movie, dim=(1, 2), keepdim=True)
    frame_lambda = torch.clamp(frame_mean, min=1e-6)
    noise = torch.poisson(frame_lambda.expand_as(movie))

    outside_mask = (mask == 0).unsqueeze(0).expand_as(movie)
    return torch.where(outside_mask, noise, movie)
