"""Guard frame alignment against far-off correlation peaks.

A frame whose alignment lands on a spurious correlation peak shows up as a jump of
hundreds of Angstroms between consecutive frames, which real specimen motion never
makes. One way this happens: early in a lamella exposure (likely from charging), the
contrast coarser than ~30 A is inverted relative to the rest of the movie. The
whole-image cross-correlation (XC) pre-pass is dominated by that band, so the true
shift becomes a correlation *minimum*, and the peak search lands on the anti-phase
offset of the strongest low-frequency pattern. The gradient stage only refines locally
around its start, so it cannot get back, and even when started on the right trajectory
it drifts such frames down the same slope.

The guard has three parts, all driven by one distance, ``max_jump``:

- :func:`find_frame_jumps` walks outward from a trusted frame and holds any frame that
  is more than ``max_jump`` from the trajectory so far on that trajectory.
- :func:`inspect_held_frames` re-searches each held frame within ``max_jump`` of the
  trajectory using only detail finer than ``FINE_BAND_LOW_A`` (where the early frames
  still correlate correctly), and flags frames whose correlation at that position, with
  the pre-pass filter, is strongly negative (inverted contrast). The alignment leaves
  such frames out of the local fit and places them afterwards with
  :func:`place_frames` (giving each the field of its nearest fitted frame,
  :func:`hold_knots`).
- :func:`repair_frame_jumps` applies the first check to any deformation field.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch_motion_correction import DeformationField, FourierFilterConfig
from torch_motion_correction.utils import prepare_patch_filters

# Number of most recently accepted frames whose median predicts the next frame's shift
DEFAULT_HISTORY = 3

# A held frame whose XC at the held position is below minus this many standard
# deviations of its XC map has inverted contrast against the reference frame. Noise
# alone essentially never reaches it (a normal tail of ~3e-7).
INVERTED_XC_SD = 5.0

# Held frames are re-searched with detail finer than this (Angstroms) only: in the
# early frames of a charging lamella, contrast coarser than ~30 A is inverted while
# finer detail still correlates at the right shift.
FINE_BAND_LOW_A = 30.0

# A re-searched peak is used only if it stands this many standard deviations above
# the mean of its correlation map (the maximum of noise over a search window of a few
# thousand pixels is ~4 sd).
RESEARCH_MIN_SD = 6.0


def format_frames(frames: list[int], noun: str = "") -> str:
    """Write frame indices compactly, e.g. ``[0, 1, 2, 5]`` as ``"0-2, 5"``.

    With a `noun` (e.g. ``"frame"``), it is put in front, in the plural for more
    than one index: ``"frame 3"``, ``"frames 0-2, 5"``.
    """
    runs: list[list[int]] = []
    for frame in sorted(frames):
        if runs and frame == runs[-1][-1] + 1:
            runs[-1].append(frame)
        else:
            runs.append([frame])
    text = ", ".join(
        str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}" for run in runs
    )
    if not noun:
        return text
    return f"{noun}{'' if len(frames) == 1 else 's'} {text}"


def knots_at_frames(frames: list[int], n_frames: int, n_knots: int) -> list[int]:
    """Time knots whose nearest frame is one of `frames`.

    Knot ``k`` of ``n_knots`` sits at frame position ``k (n_frames - 1) /
    (n_knots - 1)``.

    Parameters
    ----------
    frames : list[int]
        Frame indices.
    n_frames : int
        Number of frames in the movie.
    n_knots : int
        Number of time knots in the field.

    Returns
    -------
    list[int]
        The matching knot indices, ascending.
    """
    if n_knots == 1:
        return [0] if (n_frames - 1) // 2 in frames else []
    chosen = set(frames)
    step = (n_frames - 1) / (n_knots - 1)
    return [k for k in range(n_knots) if round(k * step) in chosen]


def find_frame_jumps(
    shifts: torch.Tensor,
    max_jump: float,
    reference_frame: int | None = None,
    history: int = DEFAULT_HISTORY,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find frames that jump away from the trajectory and predict where they belong.

    Starting from `reference_frame`, whose shift is trusted, each side of the movie is
    walked frame by frame away from it. A frame's shift is predicted as the
    per-component median of the last `history` accepted shifts on that side. If the
    measured shift is more than `max_jump` from the prediction, the frame is rejected
    and takes the prediction; rejected frames never update the prediction, so a run of
    bad frames (e.g. the first few frames of a movie) is held as a whole. A movie with
    no jumps comes back unchanged, however far it drifts in total.

    Parameters
    ----------
    shifts : torch.Tensor
        (t, 2) per-frame (y, x) shifts, in any length unit (Angstroms in RIPPLE).
    max_jump : float
        Largest accepted distance between a frame's shift and its prediction, in the
        same unit as `shifts`.
    reference_frame : int | None
        Frame trusted as the starting point. If None, the middle frame (``t // 2``),
        which is the cross-correlation pre-pass reference.
    history : int
        Number of most recently accepted frames whose median predicts the next one.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The (t, 2) guarded shifts (rejected frames replaced by their prediction) and a
        (t,) boolean tensor marking the rejected frames.

    Raises
    ------
    ValueError
        If `shifts` is not (t, 2), `max_jump` is not positive, or `reference_frame` is
        out of range.
    """
    if shifts.ndim != 2 or shifts.shape[1] != 2:
        raise ValueError(f"shifts must have shape (t, 2), got {tuple(shifts.shape)}")
    if max_jump <= 0:
        raise ValueError(f"max_jump must be positive, got {max_jump}")
    n_frames = shifts.shape[0]
    if reference_frame is None:
        reference_frame = n_frames // 2
    if not 0 <= reference_frame < n_frames:
        raise ValueError(
            f"reference_frame {reference_frame} out of range for {n_frames} frames"
        )

    guarded = shifts.detach().clone()
    rejected = torch.zeros(n_frames, dtype=torch.bool, device=shifts.device)

    for direction in (1, -1):
        accepted = [guarded[reference_frame]]
        frame = reference_frame + direction
        while 0 <= frame < n_frames:
            recent = torch.stack(accepted[-history:])
            prediction = recent.median(dim=0).values
            if torch.linalg.vector_norm(guarded[frame] - prediction) > max_jump:
                guarded[frame] = prediction
                rejected[frame] = True
            else:
                accepted.append(guarded[frame])
            frame += direction

    return guarded, rejected


def hold_knots(
    data: torch.Tensor, knots: list[int], shifts: torch.Tensor | None = None
) -> torch.Tensor:
    """Give each listed time knot the spatial grid of the nearest unlisted knot.

    Parameters
    ----------
    data : torch.Tensor
        Deformation field data with shape (2, nt, nh, nw).
    knots : list[int]
        Time knots to replace.
    shifts : torch.Tensor | None
        Optional (nt, 2) per-knot (y, x) shifts. If given, the copied grid is moved by
        ``shifts[knot] - shifts[source]``, so the replaced knot keeps its own offset
        from the knot it copies. If None, the grid is copied unchanged.

    Returns
    -------
    torch.Tensor
        A copy of `data` with the listed knots replaced (ties go to the earlier knot).

    Raises
    ------
    ValueError
        If every knot is listed, leaving nothing to copy from.
    """
    held = torch.zeros(data.shape[1], dtype=torch.bool)
    held[knots] = True
    sources = torch.nonzero(~held).flatten()
    if sources.numel() == 0:
        raise ValueError("cannot hold every time knot; none would be left to copy")

    out = data.detach().clone()
    for knot in knots:
        nearest = int(sources[torch.argmin((sources - knot).abs())])
        out[:, knot] = data[:, nearest]
        if shifts is not None:
            moved_by = (shifts[knot] - shifts[nearest]).to(out)
            out[:, knot] += moved_by[:, None, None]
    return out


def repair_frame_jumps(
    deformation_field: DeformationField,
    max_jump: float,
    reference_frame: int | None = None,
    history: int = DEFAULT_HISTORY,
) -> tuple[DeformationField, list[int]]:
    """Hold time knots that jump away from the trajectory on that trajectory.

    The trajectory is the per-knot mean shift over the spatial knot grid. Knots
    rejected by :func:`find_frame_jumps` take the spatial grid of the nearest accepted
    knot, moved so its mean sits at the predicted shift. For a whole-image field
    (spatial grid 1 x 1, e.g. the cross-correlation pre-pass) this simply replaces the
    rejected shifts with their predictions.

    Parameters
    ----------
    deformation_field : DeformationField
        Field with data shape (2, nt, nh, nw), in Angstroms.
    max_jump : float
        Largest accepted jump, in Angstroms, between a knot's mean shift and the one
        predicted from its accepted neighbours.
    reference_frame : int | None
        Time knot trusted as the starting point; the middle knot if None.
    history : int
        Number of most recently accepted knots whose median predicts the next one.

    Returns
    -------
    tuple[DeformationField, list[int]]
        The repaired field and the indices of the rejected time knots. If nothing was
        rejected, `deformation_field` itself is returned.
    """
    data = deformation_field.data.detach()
    mean_shifts = data.mean(dim=(-2, -1)).T  # (nt, 2)
    guarded, rejected = find_frame_jumps(
        mean_shifts, max_jump, reference_frame=reference_frame, history=history
    )
    rejected_knots = [int(i) for i in torch.nonzero(rejected).flatten()]
    if not rejected_knots:
        return deformation_field, []

    # Accepted knots keep their measured mean, so moving each copied grid by the
    # difference of guarded shifts puts the rejected knot's mean at its prediction.
    repaired = hold_knots(data, rejected_knots, shifts=guarded)

    return (
        DeformationField(data=repaired, grid_type=deformation_field.grid_type),
        rejected_knots,
    )


@dataclass
class HeldFrames:
    """What :func:`inspect_held_frames` found about the held frames.

    Attributes
    ----------
    shifts : torch.Tensor
        (t, 2) per-frame (y, x) shifts in Angstroms: the input shifts, with each
        re-searched held frame moved to its fine-detail peak.
    researched : list[int]
        Held frames moved to a fine-detail peak.
    inverted : list[int]
        Held frames whose contrast is inverted against the reference frame.
    """

    shifts: torch.Tensor
    researched: list[int]
    inverted: list[int]


class _FrameSpectra:  # pylint: disable=too-many-instance-attributes
    """Frames prepared as :func:`torch_motion_correction.estimate_global_motion` does.

    Each frame is (optionally) downsampled, normalised by the mean and sd of its
    central half, masked and Fourier transformed. ``coarse`` is the pre-pass filter;
    ``fine`` keeps only detail finer than ``FINE_BAND_LOW_A`` (None if the pre-pass
    band has none).
    """

    # pylint: disable=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        image: torch.Tensor,
        pixel_spacing: float,
        fourier_filter: FourierFilterConfig | None,
        device: torch.device | None,
        downsample_factor: int,
    ) -> None:
        if fourier_filter is None:
            fourier_filter = FourierFilterConfig()
        self.image = image
        self.device = device if device is not None else image.device
        self.downsample_factor = downsample_factor
        self.height = image.shape[-2] // downsample_factor
        self.width = image.shape[-1] // downsample_factor
        self.spacing = pixel_spacing * downsample_factor
        shape = (self.height, self.width)
        self.mask, b_factor_envelope, bandpass = prepare_patch_filters(
            shape=shape,
            pixel_spacing=self.spacing,
            fourier_filter=fourier_filter,
            device=self.device,
        )
        self.coarse = bandpass * b_factor_envelope
        low, high = fourier_filter.frequency_range
        self.fine: torch.Tensor | None = None
        if min(FINE_BAND_LOW_A, low) > high:
            _, _, fine_bandpass = prepare_patch_filters(
                shape=shape,
                pixel_spacing=self.spacing,
                fourier_filter=FourierFilterConfig(
                    b_factor=fourier_filter.b_factor,
                    frequency_range=(min(FINE_BAND_LOW_A, low), high),
                ),
                device=self.device,
            )
            self.fine = fine_bandpass * b_factor_envelope

    def __call__(self, index: int) -> torch.Tensor:
        """Unfiltered spectrum of frame `index`."""
        frame = self.image[index].to(self.device)
        if self.downsample_factor > 1:
            frame = F.avg_pool2d(frame[None, None], kernel_size=self.downsample_factor)
            frame = frame[0, 0]
        rows = slice(int(0.25 * self.height), int(0.75 * self.height))
        cols = slice(int(0.25 * self.width), int(0.75 * self.width))
        frame_std, frame_mean = torch.std_mean(frame[rows, cols])
        frame = (frame - frame_mean) / frame_std
        out: torch.Tensor = torch.fft.rfftn(frame * self.mask, dim=(-2, -1))
        return out

    def correlate(
        self, reference: torch.Tensor, spectrum: torch.Tensor
    ) -> torch.Tensor:
        """Real-space cross-correlation, peaking at the displacement of `spectrum`."""
        out: torch.Tensor = torch.fft.irfftn(
            torch.conj(reference) * spectrum, s=(self.height, self.width)
        )
        return out

    def place(
        self, frames: list[int], shifts: torch.Tensor, max_jump: float
    ) -> dict[int, torch.Tensor]:
        """Fine-detail peaks of `frames` against the other frames aligned by `shifts`.

        Returns the peak (y, x) in Angstroms for each frame whose peak within
        `max_jump` of its shift is significant (see :func:`place_frames`).
        """
        if self.fine is None or not frames:
            return {}
        shifts_px = shifts.to(device=self.device, dtype=torch.float32) / self.spacing
        excluded = set(frames)
        freq_y = torch.fft.fftfreq(self.height, device=self.device)[:, None]
        freq_x = torch.fft.rfftfreq(self.width, device=self.device)[None, :]
        reference = torch.zeros_like(self.coarse, dtype=torch.complex64)
        for index in range(self.image.shape[0]):
            if index in excluded:
                continue
            # Move the frame back by its shift: multiply by exp(+2 pi i k.s)
            phase = (
                2
                * torch.pi
                * (freq_y * shifts_px[index, 0] + freq_x * shifts_px[index, 1])
            )
            reference += (
                self(index) * self.fine * torch.polar(torch.ones_like(phase), phase)
            )

        placed = {}
        for index in sorted(frames):
            cross_corr = self.correlate(reference, self(index) * self.fine)
            found = _peak_near(cross_corr, shifts_px[index], max_jump / self.spacing)
            if found is not None:
                placed[index] = (found * self.spacing).to(shifts)
        return placed


# pylint: disable=too-many-arguments,too-many-positional-arguments
def place_frames(
    image: torch.Tensor,
    frames: list[int],
    shifts: torch.Tensor,
    pixel_spacing: float,
    max_jump: float,
    fourier_filter: FourierFilterConfig | None = None,
    device: torch.device | None = None,
    downsample_factor: int = 1,
) -> dict[int, torch.Tensor]:
    """Place frames against the rest of the movie using only fine detail.

    The frames not listed, each moved back by its shift, are summed into a reference.
    Each listed frame is cross-correlated with it using only detail finer than
    ``FINE_BAND_LOW_A`` (up to the filter's high cutoff, with its B-factor), and the
    peak is searched within `max_jump` of the frame's own shift. Peaks less than
    ``RESEARCH_MIN_SD`` standard deviations above the map's mean are ignored.

    Parameters
    ----------
    image : torch.Tensor
        (t, h, w) prepared movie.
    frames : list[int]
        Frames to place.
    shifts : torch.Tensor
        (t, 2) per-frame (y, x) shifts in Angstroms: where the other frames are, and
        where to start searching for the listed ones.
    pixel_spacing : float
        Pixel spacing in Angstroms.
    max_jump : float
        Search radius, in Angstroms.
    fourier_filter : FourierFilterConfig | None
        The alignment filter. Defaults to ``FourierFilterConfig()``.
    device : torch.device | None
        Device for the computation; the movie's if None.
    downsample_factor : int
        Downsampling factor applied to each frame first.

    Returns
    -------
    dict[int, torch.Tensor]
        For each listed frame with a significant peak, its (y, x) shift in Angstroms
        (sub-pixel). Empty if the filter has no detail finer than ``FINE_BAND_LOW_A``.
    """
    spectra = _FrameSpectra(
        image, pixel_spacing, fourier_filter, device, downsample_factor
    )
    return spectra.place(frames, shifts, max_jump)


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
def inspect_held_frames(
    image: torch.Tensor,
    held: list[int],
    shifts: torch.Tensor,
    pixel_spacing: float,
    max_jump: float,
    fourier_filter: FourierFilterConfig | None = None,
    reference_frame: int | None = None,
    device: torch.device | None = None,
    downsample_factor: int = 1,
) -> HeldFrames:
    """Re-search held frames near the trajectory and find those with inverted contrast.

    - **Re-search.** Each held frame is placed with :func:`place_frames` against the
      frames that were not held, within `max_jump` of its held shift; a significant
      fine-detail peak replaces the held shift, otherwise the frame stays held.
    - **Inversion.** With the pre-pass filter, the correlation of each held frame with
      the reference frame is read at its (re-searched) shift, exactly as the pre-pass
      computes it. Below ``-INVERTED_XC_SD`` standard deviations of the correlation
      map, the frame anti-correlates with the reference there: a correlation-based
      fit with this filter would push it off the trajectory rather than onto it.

    Parameters
    ----------
    image : torch.Tensor
        (t, h, w) prepared movie, as passed to the pre-pass.
    held : list[int]
        Frames the jump check held.
    shifts : torch.Tensor
        (t, 2) per-frame (y, x) shifts in Angstroms after the jump check.
    pixel_spacing : float
        Pixel spacing in Angstroms.
    max_jump : float
        Search radius around each held shift, in Angstroms.
    fourier_filter : FourierFilterConfig | None
        The pre-pass filter. Defaults to ``FourierFilterConfig()``.
    reference_frame : int | None
        The pre-pass reference frame; the middle frame if None.
    device : torch.device | None
        Device for the computation; the movie's if None.
    downsample_factor : int
        The pre-pass downsampling factor.

    Returns
    -------
    HeldFrames
        The updated shifts, the re-searched frames and the inverted frames.
    """
    shifts = shifts.detach().clone()
    if not held:
        return HeldFrames(shifts=shifts, researched=[], inverted=[])
    if reference_frame is None:
        reference_frame = image.shape[0] // 2
    spectra = _FrameSpectra(
        image, pixel_spacing, fourier_filter, device, downsample_factor
    )

    placed = spectra.place(held, shifts, max_jump)
    for index, shift in placed.items():
        shifts[index] = shift

    reference = spectra(reference_frame) * spectra.coarse
    inverted = []
    for index in sorted(held):
        cross_corr = spectra.correlate(reference, spectra(index) * spectra.coarse)
        shift_px = torch.round(shifts[index].to(torch.float64) / spectra.spacing)
        row = int(shift_px[0]) % spectra.height
        col = int(shift_px[1]) % spectra.width
        if cross_corr[row, col] < -INVERTED_XC_SD * cross_corr.std():
            inverted.append(index)

    return HeldFrames(shifts=shifts, researched=sorted(placed), inverted=inverted)


def _peak_near(  # pylint: disable=too-many-locals
    cross_corr: torch.Tensor, center: torch.Tensor, radius: float
) -> torch.Tensor | None:
    """Sub-pixel (y, x) peak of a correlation map within `radius` px of `center`.

    Returns None if the peak is not ``RESEARCH_MIN_SD`` standard deviations above the
    map's mean. Positions wrap around, as correlation shifts do.
    """
    height, width = cross_corr.shape
    y = torch.fft.fftfreq(height, 1 / height, device=cross_corr.device)[:, None]
    x = torch.fft.fftfreq(width, 1 / width, device=cross_corr.device)[None, :]
    dy = torch.remainder(y - center[0] + height / 2, height) - height / 2
    dx = torch.remainder(x - center[1] + width / 2, width) - width / 2
    window = dy**2 + dx**2 <= radius**2
    masked = torch.where(window, cross_corr, torch.full_like(cross_corr, -torch.inf))
    flat = int(torch.argmax(masked))
    row, col = divmod(flat, width)
    if cross_corr[row, col] < cross_corr.mean() + RESEARCH_MIN_SD * cross_corr.std():
        return None

    def offset(minus: torch.Tensor, mid: torch.Tensor, plus: torch.Tensor) -> float:
        curvature = minus - 2 * mid + plus
        return 0.0 if curvature >= 0 else float(0.5 * (minus - plus) / curvature)

    sub_y = offset(
        cross_corr[(row - 1) % height, col],
        cross_corr[row, col],
        cross_corr[(row + 1) % height, col],
    )
    sub_x = offset(
        cross_corr[row, (col - 1) % width],
        cross_corr[row, col],
        cross_corr[row, (col + 1) % width],
    )
    peak_y = float(center[0] + dy[row, 0]) + sub_y
    peak_x = float(center[1] + dx[0, col]) + sub_x
    return torch.tensor([peak_y, peak_x], device=cross_corr.device)
