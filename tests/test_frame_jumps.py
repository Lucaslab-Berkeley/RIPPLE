"""Tests for the frame-jump guard (ripple.core.frame_jumps) and its use in alignment."""

# pylint: disable=redefined-outer-name

import random

import pytest
import torch
from torch_motion_correction import DeformationField, estimate_global_motion

from ripple.config import (
    AlignFramesConfig,
    ComputationalConfig,
    MovieConfig,
    OutputConfig,
)
from ripple.core.frame_jumps import (
    HeldFrames,
    find_frame_jumps,
    format_frames,
    hold_knots,
    inspect_held_frames,
    knots_at_frames,
    repair_frame_jumps,
)
from ripple.managers import align_frames_manager as afm_module
from ripple.managers.align_frames_manager import AlignFramesManager

# ---------------------------------------------------------------------------
# find_frame_jumps
# ---------------------------------------------------------------------------


def test_steady_drift_is_unchanged():
    """A movie that drifts far in total, but smoothly, has no jumps."""
    t = torch.arange(40, dtype=torch.float32)
    shifts = torch.stack([3.0 * t, -2.0 * t], dim=1)  # 117 A and 78 A in total
    guarded, rejected = find_frame_jumps(shifts, max_jump=50.0)
    assert not rejected.any()
    assert torch.equal(guarded, shifts)


def test_run_of_far_frames_at_start_is_held():
    """The first frames on a spurious far peak (alternating sign) are all held."""
    shifts = torch.zeros(20, 2)
    shifts[:, 1] = torch.linspace(0.0, 4.0, 20)
    shifts[0:6, 1] = torch.tensor([520.0, 520.0, -525.0, 518.0, -522.0, -521.0])
    shifts[0:6, 0] = torch.tensor([-20.0, -21.0, 22.0, -19.0, 23.0, 21.0])
    guarded, rejected = find_frame_jumps(shifts, max_jump=50.0)
    assert rejected.tolist() == [True] * 6 + [False] * 14
    # Held at the median of the last three accepted frames on that side (6, 7, 8)
    assert torch.allclose(guarded[0:6], shifts[7].expand(6, 2))
    assert torch.equal(guarded[6:], shifts[6:])


def test_single_spike_mid_movie_is_held():
    """One frame on a far peak in the middle; its neighbours are untouched."""
    shifts = torch.zeros(30, 2)
    shifts[22] = torch.tensor([300.0, 40.0])
    guarded, rejected = find_frame_jumps(shifts, max_jump=50.0)
    assert torch.nonzero(rejected).flatten().tolist() == [22]
    assert torch.equal(guarded[22], torch.zeros(2))


def test_jump_threshold_is_a_distance():
    """The (y, x) distance counts, not each component alone."""
    shifts = torch.zeros(5, 2)
    shifts[4] = torch.tensor([40.0, 40.0])  # 56.6 A
    _, rejected = find_frame_jumps(shifts, max_jump=50.0)
    assert rejected.tolist() == [False, False, False, False, True]
    _, rejected = find_frame_jumps(shifts, max_jump=60.0)
    assert not rejected.any()


def test_reference_frame_is_trusted():
    """Frames are judged relative to the reference frame's trajectory."""
    shifts = torch.zeros(6, 2)
    shifts[3:] = 200.0
    _, rejected = find_frame_jumps(shifts, max_jump=50.0, reference_frame=5)
    assert rejected.tolist() == [True, True, True, False, False, False]


@pytest.mark.parametrize(
    ("shifts", "max_jump", "reference_frame", "match"),
    [
        (torch.zeros(5, 3), 50.0, None, "shape"),
        (torch.zeros(5, 2), 0.0, None, "positive"),
        (torch.zeros(5, 2), 50.0, 5, "out of range"),
    ],
)
def test_find_frame_jumps_validates(shifts, max_jump, reference_frame, match):
    with pytest.raises(ValueError, match=match):
        find_frame_jumps(shifts, max_jump, reference_frame=reference_frame)


# ---------------------------------------------------------------------------
# hold_knots / repair_frame_jumps / helpers
# ---------------------------------------------------------------------------


def test_hold_knots_copies_nearest_unheld_knot():
    data = torch.arange(2 * 6 * 2 * 2, dtype=torch.float32).reshape(2, 6, 2, 2)
    out = hold_knots(data, [0, 1, 4])
    assert torch.equal(out[:, 0], data[:, 2])
    assert torch.equal(out[:, 1], data[:, 2])
    assert torch.equal(out[:, 4], data[:, 3])  # tie between 3 and 5 goes to 3
    assert torch.equal(out[:, [2, 3, 5]], data[:, [2, 3, 5]])
    with pytest.raises(ValueError, match="every"):
        hold_knots(data, list(range(6)))


def test_repair_frame_jumps_moves_neighbour_grid_onto_trajectory():
    """A jumped knot takes its neighbour's local pattern at the predicted shift."""
    pattern = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    data = torch.zeros(2, 8, 2, 2)
    for k in range(8):
        data[0, k] = 0.5 * k + pattern  # slow drift in y plus a local pattern
    data[:, 0] += torch.tensor([20.0, 520.0])[:, None, None]
    field = DeformationField(data=data.clone())

    repaired, jumped = repair_frame_jumps(field, max_jump=50.0)

    assert jumped == [0]
    expected_mean = torch.tensor(
        [data[0, 1:4].mean(dim=(-2, -1)).median(), 0.0]
    )  # median of the last 3 accepted knots on that side (3, 2, 1)
    assert torch.allclose(repaired.data[:, 0].mean(dim=(-2, -1)), expected_mean)
    local = repaired.data[0, 0] - repaired.data[0, 0].mean()
    assert torch.allclose(local, pattern)
    assert torch.equal(repaired.data[:, 1:], data[:, 1:])


def test_repair_frame_jumps_returns_clean_field_itself():
    field = DeformationField(data=torch.randn(2, 10, 3, 3))
    repaired, jumped = repair_frame_jumps(field, max_jump=50.0)
    assert jumped == []
    assert repaired is field


def test_format_frames():
    assert format_frames([5, 0, 1, 2, 9, 10]) == "0-2, 5, 9-10"
    assert format_frames([]) == ""
    assert format_frames([3], "frame") == "frame 3"
    assert format_frames([0, 1, 4], "frame") == "frames 0-1, 4"


def test_knots_at_frames():
    assert knots_at_frames([0, 1, 2], n_frames=10, n_knots=10) == [0, 1, 2]
    # 4 knots over 10 frames sit at frames 0, 3, 6, 9
    assert knots_at_frames([0, 1, 2, 3], n_frames=10, n_knots=4) == [0, 1]
    assert knots_at_frames([9], n_frames=10, n_knots=4) == [3]


# ---------------------------------------------------------------------------
# Synthetic movie: a specimen with coarse (80-200 A) and fine (12-24 A) detail, drifting
# slowly. Optionally the first frames have their coarse contrast inverted, as in the
# first few e/A^2 of a charging lamella, and sit a little off the later trajectory.
# ---------------------------------------------------------------------------

PIXEL_SIZE = 2.0  # A
SIZE = 192
N_FRAMES = 12
EARLY_OFFSET_PX = (2.0, 0.0)  # real offset of the inverted frames, (y, x) px


def _band(seed: int, shortest_px: float, longest_px: float) -> torch.Tensor:
    """Periodic random texture with periods between the two lengths, unit variance."""
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(SIZE, SIZE, generator=generator)
    freq = torch.sqrt(
        torch.fft.fftfreq(SIZE)[:, None] ** 2 + torch.fft.rfftfreq(SIZE)[None, :] ** 2
    )
    keep = (freq > 1 / longest_px) & (freq < 1 / shortest_px)
    texture = torch.fft.irfft2(torch.fft.rfft2(noise) * keep, s=(SIZE, SIZE))
    return texture / texture.std()


def _shift(image: torch.Tensor, shift_px: tuple[float, float]) -> torch.Tensor:
    freq_y = torch.fft.fftfreq(SIZE)[:, None]
    freq_x = torch.fft.rfftfreq(SIZE)[None, :]
    phase = torch.exp(-2j * torch.pi * (freq_y * shift_px[0] + freq_x * shift_px[1]))
    return torch.fft.irfft2(torch.fft.rfft2(image) * phase, s=(SIZE, SIZE))


def _synthetic_movie(n_inverted: int = 0, seed: int = 0) -> torch.Tensor:
    """(N_FRAMES, SIZE, SIZE): 1 px of drift in x per 4 frames, plus noise."""
    coarse = 3.0 * _band(seed, 40.0, 100.0)
    fine = _band(seed + 1, 6.0, 12.0)
    generator = torch.Generator().manual_seed(seed + 2)
    frames = []
    for i in range(N_FRAMES):
        shift = (0.0, float(i // 4))
        if i < n_inverted:
            specimen = fine - coarse
            shift = (shift[0] + EARLY_OFFSET_PX[0], shift[1] + EARLY_OFFSET_PX[1])
        else:
            specimen = fine + coarse
        noise = 0.5 * torch.randn(SIZE, SIZE, generator=generator)
        frames.append(_shift(specimen, shift) + noise)
    return torch.stack(frames)


def test_inverted_frames_are_found_and_placed_by_fine_detail():
    """Inverted coarse contrast sends the XC pre-pass far off; the held frames are
    re-searched near the trajectory with fine detail and found to be inverted."""
    movie = _synthetic_movie(n_inverted=3)
    field = estimate_global_motion(image=movie, pixel_spacing=PIXEL_SIZE)
    shifts = field.data[:, :, 0, 0].T
    later = shifts[3:].mean(dim=0)
    assert torch.linalg.vector_norm(shifts[0:3] - later, dim=1).min() > 20.0

    guarded, rejected = find_frame_jumps(shifts, max_jump=20.0)
    held = torch.nonzero(rejected).flatten().tolist()
    assert held == [0, 1, 2]

    found = inspect_held_frames(
        movie, held, guarded, pixel_spacing=PIXEL_SIZE, max_jump=20.0
    )
    assert found.inverted == [0, 1, 2]
    assert found.researched == [0, 1, 2]
    # Re-searched onto their true position: EARLY_OFFSET_PX from frame 3 (same x drift)
    expected = shifts[3] + PIXEL_SIZE * torch.tensor(EARLY_OFFSET_PX)
    assert torch.allclose(found.shifts[0:3], expected.expand(3, 2), atol=0.5)
    assert torch.equal(found.shifts[3:], guarded[3:])


def test_noise_frame_is_held_but_not_placed_or_inverted():
    """A frame with no signal stays held: no re-searched peak, not inverted."""
    movie = _synthetic_movie()
    movie[1] = torch.randn(SIZE, SIZE, generator=torch.Generator().manual_seed(7))
    shifts = torch.zeros(N_FRAMES, 2)
    found = inspect_held_frames(
        movie, [1], shifts, pixel_spacing=PIXEL_SIZE, max_jump=20.0
    )
    assert found.inverted == []
    assert found.researched == []
    assert torch.equal(found.shifts, shifts)


def test_inspect_held_frames_nothing_held():
    shifts = torch.randn(N_FRAMES, 2)
    found = inspect_held_frames(
        torch.zeros(N_FRAMES, 8, 8), [], shifts, pixel_spacing=1.0, max_jump=20.0
    )
    assert (found.researched, found.inverted) == ([], [])
    assert torch.equal(found.shifts, shifts)


# ---------------------------------------------------------------------------
# AlignFramesManager.estimate_motion with the real backend
# ---------------------------------------------------------------------------


def _manager(max_frame_jump: float | None) -> AlignFramesManager:
    return AlignFramesManager(
        computational_config=ComputationalConfig(gpu_id="cpu"),
        movie_config=MovieConfig(
            pixel_size=PIXEL_SIZE, fluence=12.0, fluence_per_frame=1.0
        ),
        output_config=OutputConfig(),
        alignment_config=AlignFramesConfig(
            deformation_field_resolution=(N_FRAMES, 2, 2),
            patch_shape=(96, 96),
            max_iterations=5,
            loss_type="ncc",
            max_frame_jump=max_frame_jump,
        ),
    )


def _estimate(manager: AlignFramesManager, movie: torch.Tensor):
    random.seed(0)  # the local fit visits patches in a random order
    torch.manual_seed(0)
    return manager.estimate_motion(movie)


def test_clean_movie_alignment_is_unchanged_by_guard():
    movie = _synthetic_movie()
    guarded, _ = _estimate(_manager(50.0), movie)
    unguarded, _ = _estimate(_manager(None), movie)
    assert torch.equal(guarded.data, unguarded.data)


def test_inverted_frames_are_left_out_and_placed(monkeypatch):
    movie = _synthetic_movie(n_inverted=3)
    fitted_frames = []
    real_local = afm_module.estimate_local_motion

    def spy(**kwargs):
        fitted_frames.append(kwargs["image"].shape[0])
        return real_local(**kwargs)

    monkeypatch.setattr(afm_module, "estimate_local_motion", spy)

    with pytest.warns(
        UserWarning,
        match=r"frames 0-2 jumped.*Frames 0-2 left out.*frames 0-2 with inverted",
    ):
        field, _ = _estimate(_manager(20.0), movie)

    assert fitted_frames == [N_FRAMES - 3]  # the fit never saw the inverted frames
    assert field.data.shape == (2, N_FRAMES, 2, 2)
    # Each inverted frame is frame 3's field moved by its own (fine-detail) offset
    offset = PIXEL_SIZE * torch.tensor(EARLY_OFFSET_PX)
    for k in range(3):
        moved = field.data[:, k] - field.data[:, 3]
        assert torch.allclose(moved, offset[:, None, None].expand(2, 2, 2), atol=0.5)

    # Without the guard the same frames end up far away
    unguarded, _ = _estimate(_manager(None), movie)
    means = unguarded.data.mean(dim=(-2, -1))
    far = means[:, 0:3] - means[:, 3:].mean(dim=1, keepdim=True)
    assert torch.linalg.vector_norm(far, dim=0).min() > 20.0


def test_final_field_jump_is_repaired(monkeypatch):
    """A jump that survives into the final field (e.g. from the local fit) is held."""
    data = torch.zeros(2, N_FRAMES, 2, 2)
    data[1, 7] = 300.0
    monkeypatch.setattr(
        afm_module,
        "estimate_global_motion",
        lambda **kw: DeformationField(data=torch.zeros(2, N_FRAMES, 1, 1)),
    )
    monkeypatch.setattr(
        afm_module,
        "estimate_local_motion",
        lambda **kw: (DeformationField(data=data.clone()), "TRAJECTORY"),
    )
    with pytest.warns(UserWarning, match="time knot 7 of the estimated field"):
        field, _ = _manager(50.0).estimate_motion(torch.zeros(N_FRAMES, 32, 32))
    assert torch.equal(field.data, torch.zeros(2, N_FRAMES, 2, 2))


@pytest.mark.parametrize(
    ("researched", "inverted", "fitted"),
    [
        (
            [1],
            [],
            N_FRAMES - 1,
        ),  # placed by fine detail: left out, even if not inverted
        ([], [1], N_FRAMES - 1),  # inverted but not placed: left out, held
        (
            [],
            [],
            N_FRAMES,
        ),  # neither (e.g. pure noise): refined by the fit from the hold
    ],
)
def test_which_held_frames_leave_the_local_fit(
    monkeypatch, researched, inverted, fitted
):
    prepass = torch.zeros(2, N_FRAMES, 1, 1)
    prepass[1, 1] = 500.0  # frame 1 on a far peak
    monkeypatch.setattr(
        afm_module,
        "estimate_global_motion",
        lambda **kw: DeformationField(data=prepass.clone()),
    )
    shifts = torch.zeros(N_FRAMES, 2)
    monkeypatch.setattr(
        afm_module,
        "inspect_held_frames",
        lambda *a, **kw: HeldFrames(
            shifts=shifts, researched=researched, inverted=inverted
        ),
    )
    monkeypatch.setattr(afm_module, "place_frames", lambda *a, **kw: {})
    fitted_frames = []

    def fake_local(**kwargs):
        n = kwargs["image"].shape[0]
        fitted_frames.append(n)
        return DeformationField(data=torch.zeros(2, n, 2, 2)), "TRAJECTORY"

    monkeypatch.setattr(afm_module, "estimate_local_motion", fake_local)
    with pytest.warns(UserWarning, match="frame 1 jumped"):
        field, _ = _manager(50.0).estimate_motion(torch.zeros(N_FRAMES, 32, 32))
    assert fitted_frames == [fitted]
    assert field.data.shape == (2, N_FRAMES, 2, 2)
