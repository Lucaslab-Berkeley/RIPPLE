"""Tests for ripple.core.frame_times: fields valid at any time, and re-timing."""

import pytest
import torch
from torch_motion_correction import DeformationField

from ripple.core.frame_times import (
    field_at_frames,
    frame_positions,
    rebuild_between_frames,
    retime_field,
)

# Field values at knots agree to float32 rounding of the spline grid's time axis
ATOL = 1e-3  # Angstroms, for motions of a few to tens of Angstroms


def _local(values: torch.Tensor) -> torch.Tensor:
    """Local motion: each time's deviation from its spatial mean."""
    return values - values.mean((2, 3), keepdim=True)


def _between_frames(n_frames: int) -> torch.Tensor:
    return torch.arange(n_frames - 1, dtype=torch.float64) + 0.5


def _at(field: DeformationField, positions: torch.Tensor, n_frames: int):
    """`field` at alignment frame `positions`, ``(2, len(positions), nh, nw)``."""
    _, nh, nw = field.resolution
    return torch.stack(
        [field.evaluate_at_t(float(u / (n_frames - 1)), (nh, nw)) for u in positions],
        dim=1,
    )


def test_field_between_alignment_frame_times_carries_local_motion(frame_time_field):
    case = frame_time_field(n_frames=6, knots_per_frame=12)
    midpoints = _between_frames(case.n_frames)
    intended = case.motion(midpoints)
    assert _local(intended).abs().max() > 1.0  # there is local motion to lose

    # The field as estimated: at the frame times, the intended motion ...
    torch.testing.assert_close(
        field_at_frames(case.field, case.n_frames),
        case.motion(torch.arange(case.n_frames)),
        atol=ATOL,
        rtol=0,
    )
    # ... but halfway between them only the global trajectory
    raw = _at(case.field, midpoints, case.n_frames)
    assert _local(raw).abs().max() < 0.01 * _local(intended).abs().max()

    # Made valid between frames: the intended local motion halfway between frames
    rebuilt = rebuild_between_frames(case.field, case.n_frames)
    assert rebuilt.resolution == (case.n_frames, 3, 3)
    torch.testing.assert_close(
        _at(rebuilt, midpoints, case.n_frames), intended, atol=ATOL, rtol=0
    )


def test_rebuild_keeps_the_field_at_its_frame_times(frame_time_field):
    case = frame_time_field()
    rebuilt = rebuild_between_frames(case.field, case.n_frames)
    torch.testing.assert_close(
        field_at_frames(rebuilt, case.n_frames),
        field_at_frames(case.field, case.n_frames),
        atol=ATOL,
        rtol=0,
    )
    assert rebuilt.grid_type == "catmull_rom"


@pytest.mark.parametrize(("n_knots", "grid_type"), [(6, "catmull_rom"), (4, "bspline")])
def test_rebuild_leaves_fields_with_at_most_one_knot_per_frame(n_knots, grid_type):
    field = DeformationField(torch.randn(2, n_knots, 2, 2), grid_type=grid_type)
    assert rebuild_between_frames(field, 6) is field


def test_frame_positions_are_frame_centres():
    # 50 frames of 36 EER frames, re-grouped as 180 frames of 10
    positions = frame_positions(180, 10, 36)
    # frame k covers EER frames [10 k, 10 k + 10), centred at 10 k + 5; alignment
    # frame i is centred at EER frame 36 i + 18
    torch.testing.assert_close(positions[0], torch.tensor(5 / 36 - 0.5).double())
    torch.testing.assert_close(positions[-1], torch.tensor(1795 / 36 - 0.5).double())
    # frame 0 of a grouping is half a frame into the exposure, not at its start
    assert positions[0] < 0
    # the same grouping: alignment frame i is at position i
    torch.testing.assert_close(frame_positions(50, 36, 36), torch.arange(50.0).double())


def test_retime_gives_the_motion_at_each_new_frame_centre(frame_time_field):
    # Linear motion: Catmull-Rom interpolation and linear extrapolation are exact,
    # so every new frame, between alignment frames or past the first and last frame
    # centres, gets the intended motion at its centre
    case = frame_time_field(n_frames=6, knots_per_frame=12)
    for frame_length in (4, 5, 9):  # alignment frames are 12 EER frames
        n_new = case.n_frames * 12 // frame_length
        positions = frame_positions(n_new, frame_length, 12)
        assert positions[0] < 0 and positions[-1] > case.n_frames - 1.5
        retimed = retime_field(case.field, case.n_frames, positions)
        assert retimed.resolution == (n_new, 3, 3)
        torch.testing.assert_close(
            field_at_frames(retimed, n_new),
            case.motion(positions),
            atol=ATOL,
            rtol=0,
        )


def test_retime_to_the_alignment_frames_keeps_them(frame_time_field):
    case = frame_time_field()
    retimed = retime_field(
        case.field, case.n_frames, frame_positions(case.n_frames, 12, 12)
    )
    torch.testing.assert_close(
        field_at_frames(retimed, case.n_frames),
        field_at_frames(case.field, case.n_frames),
        atol=ATOL,
        rtol=0,
    )


def test_retime_extrapolates_linearly_from_the_end_frames():
    values = torch.zeros(2, 4, 1, 1)
    values[0, :, 0, 0] = torch.tensor([0.0, 1.0, 5.0, 6.0])  # not linear overall
    field = DeformationField(values)
    retimed = retime_field(field, 4, torch.tensor([-0.5, 3.5]))
    got = field_at_frames(retimed, 2)[0, :, 0, 0]
    torch.testing.assert_close(got, torch.tensor([-0.5, 6.5]), atol=ATOL, rtol=0)
