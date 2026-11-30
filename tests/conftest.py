"""Shared test helpers: fields fitted only at frame times, and fake EER movies."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from torch_motion_correction import DeformationField

from ripple.utils import data_io


@dataclass
class FrameTimeField:
    """A field with more time knots than frames, as the optimiser leaves it.

    The intended motion is linear in time, ``offset + slope * u`` at alignment frame
    position ``u`` (frame ``i`` at ``u = i``), and varies across the image (local
    motion). The optimiser only evaluates the field at the frame times, so only the
    knots in the 4-knot Catmull-Rom support of a frame time hold the intended
    motion; every other knot holds only its spatial mean (the global trajectory).
    """

    field: DeformationField
    n_frames: int
    offset: torch.Tensor  # (2, nh, nw), Angstroms
    slope: torch.Tensor  # (2, nh, nw), Angstroms per alignment frame

    def motion(self, positions: torch.Tensor) -> torch.Tensor:
        """The intended motion ``(2, len(positions), nh, nw)`` at `positions`."""
        u = torch.as_tensor(positions, dtype=torch.float32).reshape(1, -1, 1, 1)
        return self.offset[:, None] + self.slope[:, None] * u


def make_frame_time_field(
    n_frames: int = 6,
    knots_per_frame: int = 12,
    spatial_shape: tuple[int, int] = (3, 3),
    seed: int = 0,
) -> FrameTimeField:
    """Build a :class:`FrameTimeField` with ``n_frames * knots_per_frame`` time knots.

    Parameters
    ----------
    n_frames : int
        Frames of the alignment.
    knots_per_frame : int
        Time knots per frame (e.g. one per EER frame); at least 8, so that knots
        halfway between frame times are outside every frame time's support.
    spatial_shape : tuple[int, int]
        Spatial knots ``(nh, nw)``.
    seed : int
        Random seed for the local motion.

    Returns
    -------
    FrameTimeField
        The field and its intended motion.
    """
    gen = torch.Generator().manual_seed(seed)
    nh, nw = spatial_shape
    offset = 3.0 + 2.0 * torch.randn(2, nh, nw, generator=gen)
    slope = -1.0 + 0.8 * torch.randn(2, nh, nw, generator=gen)
    n_knots = n_frames * knots_per_frame
    knot_positions = torch.linspace(0, 1, n_knots) * (n_frames - 1)
    intended = offset[:, None] + slope[:, None] * knot_positions.reshape(1, -1, 1, 1)
    data = intended.mean((2, 3), keepdim=True).expand_as(intended).clone()
    for t in torch.linspace(0, 1, n_frames):
        s = float(t) * (n_knots - 1)
        start = max(0, int(np.floor(s)) - 1)
        stop = min(n_knots, int(np.floor(s)) + 3)
        data[:, start:stop] = intended[:, start:stop]
    field = DeformationField(data.contiguous(), grid_type="catmull_rom")
    return FrameTimeField(field, n_frames, offset, slope)


@pytest.fixture
def frame_time_field() -> Callable[..., FrameTimeField]:
    """Factory for :class:`FrameTimeField` (see :func:`make_frame_time_field`)."""
    return make_frame_time_field


class FakeEer:
    """An EER movie of given decoded frames, rendered as ``eerfile.render`` does."""

    def __init__(self, frames: np.ndarray):
        self.frames = frames
        self.pages = list(range(len(frames)))
        self.render_calls: list[float] = []

    # tifffile.TiffFile stand-in (count_eer_frames reads len(pages))
    def __call__(self, path):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def render(self, path, dose_per_output_frame, total_fluence, chunk_size=None):
        """Group whole runs of EER frames, dropping a final partial group."""
        n_eer = len(self.frames)
        per_frame = round(dose_per_output_frame / (total_fluence / n_eer))
        n_out = n_eer // per_frame
        self.render_calls.append(dose_per_output_frame)
        used = self.frames[: n_out * per_frame]
        grouped = used.reshape(n_out, per_frame, *used.shape[1:]).sum(1)
        return grouped.astype(np.uint16)


@pytest.fixture
def fake_eer(monkeypatch) -> Callable[[np.ndarray], FakeEer]:
    """Install a :class:`FakeEer` for every ``.eer`` path; returns the installer."""

    def install(frames: np.ndarray) -> FakeEer:
        fake = FakeEer(frames)
        monkeypatch.setattr(data_io, "TiffFile", fake)
        monkeypatch.setattr(data_io.eerfile, "render", fake.render)
        return fake

    return install
