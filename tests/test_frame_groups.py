"""Tests of the weighted frame groups (no Leopard-EM needed)."""

import numpy as np
import pytest
import torch

from ripple.core.frame_groups import (
    FrameWeightCurves,
    group_bounds,
    particle_boxes_inside,
    weighted_group_sums,
)
from ripple.core.generate_image import fourier_crop_shape, generate_dose_weighted_image

PIXEL = 2.0


@pytest.mark.parametrize(
    ("n_frames", "size", "expected"),
    [(10, 3, [0, 3, 7, 10]), (8, 4, [0, 4, 8]), (5, 0.2, [0, 1, 2, 3, 4, 5])],
)
def test_group_bounds_use_every_frame(n_frames, size, expected):
    assert group_bounds(n_frames, size).tolist() == expected


@pytest.mark.parametrize("voltage", [300.0, 200.0])
def test_groups_add_up_to_the_dose_weighted_sum(voltage):
    frames = torch.randn(10, 64, 96, generator=torch.Generator().manual_seed(3))
    curves = FrameWeightCurves("gg", 10, 1.0, 1.5, voltage, PIXEL)
    groups = weighted_group_sums(frames, curves, group_bounds(10, 3), "cpu")
    total = generate_dose_weighted_image(frames, PIXEL, 1.0, 1.5, voltage)
    assert groups.shape == (3, 64, 96)
    assert torch.allclose(groups.sum(0), total, atol=2e-4)


def test_super_resolution_groups_add_up_to_the_cropped_sum():
    frames = torch.randn(6, 64, 96, generator=torch.Generator().manual_seed(4))
    shape, pixel_size = fourier_crop_shape((64, 96), PIXEL / 2, 2)
    curves = FrameWeightCurves("gg", 6, 0.0, 2.0, 300.0, pixel_size)
    groups = weighted_group_sums(frames, curves, group_bounds(6, 2), "cpu", 2)
    total = generate_dose_weighted_image(
        frames, PIXEL / 2, 0.0, 2.0, 300.0, super_resolution_factor=2
    )
    assert groups.shape == (3, *shape)
    assert torch.allclose(groups.sum(0), total, atol=2e-4)


def test_weights_need_one_curve_per_frame():
    curves = FrameWeightCurves("gg", 10, 0.0, 1.5, 300.0, PIXEL)
    with pytest.raises(ValueError, match="10 weights"):
        weighted_group_sums(torch.zeros(9, 8, 8), curves, group_bounds(9, 3), "cpu")


def test_shares_add_up_to_one_and_fall_with_exposure():
    curves = FrameWeightCurves("gg", 12, 0.0, 4.0, 300.0, PIXEL)
    k = torch.linspace(0, 0.3, 50)
    assert torch.allclose(
        curves.noise_shares(group_bounds(12, 4), k).sum(0), torch.ones(50)
    )
    shares = curves.band_shares()
    assert np.isclose(shares.sum(), 1) and np.all(np.diff(shares) < 0)


def test_boxes_must_be_inside_the_image():
    top_left = np.array([[0, 0], [-1, 3], [10, 12], [11, 0], [0, 13]])
    assert particle_boxes_inside(top_left, 10, (20, 22)).tolist() == [0, 2]
