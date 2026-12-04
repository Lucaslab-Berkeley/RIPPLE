"""Tests for ripple.core.loss_mask."""

import numpy as np
import pytest
import torch

from ripple.core.loss_mask import (
    auto_loss_mask_weights,
    beam_edge_extent,
    loss_mask_weights,
)


def _disc(n=128, r=50):
    y, x = np.mgrid[:n, :n]
    return ((y - n / 2) ** 2 + (x - n / 2) ** 2 <= r**2).astype(np.float32)


def test_zero_percent_is_the_binary_mask():
    mask = _disc()
    w = loss_mask_weights(mask, erosion_percent=0)
    assert w.dtype == torch.float32
    np.testing.assert_array_equal(w.numpy(), mask)


@pytest.mark.parametrize("percent", [6.0, 10.0, 20.0])
def test_percent_shrinks_the_radius(percent):
    """p % erosion of a disc of radius r leaves a disc of radius ~(1 - p/100) r."""
    r = 50
    w = loss_mask_weights(_disc(r=r), erosion_percent=percent).numpy()
    kept_radius = np.sqrt(w.sum() / np.pi)
    assert abs(kept_radius - (1 - percent / 100) * r) < 1.5
    assert set(np.unique(w)) <= {0.0, 1.0}


def test_radius_is_the_equal_area_radius():
    """A notch at the edge barely changes the erosion distance (equal-area radius)."""
    mask = _disc(r=50)
    notched = mask.copy()
    notched[60:70, 100:110] = 0  # contamination-like notch at the beam edge
    w = loss_mask_weights(notched, erosion_percent=10).numpy()
    r_eq = np.sqrt(notched.sum() / np.pi)
    # far from the notch the kept edge sits ~0.1 * r_eq inside the original edge
    row = w[64, :64]  # left half of the centre row
    first_kept = int(np.argmax(row > 0))
    assert abs((64 - first_kept) - (50 - 0.1 * r_eq)) < 1.5


def test_outside_stays_zero_and_all_inside_stays_one():
    mask = _disc()
    for p in (0, 3, 12):
        w = loss_mask_weights(torch.as_tensor(mask), erosion_percent=p)
        assert float(w[mask == 0].abs().max()) == 0.0
    ones = loss_mask_weights(np.ones((16, 16), dtype=np.float32), erosion_percent=10)
    assert float(ones.min()) == 1.0


def test_rejects_out_of_range_percent():
    with pytest.raises(ValueError, match="erosion_percent"):
        loss_mask_weights(_disc(), erosion_percent=100)


def _beam_with_static_edge(n=900, r=400, px=4.0, ring_a=20.0, seed=0):
    """A round beam with specimen-like texture and a dark static ring just inside."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:n, :n]
    mask = ((y - n / 2) ** 2 + (x - n / 2) ** 2 <= r**2).astype(np.float32)
    texture = gaussian_filter(rng.standard_normal((n, n)), 1.5)
    texture /= texture.std()
    depth = distance_transform_edt(mask > 0.5) * px
    image = texture - 5.0 * ((depth > 0) & (depth < ring_a))
    return image.astype(np.float32), mask, px


def test_edge_extent_finds_the_ring_in_every_direction():
    image, mask, px = _beam_with_static_edge(ring_a=20.0)
    extent = beam_edge_extent(image, mask, px)
    assert np.isfinite(extent).all()
    assert 10.0 <= float(np.median(extent)) <= 80.0
    assert float(np.max(extent)) <= 150.0


def test_edge_extent_is_zero_without_an_edge():
    image, mask, px = _beam_with_static_edge(ring_a=0.0)
    extent = beam_edge_extent(image, mask, px)
    assert float(np.nanmedian(extent)) <= 20.0  # noise only: no coherent ring


def test_auto_weights_drop_the_ring_and_keep_the_interior():
    image, mask, px = _beam_with_static_edge(ring_a=20.0)
    weights, info = auto_loss_mask_weights(mask, image, px, margin=50.0)
    from scipy.ndimage import distance_transform_edt

    depth = distance_transform_edt(mask > 0.5) * px
    w = weights.numpy()
    assert float(w[(depth > 0) & (depth < 20.0)].max()) == 0.0  # the ring is out
    assert float(w[depth > 400.0].min()) == 1.0  # the interior is in
    assert len(info["erosion_A"]) == 36
    assert 0 < info["median_erosion_percent"] < 20.0


def test_auto_falls_back_to_ten_percent_when_the_edge_cannot_be_measured():
    """A mask too small for the reference band inside its edge: shrink by 10 %."""
    mask = _disc(n=128, r=50)  # 200 A radius at 4 A/px, reference band is 700-1300 A
    image = np.random.default_rng(0).standard_normal(mask.shape).astype(np.float32)
    weights, info = auto_loss_mask_weights(mask, image, 4.0)
    assert info["fallback"]
    torch.testing.assert_close(weights, loss_mask_weights(mask, erosion_percent=10))
    assert info["median_erosion_percent"] == pytest.approx(10.0)


def test_auto_reports_no_fallback_when_measured():
    image, mask, px = _beam_with_static_edge(ring_a=20.0)
    _, info = auto_loss_mask_weights(mask, image, px)
    assert not info["fallback"]
