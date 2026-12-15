"""Tests for prepare_movie module."""

# pylint: disable=redefined-outer-name
# (pytest fixtures intentionally use same names as parameters)

import pytest
import torch

from ripple.core.prepare_movie import (
    apply_dark,
    apply_gain,
    apply_mask,
    detect_hot_pixels,
    find_persistent_hot_pixels,
    prepare_movie,
    remove_hot_pixels,
    replace_hot_pixels,
    transform_reference_map,
)


@pytest.fixture
def sample_movie():
    """Create a sample movie tensor for testing."""
    # Create a simple 3D movie: 5 frames of 32x32 pixels
    return torch.randn(5, 32, 32, dtype=torch.float32)


@pytest.fixture
def sample_gain_map():
    """Create a sample gain map for testing."""
    return torch.ones(32, 32, dtype=torch.float32) * 2.0


@pytest.fixture
def sample_dark_map():
    """Create a sample dark map for testing."""
    return torch.ones(32, 32, dtype=torch.float32) * 0.5


# Tests for apply_gain
def test_apply_gain_none(sample_movie):
    """Test apply_gain with None gain_map returns original movie."""
    result = apply_gain(sample_movie, None, gain_flip=0, gain_rot=0, multiply_gain=True)
    assert torch.allclose(result, sample_movie)


def test_apply_gain_multiply(sample_movie, sample_gain_map):
    """Test apply_gain with multiply_gain=True."""
    result = apply_gain(
        sample_movie, sample_gain_map, gain_flip=0, gain_rot=0, multiply_gain=True
    )
    expected = sample_movie * sample_gain_map
    assert torch.allclose(result, expected)


def test_apply_gain_divide(sample_movie, sample_gain_map):
    """Test apply_gain with multiply_gain=False (divide)."""
    result = apply_gain(
        sample_movie, sample_gain_map, gain_flip=0, gain_rot=0, multiply_gain=False
    )
    expected = sample_movie / sample_gain_map
    assert torch.allclose(result, expected)


def test_apply_gain_flip_y(sample_movie, sample_gain_map):
    """Test apply_gain with flipY (gain_flip=1)."""
    result = apply_gain(
        sample_movie, sample_gain_map, gain_flip=1, gain_rot=0, multiply_gain=True
    )
    flipped_gain = sample_gain_map.flip(0)
    expected = sample_movie * flipped_gain
    assert torch.allclose(result, expected)


def test_apply_gain_flip_x(sample_movie, sample_gain_map):
    """Test apply_gain with flipX (gain_flip=2)."""
    result = apply_gain(
        sample_movie, sample_gain_map, gain_flip=2, gain_rot=0, multiply_gain=True
    )
    flipped_gain = sample_gain_map.flip(1)
    expected = sample_movie * flipped_gain
    assert torch.allclose(result, expected)


def test_apply_gain_rotation_90(sample_movie, sample_gain_map):
    """Test apply_gain with 90 degree rotation (gain_rot=1)."""
    result = apply_gain(
        sample_movie, sample_gain_map, gain_flip=0, gain_rot=1, multiply_gain=True
    )
    rotated_gain = torch.rot90(sample_gain_map, k=-1)
    expected = sample_movie * rotated_gain
    assert torch.allclose(result, expected)


def test_apply_gain_rotation_180(sample_movie, sample_gain_map):
    """Test apply_gain with 180 degree rotation (gain_rot=2)."""
    result = apply_gain(
        sample_movie, sample_gain_map, gain_flip=0, gain_rot=2, multiply_gain=True
    )
    rotated_gain = torch.rot90(sample_gain_map, k=-2)
    expected = sample_movie * rotated_gain
    assert torch.allclose(result, expected)


def test_apply_gain_rotation_270(sample_movie, sample_gain_map):
    """Test apply_gain with 270 degree rotation (gain_rot=3)."""
    result = apply_gain(
        sample_movie, sample_gain_map, gain_flip=0, gain_rot=3, multiply_gain=True
    )
    rotated_gain = torch.rot90(sample_gain_map, k=-3)
    expected = sample_movie * rotated_gain
    assert torch.allclose(result, expected)


@pytest.mark.parametrize("gain_flip", [1, 2])
@pytest.mark.parametrize("gain_rot", [1, 3])
def test_apply_gain_rotates_then_flips(sample_movie, gain_flip, gain_rot):
    """Rotate first, then flip, as MotionCor2 -RotGain/-FlipGain and RELION do."""
    gain = 1 + torch.rand(32, 32, generator=torch.Generator().manual_seed(0))
    result = apply_gain(
        sample_movie, gain, gain_flip=gain_flip, gain_rot=gain_rot, multiply_gain=True
    )
    transformed_gain = torch.rot90(gain, k=-gain_rot).flip(gain_flip - 1)
    assert torch.allclose(result, sample_movie * transformed_gain)
    # The other order gives a different gain for a quarter turn plus a flip
    other_order = torch.rot90(gain.flip(gain_flip - 1), k=-gain_rot)
    assert not torch.allclose(transformed_gain, other_order)


def test_transform_reference_map_quarter_turn_matches_motioncor():
    """MotionCor's RotGain 1: output (x', y') is input (x = y', y = ny - 1 - x')."""
    ny, nx = 3, 5
    gain = torch.arange(ny * nx, dtype=torch.float32).reshape(ny, nx)  # [y, x]
    rotated = transform_reference_map(gain, gain_flip=0, gain_rot=1)
    assert rotated.shape == (nx, ny)
    for y_out in range(nx):
        for x_out in range(ny):
            assert rotated[y_out, x_out] == gain[ny - 1 - x_out, y_out]


# Tests for apply_dark
def test_apply_dark_none(sample_movie):
    """Test apply_dark with None dark_map returns original movie."""
    result = apply_dark(sample_movie, None)
    assert torch.allclose(result, sample_movie)


def test_apply_dark_basic(sample_movie, sample_dark_map):
    """Test apply_dark with a dark map."""
    result = apply_dark(sample_movie, sample_dark_map)
    expected = sample_movie - sample_dark_map
    assert torch.allclose(result, expected)


# Tests for remove_hot_pixels
def test_remove_hot_pixels_no_hot_pixels(sample_movie):
    """Test remove_hot_pixels with a movie that has no hot pixels."""
    # Use a very high threshold so no pixels are considered hot
    result = remove_hot_pixels(sample_movie, threshold=100.0)

    # Should return a tensor of the same shape
    assert result.shape == sample_movie.shape


def test_remove_hot_pixels_with_hot_pixels():
    """Test remove_hot_pixels with a movie that has hot pixels."""
    # Create a movie with a clear hot pixel
    movie = torch.zeros(2, 10, 10, dtype=torch.float32)
    # Add a hot pixel in the middle of frame 0
    movie[0, 5, 5] = 1000.0  # Very high value

    # Use a low threshold to catch the hot pixel
    result = remove_hot_pixels(movie, threshold=3.0)

    # The hot pixel should be replaced (not equal to 1000.0)
    assert result[0, 5, 5] != 1000.0
    assert result.shape == movie.shape


def test_remove_hot_pixels_preserves_shape():
    """Test that remove_hot_pixels preserves movie shape."""
    movie = torch.randn(3, 20, 20, dtype=torch.float32)
    result = remove_hot_pixels(movie, threshold=10.0)
    assert result.shape == movie.shape


# Tests for the persistent (movie-sum) hot-pixel mask
def _sparse_movie_with_hot_pixels(n_frames=600, size=192, rate=0.08, n_hot=24, seed=0):
    """Poisson movie at `rate` counts/pixel/frame with injected persistent hot pixels.

    0.08 counts per pixel per frame is a 300 kV EER movie split into frames of about
    0.1 e/A^2. Hot pixels fire 0.3 to 5 extra counts per frame (4x to 60x the mean).

    Returns (movie, real_counts, gain, hot_mask), where `movie` = real counts plus the
    hot pixels' extra counts, and `real_counts` excludes them.
    """
    generator = torch.Generator().manual_seed(seed)
    real = torch.poisson(torch.full((n_frames, size, size), rate), generator=generator)
    gain = 1.0 + 0.03 * torch.randn(size, size, generator=generator)

    hot = torch.zeros(size, size, dtype=torch.bool)
    # Keep injected pixels away from the edges and from each other
    candidates = torch.randperm((size - 8) ** 2, generator=generator)[: n_hot * 4]
    for flat in candidates.tolist():
        y, x = divmod(flat, size - 8)
        y, x = y + 4, x + 4
        if not hot[y - 2 : y + 3, x - 2 : x + 3].any():
            hot[y, x] = True
        if int(hot.sum()) == n_hot:
            break
    extra_rate = torch.zeros(size, size)
    rates = torch.tensor([0.3, 1.0, 5.0])
    extra_rate[hot] = rates.repeat(n_hot)[: int(hot.sum())]
    extra = torch.poisson(extra_rate.expand(n_frames, size, size), generator=generator)
    return real + extra, real, gain, hot


def test_find_persistent_hot_pixels_sparse_frames():
    """The movie-sum mask finds exactly the injected hot pixels in sparse frames."""
    movie, _, gain, hot = _sparse_movie_with_hot_pixels()
    found = find_persistent_hot_pixels(movie, gain, None, chunk_size=7)
    assert torch.equal(found, hot)


def test_persistent_mask_keeps_real_counts_per_frame_does_not():
    """At ~0.08 counts/pixel/frame the per-frame filter removes real counts; the
    persistent mask removes none and still takes out the hot pixels' excess."""
    movie, real, gain, hot = _sparse_movie_with_hot_pixels()
    corrected = movie * gain
    real_corrected = real * gain
    real_total = float(real_corrected[:, ~hot].sum())

    per_frame = remove_hot_pixels(corrected)
    removed_per_frame = float((corrected - per_frame)[:, ~hot].sum()) / real_total
    assert removed_per_frame > 1e-3  # the problem this guards against

    mask = find_persistent_hot_pixels(movie, gain, None)
    persistent = replace_hot_pixels(corrected, mask)
    # Pixels that are not hot are untouched, frame by frame
    assert torch.equal(persistent[:, ~hot], corrected[:, ~hot])
    # The hot pixels' extra counts are gone (to within the neighbours' noise)
    injected = float((corrected - real_corrected)[:, hot].sum())
    left = float((persistent - real_corrected)[:, hot].sum())
    assert abs(left) < 0.05 * injected


def test_persistent_mask_independent_of_fractionation():
    """Grouping the same counts into fewer frames gives the same mask."""
    movie, _, gain, hot = _sparse_movie_with_hot_pixels(n_frames=600)
    grouped = movie.reshape(60, 10, *movie.shape[-2:]).sum(dim=1)
    fine = find_persistent_hot_pixels(movie, gain, None)
    coarse = find_persistent_hot_pixels(grouped, gain, None)
    assert torch.equal(fine, coarse)
    assert torch.equal(fine, hot)


def test_find_persistent_hot_pixels_applies_gain_and_dark():
    """A pixel made hot by its gain is found; the dark map is subtracted per frame."""
    generator = torch.Generator().manual_seed(1)
    movie = torch.poisson(torch.full((50, 64, 64), 2.0), generator=generator)
    gain = torch.ones(64, 64)
    gain[10, 20] = 40.0
    dark = torch.zeros(64, 64)
    dark[30, 40] = 5.0  # 50 frames x 5 = 250 counts (25 sd) too many in the raw sum
    movie[:, 30, 40] += 5.0

    found = find_persistent_hot_pixels(movie, gain, dark, multiply_gain=True)
    assert found[10, 20]
    assert int(found.sum()) == 1
    # Without the dark map, the offset pixel stands out as well
    assert find_persistent_hot_pixels(movie, gain, None)[30, 40]


def test_detect_hot_pixels_ignores_smooth_contrast_and_neighbours():
    """A step in brightness is not flagged, nor are a very hot pixel's neighbours."""
    generator = torch.Generator().manual_seed(2)
    level = torch.full((128, 128), 100.0)
    level[:, 64:] = 300.0  # e.g. vacuum next to ice, in a high-dose sum
    image = torch.poisson(level, generator=generator)
    image[40, 30] = 1e6  # a very hot pixel
    image[90, 100] = 0.0  # a dead pixel

    found = detect_hot_pixels(image)
    expected = torch.zeros(128, 128, dtype=torch.bool)
    expected[40, 30] = True
    expected[90, 100] = True
    assert torch.equal(found, expected)


def test_detect_hot_pixels_rejects_non_2d():
    """detect_hot_pixels takes a single image."""
    with pytest.raises(ValueError, match="2-D"):
        detect_hot_pixels(torch.zeros(2, 8, 8))


def test_replace_hot_pixels_skips_masked_neighbours():
    """Adjacent hot pixels are replaced from their unmasked neighbours only."""
    movie = torch.ones(2, 8, 8)
    movie[:, 3, 3] = 100.0
    movie[:, 3, 4] = 100.0
    movie[1, 2, 2] = 3.0  # an unmasked neighbour of (3, 3) in frame 1 only
    mask = torch.zeros(8, 8, dtype=torch.bool)
    mask[3, 3] = mask[3, 4] = True

    result = replace_hot_pixels(movie, mask)
    assert result[0, 3, 3] == pytest.approx(1.0)
    assert result[0, 3, 4] == pytest.approx(1.0)
    assert result[1, 3, 3] == pytest.approx((6 * 1.0 + 3.0) / 7)
    unmasked = ~mask
    assert torch.equal(result[:, unmasked], movie[:, unmasked])


def test_replace_hot_pixels_fully_masked_neighbourhood():
    """A masked pixel with no unmasked neighbour takes the frame's unmasked mean."""
    movie = torch.full((1, 9, 9), 2.0)
    movie[0, 3:6, 3:6] = 50.0
    mask = torch.zeros(9, 9, dtype=torch.bool)
    mask[3:6, 3:6] = True
    result = replace_hot_pixels(movie, mask)
    assert result[0, 4, 4] == pytest.approx(2.0)
    assert torch.allclose(result[0][mask], torch.full((9,), 2.0))


def test_replace_hot_pixels_shape_mismatch():
    """The mask must match the frame shape."""
    with pytest.raises(ValueError, match="does not match"):
        replace_hot_pixels(torch.zeros(2, 8, 8), torch.zeros(4, 4, dtype=torch.bool))


@pytest.mark.parametrize("mode", ["sum", "per_frame", "off"])
def test_prepare_movie_hot_pixel_modes(mode):
    """prepare_movie replaces a persistent hot pixel unless hot_pixel_mode is off."""
    generator = torch.Generator().manual_seed(3)
    movie = torch.poisson(torch.full((20, 32, 32), 5.0), generator=generator)
    movie[:, 10, 12] = 500.0

    result = prepare_movie(
        movie, None, None, gain_flip=0, gain_rot=0, hot_pixel_mode=mode
    )
    # prepare_movie subtracts each frame's mean; compare with the pixel's neighbours
    spike = result[:, 10, 12]
    neighbours = result[:, 9:12, 11:14].mean(dim=(-2, -1))
    if mode == "off":
        assert torch.all(spike - neighbours > 100.0)
    else:
        assert torch.all((spike - neighbours).abs() < 10.0)


def test_prepare_movie_sum_mode_leaves_other_pixels():
    """In "sum" mode only the persistent hot pixel changes, in every frame."""
    movie, _, gain, hot = _sparse_movie_with_hot_pixels(n_frames=200, size=96, n_hot=4)
    off = prepare_movie(movie, gain, None, 0, 0, hot_pixel_mode="off")
    summed = prepare_movie(movie, gain, None, 0, 0, hot_pixel_mode="sum")
    # Each frame's mean is subtracted after the correction, so undo that offset
    offset = (summed - off)[:, ~hot].mean(dim=-1, keepdim=True)
    assert torch.allclose(
        (summed - off)[:, ~hot], offset.expand(-1, int((~hot).sum())), atol=1e-5
    )
    assert not torch.allclose(summed[:, hot], off[:, hot])


def test_prepare_movie_per_frame_mode_matches_remove_hot_pixels():
    """hot_pixel_mode="per_frame" is the previous per-frame filter."""
    generator = torch.Generator().manual_seed(4)
    movie = torch.poisson(torch.full((6, 32, 32), 0.1), generator=generator)
    expected = remove_hot_pixels(movie.clone())
    expected = expected - expected.mean(dim=(1, 2), keepdim=True)
    result = prepare_movie(movie, None, None, 0, 0, hot_pixel_mode="per_frame")
    assert torch.allclose(result, expected)


def test_prepare_movie_rejects_unknown_hot_pixel_mode():
    """An unknown hot_pixel_mode raises."""
    with pytest.raises(ValueError, match="hot_pixel_mode"):
        prepare_movie(torch.zeros(2, 8, 8), None, None, 0, 0, hot_pixel_mode="median")


# Tests for apply_mask
def test_apply_mask_none(sample_movie):
    """Test apply_mask with None mask returns original movie."""
    result = apply_mask(sample_movie, None)
    assert torch.allclose(result, sample_movie)


def test_apply_mask_basic(sample_movie):
    """Test apply_mask multiplies the mask uniformly into every frame."""
    mask = torch.zeros(32, 32, dtype=torch.float32)
    mask[8:24, 8:24] = 1.0

    result = apply_mask(sample_movie, mask)
    expected = sample_movie * mask
    assert torch.allclose(result, expected)

    # Every frame should be masked identically
    for frame_idx in range(result.shape[0]):
        assert torch.allclose(result[frame_idx], sample_movie[frame_idx] * mask)


def test_apply_mask_shape_mismatch(sample_movie):
    """Test apply_mask raises ValueError when mask shape doesn't match frames."""
    mask = torch.ones(16, 16, dtype=torch.float32)
    with pytest.raises(ValueError, match="mask shape"):
        apply_mask(sample_movie, mask)


def test_apply_mask_fill_noise_none_mask_is_noop(sample_movie):
    """Test fill_noise has no effect when mask is None."""
    result = apply_mask(sample_movie, None, fill_noise=True)
    assert torch.allclose(result, sample_movie)


def test_apply_mask_fill_noise_replaces_masked_pixels():
    """Test fill_noise=True replaces mask==0 pixels with per-frame Poisson noise."""
    torch.manual_seed(0)
    movie = torch.full((2, 40, 40), 5.0, dtype=torch.float32)
    mask = torch.zeros(40, 40, dtype=torch.float32)
    mask[10:30, 10:30] = 1.0  # keep central region, noise-fill everything else

    result = apply_mask(movie, mask, fill_noise=True)

    # In-mask pixels are left untouched
    assert torch.allclose(result[:, mask == 1], movie[:, mask == 1])

    # Out-of-mask pixels are replaced with samples, not the original constant
    outside = result[:, mask == 0]
    assert not torch.allclose(outside, movie[:, mask == 0])

    # Poisson noise should be centered near the in-mask lambda (5.0)
    assert torch.abs(outside.mean() - 5.0) < 1.0


def test_apply_mask_fill_noise_lambda_clamped_nonnegative():
    """Test the Poisson rate is clamped to >= 1.0, so noise stays non-negative."""
    torch.manual_seed(1)
    movie = torch.zeros(4, 20, 20, dtype=torch.float32)
    mask = torch.ones(20, 20, dtype=torch.float32)
    mask[0:5, 0:5] = 0.0

    result = apply_mask(movie, mask, fill_noise=True)
    outside = result[:, mask == 0]
    assert torch.all(outside >= 0)


# Tests for prepare_movie (integration)
def test_prepare_movie_basic(sample_movie, sample_gain_map, sample_dark_map):
    """Test prepare_movie with all components."""
    result = prepare_movie(
        sample_movie,
        gain_map=sample_gain_map,
        dark_map=sample_dark_map,
        gain_flip=0,
        gain_rot=0,
        multiply_gain=True,
    )

    # Should have same shape
    assert result.shape == sample_movie.shape

    # Should have mean zero frames (last step in prepare_movie)
    for frame_idx in range(result.shape[0]):
        frame_mean = torch.mean(result[frame_idx])
        assert torch.abs(frame_mean) < 1e-5


def test_prepare_movie_with_mask(sample_movie, sample_gain_map, sample_dark_map):
    """Test prepare_movie applies a mask uniformly and stays mean-zero."""
    mask = torch.zeros(32, 32, dtype=torch.float32)
    mask[8:24, 8:24] = 1.0

    result = prepare_movie(
        sample_movie,
        gain_map=sample_gain_map,
        dark_map=sample_dark_map,
        gain_flip=0,
        gain_rot=0,
        multiply_gain=True,
        mask=mask,
    )

    assert result.shape == sample_movie.shape

    # Mask is applied before the final mean-zero step, so masked-out pixels are
    # driven to a uniform value (the negated frame mean) rather than staying at 0.
    for frame_idx in range(result.shape[0]):
        masked_out = result[frame_idx][mask == 0]
        assert torch.allclose(masked_out, masked_out[0].expand_as(masked_out))

        frame_mean = torch.mean(result[frame_idx])
        assert torch.abs(frame_mean) < 1e-5


def test_prepare_movie_with_mask_fill_noise(sample_gain_map, sample_dark_map):
    """Test prepare_movie forwards mask_fill_noise to noise-fill masked pixels."""
    torch.manual_seed(0)
    movie = torch.full((3, 32, 32), 5.0, dtype=torch.float32)
    mask = torch.zeros(32, 32, dtype=torch.float32)
    mask[8:24, 8:24] = 1.0

    result = prepare_movie(
        movie,
        gain_map=None,
        dark_map=None,
        gain_flip=0,
        gain_rot=0,
        multiply_gain=True,
        mask=mask,
        mask_fill_noise=True,
    )

    assert result.shape == movie.shape

    # Noise-filled pixels should not be uniform across a frame (unlike the
    # zero-fill case, where masked-out pixels collapse to a single value).
    for frame_idx in range(result.shape[0]):
        masked_out = result[frame_idx][mask == 0]
        assert masked_out.std() > 0


def test_prepare_movie_no_gain_no_dark(sample_movie):
    """Test prepare_movie with no gain or dark maps."""
    result = prepare_movie(
        sample_movie,
        gain_map=None,
        dark_map=None,
        gain_flip=0,
        gain_rot=0,
        multiply_gain=True,
    )

    # Should have same shape
    assert result.shape == sample_movie.shape

    # Should have mean zero frames
    for frame_idx in range(result.shape[0]):
        frame_mean = torch.mean(result[frame_idx])
        assert torch.abs(frame_mean) < 1e-5


# Tests for prepare_movie crop_bounds
def test_prepare_movie_crop_bounds_none_is_noop(sample_movie):
    """Test prepare_movie with crop_bounds=None leaves the frame shape unchanged."""
    result = prepare_movie(
        sample_movie,
        gain_map=None,
        dark_map=None,
        gain_flip=0,
        gain_rot=0,
        multiply_gain=True,
        crop_bounds=None,
    )
    assert result.shape == sample_movie.shape


def test_prepare_movie_crop_bounds_crops_movie(
    sample_movie, sample_gain_map, sample_dark_map
):
    """Test prepare_movie crops the movie (and gain/dark) to the requested bounds."""
    crop_bounds = {"min_y": 4, "max_y": 19, "min_x": 8, "max_x": 23}

    result = prepare_movie(
        sample_movie,
        gain_map=sample_gain_map,
        dark_map=sample_dark_map,
        gain_flip=0,
        gain_rot=0,
        multiply_gain=True,
        crop_bounds=crop_bounds,
    )

    assert result.shape == (sample_movie.shape[0], 16, 16)


def test_prepare_movie_crop_bounds_crops_mask(sample_movie):
    """Test prepare_movie crops the mask to match the cropped movie before applying."""
    mask = torch.zeros(32, 32, dtype=torch.float32)
    mask[8:24, 8:24] = 1.0
    crop_bounds = {"min_y": 4, "max_y": 19, "min_x": 8, "max_x": 23}

    # Should not raise (mask is cropped to the same (16, 16) shape as the movie
    # before apply_mask's shape check runs).
    result = prepare_movie(
        sample_movie,
        gain_map=None,
        dark_map=None,
        gain_flip=0,
        gain_rot=0,
        multiply_gain=True,
        mask=mask,
        crop_bounds=crop_bounds,
    )
    assert result.shape == (sample_movie.shape[0], 16, 16)


def test_prepare_movie_crop_bounds_matches_manual_crop(
    sample_movie, sample_gain_map, sample_dark_map
):
    """Test crop_bounds gives the same result as manually cropping before preparing."""
    crop_bounds = {"min_y": 4, "max_y": 19, "min_x": 8, "max_x": 23}

    cropped_first = prepare_movie(
        sample_movie[:, 4:20, 8:24],
        gain_map=sample_gain_map[4:20, 8:24],
        dark_map=sample_dark_map[4:20, 8:24],
        gain_flip=0,
        gain_rot=0,
        multiply_gain=True,
    )
    cropped_via_param = prepare_movie(
        sample_movie,
        gain_map=sample_gain_map,
        dark_map=sample_dark_map,
        gain_flip=0,
        gain_rot=0,
        multiply_gain=True,
        crop_bounds=crop_bounds,
    )

    assert torch.allclose(cropped_first, cropped_via_param)


def test_prepare_movie_crop_bounds_applies_reference_flip_before_crop(sample_movie):
    """Gain/dark flip/rot must run on full references, then crop, not crop then flip."""
    crop_bounds = {"min_y": 4, "max_y": 19, "min_x": 8, "max_x": 23}
    # Row-dependent maps so crop-then-flip would not match flip-then-crop.
    gain_map = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32)
    dark_map = torch.arange(32 * 32, dtype=torch.float32).reshape(32, 32) + 1000.0

    gain_aligned = transform_reference_map(gain_map, gain_flip=1, gain_rot=0)
    dark_aligned = transform_reference_map(dark_map, gain_flip=1, gain_rot=0)
    reference = prepare_movie(
        sample_movie[:, 4:20, 8:24],
        gain_map=gain_aligned[4:20, 8:24],
        dark_map=dark_aligned[4:20, 8:24],
        gain_flip=0,
        gain_rot=0,
        multiply_gain=True,
    )
    result = prepare_movie(
        sample_movie,
        gain_map=gain_map,
        dark_map=dark_map,
        gain_flip=1,
        gain_rot=0,
        multiply_gain=True,
        crop_bounds=crop_bounds,
    )

    assert torch.allclose(reference, result)


# Tests for the order of dark and gain correction
@pytest.mark.parametrize("multiply_gain", [True, False])
def test_prepare_movie_subtracts_dark_before_gain(multiply_gain):
    """Dark is an offset of the raw counts: (raw - dark) * gain, or / gain."""
    generator = torch.Generator().manual_seed(0)
    raw = 10.0 + torch.rand(3, 32, 32, generator=generator)
    # Non-flat gain and dark, so the wrong order is not just a constant offset
    gain = 0.5 + torch.rand(32, 32, generator=generator)
    dark = 2.0 * torch.rand(32, 32, generator=generator)

    result = prepare_movie(
        raw,
        gain_map=gain,
        dark_map=dark,
        gain_flip=0,
        gain_rot=0,
        multiply_gain=multiply_gain,
    )

    corrected = (raw - dark) * gain if multiply_gain else (raw - dark) / gain
    expected = corrected - corrected.mean(dim=(1, 2), keepdim=True)
    assert torch.allclose(result, expected, atol=1e-5)

    # The old order (gain first, then dark) gives a measurably different result
    wrong = raw * gain - dark if multiply_gain else raw / gain - dark
    wrong = wrong - wrong.mean(dim=(1, 2), keepdim=True)
    assert not torch.allclose(result, wrong, atol=1e-2)


# Tests for leaving the input movie untouched
def test_prepare_movie_does_not_modify_float32_input():
    """A float32 movie with no gain/dark/mask/hot pixels must not be mean-zeroed in
    place (the per-chunk cast and every correction step are then no-ops)."""
    movie = torch.rand(4, 32, 32) + 5.0
    original = movie.clone()

    result = prepare_movie(movie, None, None, gain_flip=0, gain_rot=0, chunk_size=2)

    assert torch.equal(movie, original)
    assert torch.allclose(result, movie - movie.mean(dim=(1, 2), keepdim=True))


def test_prepare_movie_does_not_modify_float32_input_with_crop():
    movie = torch.rand(4, 32, 32) + 5.0
    original = movie.clone()

    prepare_movie(
        movie,
        None,
        None,
        gain_flip=0,
        gain_rot=0,
        crop_bounds={"min_y": 4, "max_y": 19, "min_x": 8, "max_x": 23},
    )

    assert torch.equal(movie, original)


# Tests for integer (native dtype) input movies
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.uint16])
def test_prepare_movie_integer_movie_matches_float32(dtype):
    """Integer counts are cast per chunk; the result must equal float32 input."""
    generator = torch.Generator().manual_seed(0)
    counts = torch.randint(0, 100, (5, 32, 32), generator=generator)
    gain = 0.5 + torch.rand(32, 32, generator=generator)
    dark = torch.rand(32, 32, generator=generator)

    from_int = prepare_movie(counts.to(dtype), gain, dark, 0, 0, chunk_size=2)
    from_float = prepare_movie(counts.to(torch.float32), gain, dark, 0, 0, chunk_size=2)

    assert from_int.dtype == torch.float32
    assert torch.equal(from_int, from_float)


# Tests for the noise-fill level
def test_apply_mask_fill_noise_level_from_in_mask_pixels():
    """The Poisson rate comes from pixels inside the mask, not the frame centre."""
    torch.manual_seed(0)
    movie = torch.zeros(2, 40, 40, dtype=torch.float32)
    mask = torch.zeros(40, 40, dtype=torch.float32)
    # Off-centre mask: the central 50% box lies entirely outside it
    mask[:, :8] = 1.0
    movie[:, :, :8] = 100.0

    result = apply_mask(movie, mask, fill_noise=True)

    outside = result[:, mask == 0]
    assert torch.abs(outside.mean() - 100.0) < 2.0
    assert torch.equal(result[:, mask == 1], movie[:, mask == 1])


def test_apply_mask_fill_noise_empty_mask_uses_whole_frame():
    torch.manual_seed(0)
    movie = torch.zeros(2, 40, 40, dtype=torch.float32)
    movie[:, :, :10] = 40.0  # whole-frame mean 10, central 50% box mean 0
    mask = torch.zeros(40, 40, dtype=torch.float32)

    result = apply_mask(movie, mask, fill_noise=True)

    assert torch.abs(result.mean() - 10.0) < 0.5
