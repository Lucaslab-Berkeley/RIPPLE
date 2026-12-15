"""Tests for AlignFramesManager.

All `torch_motion_correction` backend calls (`estimate_global_motion`,
`estimate_local_motion`, `correct_motion`) are monkeypatched with cheap stand-ins so
these tests never run real motion estimation/correction. Movie preparation itself
(`prepare_movie`) is exercised for real, but only on tiny (few-frame, 16x16) tensors,
so no expensive PyTorch computation occurs anywhere in this file.
"""

# pylint: disable=redefined-outer-name,protected-access

import logging

import mrcfile
import numpy as np
import pytest
import torch
from torch_motion_correction import DeformationField

from ripple.config import (
    AlignFramesConfig,
    ComputationalConfig,
    MovieConfig,
    OutputConfig,
)
from ripple.core.loss_mask import loss_mask_weights
from ripple.managers import ResumManager
from ripple.managers import align_frames_manager as afm_module
from ripple.managers.align_frames_manager import AlignFramesManager

N_FRAMES = 4
HEIGHT = 16
WIDTH = 16


def _write_mrc(path, array: np.ndarray) -> str:
    with mrcfile.new(str(path), overwrite=True) as mrc:
        mrc.set_data(array)
    return str(path)


@pytest.fixture
def movie_array() -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.standard_normal((N_FRAMES, HEIGHT, WIDTH)) + 10.0).astype(np.float32)


@pytest.fixture
def gain_array() -> np.ndarray:
    return np.full((HEIGHT, WIDTH), 2.0, dtype=np.float32)


@pytest.fixture
def dark_array() -> np.ndarray:
    return np.full((HEIGHT, WIDTH), 0.5, dtype=np.float32)


@pytest.fixture
def mask_array() -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    mask[4:12, 4:12] = 1.0
    return mask


@pytest.fixture
def movie_config(
    tmp_path, movie_array, gain_array, dark_array, mask_array
) -> MovieConfig:
    """A MovieConfig backed by tiny on-disk MRC files for movie/gain/dark/mask."""
    return MovieConfig(
        movie_path=_write_mrc(tmp_path / "movie.mrc", movie_array),
        pixel_size=1.0,
        fluence=40.0,
        fluence_per_frame=10.0,
        gain_path=_write_mrc(tmp_path / "gain.mrc", gain_array),
        dark_path=_write_mrc(tmp_path / "dark.mrc", dark_array),
        mask_path=_write_mrc(tmp_path / "mask.mrc", mask_array),
    )


@pytest.fixture
def computational_config() -> ComputationalConfig:
    return ComputationalConfig(gpu_id="cpu")


@pytest.fixture
def output_config() -> OutputConfig:
    return OutputConfig()


@pytest.fixture
def alignment_config() -> AlignFramesConfig:
    return AlignFramesConfig(
        deformation_field_resolution=(N_FRAMES, 2, 2),
        max_iterations=1,
    )


@pytest.fixture
def manager(
    computational_config, movie_config, output_config, alignment_config
) -> AlignFramesManager:
    return AlignFramesManager(
        computational_config=computational_config,
        movie_config=movie_config,
        output_config=output_config,
        alignment_config=alignment_config,
    )


def _make_manager(
    computational_config, movie_config, output_config, alignment_config
) -> AlignFramesManager:
    return AlignFramesManager(
        computational_config=computational_config,
        movie_config=movie_config,
        output_config=output_config,
        alignment_config=alignment_config,
    )


# ---------------------------------------------------------------------------
# prepare_movie
# ---------------------------------------------------------------------------


class TestPrepareMovie:
    """Tests for AlignFramesManager.prepare_movie."""

    def test_loads_from_config_when_nothing_provided(self, manager):
        """With no arguments, movie/gain/dark/mask are all loaded from config."""
        result = manager.prepare_movie()

        assert result.shape == (N_FRAMES, HEIGHT, WIDTH)
        for frame in result:
            assert torch.abs(frame.mean()) < 1e-4

    def test_explicit_movie_tensor_skips_disk_load(self, manager, movie_config):
        """Passing `movie=` directly must never touch `movie_config.movie_path`."""
        movie_config.movie_path = "/nonexistent/path/should-never-be-read.mrc"
        raw_movie = torch.full((3, HEIGHT, WIDTH), 5.0)

        result = manager.prepare_movie(movie=raw_movie)

        assert result.shape == raw_movie.shape

    def test_explicit_gain_map_overrides_config(self, manager):
        """An explicit gain_map should be used instead of the one on disk."""
        raw_movie = torch.full((2, HEIGHT, WIDTH), 3.0)
        override_gain = torch.full((HEIGHT, WIDTH), 100.0)

        result_default = manager.prepare_movie(movie=raw_movie.clone())
        result_override = manager.prepare_movie(
            movie=raw_movie.clone(), gain_map=override_gain
        )

        assert not torch.allclose(result_default, result_override)

    def test_explicit_mask_overrides_config(self, manager):
        """An explicit mask should be used instead of the one on disk."""
        raw_movie = torch.full((2, HEIGHT, WIDTH), 3.0)
        all_ones_mask = torch.ones(HEIGHT, WIDTH)

        result_config_mask = manager.prepare_movie(movie=raw_movie.clone())
        result_override = manager.prepare_movie(
            movie=raw_movie.clone(), mask=all_ones_mask
        )

        assert not torch.allclose(result_config_mask, result_override)

    def test_result_moved_to_configured_device(self, manager):
        raw_movie = torch.randn(2, HEIGHT, WIDTH)
        result = manager.prepare_movie(movie=raw_movie)
        assert result.device == manager.computational_config.gpu_device

    def test_skip_movie_preparation_returns_movie_unchanged(
        self, computational_config, movie_config, output_config
    ):
        """`skip_movie_preparation=True` must bypass gain/dark/mask/mean-zero."""
        alignment_config = AlignFramesConfig(
            deformation_field_resolution=(3, 2, 2),
            skip_movie_preparation=True,
        )
        manager = _make_manager(
            computational_config, movie_config, output_config, alignment_config
        )
        raw_movie = torch.randn(3, HEIGHT, WIDTH)

        result = manager.prepare_movie(movie=raw_movie)

        assert torch.equal(result, raw_movie)

    def test_skip_movie_preparation_still_skips_disk_load_for_movie(
        self, computational_config, movie_config, output_config
    ):
        """Even when skipping preparation, an explicit movie must not be re-read."""
        movie_config.movie_path = "/nonexistent/path/should-never-be-read.mrc"
        alignment_config = AlignFramesConfig(
            deformation_field_resolution=(3, 2, 2),
            skip_movie_preparation=True,
        )
        manager = _make_manager(
            computational_config, movie_config, output_config, alignment_config
        )
        raw_movie = torch.randn(3, HEIGHT, WIDTH)

        result = manager.prepare_movie(movie=raw_movie)

        assert torch.equal(result, raw_movie)

    def test_crop_bounds_none_leaves_shape_unchanged(self, manager):
        """With crop_bounds=None (the default), the frame shape is untouched."""
        result = manager.prepare_movie()
        assert result.shape == (N_FRAMES, HEIGHT, WIDTH)

    def test_crop_bounds_crops_movie_gain_dark_and_mask(self, manager):
        """crop_bounds crops the movie (and loaded gain/dark/mask) consistently."""
        crop_bounds = {"min_y": 2, "max_y": 9, "min_x": 4, "max_x": 11}

        result = manager.prepare_movie(crop_bounds=crop_bounds)

        assert result.shape == (N_FRAMES, 8, 8)

    def test_crop_bounds_applies_to_explicit_movie_tensor(self, manager):
        """crop_bounds also crops an explicitly-provided movie tensor."""
        raw_movie = torch.randn(3, HEIGHT, WIDTH)
        crop_bounds = {"min_y": 0, "max_y": 7, "min_x": 0, "max_x": 7}

        result = manager.prepare_movie(movie=raw_movie, crop_bounds=crop_bounds)

        assert result.shape == (3, 8, 8)

    def test_skip_movie_preparation_ignores_crop_bounds(
        self, computational_config, movie_config, output_config
    ):
        """`skip_movie_preparation=True` bypasses cropping too."""
        alignment_config = AlignFramesConfig(
            deformation_field_resolution=(3, 2, 2),
            skip_movie_preparation=True,
        )
        manager = _make_manager(
            computational_config, movie_config, output_config, alignment_config
        )
        raw_movie = torch.randn(3, HEIGHT, WIDTH)
        crop_bounds = {"min_y": 0, "max_y": 7, "min_x": 0, "max_x": 7}

        result = manager.prepare_movie(movie=raw_movie, crop_bounds=crop_bounds)

        assert torch.equal(result, raw_movie)


# ---------------------------------------------------------------------------
# _setup_estimation_kwargs
# ---------------------------------------------------------------------------


class TestSetupEstimationKwargs:
    """Tests for AlignFramesManager._setup_estimation_kwargs."""

    def test_uses_explicit_field_over_config_default(self, manager):
        movie = torch.randn(N_FRAMES, HEIGHT, WIDTH)
        sentinel = object()

        kwargs = manager._setup_estimation_kwargs(
            movie, initial_deformation_field=sentinel
        )

        assert kwargs["initial_deformation_field"] is sentinel
        assert kwargs["image"] is movie
        assert kwargs["pixel_spacing"] == manager.movie_config.pixel_size
        assert (
            kwargs["deformation_field_resolution"]
            == manager.alignment_config.deformation_field_resolution
        )
        assert kwargs["device"] == manager.computational_config.gpu_device

    def test_falls_back_to_config_default_when_none(self, manager):
        """With no explicit field and no configured path, falls back to None."""
        movie = torch.randn(N_FRAMES, HEIGHT, WIDTH)

        kwargs = manager._setup_estimation_kwargs(movie, initial_deformation_field=None)

        assert kwargs["initial_deformation_field"] is None


# ---------------------------------------------------------------------------
# estimate_motion
# ---------------------------------------------------------------------------


# Stand-ins for the backend's results: still fields (no frame jumps), so the frame
# jump guard passes them through unchanged.
GLOBAL_FIELD = DeformationField(data=torch.zeros(2, N_FRAMES, 1, 1))
FINAL_FIELD = DeformationField(data=torch.zeros(2, N_FRAMES, 2, 2))


@pytest.fixture
def no_field_rebuild(monkeypatch):
    """Pass the mocked backend's sentinel fields through the rebuild untouched.

    The rebuild between frame times is tested with real fields in
    ``TestFieldBetweenFrames`` and ``tests/test_frame_times.py``.
    """
    monkeypatch.setattr(afm_module, "rebuild_between_frames", lambda field, n: field)


@pytest.mark.usefixtures("no_field_rebuild")
class TestEstimateMotion:
    """Tests for AlignFramesManager.estimate_motion, with the backend mocked out."""

    def test_runs_xc_prepass_when_enabled_and_no_initial_field(
        self, manager, monkeypatch
    ):
        global_calls = []
        local_calls = []
        monkeypatch.setattr(
            afm_module,
            "estimate_global_motion",
            lambda **kw: global_calls.append(kw) or GLOBAL_FIELD,
        )
        monkeypatch.setattr(
            afm_module,
            "estimate_local_motion",
            lambda **kw: local_calls.append(kw) or (FINAL_FIELD, "TRAJECTORY"),
        )
        movie = torch.randn(N_FRAMES, HEIGHT, WIDTH)

        result = manager.estimate_motion(movie)

        assert len(global_calls) == 1
        assert len(local_calls) == 1
        assert local_calls[0]["initial_deformation_field"] is GLOBAL_FIELD
        assert result == (FINAL_FIELD, "TRAJECTORY")

    def test_skips_xc_prepass_when_disabled(
        self, computational_config, movie_config, output_config, monkeypatch
    ):
        alignment_config = AlignFramesConfig(
            deformation_field_resolution=(N_FRAMES, 2, 2),
            use_xc_prepass=False,
        )
        manager = _make_manager(
            computational_config, movie_config, output_config, alignment_config
        )
        global_calls = []
        local_calls = []
        monkeypatch.setattr(
            afm_module,
            "estimate_global_motion",
            lambda **kw: global_calls.append(kw) or GLOBAL_FIELD,
        )
        monkeypatch.setattr(
            afm_module,
            "estimate_local_motion",
            lambda **kw: local_calls.append(kw) or (FINAL_FIELD, "TRAJECTORY"),
        )
        movie = torch.randn(N_FRAMES, HEIGHT, WIDTH)

        manager.estimate_motion(movie)

        assert len(global_calls) == 0
        assert local_calls[0]["initial_deformation_field"] is None

    def test_moves_movie_to_configured_device_before_estimation(
        self, manager, monkeypatch
    ):
        local_calls = []
        monkeypatch.setattr(
            afm_module, "estimate_global_motion", lambda **kw: GLOBAL_FIELD
        )
        monkeypatch.setattr(
            afm_module,
            "estimate_local_motion",
            lambda **kw: local_calls.append(kw) or (FINAL_FIELD, "TRAJECTORY"),
        )
        movie = torch.randn(N_FRAMES, HEIGHT, WIDTH)

        manager.estimate_motion(movie)

        assert local_calls[0]["image"].device == manager.computational_config.gpu_device

    def test_returns_backend_result_unchanged(self, manager, monkeypatch):
        monkeypatch.setattr(
            afm_module, "estimate_global_motion", lambda **kw: GLOBAL_FIELD
        )
        monkeypatch.setattr(
            afm_module,
            "estimate_local_motion",
            lambda **kw: (FINAL_FIELD, "TRAJECTORY"),
        )
        movie = torch.randn(N_FRAMES, HEIGHT, WIDTH)

        result = manager.estimate_motion(movie)

        assert result == (FINAL_FIELD, "TRAJECTORY")

    def test_raises_when_xc_prepass_and_explicit_initial_field_given(self, manager):
        # manager's alignment_config defaults to use_xc_prepass=True.
        movie = torch.randn(N_FRAMES, HEIGHT, WIDTH)

        with pytest.raises(ValueError, match="Cannot use both"):
            manager.estimate_motion(movie, initial_deformation_field=object())

    def test_raises_when_xc_prepass_and_deformation_field_path_configured(
        self, manager, monkeypatch
    ):
        # The config-path case (no explicit argument) must raise too -- previously
        # this was silently ignored: XC ran and the configured field was dropped.
        monkeypatch.setattr(
            type(manager.alignment_config),
            "initial_deformation_field",
            property(lambda self: "CONFIG_FIELD"),
        )
        movie = torch.randn(N_FRAMES, HEIGHT, WIDTH)

        with pytest.raises(ValueError, match="Cannot use both"):
            manager.estimate_motion(movie)


class TestLossMask:
    """Alignment loss mask: built from the movie mask and passed to the backend."""

    @staticmethod
    def _capture(monkeypatch):
        calls = []

        def fake_local(image, loss_mask=None, min_patch_weight=0.5, **kw):
            calls.append(
                dict(
                    kw,
                    image=image,
                    loss_mask=loss_mask,
                    min_patch_weight=min_patch_weight,
                )
            )
            return GLOBAL_FIELD, "TRAJECTORY"

        monkeypatch.setattr(afm_module, "estimate_global_motion", lambda **kw: GLOBAL_FIELD)
        monkeypatch.setattr(afm_module, "estimate_local_motion", fake_local)
        return calls

    def test_no_loss_mask_by_default(self, manager, monkeypatch):
        calls = []
        monkeypatch.setattr(afm_module, "estimate_global_motion", lambda **kw: GLOBAL_FIELD)
        monkeypatch.setattr(
            afm_module,
            "estimate_local_motion",
            lambda **kw: calls.append(kw) or (GLOBAL_FIELD, "TRAJECTORY"),
        )
        manager.estimate_motion(torch.randn(N_FRAMES, HEIGHT, WIDTH))
        assert "loss_mask" not in calls[0]
        assert manager.loss_mask(torch.zeros(N_FRAMES, HEIGHT, WIDTH)) is None

    def test_movie_mask_used_when_enabled(
        self, computational_config, movie_config, output_config, mask_array, monkeypatch
    ):
        alignment_config = AlignFramesConfig(
            deformation_field_resolution=(N_FRAMES, 2, 2),
            use_mask_in_loss=True,
            loss_mask_erosion_percent=0.0,
            loss_mask_min_patch_weight=0.25,
        )
        manager = _make_manager(
            computational_config, movie_config, output_config, alignment_config
        )
        calls = self._capture(monkeypatch)
        manager.estimate_motion(torch.randn(N_FRAMES, HEIGHT, WIDTH))
        np.testing.assert_array_equal(calls[0]["loss_mask"].numpy(), mask_array)
        assert calls[0]["min_patch_weight"] == 0.25

    def test_explicit_mask_and_crop_bounds(
        self, computational_config, movie_config, output_config, monkeypatch
    ):
        alignment_config = AlignFramesConfig(
            deformation_field_resolution=(N_FRAMES, 2, 2),
            use_mask_in_loss=True,
            loss_mask_erosion_percent=0.0,
        )
        manager = _make_manager(
            computational_config, movie_config, output_config, alignment_config
        )
        calls = self._capture(monkeypatch)
        beam = torch.zeros(HEIGHT, WIDTH)
        beam[2:14, 2:14] = 1.0
        bounds = {"min_y": 2, "max_y": 13, "min_x": 2, "max_x": 13}
        manager.estimate_motion(
            torch.randn(N_FRAMES, 12, 12), mask=beam, crop_bounds=bounds
        )
        assert tuple(calls[0]["loss_mask"].shape) == (12, 12)
        assert float(calls[0]["loss_mask"].min()) == 1.0

    def test_loss_mask_path_overrides_and_erodes(
        self, tmp_path, computational_config, movie_config, output_config, monkeypatch
    ):
        loss = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        loss[1:15, 1:15] = 1.0  # differs from the movie's own mask (4:12)
        alignment_config = AlignFramesConfig(
            deformation_field_resolution=(N_FRAMES, 2, 2),
            loss_mask_path=_write_mrc(tmp_path / "loss.mrc", loss),
            # largest inscribed radius 7 px: 30 % drops the outer 2 px ring
            loss_mask_erosion_percent=30.0,
        )
        manager = _make_manager(
            computational_config, movie_config, output_config, alignment_config
        )
        calls = self._capture(monkeypatch)
        manager.estimate_motion(torch.randn(N_FRAMES, HEIGHT, WIDTH))
        w = calls[0]["loss_mask"]
        assert float(w[:3].max()) == 0.0 and float(w[:, :3].max()) == 0.0
        assert float(w[3:13, 3:13].min()) == 1.0  # wider than the movie mask: path won

    @pytest.mark.parametrize(
        ("movie_name", "flipped"), [("movie.tif", True), ("movie.mrc", False)]
    )
    def test_loss_mask_path_takes_the_movie_read_flip(
        self,
        tmp_path,
        computational_config,
        output_config,
        monkeypatch,
        movie_name,
        flipped,
    ):
        """A loss mask cut from the movie file's array lines up with the movie as read.

        TIFF movies are read with the Y axis flipped, so the (MRC) loss mask is too.
        """
        beam = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        beam[1:12, 1:5] = 1.0
        beam[1:5, 1:12] = 1.0  # an L in the top-left corner: no flip symmetry
        movie_config = MovieConfig(
            movie_path=str(tmp_path / movie_name),
            pixel_size=1.0,
            fluence=40.0,
            fluence_per_frame=10.0,
        )
        alignment_config = AlignFramesConfig(
            deformation_field_resolution=(N_FRAMES, 2, 2),
            loss_mask_path=_write_mrc(tmp_path / "loss.mrc", beam),
            loss_mask_erosion_percent=0.0,
        )
        manager = _make_manager(
            computational_config, movie_config, output_config, alignment_config
        )
        calls = self._capture(monkeypatch)
        manager.estimate_motion(torch.randn(N_FRAMES, HEIGHT, WIDTH))
        expected = beam[::-1] if flipped else beam
        np.testing.assert_array_equal(calls[0]["loss_mask"].numpy(), expected)

    def test_auto_erosion_uses_the_frame_sum(
        self, computational_config, movie_config, output_config, monkeypatch
    ):
        cfg = AlignFramesConfig(
            deformation_field_resolution=(N_FRAMES, 2, 2),
            use_mask_in_loss=True,
            loss_mask_erosion_percent="auto",
            frequency_range=(200.0, 8.0),
            b_factor=300.0,
        )
        manager = _make_manager(computational_config, movie_config, output_config, cfg)
        seen = {}

        def fake_auto(mask, frame_sum, pixel_size, frequency_range, b_factor):
            seen.update(
                frame_sum=frame_sum,
                pixel_size=pixel_size,
                band=frequency_range,
                b=b_factor,
            )
            return torch.ones_like(mask, dtype=torch.float32), {"erosion_A": []}

        monkeypatch.setattr(afm_module, "auto_loss_mask_weights", fake_auto)
        movie = torch.randn(N_FRAMES, HEIGHT, WIDTH)
        manager.loss_mask(movie, mask=torch.ones(HEIGHT, WIDTH))
        torch.testing.assert_close(seen["frame_sum"], movie.sum(0))
        assert seen["pixel_size"] == movie_config.pixel_size
        assert seen["band"] == (200.0, 8.0) and seen["b"] == 300.0

    def test_auto_and_numbers_accepted_other_strings_not(self):
        base = {"deformation_field_resolution": (N_FRAMES, 2, 2)}
        assert AlignFramesConfig(**base, loss_mask_erosion_percent="auto")
        assert AlignFramesConfig(**base, loss_mask_erosion_percent=6)
        with pytest.raises(ValueError):
            AlignFramesConfig(**base, loss_mask_erosion_percent="six")
        with pytest.raises(ValueError):
            AlignFramesConfig(**base, loss_mask_erosion_percent=100)

    def test_loss_mask_output_is_binned_to_the_sum(
        self, tmp_path, computational_config, movie_config, monkeypatch
    ):
        out = OutputConfig(loss_mask_output_path=str(tmp_path / "loss_mask.mrc"))
        superres = movie_config.model_copy(update={"super_resolution_factor": 2})
        cfg = AlignFramesConfig(
            deformation_field_resolution=(N_FRAMES, 2, 2),
            use_mask_in_loss=True,
            loss_mask_erosion_percent=0.0,
        )
        manager = _make_manager(computational_config, superres, out, cfg)
        self._capture(monkeypatch)
        beam = torch.zeros(HEIGHT, WIDTH)
        beam[4:12, 2:14] = 1.0
        manager.estimate_motion(torch.randn(N_FRAMES, HEIGHT, WIDTH), mask=beam)
        with mrcfile.open(tmp_path / "loss_mask.mrc") as mrc:
            written = np.asarray(mrc.data)
            assert float(mrc.voxel_size.x) == pytest.approx(superres.output_pixel_size)
        assert written.shape == (HEIGHT // 2, WIDTH // 2)
        np.testing.assert_array_equal(
            written, beam.reshape(8, 2, 8, 2).mean((1, 3)) > 0.5
        )

    def test_default_erosion_is_auto_with_ten_percent_fallback(
        self, computational_config, movie_config, output_config, monkeypatch, caplog
    ):
        """The user gives the full beam mask; RIPPLE measures the edge by default.

        This beam is far too small for the edge measurement, so ``auto`` falls back
        to shrinking it by 10 % and warns.
        """
        cfg = AlignFramesConfig(
            deformation_field_resolution=(N_FRAMES, 2, 2), use_mask_in_loss=True
        )
        assert cfg.loss_mask_erosion_percent == "auto"
        manager = _make_manager(computational_config, movie_config, output_config, cfg)
        calls = self._capture(monkeypatch)
        size = 64  # large enough for 10 % of the radius to span pixels
        y, x = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        beam = (((y - 32) ** 2 + (x - 32) ** 2) <= 28**2).float()
        with caplog.at_level(logging.WARNING, logger=afm_module.logger.name):
            manager.estimate_motion(torch.randn(N_FRAMES, size, size), mask=beam)
        w = calls[0]["loss_mask"]
        torch.testing.assert_close(w, loss_mask_weights(beam, erosion_percent=10.0))
        assert 0 < float(w.sum()) < float(beam.sum())
        assert "could not be measured" in caplog.text

    def test_raises_without_any_mask(
        self, computational_config, movie_config, output_config
    ):
        no_mask = movie_config.model_copy(update={"mask_path": None})
        alignment_config = AlignFramesConfig(
            deformation_field_resolution=(N_FRAMES, 2, 2),
            use_mask_in_loss=True,
            loss_mask_erosion_percent=0.0,
        )
        manager = _make_manager(
            computational_config, no_mask, output_config, alignment_config
        )
        with pytest.raises(ValueError, match="no mask"):
            manager.loss_mask(torch.zeros(N_FRAMES, HEIGHT, WIDTH))

    def test_raises_on_shape_mismatch(
        self, computational_config, movie_config, output_config
    ):
        alignment_config = AlignFramesConfig(
            deformation_field_resolution=(N_FRAMES, 2, 2),
            use_mask_in_loss=True,
            loss_mask_erosion_percent=0.0,
        )
        manager = _make_manager(
            computational_config, movie_config, output_config, alignment_config
        )
        with pytest.raises(ValueError, match="does not match"):
            manager.loss_mask(
                torch.zeros(N_FRAMES, HEIGHT + 2, WIDTH), mask=torch.ones(HEIGHT, WIDTH)
            )


# ---------------------------------------------------------------------------
# correct_and_save
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("no_field_rebuild")
class TestCorrectAndSave:
    """Tests for AlignFramesManager.correct_and_save, with the backend mocked out."""

    def test_calls_correct_motion_with_expected_kwargs(self, manager, monkeypatch):
        correct_motion_calls = []
        monkeypatch.setattr(
            afm_module,
            "correct_motion",
            lambda **kw: correct_motion_calls.append(kw) or "CORRECTED_MOVIE",
        )
        monkeypatch.setattr(
            afm_module.manager_utils, "save_results", lambda *a, **k: None
        )
        movie = torch.randn(N_FRAMES, HEIGHT, WIDTH)

        manager.correct_and_save(movie, "DEFORMATION_FIELD", "TRAJECTORY")

        assert len(correct_motion_calls) == 1
        call = correct_motion_calls[0]
        assert call["image"] is movie
        assert call["deformation_field"] == "DEFORMATION_FIELD"
        assert call["pixel_spacing"] == manager.movie_config.pixel_size
        assert call["device"] == manager.computational_config.gpu_device

    def test_calls_save_results_with_correct_motion_output(self, manager, monkeypatch):
        monkeypatch.setattr(
            afm_module, "correct_motion", lambda **kw: "CORRECTED_MOVIE"
        )
        save_results_calls = []
        monkeypatch.setattr(
            afm_module.manager_utils,
            "save_results",
            lambda *a, **k: save_results_calls.append((a, k)),
        )
        movie = torch.randn(N_FRAMES, HEIGHT, WIDTH)

        manager.correct_and_save(movie, "DEFORMATION_FIELD", "TRAJECTORY")

        assert len(save_results_calls) == 1
        args, kwargs = save_results_calls[0]
        assert kwargs == {
            "device": manager.computational_config.gpu_device,
            "field_n_frames": N_FRAMES,
        }
        assert args[0] is manager.output_config
        assert args[1] is manager.movie_config
        assert args[2] == "CORRECTED_MOVIE"
        assert args[3] == "DEFORMATION_FIELD"
        assert args[4] is movie
        assert args[5] == "TRAJECTORY"


# ---------------------------------------------------------------------------
# Output checks before any work
# ---------------------------------------------------------------------------


class TestOutputChecks:
    """Outputs assigned after construction are checked before any alignment work."""

    @pytest.fixture
    def guarded_manager(self, manager, tmp_path):
        manager.output_config.allow_file_overwrite = False
        # Assigned after construction, like the per-movie paths in the scripts
        manager.output_config.deformation_field_output_path = str(
            tmp_path / "field.csv"
        )
        (tmp_path / "field.csv").write_text("keep me")
        return manager

    def test_prepare_movie_raises_before_loading(self, guarded_manager):
        guarded_manager.movie_config.movie_path = "/nonexistent/never-read.mrc"
        with pytest.raises(ValueError, match="already exists"):
            guarded_manager.prepare_movie()

    def test_estimate_motion_raises_before_estimation(
        self, guarded_manager, monkeypatch
    ):
        calls = []
        monkeypatch.setattr(
            afm_module, "estimate_global_motion", lambda **kw: calls.append(kw)
        )
        monkeypatch.setattr(
            afm_module, "estimate_local_motion", lambda **kw: calls.append(kw)
        )
        with pytest.raises(ValueError, match="already exists"):
            guarded_manager.estimate_motion(torch.randn(N_FRAMES, HEIGHT, WIDTH))
        assert not calls

    def test_prepare_movie_runs_when_outputs_free(self, manager, tmp_path):
        manager.output_config.allow_file_overwrite = False
        manager.output_config.dw_sum_output_path = str(tmp_path / "out" / "dw.mrc")
        result = manager.prepare_movie()
        assert result.shape == (N_FRAMES, HEIGHT, WIDTH)
        assert (tmp_path / "out").is_dir()


# ---------------------------------------------------------------------------
# Fields valid between frame times, and sums at a finer EER grouping
# ---------------------------------------------------------------------------


class TestFieldBetweenFrames:
    """The returned and saved field is valid at any time, not only at frame times."""

    def test_estimate_motion_returns_a_field_with_local_motion_between_frames(
        self, manager, monkeypatch, frame_time_field
    ):
        case = frame_time_field(n_frames=N_FRAMES)
        # a still pre-pass field: the frame jump guard (#25) reads it
        monkeypatch.setattr(
            afm_module, "estimate_global_motion", lambda **kw: GLOBAL_FIELD
        )
        monkeypatch.setattr(
            afm_module,
            "estimate_local_motion",
            lambda **kw: (case.field, "TRAJECTORY"),
        )
        field, trajectory = manager.estimate_motion(
            torch.randn(N_FRAMES, HEIGHT, WIDTH)
        )

        assert trajectory == "TRAJECTORY"
        assert field.resolution == (N_FRAMES, 3, 3)
        midpoints = torch.arange(N_FRAMES - 1) + 0.5
        got = torch.stack(
            [field.evaluate_at_t(float(u) / (N_FRAMES - 1), (3, 3)) for u in midpoints],
            dim=1,
        )
        torch.testing.assert_close(got, case.motion(midpoints), atol=1e-3, rtol=0)

    def test_saved_field_is_rebuilt_and_records_its_frames(
        self, manager, tmp_path, frame_time_field
    ):
        case = frame_time_field(n_frames=N_FRAMES)
        path = tmp_path / "field.h5"
        manager.output_config.deformation_field_output_path = str(path)
        manager.correct_and_save(
            torch.randn(N_FRAMES, HEIGHT, WIDTH), case.field, "TRAJECTORY"
        )
        saved = afm_module.DeformationField.from_hdf5(path)
        assert saved.resolution == (N_FRAMES, 3, 3)
        assert afm_module.manager_utils.saved_field_n_frames(path) == N_FRAMES

    def test_rebuilt_bspline_field_saved_as_csv_warns(
        self, manager, tmp_path, frame_time_field
    ):
        field = frame_time_field(n_frames=N_FRAMES).field
        bspline = afm_module.DeformationField(field.data, grid_type="bspline")
        manager.output_config.deformation_field_output_path = str(tmp_path / "f.csv")
        with pytest.warns(UserWarning, match="grid_type 'catmull_rom'"):
            manager.correct_and_save(
                torch.randn(N_FRAMES, HEIGHT, WIDTH), bspline, "TRAJECTORY"
            )


# 26 EER frames of 0.25 e-/A^2: aligned at 6 per frame (4 frames), summed at 4 per
# frame (6 frames)
N_EER, EER_DOSE = 26, 0.25


def _read_mrc(path) -> torch.Tensor:
    with mrcfile.open(str(path)) as mrc:
        return torch.as_tensor(mrc.data.copy())


def test_run_writes_finer_sums_that_resum_reproduces(
    tmp_path, fake_eer, frame_time_field
):
    fake = fake_eer(np.random.default_rng(1).poisson(0.4, (N_EER, HEIGHT, WIDTH)))
    movie_config = MovieConfig(
        movie_path="movie.eer",
        pixel_size=1.0,
        fluence=N_EER * EER_DOSE,
        fluence_per_frame=6 * EER_DOSE,
    )
    n_align = N_EER // 6
    case = frame_time_field(n_frames=n_align, spatial_shape=(2, 2))
    manager = AlignFramesManager(
        computational_config=ComputationalConfig(gpu_id="cpu"),
        movie_config=movie_config,
        output_config=OutputConfig(
            dw_sum_output_path=str(tmp_path / "dw_sum.mrc"),
            motion_corrected_movie_output_path=str(tmp_path / "corrected.mrc"),
            rendered_movie_output_path=str(tmp_path / "rendered.mrc"),
            deformation_field_output_path=str(tmp_path / "field.h5"),
            output_eer_grouping=4,
        ),
        alignment_config=AlignFramesConfig(
            deformation_field_resolution=case.field.resolution
        ),
    )
    prepared = manager.prepare_movie()
    assert prepared.shape[0] == n_align
    manager.correct_and_save(prepared, case.field, None)

    # sums and corrected movie at 4 EER frames per frame, the field and the
    # rendered movie at the alignment's frames
    assert fake.render_calls == pytest.approx([6 * EER_DOSE, 4 * EER_DOSE])
    assert _read_mrc(tmp_path / "corrected.mrc").shape[0] == N_EER // 4
    assert _read_mrc(tmp_path / "rendered.mrc").shape[0] == n_align
    field_path = tmp_path / "field.h5"
    assert afm_module.DeformationField.from_hdf5(field_path).resolution[0] == n_align

    ResumManager(
        computational_config=ComputationalConfig(gpu_id="cpu"),
        movie_config=movie_config,
        deformation_field_path=str(field_path),
        output_config=OutputConfig(
            dw_sum_output_path=str(tmp_path / "resum.mrc"), output_eer_grouping=4
        ),
    ).run()
    assert torch.equal(
        _read_mrc(tmp_path / "resum.mrc"), _read_mrc(tmp_path / "dw_sum.mrc")
    )
