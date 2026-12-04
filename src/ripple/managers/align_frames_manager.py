"""Manager for aligning frames of a cryo-EM movie."""

import warnings
from pathlib import Path
from typing import Any, ClassVar

import torch
from pydantic import ConfigDict, PrivateAttr
from teamtomo_basemodel import BaseModelTeamTomo
from torch_motion_correction import (
    DeformationField,
    OptimizationTracker,
    correct_motion,
    estimate_global_motion,
    estimate_local_motion,
)

from ripple.config import (
    AlignFramesConfig,
    ComputationalConfig,
    MovieConfig,
    OutputConfig,
)
from ripple.core.crop_bounds import CropBounds
from ripple.core.frame_times import rebuild_between_frames, retime_field
from ripple.managers import manager_utils


class AlignFramesManager(BaseModelTeamTomo):
    """Manager for aligning frames of a cryo-EM movie.

    The deformation field it returns and saves is valid at any time in the exposure,
    not only at the frame times the optimiser evaluated: a field with more time
    knots than frames is rebuilt with one knot per frame (see
    :mod:`ripple.core.frame_times`). With ``output_config.output_eer_grouping``,
    the sums and the motion-corrected movie are rendered from the EER movie at that
    grouping, each frame corrected with the field at its centre.
    """

    model_config: ClassVar = ConfigDict(arbitrary_types_allowed=True)
    computational_config: ComputationalConfig
    movie_config: MovieConfig
    output_config: OutputConfig
    alignment_config: AlignFramesConfig
    # gain, dark, mask and crop bounds of the last prepare_movie, to prepare the
    # movie again at output_config.output_eer_grouping
    _preparation: dict[str, Any] = PrivateAttr(default_factory=dict)

    def _setup_estimation_kwargs(
        self,
        movie: torch.Tensor,
        initial_deformation_field: DeformationField | None = None,
    ) -> dict[str, Any]:
        """Build the kwargs for :func:`~torch_motion_correction.estimate_local_motion`.

        Parameters
        ----------
        movie: torch.Tensor
            Prepared (gain/dark corrected, mean-zero'd) movie tensor.
        initial_deformation_field: DeformationField | None
            External override for the starting deformation field (e.g. the
            result of a previous alignment pass). When None the manager falls
            back to ``alignment_config.initial_deformation_field``, which loads
            from disk or returns None for zero-initialisation.
        """
        deformation_field = (
            initial_deformation_field
            if initial_deformation_field is not None
            else self.alignment_config.initial_deformation_field
        )
        return {
            "image": movie,
            "initial_deformation_field": deformation_field,
            "pixel_spacing": self.movie_config.pixel_size,
            "deformation_field_resolution": (
                self.alignment_config.deformation_field_resolution
            ),
            "patch_sampling": self.alignment_config.as_patch_sampling_config,
            "fourier_filter": self.alignment_config.as_fourier_filter_config,
            "optimization": self.alignment_config.as_optimization_config,
            "device": self.computational_config.gpu_device,
        }

    def prepare_movie(
        self,
        movie: torch.Tensor | None = None,
        gain_map: torch.Tensor | None = None,
        dark_map: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        crop_bounds: CropBounds | None = None,
    ) -> torch.Tensor:
        """Load and prepare the movie (gain/dark correction, mask, mean-zero).

        This is the first step of an alignment run, so it first checks every
        configured output can be written (see
        :meth:`~ripple.config.OutputConfig.check_output_paths`) before loading
        anything.

        Honors ``alignment_config.skip_movie_preparation``. When True, the loaded movie
        is only cast to float32, with no gain/dark/mask/mean-zero/crop correction
        applied.

        Parameters
        ----------
        movie: torch.Tensor | None
            Raw movie tensor. If provided, it is used as-is and never read from
            disk (``movie_config.movie_path`` is ignored). If None, loaded from
            ``movie_config``.
        gain_map: torch.Tensor | None
            Gain map tensor. If None, loaded from ``movie_config``.
        dark_map: torch.Tensor | None
            Dark map tensor. If None, loaded from ``movie_config``.
        mask: torch.Tensor | None
            Mask with shape (height, width) multiplied uniformly into every frame. If
            None, loaded from ``movie_config`` (or left unset if no ``mask_path`` is
            configured).
        crop_bounds: CropBounds | None
            Inclusive ``(min_y, max_y, min_x, max_x)`` crop bounds applied to the
            movie, gain map, dark map, and mask before any other preparation step.
            If None, no cropping is applied.

        Returns
        -------
        torch.Tensor
            Prepared movie tensor ready for motion estimation.

        Raises
        ------
        ValueError
            If an output cannot be written, or already exists while
            ``output_config.allow_file_overwrite`` is False.
        """
        self.output_config.check_output_paths()
        movie, gain_map, dark_map, mask = manager_utils.load_missing_tensors(
            self.computational_config,
            self.movie_config,
            movie,
            gain_map,
            dark_map,
            mask,
        )
        self._preparation = {
            "gain_map": gain_map,
            "dark_map": dark_map,
            "mask": mask,
            "crop_bounds": crop_bounds,
        }
        return manager_utils.prepare_movie_if_needed(
            self.movie_config,
            self.alignment_config,
            movie,
            gain_map,
            dark_map,
            mask,
            self.computational_config.gpu_device,
            storage_device=self.computational_config.movie_storage_device,
            crop_bounds=crop_bounds,
        )

    def estimate_motion(
        self,
        movie: torch.Tensor,
        initial_deformation_field: DeformationField | None = None,
    ) -> tuple[DeformationField, OptimizationTracker]:
        """Estimate motion via optional XC pre-pass then gradient-based optimization.

        If ``alignment_config.use_xc_prepass`` is True, a fast whole-image
        cross-correlation pass runs first to estimate global per-frame shifts.
        Those shifts seed the deformation field so the gradient optimizer
        starts from a good global motion estimate. The XC pre-pass and an initial
        deformation field are mutually exclusive ways of seeding the optimizer.

        Parameters
        ----------
        movie: torch.Tensor
            Prepared movie tensor (output of :meth:`prepare_movie`).
        initial_deformation_field: DeformationField | None
            Explicit starting field. If None, falls back to
            ``alignment_config.deformation_field_path`` (or zero-initialisation if
            that is unset). Only allowed when ``use_xc_prepass`` is False.

        Returns
        -------
        tuple[DeformationField, OptimizationTracker]
            Estimated deformation field and optimization history. A field with more
            time knots than the movie has frames is rebuilt with one Catmull-Rom
            knot per frame, so it is valid between the frame times
            (:func:`~ripple.core.frame_times.rebuild_between_frames`).

        Raises
        ------
        ValueError
            If ``use_xc_prepass`` is True and an initial deformation field is
            also given, whether passed explicitly via `initial_deformation_field`
            or loaded from ``alignment_config.deformation_field_path``. Also if an
            output cannot be written, or already exists while
            ``output_config.allow_file_overwrite`` is False (checked before any
            alignment work, in case :meth:`prepare_movie` was bypassed).
        """
        self.output_config.check_output_paths()
        initial_deformation_field = (
            initial_deformation_field
            if initial_deformation_field is not None
            else self.alignment_config.initial_deformation_field
        )
        if (
            self.alignment_config.use_xc_prepass
            and initial_deformation_field is not None
        ):
            raise ValueError(
                "Cannot use both 'use_xc_prepass' and an initial deformation field "
                "(whether passed explicitly or via "
                "'alignment_config.deformation_field_path'). Select only one (or "
                "neither) of them to pre-seed the optimization stage."
            )

        device = self.computational_config.gpu_device

        if self.alignment_config.use_xc_prepass:
            initial_deformation_field = estimate_global_motion(
                image=movie,
                pixel_spacing=self.movie_config.pixel_size,
                fourier_filter=self.alignment_config.as_fourier_filter_config,
                device=device,
                downsample_factor=self.alignment_config.xc_prepass_downsample_factor,
            )

        kwargs = self._setup_estimation_kwargs(movie, initial_deformation_field)
        with torch.enable_grad():
            field, trajectory = estimate_local_motion(**kwargs)
        return rebuild_between_frames(field, movie.shape[0]), trajectory

    def correct_and_save(
        self,
        movie: torch.Tensor,
        deformation_field: DeformationField,
        trajectory: OptimizationTracker,
    ) -> None:
        """Warp the movie with the estimated deformation field and save outputs.

        The field is first made valid between frame times
        (:func:`~ripple.core.frame_times.rebuild_between_frames`; a no-op on the
        output of :meth:`estimate_motion`), and that is the field saved. With
        ``output_config.output_eer_grouping``, the sums and the motion-corrected
        movie come from the EER movie rendered and prepared again (with the gain,
        dark, mask and crop of :meth:`prepare_movie`) at that grouping, each frame
        corrected with the field at its centre.

        Parameters
        ----------
        movie: torch.Tensor
            Prepared movie tensor (output of :meth:`prepare_movie`).
        deformation_field: DeformationField
            Estimated deformation field (output of :meth:`estimate_motion`).
        trajectory: OptimizationTracker
            Optimization history (output of :meth:`estimate_motion`).
        """
        device = self.computational_config.gpu_device
        n_frames = movie.shape[0]
        rebuilt = rebuild_between_frames(deformation_field, n_frames)
        if rebuilt is not deformation_field:
            self._warn_if_csv_loses_grid_type(deformation_field, rebuilt)
            deformation_field = rebuilt

        frames = manager_utils.output_frames(self.movie_config, self.output_config)
        if frames is None:
            output_movie_config = self.movie_config
            corrected_movie = correct_motion(
                image=movie,
                deformation_field=deformation_field,
                pixel_spacing=self.movie_config.pixel_size,
                device=device,
            )
        else:
            if frames.n_alignment_frames != n_frames:
                raise ValueError(
                    f"The movie has {n_frames} frames, but movie_config renders "
                    f"{frames.n_alignment_frames}"
                )
            output_movie_config = frames.movie_config
            corrected_movie = manager_utils.prepare_and_correct_movie(
                self.computational_config,
                output_movie_config,
                retime_field(deformation_field, n_frames, frames.positions),
                self.alignment_config.skip_movie_preparation,
                **self._preparation,
            )
        manager_utils.save_results(
            self.output_config,
            output_movie_config,
            corrected_movie,
            deformation_field,
            movie,
            trajectory,
            device=device,
            field_n_frames=n_frames,
        )

    def _warn_if_csv_loses_grid_type(
        self, estimated: DeformationField, rebuilt: DeformationField
    ) -> None:
        """Warn when a rebuilt B-spline field goes to a CSV, which has no grid type."""
        path = self.output_config.deformation_field_output_path
        if (
            path is not None
            and Path(path).suffix not in (".h5", ".hdf5")
            and rebuilt.grid_type != estimated.grid_type
        ):
            warnings.warn(
                f"The {estimated.grid_type} field had more time knots than frames "
                "and was rebuilt as a catmull_rom field; the CSV does not record "
                "this, so load it with grid_type 'catmull_rom'.",
                stacklevel=3,
            )
