"""Manager for aligning frames of a cryo-EM movie."""

import warnings
from typing import Any, ClassVar

import torch
from pydantic import ConfigDict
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
from ripple.core.frame_jumps import (
    FINE_BAND_LOW_A,
    find_frame_jumps,
    format_frames,
    hold_knots,
    inspect_held_frames,
    knots_at_frames,
    place_frames,
    repair_frame_jumps,
)
from ripple.managers import manager_utils


class AlignFramesManager(BaseModelTeamTomo):
    """Manager for aligning frames of a cryo-EM movie."""

    model_config: ClassVar = ConfigDict(arbitrary_types_allowed=True)
    computational_config: ComputationalConfig
    movie_config: MovieConfig
    output_config: OutputConfig
    alignment_config: AlignFramesConfig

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

        Honors ``alignment_config.skip_movie_preparation``. When True, the loaded movie
        is returned as-is with no gain/dark/mask/mean-zero/crop correction applied.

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
        """
        movie, gain_map, dark_map, mask = manager_utils.load_missing_tensors(
            self.computational_config,
            self.movie_config,
            movie,
            gain_map,
            dark_map,
            mask,
        )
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

        If ``alignment_config.use_xc_prepass`` is True and no
        ``initial_deformation_field`` is provided, a fast whole-image
        cross-correlation pass runs first to estimate global per-frame shifts.
        Those shifts seed the deformation field so the gradient optimizer
        starts from a good global motion estimate.

        Unless ``alignment_config.max_frame_jump`` is None, the alignment is guarded
        against frames that jump to a far-off correlation peak (see
        :mod:`ripple.core.frame_jumps`): pre-pass shifts that jump more than
        ``max_frame_jump`` from the trajectory are held on it and re-searched near it
        with fine detail only. Held frames that fine detail places (or whose contrast
        is inverted) are left out of the local fit, since the coarse detail that
        dominates it is what misled the pre-pass; afterwards each takes the nearest
        fitted frame's field and is placed by fine detail. Held frames fine detail
        cannot place are refined by the local fit from the hold. The final field is
        checked for jumps the same way. A ``UserWarning`` names any frames this
        changes.

        Parameters
        ----------
        movie: torch.Tensor
            Prepared movie tensor (output of :meth:`prepare_movie`).
        initial_deformation_field: DeformationField | None
            Explicit starting field. When provided, the XC pre-pass is skipped.
            When None and ``use_xc_prepass`` is True, the XC pre-pass runs
            automatically.

        Returns
        -------
        tuple[DeformationField, OptimizationTracker]
            Estimated deformation field and optimization history.

        Raises
        ------
        ValueError
            If ``use_xc_prepass`` is True and an initial deformation field is
            also given, whether passed explicitly via `initial_deformation_field`
            or loaded from ``alignment_config.deformation_field_path``.
        """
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
        max_jump = self.alignment_config.max_frame_jump
        left_out: list[int] = []

        if self.alignment_config.use_xc_prepass:
            initial_deformation_field = estimate_global_motion(
                image=movie,
                pixel_spacing=self.movie_config.pixel_size,
                fourier_filter=self.alignment_config.as_fourier_filter_config,
                device=device,
                downsample_factor=self.alignment_config.xc_prepass_downsample_factor,
            )
            if max_jump is not None:
                initial_deformation_field, left_out = self._guard_xc_prepass(
                    movie, initial_deformation_field, max_jump
                )

        kwargs = self._setup_estimation_kwargs(movie, initial_deformation_field)
        with torch.enable_grad():
            if left_out:
                field, trajectory = self._estimate_local_motion_without(
                    kwargs, left_out
                )
            else:
                field, trajectory = estimate_local_motion(**kwargs)

        if max_jump is not None:
            field = self._guard_final_field(field, movie.shape[0], max_jump)
        return field, trajectory

    def _guard_xc_prepass(
        self,
        movie: torch.Tensor,
        prepass_field: DeformationField,
        max_jump: float,
    ) -> tuple[DeformationField, list[int]]:
        """Hold pre-pass frames that jump off the trajectory and re-search them.

        Parameters
        ----------
        movie: torch.Tensor
            The prepared movie the pre-pass ran on.
        prepass_field: DeformationField
            The pre-pass result, with data shape (2, t, 1, 1) in Angstroms.
        max_jump: float
            ``alignment_config.max_frame_jump``.

        Returns
        -------
        tuple[DeformationField, list[int]]
            The guarded pre-pass field (`prepass_field` itself if no frame jumped)
            and the held frames to leave out of the local fit: those placed by fine
            detail and those with inverted contrast.
        """
        shifts = prepass_field.data[:, :, 0, 0].T  # (t, 2)
        guarded, rejected = find_frame_jumps(shifts, max_jump)
        held = [int(i) for i in torch.nonzero(rejected).flatten()]
        if not held:
            return prepass_field, []

        found = inspect_held_frames(
            movie,
            held,
            guarded,
            pixel_spacing=self.movie_config.pixel_size,
            max_jump=max_jump,
            fourier_filter=self.alignment_config.as_fourier_filter_config,
            device=self.computational_config.gpu_device,
            downsample_factor=self.alignment_config.xc_prepass_downsample_factor,
        )
        left_out = sorted(set(found.researched) | set(found.inverted))
        message = (
            f"Frame alignment: {format_frames(held, 'frame')} jumped more than "
            f"{max_jump:g} A from the trajectory in the XC pre-pass and "
            f"{'was' if len(held) == 1 else 'were'} held on it."
        )
        if left_out:
            message += (
                f" {format_frames(left_out, 'Frame')} left out of the local fit and "
                f"placed by detail finer than {FINE_BAND_LOW_A:g} A instead"
            )
            message += (
                f" ({format_frames(found.inverted, 'frame')} with inverted coarse "
                "contrast)."
                if found.inverted
                else "."
            )
        warnings.warn(message, stacklevel=3)

        data = found.shifts.T[:, :, None, None].to(prepass_field.data)
        return (
            DeformationField(data=data, grid_type=prepass_field.grid_type),
            left_out,
        )

    def _estimate_local_motion_without(  # pylint: disable=too-many-locals
        self,
        kwargs: dict[str, Any],
        frames: list[int],
    ) -> tuple[DeformationField, OptimizationTracker]:
        """Fit local motion without `frames`, then give them a neighbour's field.

        With one time knot per frame, the fit runs on the other frames only, so the
        left-out frames neither drift nor distort the other frames' reference. Each
        left-out frame then takes the nearest fitted frame's field, moved by the
        difference of their pre-pass shifts, and is then placed by fine detail
        against the fitted frames (:func:`~ripple.core.frame_jumps.place_frames`)
        where that finds a clear peak. With another time resolution, the fit
        runs on all frames and the knots nearest the left-out frames copy their
        nearest other knot afterwards.

        Parameters
        ----------
        kwargs: dict[str, Any]
            Keyword arguments for ``estimate_local_motion`` (see
            :meth:`_setup_estimation_kwargs`); the initial field is the pre-pass
            field with one knot per frame.
        frames: list[int]
            Frames to leave out.

        Returns
        -------
        tuple[DeformationField, OptimizationTracker]
            The field over all frames (mean shift zero, as from the backend) and the
            optimization history of the fit.
        """
        image = kwargs["image"]
        n_frames = image.shape[0]
        nt, nh, nw = kwargs["deformation_field_resolution"]

        if nt != n_frames:
            field, trajectory = estimate_local_motion(**kwargs)
            data = hold_knots(field.data, knots_at_frames(frames, n_frames, nt))
            data -= data.mean()
            return DeformationField(data=data, grid_type=field.grid_type), trajectory

        left_out = set(frames)
        keep = [i for i in range(n_frames) if i not in left_out]
        if keep == list(range(keep[0], keep[-1] + 1)):
            kept_image = image[keep[0] : keep[-1] + 1]
        else:
            kept_image = image[torch.tensor(keep, device=image.device)]
        initial = kwargs["initial_deformation_field"]
        field, trajectory = estimate_local_motion(
            **{
                **kwargs,
                "image": kept_image,
                "deformation_field_resolution": (len(keep), nh, nw),
                "initial_deformation_field": DeformationField(
                    data=initial.data[:, keep], grid_type=initial.grid_type
                ),
            }
        )

        fitted = field.data.detach()
        data = torch.zeros(
            (2, n_frames, nh, nw), dtype=fitted.dtype, device=fitted.device
        )
        data[:, keep] = fitted
        # Keep each left-out frame's pre-pass offset from the frame it copies, then,
        # where fine detail allows, place it against the fitted frames aligned by
        # their fitted (mean) shifts: a better anchor than one neighbour's fit and
        # the noisier single-frame pre-pass shifts.
        data = hold_knots(data, frames, shifts=initial.data[:, :, 0, 0].T)
        mean_shifts = data.mean(dim=(-2, -1)).T
        placed = place_frames(
            image,
            frames,
            mean_shifts,
            pixel_spacing=self.movie_config.pixel_size,
            max_jump=self.alignment_config.max_frame_jump or 0.0,
            fourier_filter=self.alignment_config.as_fourier_filter_config,
            device=self.computational_config.gpu_device,
            downsample_factor=self.alignment_config.xc_prepass_downsample_factor,
        )
        for index, shift in placed.items():
            moved_by = (shift - mean_shifts[index]).to(data)
            data[:, index] += moved_by[:, None, None]
        data -= data.mean()
        return DeformationField(data=data, grid_type=field.grid_type), trajectory

    @staticmethod
    def _guard_final_field(
        field: DeformationField, n_frames: int, max_jump: float
    ) -> DeformationField:
        """Hold time knots of the final field that jump off the trajectory.

        Parameters
        ----------
        field: DeformationField
            The estimated field, data shape (2, nt, nh, nw).
        n_frames: int
            Number of movie frames; with fewer knots than frames, the allowed jump
            between knots grows with the frames between them.
        max_jump: float
            ``alignment_config.max_frame_jump``.

        Returns
        -------
        DeformationField
            `field` itself if no knot jumped, else the repaired field.
        """
        nt = field.data.shape[1]
        frames_per_knot = max(1.0, (n_frames - 1) / max(nt - 1, 1))
        repaired, jumped = repair_frame_jumps(field, max_jump * frames_per_knot)
        if jumped:
            warnings.warn(
                f"Frame alignment: {format_frames(jumped, 'time knot')} of the "
                f"estimated field jumped more than {max_jump * frames_per_knot:g} A "
                "from the trajectory and held on it.",
                stacklevel=3,
            )
        return repaired

    def correct_and_save(
        self,
        movie: torch.Tensor,
        deformation_field: DeformationField,
        trajectory: OptimizationTracker,
    ) -> None:
        """Warp the movie with the estimated deformation field and save outputs.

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
        corrected_movie = correct_motion(
            image=movie,
            deformation_field=deformation_field,
            pixel_spacing=self.movie_config.pixel_size,
            device=device,
        )
        manager_utils.save_results(
            self.output_config,
            self.movie_config,
            corrected_movie,
            deformation_field,
            movie,
            trajectory,
            device=device,
        )
