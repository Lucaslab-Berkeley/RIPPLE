"""Manager for aligning frames of a cryo-EM movie."""

import inspect
import logging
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
from ripple.core.crop_bounds import CropBounds, crop_movie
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
from ripple.core.frame_times import rebuild_between_frames, retime_field
from ripple.core.loss_mask import auto_loss_mask_weights, loss_mask_weights
from ripple.managers import manager_utils
from ripple.utils.data_io import load_mask_for_movie, write_mrc_from_tensor

logger = logging.getLogger(__name__)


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
        loss_mask: torch.Tensor | None = None,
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
        loss_mask: torch.Tensor | None
            (height, width) loss weights from :meth:`loss_mask`, or None for none.
        """
        deformation_field = (
            initial_deformation_field
            if initial_deformation_field is not None
            else self.alignment_config.initial_deformation_field
        )
        kwargs = {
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
        if loss_mask is not None:
            params = inspect.signature(estimate_local_motion).parameters
            if "loss_mask" not in params:
                raise ValueError(
                    "A loss mask needs a torch-motion-correction whose "
                    "estimate_local_motion accepts 'loss_mask' (teamtomo/teamtomo, "
                    "branch jd/tmc-loss-mask or later)."
                )
            kwargs["loss_mask"] = loss_mask
            kwargs["min_patch_weight"] = (
                self.alignment_config.loss_mask_min_patch_weight
            )
        return kwargs

    def loss_mask(
        self,
        movie: torch.Tensor,
        mask: torch.Tensor | None = None,
        crop_bounds: CropBounds | None = None,
    ) -> torch.Tensor | None:
        """The patch optimizer's loss weights, or None if no loss mask is configured.

        The source is ``alignment_config.loss_mask_path`` if set, else `mask`, else
        ``movie_config.mask_path``. It is cropped as the movie was (`crop_bounds`; if
        None and the source does not already have the movie's shape, the bounds
        :meth:`~ripple.config.MovieConfig.prepare` derives from the movie's mask),
        then shrunk by the beam edge's extent measured in the movie's frame sum
        (``loss_mask_erosion_percent: "auto"``, the default) or by a fixed
        percentage of its radius.

        Parameters
        ----------
        movie: torch.Tensor
            The prepared movie, (frames, height, width).
        mask: torch.Tensor | None
            The (uncropped) mask the movie was prepared with, if any.
        crop_bounds: CropBounds | None
            The crop bounds the movie was prepared with, if any.

        Returns
        -------
        torch.Tensor | None
            float32 (height, width) weights in [0, 1], or None.

        Raises
        ------
        ValueError
            If a loss mask is requested but there is no mask to use, or the mask does
            not match the movie's frame shape after cropping.
        """
        cfg = self.alignment_config
        if not cfg.uses_loss_mask:
            return None
        movie_mask = mask if mask is not None else self.movie_config.mask
        if cfg.loss_mask_path is not None:
            source = load_mask_for_movie(
                cfg.loss_mask_path, self.movie_config.movie_path
            )
        elif movie_mask is not None:
            source = movie_mask
        else:
            raise ValueError(
                "use_mask_in_loss is set but there is no mask: pass one to "
                "estimate_motion, or set movie_config.mask_path or "
                "alignment_config.loss_mask_path."
            )
        source = source.detach().cpu()
        frame_shape = tuple(movie.shape[-2:])
        if crop_bounds is None and tuple(source.shape) != frame_shape:
            if movie_mask is not None:
                crop_bounds = self.movie_config.compute_crop_bounds(movie_mask.cpu())
        if crop_bounds is not None:
            source = crop_movie(source, crop_bounds)
        if tuple(source.shape) != frame_shape:
            raise ValueError(
                f"loss mask shape {tuple(source.shape)} does not match the movie's "
                f"frame shape {frame_shape}"
            )
        if cfg.loss_mask_erosion_percent == "auto":
            weights, info = auto_loss_mask_weights(
                source,
                movie.sum(dim=0).cpu(),
                pixel_size=self.movie_config.pixel_size,
                frequency_range=cfg.frequency_range,
                b_factor=cfg.b_factor,
            )
            erosion = info["erosion_A"]
            if info.get("fallback"):
                logger.warning(
                    "Loss mask auto erosion: the beam edge could not be measured "
                    "in any direction; shrinking the mask by %.1f %% of its radius",
                    info["median_erosion_percent"],
                )
            elif erosion:
                logger.info(
                    "Loss mask auto erosion: median %.1f %% of the radius, "
                    "%.0f-%.0f A over %d directions",
                    info["median_erosion_percent"],
                    min(erosion),
                    max(erosion),
                    len(erosion),
                )
            return weights
        return loss_mask_weights(source, erosion_percent=cfg.loss_mask_erosion_percent)

    def save_loss_mask(self, loss_mask: torch.Tensor) -> None:
        """Write the loss mask, binned to the sum's pixel size, if a path is set.

        Parameters
        ----------
        loss_mask: torch.Tensor
            (height, width) weights at the movie's pixel size (from :meth:`loss_mask`).
        """
        path = self.output_config.loss_mask_output_path
        if path is None:
            return
        f = int(self.movie_config.super_resolution_factor)
        h, w = loss_mask.shape[0] // f * f, loss_mask.shape[1] // f * f
        binned = loss_mask[:h, :w].reshape(h // f, f, w // f, f).mean(dim=(1, 3))
        write_mrc_from_tensor(
            data=(binned > 0.5).to(torch.float32),
            mrc_path=path,
            overwrite=self.output_config.allow_file_overwrite,
            pixel_size=self.movie_config.output_pixel_size,
        )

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
        mask: torch.Tensor | None = None,
        crop_bounds: CropBounds | None = None,
    ) -> tuple[DeformationField, OptimizationTracker]:
        """Estimate motion via optional XC pre-pass then gradient-based optimization.

        If ``alignment_config.use_xc_prepass`` is True, a fast whole-image
        cross-correlation pass runs first to estimate global per-frame shifts.
        Those shifts seed the deformation field so the gradient optimizer
        starts from a good global motion estimate. The XC pre-pass and an initial
        deformation field are mutually exclusive ways of seeding the optimizer.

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
            Explicit starting field. If None, falls back to
            ``alignment_config.deformation_field_path`` (or zero-initialisation if
            that is unset). Only allowed when ``use_xc_prepass`` is False.
        mask: torch.Tensor | None
            The (uncropped) mask the movie was prepared with, used as the loss mask
            if ``alignment_config.use_mask_in_loss`` is set (see :meth:`loss_mask`).
            The XC pre-pass always uses the whole frame.
        crop_bounds: CropBounds | None
            The crop bounds the movie was prepared with, applied to the loss mask.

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

        loss_mask = self.loss_mask(movie, mask=mask, crop_bounds=crop_bounds)
        if loss_mask is not None:
            self.save_loss_mask(loss_mask)
        kwargs = self._setup_estimation_kwargs(
            movie, initial_deformation_field, loss_mask=loss_mask
        )
        with torch.enable_grad():
            if left_out:
                field, trajectory = self._estimate_local_motion_without(
                    kwargs, left_out
                )
            else:
                field, trajectory = estimate_local_motion(**kwargs)

        if max_jump is not None:
            field = self._guard_final_field(field, movie.shape[0], max_jump)
        return rebuild_between_frames(field, movie.shape[0]), trajectory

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
