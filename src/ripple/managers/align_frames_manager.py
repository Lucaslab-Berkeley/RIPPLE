"""Manager for aligning frames of a cryo-EM movie."""

import inspect
import logging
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
from ripple.core.crop_bounds import CropBounds, crop_movie
from ripple.core.loss_mask import auto_loss_mask_weights, loss_mask_weights
from ripple.managers import manager_utils
from ripple.utils.data_io import load_mask_for_movie, write_mrc_from_tensor

logger = logging.getLogger(__name__)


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
            Estimated deformation field and optimization history.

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

        loss_mask = self.loss_mask(movie, mask=mask, crop_bounds=crop_bounds)
        if loss_mask is not None:
            self.save_loss_mask(loss_mask)
        kwargs = self._setup_estimation_kwargs(
            movie, initial_deformation_field, loss_mask=loss_mask
        )
        with torch.enable_grad():
            return estimate_local_motion(**kwargs)  # type: ignore[no-any-return]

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
