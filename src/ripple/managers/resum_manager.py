"""Manager for re-summing a movie from its saved deformation field."""

from pathlib import Path
from typing import ClassVar, Literal, Self

import numpy as np
import pandas as pd
import torch
from pydantic import ConfigDict, model_validator
from teamtomo_basemodel import BaseModelTeamTomo
from torch_motion_correction import DeformationField

from ripple.config import ComputationalConfig, MovieConfig, OutputConfig
from ripple.config.depth_sums_config import DepthSumsConfig, GroupSumsConfig
from ripple.config.output_config import check_file_path_and_permissions
from ripple.core.depth_motion import DepthMotion
from ripple.core.frame_groups import (
    FrameWeightCurves,
    depth_corrected_sums,
    group_bounds,
    weighted_group_sums,
)
from ripple.core.frame_times import retime_field
from ripple.core.generate_image import fourier_crop_shape
from ripple.utils.data_io import write_mrc_from_tensor

from . import manager_utils
from .manager_utils import load_deformation_field, prepare_and_correct_movie

N_SHARE_FREQUENCIES = 65  # columns of the tables of the frames' shares

__all__ = ["ResumManager", "load_deformation_field", "prepare_and_correct_movie"]


def _frame_edges(movie_config: MovieConfig, n_frames: int) -> np.ndarray:
    """``(n_frames + 1,)`` exposure at the frames' edges, e-/A^2."""
    return np.asarray(
        movie_config.pre_exposure
        + np.arange(n_frames + 1) * movie_config.fluence_per_frame
    )


def _save_shares(
    path: Path, curves: FrameWeightCurves, movie_config: MovieConfig
) -> None:
    """Each frame's share of the sum at every spatial frequency.

    One row per summed frame: ``exposure_start`` and ``exposure_end``, then a column
    for each frequency, headed by it in 1/A, evenly spaced from 0 to the Nyquist
    frequency. A share is the frame's squared normalised weight, so every frequency's
    column sums to 1.
    """
    exposure = _frame_edges(movie_config, curves.n_frames)
    k = torch.linspace(
        0, 0.5 / curves.pixel_size, N_SHARE_FREQUENCIES, dtype=torch.float64
    )
    shares = curves.noise_shares(np.arange(curves.n_frames + 1), k).numpy()
    table = pd.DataFrame(shares, columns=[f"{value:.8f}" for value in k.tolist()])
    table.insert(0, "exposure_start", exposure[:-1])
    table.insert(1, "exposure_end", exposure[1:])
    table.to_csv(path, index=False)


class ResumManager(BaseModelTeamTomo):
    """Re-sum a movie with new frame weights, from its saved deformation field.

    No motion is re-estimated: the movie is prepared as in the alignment run
    (``movie_config``), warped with the deformation field that run saved, and summed
    with ``output_config.dose_weighting`` (``gg``, ``default`` or a frame weight
    table). With ``gg`` and the alignment run's settings, the dose-weighted sum
    reproduces that run's ``dw_sum`` (up to the precision the field was saved at).

    ``movie_config`` must render the alignment's frames (its ``fluence_per_frame``):
    the field's times refer to them. To sum an EER movie at another grouping, set
    ``output_config.output_eer_grouping``; the field is then re-timed to the new
    frames' centres (:func:`~ripple.core.frame_times.retime_field`), which also works
    for fields saved before alignment runs rebuilt them between frame times. An HDF5
    field written by RIPPLE records its frame count, and a movie with other frames
    is refused.

    Attributes
    ----------
    computational_config : ComputationalConfig
        Compute device. ``keep_movie_on_cpu: true`` streams frames to the GPU, so
        super-resolution movies fit.
    movie_config : MovieConfig
        The movie and its preparation, as in the alignment run.
    output_config : OutputConfig
        Sums to write (``dw_sum_output_path``, ``non_dw_sum_output_path``), the frame
        weights (``dose_weighting``), and optionally the motion-corrected movie
        (``motion_corrected_movie_output_path``). ``deformation_field_output_path``,
        ``loss_trajectories_output_path`` and ``rendered_movie_output_path`` must be
        unset: nothing is estimated, and the unaligned movie is not kept.
    deformation_field_path : str
        The field saved by the alignment run (.csv, .h5 or .hdf5).
    grid_type : Literal["catmull_rom", "bspline"]
        Grid type of a CSV field, which does not record it: the alignment run's
        ``grid_type``, or ``catmull_rom`` if that run rebuilt its field (it then
        warns).
    skip_movie_preparation : bool
        The alignment run's ``skip_movie_preparation``.
    depth_sums : DepthSumsConfig | None
        Also write one sum per defocus plane, each corrected for the motion of
        particles at that depth, with the same frame weights.
    group_sums : GroupSumsConfig | None
        Also write the dose-weighted sum split into groups of frames.
    """

    model_config: ClassVar = ConfigDict(arbitrary_types_allowed=True)
    computational_config: ComputationalConfig = ComputationalConfig()
    movie_config: MovieConfig
    output_config: OutputConfig
    deformation_field_path: str
    grid_type: Literal["catmull_rom", "bspline"] = "catmull_rom"
    skip_movie_preparation: bool = False
    depth_sums: DepthSumsConfig | None = None
    group_sums: GroupSumsConfig | None = None

    @model_validator(mode="after")  # type: ignore
    def _check_outputs(self) -> Self:
        """Refuse outputs that only an alignment run produces."""
        if self.output_config.deformation_field_output_path is not None:
            raise ValueError(
                "resum does not estimate motion: unset "
                "output_config.deformation_field_output_path"
            )
        if self.output_config.loss_trajectories_output_path is not None:
            raise ValueError(
                "resum does not optimise anything: unset "
                "output_config.loss_trajectories_output_path"
            )
        if self.output_config.rendered_movie_output_path is not None:
            raise ValueError(
                "resum does not keep the unaligned movie: unset "
                "output_config.rendered_movie_output_path (render_movie_to_mrc.py "
                "writes it)"
            )
        return self

    @property
    def deformation_field(self) -> DeformationField:
        """The saved deformation field."""
        return load_deformation_field(self.deformation_field_path, self.grid_type)

    def _check_field_frames(self, n_alignment_frames: int) -> None:
        """Refuse a movie whose alignment frames differ from the field's record."""
        n_field = manager_utils.saved_field_n_frames(self.deformation_field_path)
        if n_field is not None and n_field != n_alignment_frames:
            raise ValueError(
                f"{self.deformation_field_path} was estimated on {n_field} frames, "
                f"but movie_config renders {n_alignment_frames}. Set movie_config "
                "as in the alignment run; to sum at another grouping, set "
                "output_config.output_eer_grouping."
            )

    def output_movie_config(self) -> MovieConfig:
        """The movie config the outputs are rendered with (frames and exposure)."""
        frames = manager_utils.output_frames(self.movie_config, self.output_config)
        return self.movie_config if frames is None else frames.movie_config

    def corrected_movie(self, movie: torch.Tensor | None = None) -> torch.Tensor:
        """Prepare the movie and warp it with the saved field.

        Parameters
        ----------
        movie : torch.Tensor | None
            The raw movie, if already loaded: at the alignment's frames, or at
            ``output_config.output_eer_grouping`` if that is set.

        Returns
        -------
        torch.Tensor
            The motion-corrected movie at the movie's own pixel size, at the output
            frames (:meth:`output_movie_config`).
        """
        return self._correct(movie)[0]

    def _correct(
        self, movie: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, MovieConfig]:
        """:meth:`corrected_movie`, and the movie config of its frames."""
        frames = manager_utils.output_frames(self.movie_config, self.output_config)
        if frames is None:
            if movie is None:
                movie = self.movie_config.movie
            self._check_field_frames(movie.shape[0])
            movie_config, field = self.movie_config, self.deformation_field
        else:
            self._check_field_frames(frames.n_alignment_frames)
            movie_config = frames.movie_config
            field = retime_field(
                self.deformation_field, frames.n_alignment_frames, frames.positions
            )
        corrected = prepare_and_correct_movie(
            self.computational_config,
            movie_config,
            field,
            self.skip_movie_preparation,
            movie=movie,
        )
        return corrected, movie_config

    @property
    def output_paths(self) -> list[str]:
        """Every file the run writes."""
        paths = list(self.output_config.output_paths)
        for sums in (self.depth_sums, self.group_sums):
            paths += sums.output_paths if sums is not None else []
        return paths

    def _check_output_paths(self) -> None:
        for path in self.output_paths:
            check_file_path_and_permissions(
                path, self.output_config.allow_file_overwrite
            )

    def _save_extra_sums(
        self, corrected: torch.Tensor, movie_config: MovieConfig
    ) -> None:
        """Write the sums per defocus plane, and the group sums."""
        _, pixel_size = fourier_crop_shape(
            (corrected.shape[-2], corrected.shape[-1]),
            movie_config.pixel_size,
            movie_config.super_resolution_factor,
        )
        curves = FrameWeightCurves(
            self.output_config.dose_weighting,
            corrected.shape[0],
            movie_config.pre_exposure,
            movie_config.fluence_per_frame,
            movie_config.voltage,
            pixel_size,
        )
        if self.depth_sums is not None:
            self._save_depth_sums(self.depth_sums, corrected, movie_config, curves)
        if self.group_sums is not None:
            self._save_group_sums(self.group_sums, corrected, movie_config, curves)

    def _save_depth_sums(
        self,
        config: DepthSumsConfig,
        corrected: torch.Tensor,
        movie_config: MovieConfig,
        curves: FrameWeightCurves,
    ) -> None:
        """One sum per defocus plane, and their table."""
        exposure = _frame_edges(movie_config, curves.n_frames)
        motion = DepthMotion.from_json(config.depth_motion_path)
        motion.check_exposure(exposure[0], exposure[-1])
        centre = motion.reference_defocus if config.defocus is None else config.defocus
        defocus = centre + np.asarray(config.defocus_offsets, float)
        displacement = motion.displacement(
            defocus, (exposure[:-1] + exposure[1:]) / 2, curves.band_shares()
        )
        sums = depth_corrected_sums(
            corrected,
            curves,
            displacement,
            self.computational_config.gpu_device,
            movie_config.super_resolution_factor,
        )
        for path, image in zip(config.plane_paths, sums, strict=True):
            write_mrc_from_tensor(
                image,
                str(path),
                overwrite=self.output_config.allow_file_overwrite,
                pixel_size=curves.pixel_size,
            )
        pd.DataFrame(
            {
                "file": [path.name for path in config.plane_paths],
                "defocus": defocus,
                "defocus_offset": config.defocus_offsets,
                "largest_displacement": np.linalg.norm(displacement, axis=2).max(1),
            }
        ).to_csv(config.table_path, index=False)
        _save_shares(config.shares_path, curves, movie_config)

    def _save_group_sums(
        self,
        config: GroupSumsConfig,
        corrected: torch.Tensor,
        movie_config: MovieConfig,
        curves: FrameWeightCurves,
    ) -> None:
        """The dose-weighted sum in groups of frames, and their table."""
        exposure = _frame_edges(movie_config, curves.n_frames)
        bounds = group_bounds(
            curves.n_frames, config.group_exposure / movie_config.fluence_per_frame
        )
        groups = weighted_group_sums(
            corrected,
            curves,
            bounds,
            self.computational_config.gpu_device,
            movie_config.super_resolution_factor,
        )
        write_mrc_from_tensor(
            groups.cpu(),
            config.output_path,
            overwrite=self.output_config.allow_file_overwrite,
            pixel_size=curves.pixel_size,
        )
        pd.DataFrame(
            {
                "exposure_start": exposure[bounds[:-1]],
                "exposure_end": exposure[bounds[1:]],
                "weight": np.add.reduceat(curves.band_shares(), bounds[:-1]),
            }
        ).to_csv(config.table_path, index=False)
        _save_shares(config.shares_path, curves, movie_config)

    def run(self, movie: torch.Tensor | None = None) -> None:
        """Write the configured sums (and movies) from the saved field.

        Parameters
        ----------
        movie : torch.Tensor | None
            The raw movie, if already loaded (see :meth:`corrected_movie`). If None,
            read from ``movie_config``.
        """
        self._check_output_paths()
        if self.depth_sums is not None:  # before the movie is read
            DepthMotion.from_json(self.depth_sums.depth_motion_path)
        corrected, movie_config = self._correct(movie)
        manager_utils.save_results(
            self.output_config,
            movie_config,
            corrected,
            self.deformation_field,
            corrected,
            None,  # type: ignore[arg-type, unused-ignore]
            device=self.computational_config.gpu_device,
        )
        if self.depth_sums is not None or self.group_sums is not None:
            self._save_extra_sums(corrected, movie_config)
