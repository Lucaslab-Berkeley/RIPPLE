"""Manager for re-summing a movie from its saved deformation field."""

from typing import ClassVar, Literal, Self

import torch
from pydantic import ConfigDict, model_validator
from teamtomo_basemodel import BaseModelTeamTomo
from torch_motion_correction import DeformationField

from ripple.config import ComputationalConfig, MovieConfig, OutputConfig
from ripple.core.frame_times import retime_field

from . import manager_utils
from .manager_utils import load_deformation_field, prepare_and_correct_movie

__all__ = ["ResumManager", "load_deformation_field", "prepare_and_correct_movie"]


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
    """

    model_config: ClassVar = ConfigDict(arbitrary_types_allowed=True)
    computational_config: ComputationalConfig = ComputationalConfig()
    movie_config: MovieConfig
    output_config: OutputConfig
    deformation_field_path: str
    grid_type: Literal["catmull_rom", "bspline"] = "catmull_rom"
    skip_movie_preparation: bool = False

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

    def run(self, movie: torch.Tensor | None = None) -> None:
        """Write the configured sums (and movies) from the saved field.

        Parameters
        ----------
        movie : torch.Tensor | None
            The raw movie, if already loaded (see :meth:`corrected_movie`). If None,
            read from ``movie_config``.
        """
        self.output_config.check_output_paths()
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
