"""Configuration for output files for RIPPLE."""

import os
from typing import Self

from pydantic import PositiveInt, field_validator, model_validator
from teamtomo_basemodel import BaseModelTeamTomo

from ripple.core.dose_weighting import validate_dose_weighting


def check_file_path_and_permissions(path: str | None, allow_overwrite: bool) -> None:
    """Ensures path is writable and it does not exist, if `allow_overwrite` is False."""
    # If path is None, skip validation (no output file specified)
    if path is None:
        return

    # 1. Create path to file, if it does not exist
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

    # 2. Check write permissions
    if directory and not os.access(directory, os.W_OK):
        raise ValueError(
            f"Directory '{directory}' does not permit writing."
            f"Will be unable to write results to '{path}'."
        )

    # 3. Check if file exists
    if not allow_overwrite and os.path.exists(path):
        raise ValueError(
            f"File '{path}' already exists, but 'allow_file_overwrite' "
            "is False. Set 'allow_file_overwrite' to True to permit. "
            "overwriting.\n"
            "WARNING: Overwriting will delete the existing file(s)!"
        )


class OutputConfig(BaseModelTeamTomo):
    """Configuration for output files for RIPPLE.

    Each output is written only if its path is set.

    Attributes
    ----------
    allow_file_overwrite : bool
        Whether existing output files may be overwritten. If False, a run stops
        before any work if one of its outputs already exists. Default True.
    dw_sum_output_path : str | None
        MRC file for the dose-weighted sum of the motion-corrected movie.
    deformation_field_output_path : str | None
        File for the estimated deformation field: HDF5 for a ``.h5`` or ``.hdf5``
        path, otherwise CSV.
    motion_corrected_movie_output_path : str | None
        MRC file for the motion-corrected movie.
    rendered_movie_output_path : str | None
        MRC file for the prepared movie before motion correction (cropped, dark and
        gain corrected, masked and mean-zero).
    non_dw_sum_output_path : str | None
        MRC file for the sum of the motion-corrected movie without dose weighting.
    loss_trajectories_output_path : str | None
        CSV file for the optimizer's loss trajectory.
    loss_mask_output_path : str | None
        MRC file for the alignment loss mask as used (after shrinking), at the sum's
        pixel size, 1 inside and 0 outside. Pass it to a 2DTM search as the mask of
        positions where particles may lie (Panther-EM's per-micrograph ``mask``,
        Leopard-EM's ``search_mask_path``), so peaks on and beyond the beam edge are
        not picked. Written only when a loss mask is used.

    Notes
    -----
    Paths are checked once at construction. Paths assigned afterwards (e.g. the
    per-movie paths set by the directory scripts) are not; call
    :meth:`check_output_paths` before starting work that writes them. The managers do
    this at the start of a run and again before writing any output.

    Attributes
    ----------
    dose_weighting : str
        How the dose-weighted sum weights its frames:

        - ``"gg"`` (default): Grant & Grigorieff (2015) critical-exposure weights,
          as RIPPLE has always used.
        - ``"default"``: per-frame B-factor weights ``exp(B_f k^2 / 4 + C_f)`` from
          the default curve in cumulative exposure
          (:func:`ripple.core.frame_weight_table.default_frame_bfactors`).
        - a path to a frame weight table (``.json``), such as the one RIPPLE's
          ``estimate_frame_weights`` program writes. It is resampled onto the
          movie's frames by exposure.

        Every option normalises the weights at each frequency by
        ``sqrt(sum_f w_f^2)``.
    output_eer_grouping : int | None
        EER movies only: EER frames per frame of the movie the sums
        (``dw_sum_output_path``, ``non_dw_sum_output_path``) and the motion-corrected
        movie are made from. None (default) uses the alignment's frames
        (``movie_config.fluence_per_frame``). A finer grouping than the alignment's
        (e.g. 10 EER frames per frame where the alignment used 36) blurs less motion
        within each frame. The movie is rendered again at this grouping and each
        frame is corrected with the deformation field at that frame's centre in
        time (see :mod:`ripple.core.frame_times`); its dose weights use that frame's
        exposure, ``output_eer_grouping * fluence / n_eer_frames``. The rendered
        (unaligned) movie and the deformation field stay at the alignment's frames.
        In an alignment run the finer movie is prepared and corrected while the
        alignment's movie is still held, on ``movie_storage_device``
        (``keep_movie_on_cpu`` keeps them in CPU RAM).
    """

    allow_file_overwrite: bool = True
    dw_sum_output_path: str | None = None
    deformation_field_output_path: str | None = None
    motion_corrected_movie_output_path: str | None = None
    rendered_movie_output_path: str | None = None
    non_dw_sum_output_path: str | None = None
    loss_trajectories_output_path: str | None = None
    loss_mask_output_path: str | None = None
    dose_weighting: str = "gg"
    output_eer_grouping: PositiveInt | None = None

    @field_validator("dose_weighting")  # type: ignore[misc]
    @classmethod
    def _validate_dose_weighting(cls, value: str) -> str:
        """Check the value is "gg", "default" or an existing table file."""
        return validate_dose_weighting(value)

    @property
    def output_paths(self) -> list[str]:
        """All configured (non-None) output paths."""
        paths = [
            self.dw_sum_output_path,
            self.deformation_field_output_path,
            self.motion_corrected_movie_output_path,
            self.rendered_movie_output_path,
            self.non_dw_sum_output_path,
            self.loss_trajectories_output_path,
            self.loss_mask_output_path,
        ]
        return [path for path in paths if path is not None]

    def existing_output_paths(self) -> list[str]:
        """Return the configured output paths that already exist on disk.

        Returns
        -------
        list[str]
            Subset of :attr:`output_paths` that already exist.
        """
        return [path for path in self.output_paths if os.path.exists(path)]

    def check_output_paths(self) -> None:
        """Check every configured output path can be written.

        Creates missing parent directories, checks they are writable, and, if
        `allow_file_overwrite` is False, checks that no output already exists.

        Raises
        ------
        ValueError
            If an output directory is not writable, or an output already exists while
            `allow_file_overwrite` is False.
        """
        for path in self.output_paths:
            check_file_path_and_permissions(path, self.allow_file_overwrite)

    @model_validator(mode="after")  # type: ignore
    def validate_paths(self) -> Self:
        """Validate output paths for write permissions and overwriting.

        Note: This method runs after instantiation, so attributes are already
        set. We can safely access them with `self`.

        Returns
        -------
        Self
            The validated instance.

        Raises
        ------
        ValueError
            If the output paths are not writable or do not permit overwriting.
        """
        self.check_output_paths()
        return self
