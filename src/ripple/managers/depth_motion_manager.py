# pylint: disable=duplicate-code
"""Manager estimating motion that depends on depth from particles of known pose."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import ConfigDict, Field, PositiveInt
from teamtomo_basemodel import BaseModelTeamTomo

from ripple.config import ComputationalConfig, MovieConfig, OutputConfig
from ripple.config.depth_motion_config import (
    DepthMotionEstimation,
    DepthMotionOutput,
    TemplateScaleEstimation,
)
from ripple.config.frame_weights_config import FrameWeightsMovie, ParticleSelection
from ripple.core.depth_motion import DepthMotion, exposure_knots, fit_depth_motion
from ripple.core.dose_weighting import validate_dose_weighting
from ripple.core.frame_groups import (
    FrameWeightCurves,
    correlation_maps,
    group_bounds,
    weighted_group_sums,
)
from ripple.core.generate_image import fourier_crop_shape
from ripple.core.particle_pieces import (
    keep_grad_mode,
    particle_positions,
    radial_profile,
    whiten_frames,
)
from ripple.core.template_scale import (
    ScaleScores,
    TemplateScale,
    fit_template_scale,
    scale_scores,
)
from ripple.utils.data_io import load_tensor_from_path, write_mrc_from_tensor

from .particle_inputs import leopard_backend_kwargs, load_particle_table
from .resum_manager import ResumManager

DEFAULT_PREPROCESSING_FILTERS: dict[str, Any] = {
    "whitening_filter": {"enabled": True, "do_power_spectrum": True, "max_freq": 1.0}
}


@dataclass
class MovieGroups:
    """One movie's particles and whitened frame groups.

    Attributes
    ----------
    groups : torch.Tensor
        ``(g, h, w)`` whitened, dose-weighted group sums.
    curves : FrameWeightCurves
        The sum's weights.
    bounds : np.ndarray
        ``(g + 1,)`` the groups' first frames, and the number of frames.
    exposure : np.ndarray
        ``(g + 1,)`` exposure at `bounds`, e-/A^2.
    kwargs : dict
        Leopard-EM's backend inputs for the particles.
    positions : np.ndarray
        ``(n, 2)`` the particles' top-left positions (y, x).
    defocus : np.ndarray
        ``(n,)`` the particles' absolute defocus, Angstroms.
    """

    groups: torch.Tensor
    curves: FrameWeightCurves
    bounds: np.ndarray
    exposure: np.ndarray
    kwargs: dict[str, Any]
    positions: np.ndarray
    defocus: np.ndarray

    @property
    def weight(self) -> np.ndarray:
        """``(g,)`` the groups' shares of the sum."""
        shares = np.add.reduceat(self.curves.band_shares(), self.bounds[:-1])
        return np.asarray(shares)


class EstimateDepthMotionManager(BaseModelTeamTomo):
    """Fit each movie's depth-dependent motion on particles that a search found.

    For every movie, with its saved deformation field (nothing is re-aligned):

    1. the movie is prepared and warped as in the alignment run, at
       ``output_eer_grouping`` if set;
    2. its frames are weighted as in the sum (``dose_weighting``) and added in groups
       of about ``estimation.group_exposure``, whitened with Leopard-EM's filter for
       the whole sum;
    3. each particle's correlation with its template projection, at its pose and
       defocus, is computed for every group around the particle's position;
    4. a shift common to all depths and a shift per unit of depth, both splines of the
       exposure, are fitted to all the particles together, and checked on halves held
       out (:mod:`ripple.core.depth_motion`).

    Use particles whose defocus was refined one by one: it is their depth.

    Outputs (``output.output_dir``): ``<movie stem>_depth_motion.json`` for each movie
    (:class:`~ripple.core.depth_motion.DepthMotion`; the conventions are in the file)
    and ``summary.csv``.

    With ``template_scale.enabled``, the particles' size against the exposure is
    measured too, as one line for all the movies, and written to
    ``template_scale.json`` (:class:`~ripple.core.template_scale.TemplateScale`). The
    depth motion does not use it.

    Attributes
    ----------
    computational_config : ComputationalConfig
        Compute device. ``keep_movie_on_cpu: true`` streams frames to the GPU.
    movie_config : MovieConfig
        The movies' preparation, as in the alignment run (``movie_path`` is per movie).
    skip_movie_preparation : bool
        The alignment run's ``skip_movie_preparation``.
    grid_type : Literal["catmull_rom", "bspline"]
        Grid type of CSV deformation fields, which do not record it.
    output_eer_grouping : int | None
        EER frames per frame, as ``output_config.output_eer_grouping`` of the sum.
    dose_weighting : str
        The frame weights of the sum the particles were found on, as
        ``output_config.dose_weighting``. ``{stem}`` is replaced by the movie's stem,
        for one table per movie.
    movies : list[FrameWeightsMovie]
        The movies and their fields (or aligned stacks).
    particles_path : str
        Leopard-EM particle stack CSV.
    template_path : str
        The template the particles were found with.
    particle_overrides : dict[str, Any]
        Particle columns to set.
    preprocessing_filters : dict[str, Any]
        Leopard-EM's preprocessing filters, as in the search.
    selection : ParticleSelection
        Which particles to use.
    estimation : DepthMotionEstimation
        The fit's settings.
    template_scale : TemplateScaleEstimation
        The optional measurement of the particles' size against the exposure.
    output : DepthMotionOutput
        Where to write.
    """

    model_config: ClassVar = ConfigDict(arbitrary_types_allowed=True)
    computational_config: ComputationalConfig = ComputationalConfig(
        keep_movie_on_cpu=True
    )
    movie_config: MovieConfig
    skip_movie_preparation: bool = False
    grid_type: Literal["catmull_rom", "bspline"] = "catmull_rom"
    output_eer_grouping: PositiveInt | None = None
    dose_weighting: str = "gg"
    movies: list[FrameWeightsMovie] = Field(min_length=1)
    particles_path: str
    template_path: str
    particle_overrides: dict[str, Any] = Field(default_factory=dict)
    preprocessing_filters: dict[str, Any] = Field(
        default_factory=lambda: dict(DEFAULT_PREPROCESSING_FILTERS)
    )
    selection: ParticleSelection = ParticleSelection()
    estimation: DepthMotionEstimation = DepthMotionEstimation()
    template_scale: TemplateScaleEstimation = TemplateScaleEstimation()
    output: DepthMotionOutput

    def movie_dose_weighting(self, movie: FrameWeightsMovie) -> str:
        """The movie's ``dose_weighting``, checked."""
        return validate_dose_weighting(
            self.dose_weighting.replace("{stem}", movie.stem)
        )

    def aligned_frames(
        self, movie: FrameWeightsMovie
    ) -> tuple[torch.Tensor, MovieConfig]:
        """The movie's aligned frames (as recorded, not cropped), and their config."""
        if movie.aligned_movie_path is not None:
            if self.output_eer_grouping is not None:
                raise ValueError(
                    "output_eer_grouping needs a raw movie; an aligned stack already "
                    "has its frames"
                )
            config = self.movie_config
            frames = load_tensor_from_path(movie.aligned_movie_path, expected_ndim=3)
            frames = frames.to(torch.float32)
        else:
            assert movie.deformation_field_path is not None
            source = self.movie_config.model_copy(deep=True)
            source.movie_path = movie.movie_path
            resum = ResumManager(
                computational_config=self.computational_config,
                movie_config=source,
                output_config=OutputConfig(
                    output_eer_grouping=self.output_eer_grouping
                ),
                deformation_field_path=movie.deformation_field_path,
                grid_type=self.grid_type,
                skip_movie_preparation=self.skip_movie_preparation,
            )
            config = resum.output_movie_config()
            frames = resum.corrected_movie()
        return frames, config

    def movie_groups(  # pylint: disable=too-many-locals
        self, movie: FrameWeightsMovie, df: pd.DataFrame
    ) -> MovieGroups:
        """The movie's whitened frame groups, and its particles' template inputs.

        Parameters
        ----------
        movie : FrameWeightsMovie
            The movie.
        df : pd.DataFrame
            Its particles.

        Returns
        -------
        MovieGroups
        """
        # pylint: disable=import-outside-toplevel
        with keep_grad_mode():
            from leopard_em.utils.data_io import load_template_tensor

        device = self.computational_config.gpu_device
        frames, config = self.aligned_frames(movie)
        factor = config.super_resolution_factor
        _, pixel_size = fourier_crop_shape(
            (frames.shape[-2], frames.shape[-1]), config.pixel_size, factor
        )
        curves = FrameWeightCurves(
            self.movie_dose_weighting(movie),
            frames.shape[0],
            config.pre_exposure,
            config.fluence_per_frame,
            config.voltage,
            pixel_size,
        )
        bounds = group_bounds(
            frames.shape[0], self.estimation.group_exposure / config.fluence_per_frame
        )
        groups = weighted_group_sums(frames, curves, bounds, device, factor).cpu()
        del frames
        work = Path(self.output.output_dir) / "work"
        work.mkdir(parents=True, exist_ok=True)
        sum_path = work / f"{movie.stem}_sum.mrc"
        write_mrc_from_tensor(
            groups.sum(0), str(sum_path), overwrite=True, pixel_size=pixel_size
        )
        size = int(
            load_template_tensor(template_volume_path=self.template_path).shape[-1]
        )
        kwargs = leopard_backend_kwargs(
            df,
            str(sum_path),
            self.template_path,
            work / f"{movie.stem}_particles.csv",
            size,
            box=size,
            n_image=1,
            preprocessing_filters=self.preprocessing_filters,
            device=device,
        )
        whiten_frames(
            groups,
            radial_profile(kwargs["projective_filters"][0]),
            np.array([0.0, 1.0]),
            device,
        )
        defocus = (kwargs["defocus_u"] + kwargs["defocus_v"]) / 2
        return MovieGroups(
            groups=groups,
            curves=curves,
            bounds=bounds,
            exposure=config.pre_exposure + bounds * config.fluence_per_frame,
            kwargs=kwargs,
            positions=particle_positions(df),
            defocus=defocus.cpu().double().numpy(),
        )

    def estimate_movie(
        self, movie: FrameWeightsMovie, df: pd.DataFrame
    ) -> tuple[DepthMotion, dict[str, Any]]:
        """Fit one movie's depth-dependent motion.

        Parameters
        ----------
        movie : FrameWeightsMovie
            The movie.
        df : pd.DataFrame
            Its particles.

        Returns
        -------
        tuple[DepthMotion, dict[str, Any]]
            The motion, and the fit's per-particle diagnostics (with ``rows``, the
            particles used: those whose box is inside the image; and, if
            ``template_scale.enabled``, their ``scale_scores``).
        """
        est = self.estimation
        data = self.movie_groups(movie, df)
        maps, rows = correlation_maps(
            data.groups,
            data.kwargs,
            data.positions,
            data.kwargs["projective_filters"].shape[-2],
            data.curves.pixel_size,
            est.max_displacement,
            self.computational_config.gpu_device,
        )
        if len(rows) < est.min_particles:
            raise ValueError(
                f"{movie.stem}: {len(rows)} particles have their box inside the image, "
                f"fewer than min_particles ({est.min_particles})"
            )
        start, end = data.exposure[:-1], data.exposure[1:]
        middle = (start + end) / 2
        if len(middle) < 2:
            raise ValueError(
                f"{movie.stem}: one frame group; lower estimation.group_exposure"
            )
        knots = (
            np.asarray(est.knot_exposures, float)
            if est.knot_exposures is not None
            else exposure_knots(middle[0], middle[-1], est.n_knots, est.knot_ratio)
        )
        motion, details = fit_depth_motion(
            maps,
            data.defocus[rows],
            start,
            end,
            data.weight,
            knots,
            ridge=est.ridge,
            search_radius=est.search_radius,
            seed=est.seed,
        )
        details["rows"] = rows
        if self.template_scale.enabled:
            details["scale_scores"] = self._scale_scores(data, rows, motion, details)
        motion.provenance = {
            "program": "RIPPLE estimate_depth_motion",
            "movie": movie.stem,
            "pixel_size": data.curves.pixel_size,
            "dose_weighting": self.dose_weighting,
            "estimation": est.model_dump(),
            "defocus_sd": float(np.std(data.defocus[rows])),
        }
        if details["clamped"] > 0.001:
            warnings.warn(
                f"{movie.stem}: some displacements reached the fit's limit; raise "
                "estimation.max_displacement",
                stacklevel=2,
            )
        gain = motion.held_out["gain_percent"]
        if gain <= 2 * motion.held_out["gain_percent_se"]:
            warnings.warn(
                f"{movie.stem}: the fitted motion does not clearly raise the scores of "
                f"held-out particles ({gain:+.2f} %); it may be noise",
                stacklevel=2,
            )
        return motion, details

    def _scale_scores(
        self,
        data: MovieGroups,
        rows: np.ndarray,
        motion: DepthMotion,
        details: dict[str, Any],
    ) -> ScaleScores:
        """The particles' scores against the template's scale, at the fitted motion."""
        displacement = details["offset"][:, None] + motion.displacement(
            data.defocus[rows]
        )
        return scale_scores(
            data.groups,
            data.kwargs,
            data.positions,
            rows,
            displacement,
            motion.exposure,
            self.template_scale.scales,
            data.curves.pixel_size,
            self.computational_config.gpu_device,
        )

    def run(self) -> dict[str, DepthMotion]:
        """Fit every movie and write the outputs.

        Returns
        -------
        dict[str, DepthMotion]
            Each fitted movie's motion, by its stem. Movies with fewer than
            ``estimation.min_particles`` particles are skipped, with a warning.
        """
        self.output.check([movie.stem for movie in self.movies])
        for movie in self.movies:
            self.movie_dose_weighting(movie)
        df = load_particle_table(
            self.particles_path, self.particle_overrides, self.selection
        )
        claimed = np.zeros(len(df), dtype=bool)
        results: dict[str, DepthMotion] = {}
        scores: dict[str, ScaleScores] = {}
        summary = []
        for movie in self.movies:
            mask = movie.matches(df["micrograph_path"].to_numpy()) & ~claimed
            claimed |= mask
            if mask.sum() < self.estimation.min_particles:
                warnings.warn(
                    f"{movie.stem}: skipped, {int(mask.sum())} particles "
                    f"(min_particles is {self.estimation.min_particles})",
                    stacklevel=2,
                )
                continue
            t0 = time.time()
            motion, details = self.estimate_movie(
                movie, df[mask].reset_index(drop=True)
            )
            if self.template_scale.enabled:
                scores[movie.stem] = details["scale_scores"]
            motion.to_json(self.output.movie_path(movie.stem))
            results[movie.stem] = motion
            summary.append(
                {
                    "movie": movie.stem,
                    **motion.held_out,
                    "largest_tilt_degrees": float(motion.tilt_degrees.max()),
                    "seconds": round(time.time() - t0, 1),
                }
            )
        if not results:
            raise ValueError("no movie had enough particles")
        pd.DataFrame(summary).to_csv(self.output.summary_path, index=False)
        if self.template_scale.enabled:
            self._save_template_scale(scores)
        return results

    def _save_template_scale(self, scores: dict[str, ScaleScores]) -> TemplateScale:
        """Fit the data set's template scale, and write it."""
        scale, gains = fit_template_scale(scores, self.estimation.seed)
        scale.held_out["gain_percent_by_movie"] = {
            stem: float(100 * gain.mean()) for stem, gain in gains.items()
        }
        scale.provenance = {
            "program": "RIPPLE estimate_depth_motion",
            "template": Path(self.template_path).name,
            "dose_weighting": self.dose_weighting,
            "template_scale": self.template_scale.model_dump(),
        }
        largest = np.abs(scale.percent(scale.exposure_range)).max()
        if largest > self.template_scale.max_percent:
            warnings.warn(
                f"the template scale reaches {largest:.2f} %, beyond the scales tried; "
                "raise template_scale.max_percent",
                stacklevel=3,
            )
        scale.to_json(self.output.template_scale_path)
        return scale
