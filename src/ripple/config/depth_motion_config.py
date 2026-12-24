"""Configuration of the depth-dependent motion estimator (estimate_depth_motion)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Self

import numpy as np
from pydantic import Field, model_validator
from teamtomo_basemodel import BaseModelTeamTomo


class DepthMotionEstimation(BaseModelTeamTomo):
    """Settings of the depth-dependent motion fit.

    Attributes
    ----------
    group_exposure : float
        The frames are summed in groups of about this exposure, e-/A^2, before the
        fit. Motion within a group is not seen.
    n_knots : int
        Knots of the natural cubic splines of exposure that the shift and the depth
        gradient follow.
    knot_ratio : float
        Each interval between knots is this many times the one before, so the knots
        are denser early, where the motion is fast. 1 gives even knots.
    knot_exposures : list[float] | None
        Explicit knots, e-/A^2, instead of ``n_knots`` and ``knot_ratio``.
    max_displacement : float
        Largest displacement of a particle in any group that the fit can follow, A.
    search_radius : float
        How far a particle may be from its position in the table, A.
    ridge : float
        Shrinkage of the curves towards zero, as a fraction of the data's median
        curvature per group: 0.05 shrinks a well determined curve by about 5 %.
    min_particles : int
        Movies with fewer particles are skipped.
    seed : int
        Seed of the random halves of the held-out check.
    """

    group_exposure: float = Field(default=1.0, gt=0)
    n_knots: int = Field(default=9, ge=2)
    knot_ratio: float = Field(default=1.5, gt=0)
    knot_exposures: list[float] | None = None
    max_displacement: float = Field(default=15.0, gt=0)
    search_radius: float = Field(default=2.0, gt=0)
    ridge: float = Field(default=0.05, ge=0)
    min_particles: int = Field(default=20, ge=4)
    seed: int = 0

    @model_validator(mode="after")  # type: ignore
    def _check_knots(self) -> Self:
        """Explicit knots must increase."""
        knots = self.knot_exposures
        if knots is not None and (len(knots) < 2 or np.min(np.diff(knots)) <= 0):
            raise ValueError("knot_exposures needs at least 2 increasing values")
        return self


class TemplateScaleEstimation(BaseModelTeamTomo):
    """The optional measurement of the particles' size against the exposure.

    Attributes
    ----------
    enabled : bool
        Measure it (off by default). One line in exposure is fitted to every movie's
        particles together (:mod:`ripple.core.template_scale`).
    max_percent : float
        Largest scale tried, either way, percent.
    step_percent : float
        Step between the scales tried, percent; the scores are interpolated between
        them.
    """

    enabled: bool = False
    max_percent: float = Field(default=2.5, gt=0, lt=20)
    step_percent: float = Field(default=0.25, gt=0)

    @property
    def scales(self) -> np.ndarray:
        """The scales tried, percent; zero is one of them."""
        steps = max(2, round(self.max_percent / self.step_percent))
        return np.linspace(-1, 1, 2 * steps + 1) * self.max_percent


class DepthMotionOutput(BaseModelTeamTomo):
    """Where the estimator writes.

    Attributes
    ----------
    output_dir : str
        Directory for every output: ``<movie stem>_depth_motion.json`` for each movie
        and ``summary.csv``, one line per movie; with ``template_scale.enabled``,
        ``template_scale.json`` for all of them.
    allow_file_overwrite : bool
        Allow replacing existing outputs.
    """

    output_dir: str
    allow_file_overwrite: bool = False

    def movie_path(self, stem: str) -> Path:
        """The depth motion file of the movie `stem`."""
        return Path(self.output_dir) / f"{stem}_depth_motion.json"

    @property
    def summary_path(self) -> Path:
        """The table of every movie's fit."""
        return Path(self.output_dir) / "summary.csv"

    @property
    def template_scale_path(self) -> Path:
        """The data set's template scale."""
        return Path(self.output_dir) / "template_scale.json"

    def check(self, stems: list[str]) -> None:
        """Create the directory; refuse existing outputs unless overwriting."""
        os.makedirs(self.output_dir, exist_ok=True)
        if not os.access(self.output_dir, os.W_OK):
            raise ValueError(f"cannot write to {self.output_dir}")
        if not self.allow_file_overwrite:
            paths = [self.movie_path(stem) for stem in stems]
            paths += [self.summary_path, self.template_scale_path]
            existing = [str(p) for p in paths if p.exists()]
            if existing:
                raise ValueError(
                    f"outputs exist and allow_file_overwrite is false: {existing}"
                )
