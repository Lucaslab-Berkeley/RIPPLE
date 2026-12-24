"""Configuration of the resum program's sums for a search over defocus planes."""

from __future__ import annotations

from pathlib import Path
from typing import Self

from pydantic import Field, model_validator
from teamtomo_basemodel import BaseModelTeamTomo


def _shares_path(output_path: str) -> Path:
    """``<name>_shares.csv`` next to `output_path`."""
    path = Path(output_path)
    return path.with_name(f"{path.stem}_shares.csv")


class DepthSumsConfig(BaseModelTeamTomo):
    """One dose-weighted sum per defocus plane, corrected for that plane's depth.

    Attributes
    ----------
    depth_motion_path : str
        The movie's ``<stem>_depth_motion.json`` from ``estimate_depth_motion``.
    defocus : float | None
        Absolute defocus the offsets are from, Angstroms: ``(defocus_u + defocus_v)
        / 2`` of the micrograph in the search. None uses the depth motion file's
        ``reference_defocus`` (the mean defocus of the particles it was fitted on).
    defocus_offsets : list[float]
        The planes, Angstroms from `defocus`: the search's relative defocus values.
    output_path : str
        ``sum.mrc`` writes ``sum_dz+0200.mrc`` and so on, one sum per plane, and
        ``sum_planes.csv`` with each file's absolute defocus, and ``sum_shares.csv``
        with each frame's share of the sum at every spatial frequency.
    """

    depth_motion_path: str
    defocus: float | None = None
    defocus_offsets: list[float] = Field(default=[0.0], min_length=1)
    output_path: str

    @model_validator(mode="after")  # type: ignore
    def _check_planes(self) -> Self:
        """Every plane needs its own file."""
        if len(set(self.plane_paths)) < len(self.defocus_offsets):
            raise ValueError("defocus_offsets must differ by at least 1 Angstrom")
        return self

    @property
    def plane_paths(self) -> list[Path]:
        """The sum of each plane."""
        path = Path(self.output_path)
        return [
            path.with_name(f"{path.stem}_dz{offset:+05.0f}{path.suffix}")
            for offset in self.defocus_offsets
        ]

    @property
    def table_path(self) -> Path:
        """The table of planes."""
        path = Path(self.output_path)
        return path.with_name(f"{path.stem}_planes.csv")

    @property
    def shares_path(self) -> Path:
        """The table of each frame's share of the sum."""
        return _shares_path(self.output_path)

    @property
    def output_paths(self) -> list[str]:
        """Every file written."""
        return [str(p) for p in (*self.plane_paths, self.table_path, self.shares_path)]


class GroupSumsConfig(BaseModelTeamTomo):
    """The dose-weighted sum, split into consecutive groups of frames.

    Each group has the weights its frames have in the whole sum, so the groups add up
    to it. A search can shift them itself, for any plane.

    Attributes
    ----------
    output_path : str
        MRC stack, one image per group; ``<name>_groups.csv`` next to it has each
        group's exposure and its share of the sum, and ``<name>_shares.csv`` each
        frame's share at every spatial frequency.
    group_exposure : float
        Exposure of each group, about, e-/A^2.
    """

    output_path: str
    group_exposure: float = Field(default=1.0, gt=0)

    @property
    def table_path(self) -> Path:
        """The table of groups."""
        path = Path(self.output_path)
        return path.with_name(f"{path.stem}_groups.csv")

    @property
    def shares_path(self) -> Path:
        """The table of each frame's share of the sum."""
        return _shares_path(self.output_path)

    @property
    def output_paths(self) -> list[str]:
        """Every file written."""
        return [self.output_path, str(self.table_path), str(self.shares_path)]
