"""Inputs shared by the programs that score particles on a movie's frames.

The particles come from a Leopard-EM particle table, and the template side of their
correlations (pose, defocus, CTF, whitening) from Leopard-EM itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mrcfile
import pandas as pd
import torch

from ripple.core.particle_pieces import keep_grad_mode

if TYPE_CHECKING:
    from pathlib import Path

    from ripple.config.frame_weights_config import ParticleSelection


def load_particle_table(
    path: str, overrides: dict[str, Any], selection: ParticleSelection
) -> pd.DataFrame:
    """A particle stack CSV, with columns overridden and the selection made.

    Parameters
    ----------
    path : str
        Leopard-EM particle stack CSV.
    overrides : dict[str, Any]
        Columns to set, and their values.
    selection : ParticleSelection
        Which particles to keep.

    Returns
    -------
    pd.DataFrame
        The particles, renumbered from 0.
    """
    df = pd.read_csv(path, index_col=0)
    for column, value in overrides.items():
        df[column] = value
    if selection.score_column is not None:
        if selection.score_column not in df.columns:
            raise ValueError(f"no column {selection.score_column!r} in the particles")
        if selection.min_score is not None:
            df = df[df[selection.score_column] >= selection.min_score]
        df = df.sort_values(selection.score_column, ascending=False, kind="stable")
    if selection.max_particles is not None:
        df = df.iloc[: selection.max_particles]
    return df.reset_index(drop=True)


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
def leopard_backend_kwargs(
    df: pd.DataFrame,
    micrograph: str,
    template_path: str,
    work_csv: Path,
    template_size: int,
    box: int,
    n_image: int,
    preprocessing_filters: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Leopard-EM's backend inputs for one micrograph's particles.

    The per-particle inputs (pose, defocus, CTF settings, magnification) come from
    Leopard-EM's particle stack for every particle. The image-side inputs (the
    template-side whitening filter, which is the same for every particle of a
    micrograph, and the whitened particle boxes, which are only used to check the
    pieces) come from Leopard-EM for the first `n_image` particles only, as
    Leopard-EM computes the micrograph's filter once per particle.

    Parameters
    ----------
    df : pd.DataFrame
        The micrograph's particles.
    micrograph : str
        Path of the image that sets the whitening filter.
    template_path : str
        The template volume.
    work_csv : Path
        Where to write the particle stack that Leopard-EM reads.
    template_size : int
        Template box size (square).
    box : int
        Extracted box size (square).
    n_image : int
        Particles with image-side inputs.
    preprocessing_filters : dict[str, Any]
        Leopard-EM's ``PreprocessingFilters``.
    device : torch.device
        Device of the inputs.

    Returns
    -------
    dict[str, Any]
        The backend's keyword arguments.
    """
    # pylint: disable=import-outside-toplevel
    with keep_grad_mode():
        from leopard_em.pydantic_models.config import PreprocessingFilters
        from leopard_em.pydantic_models.data_structures import ParticleStackCSV
        from leopard_em.utils.backend_setup import (
            setup_particle_backend_kwargs,
            setup_static_particle_kwargs,
        )
        from leopard_em.utils.data_io import load_template_tensor

    d = df.copy()
    d["micrograph_path"] = micrograph
    d["template_path"] = template_path

    def stack_of(rows: pd.DataFrame, path: Path) -> Any:
        rows.to_csv(path)
        return ParticleStackCSV(
            df_path=str(path),
            extracted_box_size=(box, box),
            original_template_size=(template_size, template_size),
        )

    stack = stack_of(d, work_csv)
    image_stack = stack_of(
        d.iloc[:n_image], work_csv.with_name(f"{work_csv.stem}_first.csv")
    )
    template = load_template_tensor(template_volume_path=template_path).to(device)
    with mrcfile.open(micrograph, permissive=True) as mrc:
        shape = mrc.data.shape[-2:]
    zeros = torch.zeros(1, *shape, device=device)
    offsets = {
        "euler_angle_offsets": torch.zeros(1, 3, device=device),
        "defocus_offsets": torch.zeros(1, device=device),
        "pixel_size_offsets": torch.zeros(1, device=device),
    }
    with torch.no_grad():
        kwargs = setup_static_particle_kwargs(
            particle_stack=stack,
            template=template,
            euler_angles=stack.get_euler_angles(True).to(device),
            device_list=[device],
            mean_stack=zeros,
            std_stack=zeros + 1,
            particle_indices=[pd.RangeIndex(len(d))],
            **offsets,
        )
        first = setup_particle_backend_kwargs(
            particle_stack=image_stack,
            template=template,
            preprocessing_filters=PreprocessingFilters(**preprocessing_filters),
            euler_angles=image_stack.get_euler_angles(True).to(device),
            apply_global_filtering=True,
            device_list=[device],
            mean_stack=zeros,
            std_stack=zeros + 1,
            particle_indices=[pd.RangeIndex(n_image)],
            **offsets,
        )
    filt = first["projective_filters"][0]
    kwargs["projective_filters"] = filt[None].expand(len(d), *filt.shape)
    kwargs["template_dft"] = first["template_dft"]
    kwargs["particle_stack_dft"] = first["particle_stack_dft"]
    return dict(kwargs)
