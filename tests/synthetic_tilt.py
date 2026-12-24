"""A synthetic movie of particles at known depths in a specimen that tilts.

The geometry is written out here from first principles, without RIPPLE's depth motion
code: a particle at depth ``z`` above the tilt axis moves sideways by ``z tan(angle)``.
"""

import math
from pathlib import Path

import mrcfile
import numpy as np
import pandas as pd
import torch

from ripple.core.particle_pieces import (
    particle_template_filter,
    rfft_grid_bins,
    template_projections,
)
from ripple.managers.particle_inputs import leopard_backend_kwargs

PIXEL = 2.0
N_FRAMES, SIZE, T = 12, 1024, 48
FLUENCE_PER_FRAME = 4.0
DEFOCUS_U, DEFOCUS_V = 650.0, 550.0  # Angstroms; the mean is 600
FILTERS = {
    "whitening_filter": {"enabled": True, "do_power_spectrum": True, "max_freq": 1.0}
}


def write_template(path: Path, scale: float = 1.0) -> None:
    """Narrow Gaussians at random points of a ball, enlarged `scale` times."""
    rng = np.random.default_rng(3)
    g = np.mgrid[:T, :T, :T].astype(np.float32) - T / 2
    vol = np.zeros((T, T, T), np.float32)
    atoms = rng.normal(0, T / 7, (400, 3))
    atoms = atoms[np.linalg.norm(atoms, axis=1) < T / 2.8] * scale
    for z, y, x in atoms:
        r2 = (g[0] - z) ** 2 + (g[1] - y) ** 2 + (g[2] - x) ** 2
        vol += np.exp(-r2 / (2 * scale**2))
    with mrcfile.new(str(path), overwrite=True) as mrc:
        mrc.set_data(vol)
        mrc.voxel_size = PIXEL


def particle_table(micrograph: Path, template: Path, seed: int = 0) -> pd.DataFrame:
    """Particles on a grid, with random poses and depths, as refine_template writes."""
    rng = np.random.default_rng(seed)
    step = range(24, SIZE - T - 24, 84)
    pos = np.array([(y, x) for y in step for x in step])
    n = len(pos)
    angles = rng.uniform([0, 0, 0], [360, 180, 360], (n, 3))
    df = pd.DataFrame(
        {
            "particle_index": np.arange(n),
            "mip": 10.0,
            "scaled_mip": np.linspace(12, 8, n),
            "correlation_mean": 0.0,
            "correlation_variance": 1.0,
            "total_correlations": 1,
            "pos_y": pos[:, 0],
            "pos_x": pos[:, 1],
            "pos_y_img": pos[:, 0] + T // 2,
            "pos_x_img": pos[:, 1] + T // 2,
            "pos_y_img_angstrom": (pos[:, 0] + T // 2) * PIXEL,
            "pos_x_img_angstrom": (pos[:, 1] + T // 2) * PIXEL,
            "phi": angles[:, 0],
            "theta": angles[:, 1],
            "psi": angles[:, 2],
            "relative_defocus": rng.uniform(-500, 500, n),
        }
    )
    for col in [c for c in df.columns if c[:3] in ("mip", "sca", "pos", "phi", "the")]:
        df[f"refined_{col}"] = df[col]
    df["refined_psi"] = df["psi"]
    df["refined_relative_defocus"] = df["relative_defocus"]
    constants = {
        "defocus_u": DEFOCUS_U,
        "defocus_v": DEFOCUS_V,
        "astigmatism_angle": 10.0,
        "pixel_size": PIXEL,
        "refined_pixel_size": PIXEL,
        "voltage": 300.0,
        "spherical_aberration": 2.7,
        "amplitude_contrast_ratio": 0.07,
        "phase_shift": 0.0,
        "ctf_B_factor": 0.0,
        "micrograph_path": str(micrograph),
        "template_path": str(template),
        "even_zernikes": np.nan,
        "odd_zernikes": np.nan,
        "mag_matrix": np.nan,
    }
    for name, value in constants.items():
        df[name] = value
    paths = ("mip", "scaled_mip", "psi", "theta", "phi", "defocus")
    for name in (*paths, "correlation_average", "correlation_variance"):
        df[f"{name}_path"] = "unused.mrc"
    return df


def tilt_displacements(
    angles_yx: np.ndarray, depth: np.ndarray, drift: np.ndarray
) -> np.ndarray:
    """``(n, f, 2)`` displacement (y, x) in Angstroms of particles at `depth`.

    `angles_yx` is ``(f, 2)``: how far, in radians, the specimen has turned towards +y
    and +x in each frame. `drift` ``(f, 2)`` moves every depth alike.
    """
    return drift[None] + np.asarray(depth)[:, None, None] * np.tan(angles_yx)[None]


def paint_movie(
    frames: torch.Tensor,
    df: pd.DataFrame,
    templates: list[Path],
    displacement: np.ndarray,
    amplitude: float,
    work: Path,
) -> None:
    """Add every particle to white-noise `frames`, displaced in each frame.

    `templates` has one template, or one per frame.
    """
    sum_path = work / "noise_sum.mrc"
    with mrcfile.new(str(sum_path), overwrite=True) as mrc:
        mrc.set_data(frames.sum(0).numpy())
        mrc.voxel_size = PIXEL
    kwargs = [
        leopard_backend_kwargs(
            df, str(sum_path), str(t), work / "p.csv", T, T, 1, FILTERS, frames.device
        )
        for t in templates
    ]
    _, _, ky, kx = rfft_grid_bins(T, np.array([0.0, 1.0]))
    for i in range(len(df)):
        filt, rot = particle_template_filter(kwargs[0], i, "cpu")
        dft = torch.cat([template_projections(kw, rot, filt, T) for kw in kwargs])
        still = torch.fft.irfftn(dft[0], s=(T, T))
        d = torch.as_tensor(displacement[i] / PIXEL, dtype=torch.float32)
        # moving an image by +d multiplies its transform by exp(-2 pi i k.d)
        turns = ky[None, :, None] * d[:, 0, None, None] + kx * d[:, 1, None, None]
        image = torch.fft.irfftn(
            dft * torch.exp(-2j * math.pi * turns / T), s=(T, T), dim=(-2, -1)
        )
        y, x = int(df.pos_y[i]), int(df.pos_x[i])
        frames[:, y : y + T, x : x + T] += image * (amplitude / still.std())


def write_stack(path: Path, frames: torch.Tensor) -> None:
    """Write frames as an MRC stack."""
    with mrcfile.new(str(path), overwrite=True) as mrc:
        mrc.set_data(frames.numpy().astype(np.float32))
        mrc.voxel_size = PIXEL
