"""End-to-end tests of EstimateDepthMotionManager on a specimen of known tilt (CPU)."""

# pylint: disable=redefined-outer-name

import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from synthetic_tilt import (
    DEFOCUS_U,
    DEFOCUS_V,
    FILTERS,
    FLUENCE_PER_FRAME,
    N_FRAMES,
    PIXEL,
    SIZE,
    T,
    paint_movie,
    particle_table,
    tilt_displacements,
    write_stack,
    write_template,
)
from torch_motion_correction import DeformationField

from ripple.core.depth_motion import DepthMotion
from ripple.core.frame_groups import correlation_maps
from ripple.core.particle_pieces import keep_grad_mode, particle_positions
from ripple.core.template_scale import TemplateScale
from ripple.managers import EstimateDepthMotionManager
from ripple.managers.particle_inputs import leopard_backend_kwargs

# leopard-em before 1.3.1 does not import with torch-motion-correction 0.6
with keep_grad_mode():
    pytest.importorskip("leopard_em.pydantic_models.config", exc_type=ImportError)

EXPOSURE = FLUENCE_PER_FRAME * (np.arange(N_FRAMES) + 0.5)
# the specimen turns by 0.6 degrees towards +x and 0.25 degrees towards -y, and drifts
TURN = 1 - np.exp(-EXPOSURE / 10)
ANGLES = np.radians(np.stack([-0.25 * TURN, 0.6 * TURN], 1))
DRIFT = np.stack([1.0 * TURN, -0.6 * TURN], 1)


@pytest.fixture(scope="module")
def movies(tmp_path_factory):
    """Aligned movies of a tilting and of a still specimen, with their particles."""
    tmp = tmp_path_factory.mktemp("tilt")
    write_template(tmp / "template.mrc")
    tables = []
    for seed, name in enumerate(("tilting", "still")):
        df = particle_table(tmp / f"{name}_sum.mrc", tmp / "template.mrc", seed)
        still = np.zeros((N_FRAMES, 2))
        displacement = (
            tilt_displacements(ANGLES, df.relative_defocus, DRIFT)
            if name == "tilting"
            else tilt_displacements(still, df.relative_defocus, still)
        )
        gen = torch.Generator().manual_seed(seed)
        frames = torch.randn(N_FRAMES, SIZE, SIZE, generator=gen)
        paint_movie(frames, df, [tmp / "template.mrc"], displacement, 0.16, tmp)
        write_stack(tmp / f"{name}.mrc", frames)
        tables.append(df)
    pd.concat(tables, ignore_index=True).to_csv(tmp / "particles.csv")
    return tmp


def _config(tmp, out, names=("tilting",), **changes):
    return {
        "computational_config": {"gpu_id": "cpu"},
        "movie_config": {
            "pixel_size": PIXEL,
            "fluence": N_FRAMES * FLUENCE_PER_FRAME,
            "fluence_per_frame": FLUENCE_PER_FRAME,
            "voltage": 300.0,
        },
        "movies": [{"aligned_movie_path": str(tmp / f"{name}.mrc")} for name in names],
        "particles_path": str(tmp / "particles.csv"),
        "template_path": str(tmp / "template.mrc"),
        "estimation": {"n_knots": 5},
        "output": {"output_dir": str(out), "allow_file_overwrite": True},
        **changes,
    }


def _centred(curve, weight):
    return curve - (weight[:, None] * curve).sum(0)


def test_known_tilt_is_recovered_and_none_is_found_when_still(movies, tmp_path):
    manager = EstimateDepthMotionManager(
        **_config(movies, tmp_path, ("tilting", "still"))
    )
    with pytest.warns(UserWarning, match="still: the fitted motion does not clearly"):
        results = manager.run()
    motion = DepthMotion.from_json(tmp_path / "tilting_depth_motion.json")
    assert np.array_equal(motion.gradient, results["tilting"].gradient)
    assert np.allclose(motion.exposure, EXPOSURE)
    w = motion.weight
    assert np.isclose(w.sum(), 1) and np.all(np.diff(w) < 0)  # early frames count more

    def rms(curve):
        return float(np.sqrt((w[:, None] * curve**2).sum()))

    # sign, (y, x) order and size of the tilt
    gradient = _centred(np.tan(ANGLES), w)
    assert rms(motion.gradient - gradient) < 0.12 * rms(gradient)
    # the drift is that of a particle at the reference defocus
    depth = motion.reference_defocus - (DEFOCUS_U + DEFOCUS_V) / 2
    shift = _centred(DRIFT + depth * np.tan(ANGLES), w)
    assert rms(motion.shift - shift) < 0.15
    turned = np.degrees(np.arctan(np.linalg.norm(np.tan(ANGLES[-1] - ANGLES[0]))))
    assert abs(motion.tilt_degrees[-1] - turned) < 0.15 * turned
    assert motion.held_out["gain_percent"] > 4 * motion.held_out["gain_percent_se"]
    assert motion.held_out["gradient_agreement_of_halves"] > 0.9

    still = results["still"]
    assert rms(still.gradient) < 0.12 * rms(gradient)
    assert rms(still.shift) < 0.15
    assert abs(still.held_out["gain_percent"]) < 1

    # the template scale is an option, off by default
    assert not (tmp_path / "template_scale.json").exists()
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert summary["movie"].tolist() == ["tilting", "still"]
    assert summary["particles"][0] == motion.held_out["particles"]


def test_movie_and_field_give_the_same_fit_as_aligned_frames(movies, tmp_path):
    """A raw movie with a saved field is warped as in a resum, then fitted alike."""
    field = DeformationField(torch.zeros(2, 2, 2, 2), grid_type="catmull_rom")
    field.to_hdf5(tmp_path / "field.h5")
    selection = {"max_particles": 60}
    aligned = EstimateDepthMotionManager(
        **_config(movies, tmp_path / "a", selection=selection)
    ).run()["tilting"]
    movie = {
        "movie_path": str(movies / "tilting.mrc"),
        "deformation_field_path": str(tmp_path / "field.h5"),
    }
    config = _config(movies, tmp_path / "b", selection=selection, movies=[movie])
    raw = EstimateDepthMotionManager(**config, skip_movie_preparation=True).run()
    assert np.allclose(raw["tilting"].gradient, aligned.gradient, atol=2e-5)


def test_maps_peak_where_a_particle_is_drawn(movies, tmp_path):
    """Displacements are where the particle is, (y, x), in Angstroms."""
    df = particle_table(tmp_path / "x_sum.mrc", movies / "template.mrc").iloc[:4]
    frames = 1e-3 * torch.randn(2, SIZE, SIZE, generator=torch.Generator())
    where = np.array([[[3.0, -5.0], [-1.5, 2.25]]]).repeat(4, 0)
    template = movies / "template.mrc"
    paint_movie(frames, df, [template], where, 0.2, tmp_path)
    kwargs = leopard_backend_kwargs(
        df, str(tmp_path / "noise_sum.mrc"), str(template), tmp_path / "p.csv", T, T, 1,
        FILTERS, torch.device("cpu"),
    )  # fmt: skip
    maps, rows = correlation_maps(
        frames, kwargs, particle_positions(df), T, PIXEL, 8.0, "cpu"
    )
    assert rows.tolist() == [0, 1, 2, 3]
    for i in range(4):
        _, grad, hess = maps.evaluate(np.array([i]), where[:1])
        newton = -np.linalg.solve(hess[0], grad[0][..., None])[..., 0]
        assert np.abs(newton).max() < 0.05
        for g in range(2):
            shape = maps.values.shape[2:]
            best = np.array(np.unravel_index(maps.values[i, g].argmax(), shape))
            peak = (best - shape[0] // 2) * maps.spacing
            assert np.abs(peak - where[0, g]).max() <= maps.spacing


def test_growing_particles_give_a_falling_scale(movies, tmp_path):
    """Particles that are magnified by 3 % in all during the exposure."""
    size = np.linspace(0.985, 1.015, N_FRAMES)
    templates = [tmp_path / f"t{f}.mrc" for f in range(N_FRAMES)]
    for path, factor in zip(templates, size, strict=True):
        write_template(path, factor)
    df = particle_table(tmp_path / "grow_sum.mrc", movies / "template.mrc", 4)
    frames = torch.randn(N_FRAMES, SIZE, SIZE, generator=torch.Generator())
    still = np.zeros((len(df), N_FRAMES, 2))
    paint_movie(frames, df, templates, still, 0.25, tmp_path)
    write_stack(tmp_path / "grow.mrc", frames)
    df.to_csv(tmp_path / "particles.csv")
    config = _config(
        tmp_path, tmp_path / "out", ("grow",),
        template_path=str(movies / "template.mrc"),
        template_scale={"enabled": True, "max_percent": 4.0, "step_percent": 0.5},
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # there is no depth motion to find
        EstimateDepthMotionManager(**config).run()
    scale = TemplateScale.from_json(tmp_path / "out" / "template_scale.json")
    # an image that is `size` times larger is the projection at r / size
    truth = 100 * (1 / size - 1)
    slope = np.polyfit(EXPOSURE, truth, 1)[0]
    assert slope < 0
    assert abs(scale.slope - slope) < max(4 * scale.held_out["slope_se"], 0.15 * -slope)
    assert np.abs(scale.percent(EXPOSURE) - truth)[:6].max() < 0.5
    assert scale.held_out["gain_percent"] > 3 * scale.held_out["gain_percent_se"]
    assert scale.held_out["left_out"] == "particles"


def test_existing_outputs_and_unusable_inputs_are_refused(movies, tmp_path):
    config = _config(movies, tmp_path)
    (tmp_path / "tilting_depth_motion.json").write_text("{}")
    config["output"]["allow_file_overwrite"] = False
    with pytest.raises(ValueError, match="allow_file_overwrite"):
        EstimateDepthMotionManager(**config).run()
    with pytest.raises(ValueError, match="increasing"):
        EstimateDepthMotionManager(
            **_config(movies, tmp_path, estimation={"knot_exposures": [1.0, 1.0]})
        )
    config = _config(movies, tmp_path / "few", selection={"max_particles": 10})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="no movie had enough particles"):
            EstimateDepthMotionManager(**config).run()
    config = _config(movies, tmp_path / "grouping", output_eer_grouping=4)
    with pytest.raises(ValueError, match="needs a raw movie"):
        EstimateDepthMotionManager(**config).run()
