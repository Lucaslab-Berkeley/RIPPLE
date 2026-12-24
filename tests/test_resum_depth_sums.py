"""Tests of the resum program's sums per defocus plane and per frame group (CPU)."""

import importlib.util
from pathlib import Path

import mrcfile
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch_motion_correction import DeformationField

from ripple.core.depth_motion import DepthMotion, exposure_knots, natural_spline_matrix
from ripple.core.frame_groups import FrameWeightCurves, depth_corrected_sums
from ripple.core.generate_image import generate_dose_weighted_image
from ripple.managers import ResumManager

PROGRAMS_DIR = Path(__file__).resolve().parents[1] / "programs"
N_FRAMES, H, W, PIXEL, PER_FRAME = 8, 64, 80, 2.0, 5.0
EDGES = PER_FRAME * np.arange(N_FRAMES + 1)
MIDDLE = (EDGES[:-1] + EDGES[1:]) / 2


def _motion():
    knots = exposure_knots(MIDDLE[0], MIDDLE[-1], 4)
    knot_shift = np.stack([knots, -knots], 1) / 20
    knot_gradient = np.stack([-knots, 2 * knots], 1) / 5000
    weight = FrameWeightCurves("gg", N_FRAMES, 0.0, PER_FRAME, 300.0, PIXEL)
    spline, w = natural_spline_matrix(knots, MIDDLE), weight.band_shares()
    knot_shift -= w @ spline @ knot_shift
    knot_gradient -= w @ spline @ knot_gradient
    return DepthMotion(
        EDGES[:-1], EDGES[1:], spline @ knot_shift, spline @ knot_gradient, w, 9000.0,
        knots, knot_shift, knot_gradient,
    )  # fmt: skip


def _moved(image, displacement):
    """`image` with its content at p moved to p + displacement (A), periodically."""
    ky, kx = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None]
    dy, dx = np.asarray(displacement) / PIXEL
    phase = np.exp(-2j * np.pi * (ky * dy + kx * dx))
    return np.fft.irfft2(np.fft.rfft2(image) * phase, s=(H, W)).astype(np.float32)


def _specimen():
    """A smooth image (no power at the Nyquist frequency, where shifts are lossy)."""
    f = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None])
    noise = np.fft.rfft2(np.random.default_rng(0).normal(size=(H, W)))
    return np.fft.irfft2(noise * np.exp(-((f / 0.2) ** 4)), s=(H, W))


@pytest.fixture
def movie(tmp_path):
    """A movie of an image at defocus 9400 A in a tilting specimen, with its field."""
    motion = _motion()
    motion.to_json(tmp_path / "m_depth_motion.json")
    u = motion.shift + 400.0 * motion.gradient
    image = _specimen()
    frames = np.stack([_moved(image, u[f]) for f in range(N_FRAMES)])
    with mrcfile.new(str(tmp_path / "m.mrc")) as mrc:
        mrc.set_data(frames)
    field = DeformationField(torch.zeros(2, 2, 2, 2), grid_type="catmull_rom")
    field.to_hdf5(tmp_path / "m_field.h5")
    return tmp_path, image


def _config(tmp, **changes):
    return {
        "computational_config": {"gpu_id": "cpu"},
        "movie_config": {
            "movie_path": str(tmp / "m.mrc"),
            "pixel_size": PIXEL,
            "fluence": N_FRAMES * PER_FRAME,
            "fluence_per_frame": PER_FRAME,
        },
        "output_config": {"allow_file_overwrite": False},
        "deformation_field_path": str(tmp / "m_field.h5"),
        "skip_movie_preparation": True,
        **changes,
    }


def _planes(tmp, **changes):
    return {
        "depth_motion_path": str(tmp / "m_depth_motion.json"),
        "defocus": 9200.0,
        "defocus_offsets": [-600, 200],
        "output_path": str(tmp / "sum.mrc"),
        **changes,
    }


def test_the_plane_at_the_images_depth_undoes_its_motion(movie):
    tmp, image = movie
    still = torch.as_tensor(np.stack([image] * N_FRAMES), dtype=torch.float32)
    target = generate_dose_weighted_image(still, PIXEL, 0.0, PER_FRAME, 300.0).numpy()
    config = _config(tmp, depth_sums=_planes(tmp))
    config["output_config"]["dw_sum_output_path"] = str(tmp / "plain.mrc")
    ResumManager(**config).run()
    table = pd.read_csv(tmp / "sum_planes.csv")
    assert table["file"].tolist() == ["sum_dz-0600.mrc", "sum_dz+0200.mrc"]
    assert table["defocus"].tolist() == [8600.0, 9400.0]

    def error(name):
        with mrcfile.open(tmp / name) as mrc:
            assert np.isclose(mrc.voxel_size.x, PIXEL)
            return float(np.std(mrc.data - target) / np.std(target))

    assert error("sum_dz+0200.mrc") < 0.01
    assert error("plain.mrc") > 0.05
    assert error("sum_dz-0600.mrc") > error("plain.mrc")  # further from its depth


def test_no_displacement_gives_the_dose_weighted_sum():
    frames = torch.randn(N_FRAMES, H, W, generator=torch.Generator().manual_seed(1))
    curves = FrameWeightCurves("gg", N_FRAMES, 0.0, PER_FRAME, 300.0, PIXEL)
    sums = depth_corrected_sums(frames, curves, np.zeros((2, N_FRAMES, 2)), "cpu")
    total = generate_dose_weighted_image(frames, PIXEL, 0.0, PER_FRAME, 300.0)
    assert torch.allclose(sums, total.expand(2, -1, -1), atol=2e-4)
    with pytest.raises(ValueError, match="frames"):
        depth_corrected_sums(frames, curves, np.zeros((2, 3, 2)), "cpu")


def test_group_sums_add_up_to_the_dose_weighted_sum(movie):
    tmp, _ = movie
    config = _config(
        tmp, group_sums={"output_path": str(tmp / "g.mrc"), "group_exposure": 10.0}
    )
    config["output_config"]["dw_sum_output_path"] = str(tmp / "plain.mrc")
    ResumManager(**config).run()
    groups, plain = mrcfile.read(tmp / "g.mrc"), mrcfile.read(tmp / "plain.mrc")
    assert groups.shape == (4, H, W)
    assert np.allclose(groups.sum(0), plain, atol=2e-4 * np.abs(plain).max())
    table = pd.read_csv(tmp / "g_groups.csv")
    assert table["exposure_end"].tolist() == [10.0, 20.0, 30.0, 40.0]
    assert np.isclose(table["weight"].sum(), 1)


def test_other_exposures_and_existing_files_are_refused(movie):
    tmp, _ = movie
    config = _config(tmp, depth_sums=_planes(tmp))
    config["movie_config"]["pre_exposure"] = 20.0
    with pytest.raises(ValueError, match="outside the depth motion's"):
        ResumManager(**config).run()
    (tmp / "sum_dz+0200.mrc").write_text("")
    with pytest.raises(ValueError, match="already exists"):
        ResumManager(**_config(tmp, depth_sums=_planes(tmp))).run()
    with pytest.raises(ValueError, match="differ by at least"):
        ResumManager(
            **_config(tmp, depth_sums=_planes(tmp, defocus_offsets=[0.0, 0.2]))
        )


def test_directory_mode_finds_each_movies_depth_motion(movie, capsys):
    tmp, _ = movie
    path = PROGRAMS_DIR / "align_movie" / "run_resum.py"
    spec = importlib.util.spec_from_file_location("run_resum", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    movies = tmp / "movies"
    movies.mkdir()
    for stem in ("m", "n"):
        (movies / f"{stem}.mrc").symlink_to(tmp / "m.mrc")
    (tmp / "n_field.h5").symlink_to(tmp / "m_field.h5")
    planes = _planes(
        tmp, defocus=None, depth_motion_path=str(tmp / "depth_motion.json")
    )
    config = _config(tmp, depth_sums=planes)
    config["deformation_field_path"] = str(tmp / "field.h5")
    script.resum_directory(ResumManager(**config), str(movies))
    assert pd.read_csv(tmp / "m_sum_planes.csv")["defocus"].tolist() == [8400, 9200]
    assert "n.mrc: no depth motion" in capsys.readouterr().out


def test_example_config_blocks_parse(movie):
    """The commented examples in the config are valid once uncommented."""
    path = PROGRAMS_DIR / "align_movie" / "resum_example_config.yaml"
    text = path.read_text()
    assert yaml.safe_load(text)["depth_sums"] is None
    block = text[text.index("# depth_sums:") :].replace("group_sums: null\n", "")
    lines = [x[2:] for x in block.splitlines() if x.startswith(("# d", "# g", "#   "))]
    extra = yaml.safe_load("\n".join(lines))
    manager = ResumManager(**_config(movie[0], **extra))
    assert manager.depth_sums is not None and manager.group_sums is not None
    assert manager.depth_sums.plane_paths[0].name == "depth_sum_dz-0400.mrc"
