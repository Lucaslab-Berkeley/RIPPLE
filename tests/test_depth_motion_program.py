"""Tests for programs/depth_motion (movie discovery and the example config)."""

import importlib.util
from pathlib import Path

import yaml

from ripple.managers import EstimateDepthMotionManager

PROGRAMS_DIR = Path(__file__).resolve().parents[1] / "programs" / "depth_motion"


def test_movies_from_directory_pairs_movies_with_fields(tmp_path, capsys):
    path = PROGRAMS_DIR / "run_estimate_depth_motion.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    for name in ("a.tif", "b.EER", "c.mrc", "notes.txt", "a_field.h5", "b_field.h5"):
        (tmp_path / name).write_text("")
    found = script.movies_from_directory(str(tmp_path), str(tmp_path / "field.h5"))
    assert [m.stem for m in found] == ["a", "b"]
    assert found[0].deformation_field_path == str(tmp_path / "a_field.h5")
    assert "Skipping c.mrc" in capsys.readouterr().out


def test_example_config_has_the_defaults():
    path = PROGRAMS_DIR / "estimate_depth_motion_example_config.yaml"
    manager = EstimateDepthMotionManager(**yaml.safe_load(path.read_text()))
    defaults = type(manager.estimation)()
    assert manager.estimation == defaults
    assert manager.dose_weighting == "gg" and manager.output_eer_grouping is None
