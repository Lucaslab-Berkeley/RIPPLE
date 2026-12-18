"""Tests for ripple.core.frame_weight_table and run_write_template_envelope."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from ripple.config.frame_weights_config import TemplateEnvelopeSource
from ripple.core.dose_weighting import frame_bfactors_supported
from ripple.core.frame_weight_table import (
    FrameWeightTable,
    default_bfactor_curve,
    default_frame_bfactors,
    envelope_curve_at,
    envelope_frequencies,
    frame_exposures,
    read_envelope_csv,
    template_frame_table,
    write_envelope_csv,
)

PROGRAMS_DIR = Path(__file__).resolve().parents[1] / "programs"


def _table(n=8, seed=0, b_scale=300.0):
    g = torch.Generator().manual_seed(seed)
    start, end = frame_exposures(n, 0.0, 1.0)
    bfactor = -b_scale * torch.rand(n, generator=g, dtype=torch.float64)
    log_scale = -0.5 * torch.rand(n, generator=g, dtype=torch.float64)
    return FrameWeightTable(start, end, bfactor, log_scale, voltage=300.0)


def test_table_validation():
    start, end = frame_exposures(3)
    with pytest.raises(ValueError):
        FrameWeightTable(start, end, [0.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        FrameWeightTable(end, start, [0.0] * 3, [0.0] * 3)
    with pytest.raises(ValueError):
        FrameWeightTable(start, end, [0.0, np.nan, 0.0], [0.0] * 3)
    t = FrameWeightTable(start, end, [0, -10, -20], [0, -0.1, -0.2])
    assert t.n_frames == 3
    assert torch.allclose(
        t.exposure_mid, torch.tensor([0.5, 1.5, 2.5], dtype=torch.float64)
    )


def test_table_json_roundtrip(tmp_path):
    t = _table()
    t.provenance = {"particles": 100}
    t.to_json(tmp_path / "w.json")
    u = FrameWeightTable.from_json(tmp_path / "w.json")
    for name in ("exposure_start", "exposure_end", "bfactor", "log_scale"):
        assert torch.equal(getattr(t, name), getattr(u, name))
    assert u.voltage == 300.0 and u.provenance == {"particles": 100}


def test_log_amplitudes_match_the_model():
    t = _table(n=4)
    k = torch.linspace(0, 0.4, 9, dtype=torch.float64)
    expected = t.bfactor[:, None] * k[None] ** 2 / 4 + t.log_scale[:, None]
    assert torch.allclose(t.log_amplitudes(k), expected)


def test_default_curve():
    exposure = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 56.0])
    bfactor, log_scale = default_bfactor_curve(exposure)
    assert torch.allclose(
        bfactor,
        torch.tensor(
            [0.0, -15.925, -76.436, -172.553, -326.917, -488.124], dtype=torch.float64
        ),
    )
    assert log_scale[0] == 0 and (log_scale[1:] < 0).all()
    bfactor, log_scale = default_bfactor_curve(np.linspace(0, 56, 400))
    assert (torch.diff(bfactor) <= 1e-9).all() and (torch.diff(log_scale) <= 1e-9).all()
    with pytest.warns(UserWarning):
        b70, _ = default_bfactor_curve([70.0])
    assert b70[0] < -488.124


def test_default_table_across_fractionations():
    a = default_frame_bfactors(*frame_exposures(50, 0.0, 1.0), voltage=200.0)
    b = default_frame_bfactors(*frame_exposures(100, 0.0, 0.5))
    assert a.source == "default" and a.voltage == 200.0
    # every frame takes the curve at its mid exposure, whatever the fractionation
    for t in (a, b):
        bfactor, log_scale = default_bfactor_curve(t.exposure_mid.numpy())
        assert torch.allclose(t.bfactor, bfactor)
        assert torch.allclose(t.log_scale, log_scale)
    assert torch.allclose(a.exposure_mid[10], b.exposure_mid[20:22].mean())
    # a table carried to another fractionation keeps the curve
    r = a.resample(b.exposure_start, b.exposure_end)
    inside = (b.exposure_mid >= a.exposure_mid[0]) & (
        b.exposure_mid <= a.exposure_mid[-1]
    )
    assert torch.allclose(r.bfactor[inside], b.bfactor[inside], atol=0.5)
    same = a.resample(a.exposure_start, a.exposure_end)
    assert torch.allclose(same.bfactor, a.bfactor)
    assert torch.allclose(same.log_scale, a.log_scale)


def test_template_frame_table():
    frames = template_frame_table(0.0, 50.0)
    assert frames.n_frames == 50 and frames.source == "default"
    assert frames.exposure_start[0] == 0 and frames.exposure_end[-1] == 50
    table = _table(n=20)
    resampled = template_frame_table(2.0, 12.0, table, dose_per_frame=2.0)
    assert resampled.n_frames == 5
    assert torch.allclose(
        resampled.bfactor,
        table.resample(resampled.exposure_start, resampled.exposure_end).bfactor,
    )
    with pytest.raises(ValueError):
        template_frame_table(10.0, 5.0)


def test_envelope_csv_roundtrip_and_interpolation(tmp_path):
    k = envelope_frequencies(0.5, 11)
    e = torch.exp(-20 * k**2)
    path = tmp_path / "env.csv"
    write_envelope_csv(path, k, e, comments={"program": "test", "dose": [0, 50]})
    text = path.read_text(encoding="utf-8").splitlines()
    assert text[0] == '# program: "test"' and text[2] == "frequency,envelope"
    k_read, e_read = read_envelope_csv(path)
    assert np.allclose(k_read, k.numpy()) and np.allclose(e_read, e.numpy())
    at = envelope_curve_at(path, [0.0, 0.025, 0.5, 0.9])
    assert at[0] == pytest.approx(1.0)
    assert at[1] == pytest.approx(0.5 * (e[0] + e[1]).item())
    assert at[3] == pytest.approx(e[-1].item())  # held past the last frequency


@pytest.mark.parametrize(
    "rows",
    [
        "freq,env\n0,1\n0.1,0.5\n",  # wrong header
        "frequency,envelope\n0,1\n",  # one row
        "frequency,envelope\n0.1,1\n0.2,0.5\n",  # does not start at 0
        "frequency,envelope\n0,1\n0.2,0.5\n0.1,0.4\n",  # not increasing
        "frequency,envelope\n0,1\n0.1,-0.5\n",  # negative
    ],
)
def test_envelope_csv_validation(tmp_path, rows):
    path = tmp_path / "bad.csv"
    path.write_text(rows, encoding="utf-8")
    with pytest.raises(ValueError):
        read_envelope_csv(path)


def test_template_envelope_source_reads_the_csv(tmp_path):
    k = envelope_frequencies(0.5, 51)
    path = tmp_path / "env.csv"
    write_envelope_csv(path, k, 1 / (1 + 10 * k))
    src = TemplateEnvelopeSource(kind="file", path=str(path))
    q = np.linspace(0, 0.5, 7)
    assert np.allclose(src.curve(q), 1 / (1 + 10 * q), atol=1e-3)


def test_write_template_envelope_program(tmp_path):
    if not frame_bfactors_supported():
        pytest.skip(
            "torch-fourier-filter has no per-frame B-factors (teamtomo/teamtomo#203)"
        )
    path = PROGRAMS_DIR / "frame_weights" / "run_write_template_envelope.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    out = tmp_path / "default.csv"
    script.write_template_envelope(str(out), dose_end=50.0)
    k, e = read_envelope_csv(out)
    assert k[-1] == pytest.approx(1.0) and e[0] == pytest.approx(1.0)
    assert (np.diff(e) <= 1e-12).all()  # the default damage only fades

    table = _table(n=30)
    table_path = tmp_path / "table.json"
    table.to_json(table_path)
    fitted = tmp_path / "fitted.csv"
    script.write_template_envelope(
        str(fitted), dose_end=30.0, frame_weights=str(table_path), max_frequency=0.5
    )
    k2, e2 = read_envelope_csv(fitted)
    a = table.log_amplitudes(torch.as_tensor(k2)).exp()
    expected = torch.sqrt((a**2).sum(0)) / torch.sqrt((a[:, :1] ** 2).sum(0))
    assert k2[-1] == pytest.approx(0.5)
    assert np.allclose(e2, expected.numpy(), rtol=1e-6)
