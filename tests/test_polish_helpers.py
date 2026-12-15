"""Tests for helpers the particle-polishing code relies on."""

import importlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch_cubic_spline_grids import CubicBSplineGrid3d, CubicCatmullRomGrid3d
from torch_motion_correction import DeformationField, correct_motion_two_grids

from ripple.core.core_polish_particles import (
    _base_two_grid_field,
    _new_two_grid_field,
)
from ripple.core.core_utils import _make_differentiable_refine_manager

# The module, not the function of the same name that ripple.core exports
polish_module = importlib.import_module("ripple.core.core_polish_particles")


@pytest.mark.parametrize(
    ("base_grid_class", "grid_type"),
    [(CubicCatmullRomGrid3d, "catmull_rom"), (CubicBSplineGrid3d, "bspline")],
)
def test_two_grid_correction_trains_the_new_field(base_grid_class, grid_type):
    """Polishing's two-grid correction sends gradients to the new field only.

    Holds for the installed torch-motion-correction, whichever version: 0.6.0 (whose
    DeformationField.to builds a new field) and later ones (which read grid_type).
    """
    image = torch.randn(4, 32, 24)
    base_grid = base_grid_class.from_grid_data(torch.randn(2, 3, 2, 2))
    new = _new_two_grid_field((3, 2, 2), "cpu")
    with torch.no_grad():
        for parameter in new.parameters():
            parameter.normal_(0, 0.5)
    optimizer = torch.optim.Adam(new.parameters(), lr=0.1)
    before = new.data.clone()

    corrected = correct_motion_two_grids(
        image=image,
        new_deformation_field=new,
        base_deformation_field=_base_two_grid_field(base_grid, grid_type),
        pixel_spacing=1.0,
    )
    corrected.square().sum().backward()

    assert corrected.shape == image.shape
    grads = [p.grad for p in new.parameters()]
    assert grads and all(g is not None and g.abs().sum() > 0 for g in grads)
    assert all(p.grad is None for p in base_grid.parameters())
    optimizer.step()
    assert not torch.equal(new.data, before)  # .data follows the optimised values


def test_new_two_grid_field_starts_at_zero():
    new = _new_two_grid_field((3, 2, 4), "cpu")
    assert tuple(new.data.shape) == (2, 3, 2, 4)
    assert float(new.data.abs().max()) == 0.0


@pytest.mark.parametrize(
    ("keeps", "expected"), [(True, DeformationField), (False, CubicCatmullRomGrid3d)]
)
def test_new_two_grid_field_type_follows_deformation_field_to(
    monkeypatch, keeps, expected
):
    """A DeformationField where its .to keeps the field; the bare grid with 0.6.0."""
    monkeypatch.setattr(
        polish_module, "_deformation_field_to_keeps_the_field", lambda: keeps
    )
    assert isinstance(_new_two_grid_field((3, 2, 2), "cpu"), expected)


def test_refine_manager_disables_its_movie_config(monkeypatch):
    """The manager comes from the refine config, with its movie config off."""
    # Importing Leopard-EM's backend turns autograd off: keep it on for later tests
    grad_enabled = torch.is_grad_enabled()
    try:
        pytest.importorskip("leopard_em")
        # pylint: disable-next=import-outside-toplevel
        from leopard_em.pydantic_models.managers import RefineTemplateManager
    finally:
        torch.set_grad_enabled(grad_enabled)

    loaded = SimpleNamespace(movie_config=SimpleNamespace(enabled=True))
    monkeypatch.setattr(
        RefineTemplateManager, "from_yaml", classmethod(lambda cls, path: loaded)
    )

    manager = _make_differentiable_refine_manager("refine.yaml")

    assert manager is loaded
    assert manager.movie_config.enabled is False


def test_refine_manager_leaves_autograd_on():
    """Importing Leopard-EM's backend turns autograd off; the helper restores it.

    Run in a fresh interpreter, so that Leopard-EM is imported for the first time.
    """
    pytest.importorskip("leopard_em")
    code = """
import sys
import torch
from ripple.core.core_utils import _make_differentiable_refine_manager
assert not any(name.startswith("leopard_em") for name in sys.modules)
try:
    _make_differentiable_refine_manager("missing_refine_config.yaml")
except Exception:  # the config does not exist; only the import matters here
    pass
assert "leopard_em.pydantic_models.managers" in sys.modules, "Leopard-EM did not import"
assert torch.is_grad_enabled(), "autograd was left off"
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
