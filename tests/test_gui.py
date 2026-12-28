"""Headless GUI and host-integration tests for the ELF Analyzer plugin."""

import os
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("rdkit")
pv = pytest.importorskip("pyvista")

from rdkit import Chem

import elf_analyzer as plugin

FOLDER = os.path.join(os.path.dirname(__file__), "sample_outputs")


@pytest.fixture(scope="session")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


class FakePlotter:
    def __init__(self):
        self.actors = {}

    def add_mesh(self, mesh, name, **_kwargs):
        assert mesh.n_points > 0
        self.actors[name] = mesh
        return MagicMock()

    def remove_actor(self, name, render=True):
        self.actors.pop(name, None)

    def render(self):
        pass


class FakeContext:
    def __init__(self):
        self.plotter = FakePlotter()
        self._current_molecule = None
        self.draw_calls = 0
        self.windows, self.menus, self.resets = {}, {}, []
        self.project, self.messages, self.modified = None, [], 0

    @property
    def current_molecule(self):
        return self._current_molecule

    @current_molecule.setter
    def current_molecule(self, mol):
        self._current_molecule = mol
        if mol is not None:
            self.draw_molecule_3d(mol)

    def register_document_reset_handler(self, callback):
        self.resets.append(callback)

    def register_save_handler(self, callback):
        self.save = callback

    def register_load_handler(self, callback):
        self.load = callback

    def get_current_file(self):
        return self.project

    def show_status_message(self, message, timeout=3000):
        self.messages.append(message)

    def mark_project_modified(self):
        self.modified += 1

    def add_menu_action(self, path, callback):
        self.menus[path] = callback

    def get_window(self, key):
        return self.windows.get(key)

    def register_window(self, key, window):
        self.windows[key] = window

    def get_main_window(self):
        return None

    def draw_molecule_3d(self, mol):
        self.draw_calls += 1
        self.plotter.actors.clear()
        self.plotter.actors["atoms"] = pv.Actor()

    def enter_3d_viewer_mode(self):
        pass

    def reset_3d_camera(self):
        pass


@pytest.fixture
def context(qapp):
    ctx = FakeContext()
    plugin.initialize(ctx)
    yield ctx
    for reset in ctx.resets:
        reset()


def test_open_calculate_slice_and_project_roundtrip(context, qapp):
    context.menus["Extensions/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))
    assert context.draw_calls == 1
    assert "closed-shell" in window.file_label.text()

    window.spacing_spin.setValue(0.35)
    window.margin_spin.setValue(2.0)
    window.start_calculation()
    assert window._worker is not None
    assert window._worker.wait(30000)
    qapp.processEvents()

    assert window.grid is not None
    assert "elf_surface" in context.plotter.actors
    assert context.modified == 1

    # Toggling show_surface hides and restores the 3D isosurface
    window.show_check.setChecked(False)
    assert "elf_surface" not in context.plotter.actors
    window.show_check.setChecked(True)
    assert "elf_surface" in context.plotter.actors

    # 2D plane slice window opens, computes, and switches plane mode cleanly
    window.open_slice()
    assert window._slice is not None and window._slice.isVisible()
    assert window._slice.elf_slice is not None
    window._slice.size_spin.setValue(25)
    xy_idx = window._slice.plane_combo.findData("XY")
    window._slice.plane_combo.setCurrentIndex(xy_idx)
    assert window._slice.elf_slice is not None

    # Project save/restore
    state = context.save()
    assert state["wfn"].endswith("h2o_631gd.wfn")
    assert state["options"]["grid_spacing"] == pytest.approx(0.35)
    assert state["options"]["isovalue"] == pytest.approx(0.80)

    # Host swap clears results
    context.current_molecule = Chem.MolFromSmiles("C")
    window.follow_host()
    assert window.grid is None and "elf_surface" not in context.plotter.actors
    window.close()


def test_open_shell_label_in_gui(context, qapp):
    context.menus["Extensions/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "ch2_triplet.wfn"))
    assert "open-shell" in window.file_label.text()
    window.close()
