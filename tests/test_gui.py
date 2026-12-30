"""Headless GUI and host-integration tests for the ELF Analyzer plugin."""

import json
import os
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("rdkit")
pv = pytest.importorskip("pyvista")

from rdkit import Chem

import elf_analyzer as plugin
from elf_analyzer import settings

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
def context(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(
        settings, "SETTINGS_FILE", str(tmp_path / "settings.json")
    )
    ctx = FakeContext()
    plugin.initialize(ctx)
    yield ctx
    for reset in ctx.resets:
        reset()


def test_open_calculate_slice_and_project_roundtrip(context, qapp):
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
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
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "ch2_triplet.wfn"))
    assert "open-shell" in window.file_label.text()
    window.close()


def test_stale_worker_signals_ignored_after_stop(context, qapp, monkeypatch):
    """Queued signals from a cancelled worker must not mutate state or redraw."""
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))

    window.spacing_spin.setValue(0.35)
    window.margin_spin.setValue(2.0)
    window.start_calculation()
    stale_id = window._calc_id
    window._stop_worker()

    # Simulate stale signals arriving from the stopped worker
    errors = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "critical", lambda *args: errors.append(args)
    )
    window._on_progress("Stale progress", 0.5, stale_id)
    window._on_finished(MagicMock(), stale_id)
    window._on_failed("Stale error", stale_id)
    window._on_worker_done(stale_id)

    assert window.grid is None
    assert "elf_surface" not in context.plotter.actors
    assert errors == []
    assert "Stale" not in window.status.text()
    window.close()


def test_zero_actor_host_tracking_and_redraw(context, qapp):
    """Host tracking works even when the plotter starts with 0 actors."""
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))

    # Simulate host having 0 actors when noted, then later populating actors
    context.plotter.actors.clear()
    window.note_molecule_actors()
    assert not window.host_has_redrawn()

    context.plotter.actors["atoms"] = pv.Actor()
    assert window.host_has_redrawn()
    window.follow_host()
    assert not window.host_has_redrawn()
    window.close()


def test_restore_blocks_signals_and_preserves_settings_on_mismatch(
    context, qapp, monkeypatch
):
    """restore() stops workers, rejects mismatched files cleanly, and applies valid options."""
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))

    save_calls = []
    monkeypatch.setattr(
        plugin.settings, "save_settings", lambda *a, **k: save_calls.append(a)
    )
    # Mismatched molecule (ch2 vs h2o) must not overwrite settings
    orig_iso = window.settings["isovalue"]
    assert not window.restore(
        os.path.join(FOLDER, "ch2_triplet.wfn"), {"isovalue": 0.65}
    )
    assert window.settings["isovalue"] == orig_iso
    assert save_calls == []

    # Matching molecule applies options without spurious save_settings() calls
    assert window.restore(
        os.path.join(FOLDER, "h2o_631gd.wfn"), {"isovalue": 0.65, "smooth": False}
    )
    assert window.settings["isovalue"] == pytest.approx(0.65)
    assert window.iso_spin.value() == pytest.approx(0.65)
    assert not window.smooth_check.isChecked()
    assert save_calls == []
    window.close()


def test_slice_window_save_image_unsupported_format_handled(
    context, qapp, tmp_path, monkeypatch
):
    """Unsupported image extension shows a critical dialog instead of crashing."""
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))
    window.open_slice()
    assert window._slice is not None

    bad_path = str(tmp_path / "out.unsupported_ext")
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (bad_path, "")
    )
    errors = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "critical", lambda *a, **k: errors.append(a)
    )
    window._slice.save_image()
    assert len(errors) == 1
    window.close()


def test_gui_calculate_and_cube_export(context, qapp, tmp_path, monkeypatch):
    """start_calculation computes (no disk cache) and exports .cube."""
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))
    assert not window.cube_button.isEnabled()

    window.spacing_spin.setValue(0.45)
    window.margin_spin.setValue(1.5)
    window.start_calculation()
    assert window._worker is not None
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid is not None
    assert window.cube_button.isEnabled()
    assert "(cached)" not in window.status.text()

    # No disk cache: a second calculation runs the worker again.
    window.grid = None
    window.start_calculation()
    assert window._worker is not None
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid is not None

    # Export Cube...
    cube_file = str(tmp_path / "exported.cube")
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (cube_file, "")
    )
    window.export_cube()
    assert os.path.isfile(cube_file)
    with open(cube_file, encoding="utf-8") as handle:
        assert "ELF Analyzer" in handle.readline()
    window.close()


def test_edf_core_file_is_labelled_valence_elf(context, qapp, monkeypatch):
    """An EDF-core (ECP) file must say ELF excludes the core; others must not."""
    import numpy as np

    from elf_analyzer import gui

    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    path = os.path.join(FOLDER, "h2o_631gd.wfn")
    assert window.load_file(path)
    assert "valence ELF" not in window.file_label.text()
    assert "valence ELF" not in window.status.text()

    real_read = gui.read_wfn

    def read_with_core(p):
        wfn = real_read(p)
        wfn.core_centers = np.array([0])
        wfn.core_exponents = np.array([5.0])
        wfn.core_coefficients = np.array([2.0 * (5.0 / np.pi) ** 1.5])
        return wfn

    monkeypatch.setattr(gui, "read_wfn", read_with_core)
    assert window.load_file(path)
    assert "valence ELF (EDF core excluded)" in window.file_label.text()
    assert "valence ELF" in window.status.text()
    # Electron count includes the 2-electron EDF core (10 orbital + 2 core).
    assert "12 e⁻" in window.file_label.text()

    window.open_slice()
    assert "valence ELF" in window._slice.windowTitle()

    # Host swap clears the file label and path, not just the results.
    context.current_molecule = Chem.MolFromSmiles("C")
    window.follow_host()
    assert window.wfn is None and window.path == ""
    assert window.file_label.text() == "No file opened."
    assert window.file_label.toolTip() == ""
    window.close()


def test_build_molecule_maps_deuterium_and_tritium_to_hydrogen():
    """D and T isotopes must map to atomic number 1 instead of dummy atom 0."""
    from elf_analyzer import gui
    from elf_analyzer.wavefunction import read_wfn

    wfn = read_wfn(os.path.join(FOLDER, "h2o_631gd.wfn"))
    wfn.symbols = ["O", "D", "T"]
    mol = gui.build_molecule(wfn)
    assert [a.GetAtomicNum() for a in mol.GetAtoms()] == [8, 1, 1]


def test_reject_and_close_clear_memory_and_prevent_zombie_save_state(context, qapp):
    """Escape (reject) closes cleanly, releases grid/wfn, and suppresses zombie project state."""
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))
    window.spacing_spin.setValue(0.45)
    window.margin_spin.setValue(1.5)
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid is not None
    assert context.save() != {}

    window.reject()
    qapp.processEvents()
    assert not window.isVisible()
    assert window.grid is None
    assert window.wfn is None
    assert window.path == ""
    assert context.save() == {}
    assert "elf_surface" not in context.plotter.actors


def test_restore_skips_when_workspace_is_empty(context, qapp):
    """restore() must not load a new molecule when context.current_molecule is None."""
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert context.current_molecule is None
    assert not window.restore(
        os.path.join(FOLDER, "h2o_631gd.wfn"), {"isovalue": 0.65}
    )
    assert context.current_molecule is None
    assert window.wfn is None
    window.close()


def test_open_window_and_clear_overlay_handle_deleted_objects(context, qapp):
    """RuntimeError from deleted Qt windows or plotters is handled without crashing."""

    class DeletedWindow:
        def isVisible(self):
            raise RuntimeError("Internal C++ object already deleted")

    context.windows[plugin.WINDOW_ID] = DeletedWindow()
    window = plugin._open_window(context)
    assert window.isVisible()

    # Also test discard raising RuntimeError when replacing an invisible old window
    class InvisibleBrokenWindow:
        def isVisible(self):
            return False

        def _stop_worker(self):
            raise RuntimeError("already deleted")

    context.windows[plugin.WINDOW_ID] = InvisibleBrokenWindow()
    window2 = plugin._open_window(context)
    assert window2.isVisible()

    # clear_overlay handles RuntimeError from a torn-down plotter
    broken_plotter = MagicMock()
    broken_plotter.remove_actor.side_effect = RuntimeError("plotter destroyed")
    context.plotter = broken_plotter
    window2.clear_overlay()
    window.close()
    window2.close()


def test_stop_worker_detaches_thread_on_timeout(context, qapp):
    """A worker still running after wait() timeout is detached rather than aborted."""
    from elf_analyzer import gui

    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    finished_callbacks = []

    class StubSignal:
        def disconnect(self):
            pass

        def connect(self, fn):
            finished_callbacks.append(fn)

    fake_worker = MagicMock()
    fake_worker.progressed = StubSignal()
    fake_worker.finished_grid = StubSignal()
    fake_worker.failed = StubSignal()
    fake_worker.finished = StubSignal()
    fake_worker.wait.return_value = False
    fake_worker.isRunning.return_value = True

    window._worker = fake_worker
    window._stop_worker()

    assert window._worker is None
    fake_worker.requestInterruption.assert_called_once()
    fake_worker.setParent.assert_called_once_with(None)
    assert fake_worker in gui._DETACHED_WORKERS
    # Simulate late completion cleaning up the detached reference
    for cb in finished_callbacks:
        cb()
    assert fake_worker not in gui._DETACHED_WORKERS
    fake_worker.deleteLater.assert_called()
    window.close()


def test_ecp_without_edf_is_labelled_valence_elf_in_gui(context, qapp, monkeypatch):
    """ECP files without EDF core densities are still labelled as valence ELF in GUI."""
    import numpy as np

    from elf_analyzer import gui

    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    path = os.path.join(FOLDER, "gaussian_hi_lanl2dz.wfx")
    real_read = gui.read_wfn

    def read_ecp_no_edf(p):
        wfn = real_read(p)
        wfn.core_centers = np.zeros(0, dtype=int)
        wfn.core_exponents = np.zeros(0)
        wfn.core_coefficients = np.zeros(0)
        return wfn

    monkeypatch.setattr(gui, "read_wfn", read_ecp_no_edf)
    assert window.load_file(path)
    assert "valence ELF (ECP core absent)" in window.file_label.text()
    assert "valence ELF" in window.status.text()

    window.open_slice()
    assert "valence ELF" in window._slice.windowTitle()
    window.close()


def test_unresolved_open_shell_rejected_in_gui(context, qapp, monkeypatch):
    """Open-shell files with unresolved spins are rejected cleanly in load_file()."""
    from elf_analyzer import gui

    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    real_read = gui.read_wfn

    def read_unresolved(p):
        wfn = real_read(p)
        wfn.energies = None
        return wfn

    errors = []
    monkeypatch.setattr(gui, "read_wfn", read_unresolved)
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "critical", lambda *a, **k: errors.append(a)
    )
    assert not window.load_file(os.path.join(FOLDER, "ch2_triplet.wfn"))
    assert len(errors) == 1
    assert "unresolved alpha/beta spins" in errors[0][2]
    assert window.wfn is None
    window.close()


def test_host_knows_that_bond_orders_are_unknown(context, monkeypatch):
    """Bonds come from the distances: the host must not offer to optimize them."""
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    host = MagicMock(is_xyz_derived=False)
    monkeypatch.setattr(context, "get_main_window", lambda: host)
    window.load_file(os.path.join(FOLDER, "benzene.wfn"))
    assert host.is_xyz_derived is True
    mol = context.current_molecule
    assert mol.GetIntProp("_xyz_skip_checks") == 1
    assert sum(atom.GetTotalNumHs() for atom in mol.GetAtoms()) == 0
    assert mol.GetRingInfo().NumRings() == 1


def test_build_molecule_maps_zero_charge_ghost_atom_to_atomic_num_zero():
    """Element-labeled zero-charge ghost atoms map to Chem.Atom(0) instead of real elements."""
    import numpy as np

    from elf_analyzer import gui
    from elf_analyzer.wavefunction import read_wfn

    wfn = read_wfn(os.path.join(FOLDER, "h2o_631gd.wfn"))
    wfn.symbols = ["O", "H", "O"]
    wfn.charges = np.array([8.0, 1.0, 0.0])
    mol = gui.build_molecule(wfn)
    assert [a.GetAtomicNum() for a in mol.GetAtoms()] == [8, 1, 0]


def test_slice_window_2d_contour_matches_unmasked_elf_without_cutoff_cliff(
    context, qapp, monkeypatch
):
    """2D contour plots display unmasked elf_slice.elf so plots match CSV and avoid rho=1e-4 cliffs."""
    import numpy as np
    from matplotlib.axes import Axes

    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "benzene.wfn"))

    plotted = []
    real_contourf = Axes.contourf

    def capture_contourf(self, *args, **kwargs):
        plotted.append(np.array(args[2], copy=True))
        return real_contourf(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "contourf", capture_contourf)
    window.open_slice()
    assert window._slice is not None and window._slice.elf_slice is not None
    assert plotted
    sl = window._slice.elf_slice
    assert (sl.rho < plugin.elf.SURFACE_RHO_CUTOFF).any()
    assert np.array_equal(plotted[-1], sl.elf)
    window.close()


def test_cancelled_grid_worker_uses_event_after_qthread_deletion(qapp, monkeypatch):
    """Surviving ThreadPoolExecutor threads never touch deleted C++ _GridWorker on cancel."""
    import time

    import shiboken6
    from PySide6 import QtCore

    from elf_analyzer import elf, gui
    from elf_analyzer.wavefunction import read_wfn

    wfn = read_wfn(os.path.join(FOLDER, "h2o_631gd.wfn"))
    caught = []
    real_eval = elf.evaluate_points

    def tracking_eval(*args, **kwargs):
        try:
            return real_eval(*args, **kwargs)
        except elf._Cancelled:
            raise
        except Exception as exc:
            caught.append(exc)
            raise

    monkeypatch.setattr(elf, "evaluate_points", tracking_eval)

    for _ in range(3):
        worker = gui._GridWorker(wfn, spacing=0.09, margin=3.5)
        worker.start()
        time.sleep(0.03)
        worker.requestInterruption()
        assert worker._cancel.is_set()
        assert worker.wait(5000)
        worker.deleteLater()
        QtCore.QTimer.singleShot(50, qapp.quit)
        qapp.exec()
        assert not shiboken6.isValid(worker)
        time.sleep(0.1)

    assert caught == []


def test_restore_validates_before_stopping_worker_or_mutating(
    context, qapp, monkeypatch
):
    """Failed restore() leaves an active worker and loaded session untouched."""
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))

    stopped = []
    monkeypatch.setattr(window, "_stop_worker", lambda: stopped.append(True))

    # Mismatched molecule does not stop an active worker or clear current state
    assert not window.restore(
        os.path.join(FOLDER, "ch2_triplet.wfn"), {"isovalue": 0.65}
    )
    assert stopped == []
    assert window.wfn is not None

    # Empty workspace also does not stop an active worker
    context._current_molecule = None
    assert not window.restore(
        os.path.join(FOLDER, "h2o_631gd.wfn"), {"isovalue": 0.65}
    )
    assert stopped == []
    window.close()


def test_exports_guard_against_reentrant_clear_during_file_dialog(
    context, qapp, tmp_path, monkeypatch
):
    """Clearing state while QFileDialog is open aborts cube/image/CSV exports cleanly."""
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))

    window.spacing_spin.setValue(0.45)
    window.margin_spin.setValue(1.5)
    window.start_calculation()
    assert window._worker is not None and window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid is not None

    cube_out = tmp_path / "stale.cube"

    def clear_then_return_cube(*_a, **_k):
        window.wfn = None
        window.grid = None
        return str(cube_out), ""

    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", clear_then_return_cube
    )
    window.export_cube()
    assert not cube_out.exists()

    # Reload and test 2D slice image and CSV export re-entrancy
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))
    window.open_slice()
    assert window._slice is not None and window._slice.elf_slice is not None

    img_out = tmp_path / "stale.png"
    csv_out = tmp_path / "stale.csv"

    def clear_slice_then_return_img(*_a, **_k):
        window._slice.elf_slice = None
        return str(img_out), ""

    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", clear_slice_then_return_img
    )
    window._slice.save_image()
    assert not img_out.exists()

    window._slice.recompute()
    assert window._slice.elf_slice is not None

    def clear_slice_then_return_csv(*_a, **_k):
        window._slice.elf_slice = None
        return str(csv_out), ""

    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName", clear_slice_then_return_csv
    )
    window._slice.export_csv()
    assert not csv_out.exists()
    window.close()


def _opened(context, name):
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, name))
    return window


def _choose_atoms(window, atoms):
    for combo, index in zip(window._slice.atom_combos, atoms):
        combo.setCurrentIndex(index)
    window._slice.recompute()


def test_status_says_when_there_is_no_isosurface(context, qapp):
    """ELF is 1 everywhere for one electron pair, so no surface can be drawn."""
    window = _opened(context, "heh_sto.wfn")
    window.spacing_spin.setValue(0.5)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert "elf_surface" not in context.plotter.actors
    assert "Done" in window.status.text()
    assert "No ELF = 0.80 isosurface" in window.status.text()

    window.grid.elf[:4] = 0.0
    window.draw()
    assert "elf_surface" in context.plotter.actors
    assert "No ELF" not in window.status.text()
    window.close()


def test_cancel_is_reported(context, qapp):
    window = _opened(context, "cubane.wfn")
    window.spacing_spin.setValue(0.1)
    window.start_calculation()
    window.cancel_button.click()
    qapp.processEvents()
    assert window.grid is None and window._worker is None
    assert window.status.text() == "Calculation cancelled."

    # An earlier grid stays on screen: its spacing is not the one in the box.
    window.spacing_spin.setValue(0.5)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    grid = window.grid
    window.spacing_spin.setValue(0.1)
    window.start_calculation()
    window.cancel_button.click()
    qapp.processEvents()
    assert window.grid is grid
    assert "previous grid (spacing 0.50 bohr)" in window.status.text()
    window.close()


def test_slice_says_when_the_atoms_do_not_fix_the_plane(context, qapp):
    window = _opened(context, "benzene.wfn")
    window.open_slice()
    window._slice.size_spin.setValue(20)
    for atoms, on_a_line in (((0, 1, 6), True), ((0, 2, 4), False)):
        _choose_atoms(window, atoms)
        title = window._slice.figure.axes[0].get_title()
        assert ("chosen freely" in title) is on_a_line
    window.close()


def test_slice_atoms_and_display_options_survive_reopening_and_project(context, qapp):
    window = _opened(context, "cubane.wfn")
    window.open_slice()
    window._slice.size_spin.setValue(20)
    _choose_atoms(window, (1, 8, 9))
    window.open_slice()
    assert window._slice.chosen_atoms() == [1, 8, 9]

    hidden = {
        "show_surface": window.show_check,
        "slice_contours": window._slice.contours_check,
        "slice_show_atoms": window._slice.atoms_check,
    }
    for box in hidden.values():
        box.setChecked(False)
    state = json.loads(json.dumps(context.save()))
    for box in hidden.values():
        box.setChecked(True)
    assert window.restore(state["wfn"], state["options"])
    assert not any(window.settings[key] for key in hidden)
    assert context.save() == state  # also before the slice is opened again
    window.open_slice()
    assert window._slice.chosen_atoms() == [1, 8, 9]
    assert not window._slice.contours_check.isChecked()

    # Atoms that the molecule does not have are ignored; a new file starts afresh.
    assert window.restore(state["wfn"], {"slice_atoms": [0, 1, 99]})
    window.open_slice()
    assert window._slice.chosen_atoms() == [0, 2, 4]
    _choose_atoms(window, (1, 8, 9))
    assert window.load_file(os.path.join(FOLDER, "benzene.wfn"))
    window.open_slice()
    assert window._slice.chosen_atoms() == [0, 2, 4]
    window.close()


def _copy(target, name="h2o_631gd.wfn"):
    with open(os.path.join(FOLDER, name), encoding="utf-8") as handle:
        target.write_text(handle.read(), encoding="utf-8")


def test_rewritten_file_is_read_again_for_grid_and_slice(context, qapp, tmp_path):
    """New orbitals for the same nuclei must not give the old results."""
    path = tmp_path / "job.wfn"
    _copy(path)
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(str(path))
    molecule = context.current_molecule
    window.open_slice()
    window._slice.size_spin.setValue(20)
    _choose_atoms(window, (1, 0, 2))
    old_map = window._slice.elf_slice

    def one_orbital():
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for k, line in enumerate(lines):
            if line.startswith("MO") and not line.startswith("MO  1 "):
                lines[k] = line.replace("2.0000000", "0.0000000", 1)
        path.write_text("".join(lines), encoding="utf-8")

    one_orbital()
    window._slice.update_button.click()
    assert window._slice.isVisible()
    assert window._slice.chosen_atoms() == [1, 0, 2]
    assert window._slice.elf_slice.elf.shape == old_map.elf.shape
    assert abs(window._slice.elf_slice.elf - old_map.elf).max() > 0.5
    assert "read again" in window.status.text()

    _copy(path)
    window.spacing_spin.setValue(0.5)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert window.grid.elf.min() < 0.5
    assert "read again" in window.status.text()
    assert context.current_molecule is molecule  # the document stays open
    window.close()


def test_unusable_rewritten_file_stops_the_calculation(
    context, qapp, tmp_path, monkeypatch
):
    path = tmp_path / "job.wfn"
    _copy(path)
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(str(path))
    window.open_slice()
    old_map = window._slice.elf_slice
    path.write_text("unfinished", encoding="utf-8")
    errors = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "critical", lambda *args: errors.append(args)
    )
    window.start_calculation()
    assert window._worker is None and len(errors) == 1
    assert "not read again" in window.status.text()
    window._slice.recompute()
    assert window._slice.elf_slice is old_map and len(errors) == 2
    window.open_slice()
    texts = [text.get_text() for text in window._slice.figure.axes[0].texts]
    assert texts == ["No ELF slice computed."] and len(errors) == 3

    # Another molecule in the file starts a new document; its atoms are its own.
    _copy(path, "benzene.wfn")
    window.open_slice()
    assert len(context.current_molecule.GetAtoms()) == 12
    assert window._slice.chosen_atoms() == [0, 2, 4]
    window.close()


def test_restoring_a_project_keeps_its_molecule(context, qapp):
    window = _opened(context, "h2o_631gd.wfn")
    own = Chem.Mol(context.current_molecule)
    context._current_molecule = own
    assert window.restore(os.path.join(FOLDER, "h2o_631gd.wfn"), {})
    assert context.current_molecule is own
    window.close()


def test_label_names_the_spin_occupation_that_is_used(context, qapp):
    """A .wfn file does not say whether two single electrons are a triplet."""
    window = _opened(context, "ch2_triplet.wfn")
    assert "8 e⁻, open-shell, 5 α + 3 β" in window.file_label.text()
    window.close()


def test_status_says_when_electrons_are_missing(context, qapp, tmp_path):
    with open(os.path.join(FOLDER, "h2o_631gd.wfn"), encoding="utf-8") as handle:
        head, tail = handle.read().rsplit("2.00000000", 1)
    path = tmp_path / "part.wfn"
    path.write_text(head + "1.46997463" + tail, encoding="utf-8")
    context.menus["Analysis/Wavefunction/ELF Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(str(path))
    assert "9.47 electrons, not a whole number" in window.status.text()
    window.spacing_spin.setValue(0.5)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert "Done" in window.status.text()
    assert "9.47 electrons, not a whole number" in window.status.text()
    window.close()


def test_status_says_when_the_box_cuts_the_surface(context, qapp):
    window = _opened(context, "cubane.wfn")
    window.spacing_spin.setValue(0.5)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert "cut by the edge of the grid" in window.status.text()
    window.change_settings({"isovalue": 0.98})
    assert "cut by the edge" not in window.status.text()
    window.close()
