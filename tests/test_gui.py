"""Headless GUI and host-integration tests for the ELF Analyzer plugin."""

import json
import os
from unittest.mock import MagicMock

import numpy as np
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
    monkeypatch.setattr(settings, "SETTINGS_FILE", str(tmp_path / "settings.json"))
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


def test_only_a_missing_surface_is_drawn_again(context, qapp, monkeypatch):
    """The new actors of another analyzer are no redraw by the host."""
    window = _calculated(context, qapp)
    drawn = []
    draw = window.draw
    monkeypatch.setattr(window, "draw", lambda: (drawn.append(1), draw()))
    for k in range(3):  # another analyzer that always draws anew
        context.plotter.actors["fukui_surface"] = pv.Actor()
        context.plotter.actors[f"qtaim_{k}"] = pv.Actor()
        window.follow_host()
    assert drawn == []

    context.draw_molecule_3d(context.current_molecule)  # empties the plotter
    window.follow_host()
    window.follow_host()
    assert drawn == [1] and "elf_surface" in context.plotter.actors

    window.change_settings({"show_surface": False})
    drawn.clear()
    window.follow_host()
    assert drawn == []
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
    assert not window.restore(os.path.join(FOLDER, "h2o_631gd.wfn"), {"isovalue": 0.65})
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
    from elf_analyzer import workers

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
    assert fake_worker in workers._DETACHED_WORKERS
    # Simulate late completion cleaning up the detached reference
    for cb in finished_callbacks:
        cb()
    assert fake_worker not in workers._DETACHED_WORKERS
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
    assert not window.restore(os.path.join(FOLDER, "h2o_631gd.wfn"), {"isovalue": 0.65})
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
    return target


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
    window.margin_spin.setValue(3.0)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert "cut by the edge of the grid" in window.status.text()
    window.change_settings({"isovalue": 0.98})
    assert "cut by the edge" not in window.status.text()
    window.close()


def _calculated(context, qapp, name="h2o_631gd.wfn"):
    window = _opened(context, name)
    window.spacing_spin.setValue(0.5)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    assert "elf_surface" in context.plotter.actors
    return window


class FakeHost:
    """The parts of the main window that a new document needs, with its undo rules."""

    def __init__(self, context):
        self.context, self.is_xyz_derived = context, False
        self.undo_stack, self.redo_stack = [None], []
        self.has_unsaved_changes, self.asked, self.titles = False, 0, 0
        self.edit_actions_manager = self.state_manager = self

    def check_unsaved_changes(self):
        self.asked += 1
        return True

    def clear_all(self, skip_check=False):
        self.context._current_molecule = None
        self.undo_stack, self.redo_stack = [None], []
        self.context.project = None
        for reset in self.context.resets:
            reset()

    def reset_history(self):
        self.undo_stack, self.redo_stack = [], []
        self.push_undo_state()

    def push_undo_state(self):
        self.undo_stack.append(self.context.current_molecule)
        self.has_unsaved_changes = True

    def set_has_unsaved_changes(self, value):
        self.has_unsaved_changes = value

    def update_window_title(self):
        self.titles += 1


def _with_host(context, monkeypatch):
    host = FakeHost(context)
    window = _opened(context, "h2o_631gd.wfn")  # a FakeHost is no parent for it
    monkeypatch.setattr(context, "get_main_window", lambda: host)
    return host, window


MENU = "Analysis/Wavefunction/ELF Analyzer..."


def test_undo_after_opening_keeps_the_molecule(context, qapp, monkeypatch):
    host, window = _with_host(context, monkeypatch)
    assert window.load_file(os.path.join(FOLDER, "benzene.wfn"))
    assert host.undo_stack == [context.current_molecule]
    assert context.current_molecule.GetNumAtoms() == 12
    assert not host.has_unsaved_changes and host.titles == 1
    window.close()


def test_menu_loads_the_file_the_host_shows_now(context, qapp, monkeypatch, tmp_path):
    """Another functional or charge: the same nuclei in another file."""
    host, window = _with_host(context, monkeypatch)
    window.spacing_spin.setValue(0.5)
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    grid = window.grid

    other = _copy(tmp_path / "other.wfn")
    shown = context.current_molecule
    context.project = str(other)
    window.follow_host()
    assert "elf_surface" not in context.plotter.actors
    assert "now shows other.wfn" in window.status.text()
    assert "still holds h2o_631gd.wfn" in window.status.text()
    assert window.grid is grid and context.save() == {}
    window.start_calculation()
    assert window._worker is None

    # Saved as a project, the document is still that of the other file.
    context.project = str(tmp_path / "work.pmeprj")
    window.follow_host()
    assert "elf_surface" not in context.plotter.actors

    context.project = str(other)
    host.has_unsaved_changes = True
    context.menus[MENU]()
    assert context.windows[plugin.WINDOW_ID] is window
    assert window.path == str(other) and window.grid is None
    assert context.current_molecule is shown and host.asked == 0
    assert host.undo_stack == [shown] and host.has_unsaved_changes
    window.follow_host()
    assert "Press Calculate" in window.status.text()

    # Steps the user can undo are not lost.
    host.undo_stack = [None, shown]
    context.project = str(_copy(tmp_path / "third.wfn"))
    context.menus[MENU]()
    assert window.path == context.project and host.undo_stack == [None, shown]
    window.close()


def test_saving_the_project_does_not_hide_the_surface(context, qapp, tmp_path):
    window = _calculated(context, qapp)
    for name in ("one.pmeprj", "two.pmeprj"):
        context.project = str(tmp_path / name)
        window.follow_host()
        assert "elf_surface" in context.plotter.actors
        assert context.save()["wfn"] == window.path
    window.close()


def test_moved_atoms_hide_the_surface_until_undo(context, qapp):
    window = _calculated(context, qapp)
    before, grid = context.current_molecule, window.grid
    moved = Chem.Mol(before)
    moved.GetConformer().SetAtomPosition(1, (3.0, 0.0, 0.0))
    context.current_molecule = moved
    window.follow_host()
    assert "elf_surface" not in context.plotter.actors
    assert "Undo brings it back" in window.status.text()
    assert context.save() == {}
    window.start_calculation()
    assert window._worker is None

    context.current_molecule = before
    window.follow_host()
    assert window.grid is grid and "elf_surface" in context.plotter.actors
    assert "Done" in window.status.text()
    window.close()


def test_a_new_file_starts_without_the_plane_offset(context, qapp):
    window = _opened(context, "benzene.wfn")
    window.open_slice()
    window._slice.size_spin.setValue(20)
    window._slice.offset_spin.setValue(0.5)
    window._slice.recompute()
    assert "C1-C3-C5, offset +0.50 bohr" in window._slice.figure.axes[0].get_title()
    state = json.loads(json.dumps(context.save()))
    assert settings.load_settings()["slice_offset"] == 0.0

    assert window.load_file(os.path.join(FOLDER, "cubane.wfn"))
    window.open_slice()
    assert window._slice.offset_spin.value() == 0.0
    assert window._slice.elf_slice.plane.origin == pytest.approx(window.wfn.coords[0])
    assert "C1-C3-C5, no offset" in window._slice.figure.axes[0].get_title()

    assert window.load_file(state["wfn"])
    assert window.restore(state["wfn"], state["options"])  # a project keeps its own
    window.open_slice()
    assert window._slice.offset_spin.value() == 0.5
    window.close()


def test_map_is_marked_when_its_controls_change(context, qapp):
    window = _opened(context, "cubane.wfn")
    window.open_slice()
    view = window._slice
    view.size_spin.setValue(20)
    view.recompute()
    assert view.note.text() == ""
    for control, value in (
        (view.offset_spin, 1.0),
        (view.margin_spin, 5.0),
        (view.size_spin, 30),
    ):
        old = control.value()
        control.setValue(value)
        assert "Out of date" in view.note.text()
        assert "plane C1-C3-C5, no offset" in view.note.text()
        control.setValue(old)
        assert view.note.text() == ""
    view.atom_combos[2].setCurrentIndex(8)
    assert "Out of date" in view.note.text()
    view.recompute()
    assert view.note.text() == ""
    assert view.elf_slice.label == "plane C1-C3-C9, no offset"
    window.close()


def test_large_map_is_calculated_beside_the_window(context, qapp, monkeypatch):
    from elf_analyzer import slice_window

    window = _opened(context, "h2o_631gd.wfn")
    window.open_slice()
    view = window._slice
    first = view.elf_slice
    monkeypatch.setattr(slice_window, "_DIRECT", 0)
    view.size_spin.setValue(60)
    view.recompute()
    assert view._worker is not None and view.elf_slice is first
    assert view.cancel_button.isEnabled()
    view.cancel()
    qapp.processEvents()
    assert view._worker is None and view.elf_slice is first
    assert "cancelled" in view.note.text() and "Out of date" in view.note.text()

    view.recompute()
    worker = view._worker
    view.size_spin.setValue(50)  # changed while the map of 60 points is calculated
    assert worker.wait(30000)
    qapp.processEvents()
    assert view._worker is None and max(view.elf_slice.elf.shape) == 60
    assert "Out of date" in view.note.text()

    view.recompute()
    window.close()
    assert view._worker is None and view.elf_slice is None


def test_failed_map_is_reported(context, qapp, monkeypatch):
    from elf_analyzer import elf, slice_window

    window = _opened(context, "h2o_631gd.wfn")
    window.open_slice()
    monkeypatch.setattr(slice_window, "_DIRECT", 0)

    def fail(*_args, **_kwargs):
        raise MemoryError

    monkeypatch.setattr(elf, "evaluate_plane", fail)
    window._slice.recompute()
    assert window._slice._worker.wait(30000)
    qapp.processEvents()
    assert "could not be calculated: MemoryError" in window._slice.note.text()
    window.close()


def test_files_get_the_ending_of_the_chosen_type(context, qapp, tmp_path, monkeypatch):
    window = _opened(context, "h2o_631gd.wfn")
    window.open_slice()
    offered = []
    answers = iter(
        [
            (str(tmp_path / "map"), "PDF Document (*.pdf)"),
            (str(tmp_path / "map"), "PDF Document (*.pdf)"),
            (str(tmp_path / "data"), "All Files (*)"),
        ]
    )

    def dialog(_parent, _title, name, _filters):
        offered.append(os.path.basename(name))
        return next(answers)

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", dialog)
    asked = []

    def question(*args):
        asked.append(args[2])
        return QtWidgets.QMessageBox.StandardButton.No

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", question)
    window._slice.save_image()
    path = tmp_path / "map.pdf"
    assert path.read_bytes().startswith(b"%PDF")
    path.write_text("kept")
    window._slice.save_image()
    assert asked == ["map.pdf exists already. Replace it?"]
    assert path.read_text() == "kept"
    window._slice.export_csv()
    text = (tmp_path / "data.csv").read_text(encoding="utf-8")
    assert "# Plane: plane O1-H2-H3, no offset" in text
    assert offered[0] == "h2o_631gd_elf_slice.png"
    assert offered[2] == "h2o_631gd_elf_slice.csv"
    window.close()


def test_exported_cube_names_what_the_view_leaves_out(
    context, qapp, tmp_path, monkeypatch
):
    window = _calculated(context, qapp)
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *a: (str(tmp_path / "w"), "Gaussian Cube Files (*.cube *.cub)"),
    )
    window.export_cube()
    assert (tmp_path / "w.cube").is_file()
    assert "densities below 0.0001" in window.status.text()
    window.close()


def test_failed_drawing_is_reported(context, qapp, monkeypatch):
    from elf_analyzer import elf

    window = _calculated(context, qapp)

    def fail(*_args, **_kwargs):
        raise MemoryError("Unable to allocate")

    monkeypatch.setattr(elf, "isosurface_mesh", fail)
    window.change_settings({"isovalue": 0.7})
    assert "could not be drawn: Unable to allocate" in window.status.text()
    window.close()


def _open_project(context, qapp, state):
    context.load(state)
    for _ in range(3):
        qapp.processEvents()


def test_project_without_its_file_loses_nothing(context, qapp, tmp_path):
    path = _copy(tmp_path / "w.wfn")
    window = _opened(context, "h2o_631gd.wfn")
    assert window.load_file(str(path))
    window.change_settings({"isovalue": 0.7})
    state = json.loads(json.dumps(context.save()))
    window.close()
    path.unlink()

    molecule = context.current_molecule
    context.project = str(tmp_path / "p.pmeprj")
    _open_project(context, qapp, state)
    assert "was not found" in context.messages[-1]
    assert context.save() == state
    context._current_molecule = Chem.MolFromSmiles("C")  # another document
    assert context.save() == {}
    context._current_molecule = molecule
    for reset in context.resets:
        reset()
    assert context.save() == {}


def test_copied_project_reads_the_file_beside_it(context, qapp, tmp_path):
    for name in ("old", "new"):
        (tmp_path / name).mkdir()
        _copy(tmp_path / name / "w.wfn")
    window = _opened(context, "h2o_631gd.wfn")
    assert window.load_file(str(tmp_path / "old" / "w.wfn"))
    state = json.loads(json.dumps(context.save()))
    context.project = str(tmp_path / "new" / "p.pmeprj")
    _open_project(context, qapp, state)
    window = context.windows[plugin.WINDOW_ID]
    assert window.path == str(tmp_path / "new" / "w.wfn")
    window.close()


def test_project_options_do_not_become_the_defaults(context, qapp):
    window = _opened(context, "h2o_631gd.wfn")
    state = json.loads(json.dumps(context.save()))
    state["options"].update(isovalue=0.6, surface_color="#ef4444", grid_spacing=0.45)
    context.modified = 0
    assert window.restore(state["wfn"], state["options"])
    window.open_slice()
    assert context.modified == 0  # opening a project changes nothing

    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()
    window.opacity_spin.setValue(0.5)
    saved = settings.load_settings()
    assert saved["opacity"] == 0.5
    for key in ("isovalue", "surface_color", "grid_spacing"):
        assert saved[key] == settings.DEFAULTS[key]
    window.close()


def test_changed_options_and_slice_atoms_mark_the_project(context, qapp):
    window = _opened(context, "cubane.wfn")
    window.open_slice()
    assert context.modified == 0
    window.iso_spin.setValue(0.7)
    assert context.modified == 1
    window.change_settings({"isovalue": 0.7})
    assert context.modified == 1
    window._slice.atom_combos[1].setCurrentIndex(5)
    assert context.modified == 2
    window.close()


def test_title_uses_a_font_that_has_the_signs(monkeypatch):
    from types import SimpleNamespace

    from elf_analyzer import slice_window

    fonts = [SimpleNamespace(name="DejaVu Sans"), SimpleNamespace(name="Meiryo")]
    monkeypatch.setattr(slice_window.fontManager, "ttflist", fonts)
    assert slice_window.title_fonts("ELF (Å) — a.wfn") == ["sans-serif"]
    assert slice_window.title_fonts("ELF — 水.wfn") == ["sans-serif", "Meiryo"]


def test_file_name_with_dollar_signs_is_no_formula(context, qapp, tmp_path):
    window = _opened(context, "h2o_631gd.wfn")
    assert window.load_file(str(_copy(tmp_path / "a$b^$c.wfn")))
    window.open_slice()
    window._slice.canvas.draw()
    assert "a$b^$c.wfn" in window._slice.figure.axes[0].get_title()
    window.close()


# -- result files and cube files ---------------------------------------------


def _through_dialogs(monkeypatch, save=None, load=None):
    """Answer the file dialogs of the Results button."""
    from elf_analyzer import results_button

    dialog = results_button.QFileDialog
    several = isinstance(load, list)
    monkeypatch.setattr(dialog, "getSaveFileName", lambda *_a: (save or "", ""))
    monkeypatch.setattr(
        dialog, "getOpenFileName", lambda *_a: ("" if several else load, "")
    )
    monkeypatch.setattr(dialog, "getOpenFileNames", lambda *_a: (load, ""))


def _saved(window, monkeypatch, path):
    """Save the results of *window* with its button."""
    button = window.results_button
    button.update_actions()
    assert button.save_action.isEnabled() and button.load_action.isEnabled()
    # The ending is added; the system has asked before a name that exists comes back.
    name = str(path) if path.exists() else str(path)[: -len(".npz")]
    _through_dialogs(monkeypatch, save=name)
    button.save_action.trigger()
    assert path.is_file()
    return str(path)


def _finish(window, qapp):
    window.start_calculation()
    assert window._worker.wait(30000)
    qapp.processEvents()


def _finish_or_reuse(window, qapp):
    """Calculate; an unchanged grid in memory needs no worker."""
    window.start_calculation()
    if window._worker is not None:
        assert window._worker.wait(30000)
        qapp.processEvents()


def test_results_come_back_without_the_wavefunction_file(
    context, qapp, tmp_path, monkeypatch
):
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    window.results_button.update_actions()
    assert not window.results_button.save_action.isEnabled()
    copied = _copy(tmp_path / "copy.wfn")
    assert window.load_file(str(copied))
    window.spacing_spin.setValue(0.5)
    window.margin_spin.setValue(2.0)
    window.iso_spin.setValue(0.75)
    _finish(window, qapp)
    grid, options = window.grid, context.save()["options"]
    path = _saved(window, monkeypatch, tmp_path / "saved.npz")
    window.close()
    copied.unlink()

    context._current_molecule = None
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.grid is None
    modified = context.modified
    _through_dialogs(monkeypatch, load=path)
    window.results_button.load_action.trigger()
    for name in ("rho", "elf"):
        assert np.allclose(getattr(window.grid, name), getattr(grid, name), rtol=1e-6)
    assert window.grid.spacing == grid.spacing and window.grid.version == grid.version
    assert "elf_surface" in context.plotter.actors
    assert window._worker is None and context.modified == modified
    assert "calculated with v" in window.status.text()
    assert window.iso_spin.value() == 0.75
    state = json.loads(json.dumps(context.save()))
    assert state["options"] == options and state["wfn"] == path

    # The wavefunction is in the file as well.
    window.spacing_spin.setValue(0.48)
    _finish(window, qapp)
    assert window.grid.spacing == 0.48
    window.close()

    # A project that names the result file shows the results at once.
    context.plotter.actors.clear()
    context.load(state)
    for _ in range(3):
        qapp.processEvents()
    window = context.windows[plugin.WINDOW_ID]
    assert window.grid.spacing == 0.5
    assert "elf_surface" in context.plotter.actors
    window.close()


def test_results_beside_the_open_wavefunction_file(
    context, qapp, tmp_path, monkeypatch
):
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    source = str(_copy(tmp_path / "copy.wfn"))
    assert window.load_file(source)
    window.spacing_spin.setValue(0.5)
    _finish(window, qapp)
    context.project = source  # as opened by the host
    path = _saved(window, monkeypatch, tmp_path / "saved.npz")
    molecule = context.current_molecule
    assert window.load_file(path)
    assert context.current_molecule is molecule  # the document stays
    window.follow_host()
    assert "elf_surface" in context.plotter.actors
    context.menus[MENU]()  # only raises the window
    assert window.path == path and window.grid is not None

    # Saving over the open file is no change by somebody else.
    _saved(window, monkeypatch, tmp_path / "saved.npz")
    _finish_or_reuse(window, qapp)
    assert window.path == path and "changed" not in window.status.text()

    context.project = str(_copy(tmp_path / "another.wfn"))
    window.follow_host()
    assert "elf_surface" not in context.plotter.actors
    window.close()


def test_foreign_result_files_are_refused(context, tmp_path, monkeypatch):
    from elf_analyzer.results import Results, save_results

    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file(os.path.join(FOLDER, "h2o_631gd.wfn"))
    wfn, shown = window.wfn, []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "critical", lambda *a: shown.append(a[2])
    )
    foreign, damaged = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    save_results(foreign, "Another Analyzer", Results({"wfn": wfn}))
    save_results(damaged, gui_module()._RESULTS, Results({"wfn": wfn}))
    assert not window.load_file(foreign) and "Another Analyzer" in shown[0]
    assert not window.load_file(damaged) and "results" in shown[1]
    assert window.wfn is wfn
    window.close()


def gui_module():
    from elf_analyzer import gui

    return gui


def test_a_cube_file_gives_the_same_surface(context, qapp, tmp_path, monkeypatch):
    from elf_analyzer import elf

    window = _calculated(context, qapp)
    before = context.plotter.actors["elf_surface"]
    path = str(tmp_path / "elf.cube")
    elf.write_cube(path, window.wfn, window.grid)
    _through_dialogs(monkeypatch, load=path)
    window.results_button.cube_action.trigger()
    after = context.plotter.actors["elf_surface"]
    assert after.n_points == pytest.approx(before.n_points, rel=0.01)
    assert np.allclose(after.bounds, before.bounds, atol=0.01)
    assert "cube file" in window.file_label.text()
    assert "does not store cube files" in window.status.text()
    assert not window.calc_button.isEnabled() and not window.slice_button.isEnabled()
    assert context.save() == {}

    saved = _saved(window, monkeypatch, tmp_path / "saved.npz")
    assert window.load_file(saved) and window.grid.rho is None
    assert "elf_surface" in context.plotter.actors

    text = (tmp_path / "elf.cube").read_text("utf-8").replace("E-01", "E+01")
    (tmp_path / "rho.cube").write_text(text, "utf-8")
    shown = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "critical", lambda *a: shown.append(a[2])
    )
    _through_dialogs(monkeypatch, load=str(tmp_path / "rho.cube"))
    window.results_button.cube_action.trigger()
    assert "does not hold ELF" in shown[0] and window.path == saved
    window.close()


OWN_MATERIAL = {"ambient": 0.1, "diffuse": 0.9, "specular": 0.2}
SOFT_MATERIAL = {"ambient": 0.65, "diffuse": 0.25, "specular": 0.0}


class MaterialPlotter(FakePlotter):
    """Gives each actor a real material, and remembers the actors it removed."""

    def __init__(self):
        super().__init__()
        self.removed = []

    @staticmethod
    def actor():
        actor = pv.Actor()
        for key, value in OWN_MATERIAL.items():
            setattr(actor.prop, key, value)
        return actor

    def add_mesh(self, mesh, name, **kwargs):
        assert not set(kwargs) & set(OWN_MATERIAL)
        super().add_mesh(mesh, name, **kwargs)
        self.actors[name] = self.actor()

    def remove_actor(self, name, render=True):
        if name in self.actors:
            self.removed.append(self.actors[name])
        super().remove_actor(name, render=render)


def _material(actor):
    return {key: getattr(actor.prop, key) for key in OWN_MATERIAL}


def _surfaces(context):
    shown = [context.plotter.actors[name] for name in ("elf_surface",)]
    assert _material(context.plotter.actors["atoms"]) == _material(pv.Actor())
    return shown


def test_soft_shading_changes_only_the_surface_and_survives_a_redraw(context, qapp):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp)
    assert window.soft_check.text() == "Soft shading"
    assert not window.soft_check.isChecked()
    first = _surfaces(context)
    assert all(_material(actor) == OWN_MATERIAL for actor in first)

    for _ in range(2):  # applied to the surface that is shown, without drawing it anew
        window.soft_check.setChecked(True)
        assert all(a is b for a, b in zip(_surfaces(context), first))
        assert all(_material(actor) == SOFT_MATERIAL for actor in first)
        window.soft_check.setChecked(False)
        assert all(a is b for a, b in zip(_surfaces(context), first))
        assert all(_material(actor) == OWN_MATERIAL for actor in first)

    window.soft_check.setChecked(True)
    window.opacity_spin.setValue(0.5)
    window.draw() if hasattr(window, "draw") else window._redraw()
    again = _surfaces(context)
    assert all(a is not b for a, b in zip(again, first))
    assert all(_material(actor) == SOFT_MATERIAL for actor in again)
    window.soft_check.setChecked(
        False
    )  # also right for a surface drawn while it was on
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    window.close()


def test_soft_shading_values_can_be_changed(context, qapp):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp)
    check = window.soft_check
    values = {key: spin.value() for key, spin in check.spins.items()}
    assert values == SOFT_MATERIAL
    assert not any(spin.isEnabled() for spin in check.spins.values())
    first = _surfaces(context)
    check.setChecked(True)
    assert all(spin.isEnabled() for spin in check.spins.values())
    chosen = {"ambient": 0.4, "diffuse": 0.5, "specular": 0.3}
    for key, value in chosen.items():
        check.spins[key].setValue(value)
    assert all(a is b for a, b in zip(_surfaces(context), first))
    assert all(_material(actor) == chosen for actor in first)
    window.opacity_spin.setValue(0.5)
    assert all(_material(actor) == chosen for actor in _surfaces(context))
    check.setChecked(False)
    assert not any(spin.isEnabled() for spin in check.spins.values())
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    check.setChecked(True)  # the values stay until the window is closed
    assert all(_material(actor) == chosen for actor in _surfaces(context))
    window.close()
    assert {key: spin.value() for key, spin in check.spins.items()} == SOFT_MATERIAL
    window = _calculated(context, qapp)
    values = {key: spin.value() for key, spin in window.soft_check.spins.items()}
    assert values == SOFT_MATERIAL
    window.close()


@pytest.mark.parametrize("leave", ["close", "reject", "new document"])
def test_soft_shading_ends_with_the_window(context, qapp, leave):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp)
    window.soft_check.setChecked(True)
    shown = _surfaces(context)
    context.plotter.removed.clear()
    if leave == "new document":
        for reset in context.resets:
            reset()
    else:
        getattr(window, leave)()
    assert not window.isVisible() and not window.soft_check.isChecked()
    assert set(shown) <= set(context.plotter.removed)
    assert all(_material(actor) == OWN_MATERIAL for actor in shown)
    assert list(context.plotter.actors) == ["atoms"]
    assert _material(context.plotter.actors["atoms"]) == _material(pv.Actor())

    window = _calculated(context, qapp)
    assert not window.soft_check.isChecked()
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    window.close()


def test_soft_shading_is_not_stored(context, qapp, tmp_path, monkeypatch):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp)
    project, modified = context.save(), context.modified
    plain = _saved(window, monkeypatch, tmp_path / "plain.npz")
    window.soft_check.setChecked(True)
    assert context.save() == project and context.modified == modified
    assert not any("soft" in key for key in window.settings)
    path = _saved(window, monkeypatch, tmp_path / "soft.npz")
    with np.load(plain) as one, np.load(path) as other:
        assert set(one.files) == set(other.files)
        assert all(np.array_equal(one[key], other[key]) for key in one.files)

    assert window.load_file(path)  # the option stays as it is
    assert window.soft_check.isChecked()
    assert all(_material(actor) == SOFT_MATERIAL for actor in _surfaces(context))
    window.close()
    assert not list(tmp_path.glob("settings.json")) or "soft" not in (
        tmp_path / "settings.json"
    ).read_text(encoding="utf-8")
