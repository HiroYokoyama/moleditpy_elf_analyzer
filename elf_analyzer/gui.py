"""Main window and 3D viewer integration for the ELF Analyzer plugin."""

from __future__ import annotations

import hashlib
import logging
import os
import threading

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from . import _same_file, elf, settings
from .results import (
    CUBE_NOTE,
    has_orbitals,
    is_result_file,
    load_results,
    read_cube,
    save_results,
    spacing_text,
)
from .results_button import ResultsButton
from .slice_window import SliceWindow, with_ending
from .soft_shading import SoftShadingCheck
from .wavefunction import BOHR_TO_ANGSTROM, WfnError, read_wfn
from .workers import retire

_LOG = logging.getLogger(__name__)
_RESULTS = "ELF Analyzer"
_OVERLAY = "elf_surface"
_SURFACE_KEYS = frozenset(
    {"show_surface", "isovalue", "surface_color", "opacity", "smooth"}
)
_SAME_ATOM = 0.01  # Angstrom


def file_digest(path):
    """SHA-256 of the content of a file, or None if it cannot be read."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def discard(window):
    """Shut down a closed window before releasing it."""
    window._stop_worker()
    window.close_slice()
    window.timer.stop()
    window.clear_overlay()
    window.deleteLater()


def build_molecule(wfn):
    """Build an RDKit 3D molecule from *wfn* with distance-based bonds."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    mol = Chem.RWMol()
    table = Chem.GetPeriodicTable()
    real_indices = []
    for i, (symbol, charge) in enumerate(zip(wfn.symbols, wfn.charges)):
        if float(charge) <= 0.0:
            atomic_num = 0
        elif symbol in ("D", "T"):
            atomic_num = 1
        else:
            try:
                atomic_num = table.GetAtomicNumber(symbol)
            except RuntimeError:
                atomic_num = 0
        if atomic_num > 0:
            real_indices.append(i)
        atom = Chem.Atom(atomic_num)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    coords_ang = wfn.coords * BOHR_TO_ANGSTROM
    conf = Chem.Conformer(len(wfn.symbols))
    for i, pos in enumerate(coords_ang):
        conf.SetAtomPosition(i, pos.tolist())
    mol.AddConformer(conf, assignId=True)
    if len(real_indices) == len(wfn.symbols):
        result = mol.GetMol()
        try:
            rdDetermineBonds.DetermineConnectivity(result)
        except (ValueError, RuntimeError):
            pass
    else:
        if len(real_indices) > 1:
            sub = Chem.RWMol()
            sub_conf = Chem.Conformer(len(real_indices))
            for sub_i, orig_i in enumerate(real_indices):
                src = mol.GetAtomWithIdx(orig_i)
                atom = Chem.Atom(src.GetAtomicNum())
                atom.SetNoImplicit(True)
                sub.AddAtom(atom)
                sub_conf.SetAtomPosition(sub_i, coords_ang[orig_i].tolist())
            sub.AddConformer(sub_conf, assignId=True)
            sub_mol = sub.GetMol()
            try:
                rdDetermineBonds.DetermineConnectivity(sub_mol)
            except (ValueError, RuntimeError):
                pass
            for bond in sub_mol.GetBonds():
                mol.AddBond(
                    real_indices[bond.GetBeginAtomIdx()],
                    real_indices[bond.GetEndAtomIdx()],
                    bond.GetBondType(),
                )
        result = mol.GetMol()
    result.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(result)
    return result


def share_molecule(context, mol):
    """Make *mol*, whose bonds come from the distances alone, the host's molecule.

    MoleditPy then offers no 3D optimization and takes the properties from the atoms,
    as for an XYZ file read without bond orders.
    """
    mol.SetIntProp("_xyz_skip_checks", 1)
    host = context.get_main_window()
    if host is not None:
        host.is_xyz_derived = True
    context.current_molecule = mol


def same_elements(first, second):
    """Whether two RDKit molecules have the same elements in the same order."""
    if first is None or second is None:
        return False
    return [a.GetAtomicNum() for a in first.GetAtoms()] == [
        a.GetAtomicNum() for a in second.GetAtoms()
    ]


def same_geometry(first, second):
    """Whether two RDKit molecules have the same elements at the same positions."""
    if not same_elements(first, second):
        return False
    if first.GetNumConformers() == 0 or second.GetNumConformers() == 0:
        return False
    c1 = np.array(first.GetConformer().GetPositions())
    c2 = np.array(second.GetConformer().GetPositions())
    return bool(np.allclose(c1, c2, atol=_SAME_ATOM))


class _GridWorker(QThread):
    progressed = Signal(str, float)
    finished_grid = Signal(object)
    failed = Signal(str)

    def __init__(self, wfn, spacing, margin, parent=None):
        super().__init__(parent)
        self.wfn = wfn
        self.spacing = spacing
        self.margin = margin
        self._cancel = threading.Event()

    def requestInterruption(self):
        self._cancel.set()
        super().requestInterruption()

    def run(self):
        cancel = self._cancel
        try:
            grid = elf.compute_grid(
                self.wfn,
                spacing=self.spacing,
                margin=self.margin,
                progress=lambda msg, frac: (
                    None if cancel.is_set() else self.progressed.emit(msg, frac)
                ),
                cancelled=cancel.is_set,
            )
        except (ValueError, RuntimeError, ArithmeticError, MemoryError, OSError) as exc:
            if not cancel.is_set():
                self.failed.emit(str(exc))
            return
        if not cancel.is_set() and grid is not None:
            self.finished_grid.emit(grid)


class ElfDialog(QDialog):
    """Main dialog of the ELF Analyzer plugin."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.setWindowTitle("ELF Analyzer")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.Window)
        self.resize(440, 440)

        self.settings = settings.load_settings()
        self.wfn = None
        self.path = ""
        self.grid = None
        self._molecule = None
        self._actor = None  # the surface as drawn last
        self._moved = False  # the atoms are not at the geometry of the file
        self._host_file = None  # the current file of the host at the last look
        self._other = None  # a wavefunction file the host opened after this one
        self._cut = False  # the surface drawn last is cut by the box
        self._worker = None
        self._calc_id = 0
        self._slice = None
        self._slice_atoms = None  # A1-A3 of the project, until the slice is opened
        self._grid_status = ""
        self._ready_status = ""
        self.results_for = None  # the file that the host had open with these results
        self._digest = None  # of the file when it was read
        self._reread_note = ""
        self._electron_note = ""
        self.opening = False

        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.follow_host)

        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self.open_button = QPushButton("Open WFN/WFX File...")
        self.open_button.setAutoDefault(False)
        self.open_button.clicked.connect(self.choose_file)
        top.addWidget(self.open_button)
        self.file_label = QLabel("No file opened.")
        self.file_label.setWordWrap(True)
        top.addWidget(self.file_label, 1)
        layout.addLayout(top)

        grid_box = QGroupBox("3D Grid Calculation")
        grid_form = QFormLayout(grid_box)
        self.spacing_spin = QDoubleSpinBox()
        self.spacing_spin.setRange(0.05, 0.50)
        self.spacing_spin.setDecimals(2)
        self.spacing_spin.setSingleStep(0.02)
        self.spacing_spin.setValue(self.settings["grid_spacing"])
        grid_form.addRow("Spacing (bohr):", self.spacing_spin)

        self.margin_spin = QDoubleSpinBox()
        self.margin_spin.setRange(0.5, 10.0)
        self.margin_spin.setDecimals(1)
        self.margin_spin.setSingleStep(0.5)
        self.margin_spin.setValue(self.settings["grid_margin"])
        grid_form.addRow("Margin (bohr):", self.margin_spin)

        calc_row = QHBoxLayout()
        self.calc_button = QPushButton("Calculate ELF Grid")
        self.calc_button.setAutoDefault(False)
        self.calc_button.setEnabled(False)
        self.calc_button.clicked.connect(self.start_calculation)
        calc_row.addWidget(self.calc_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_calculation)
        calc_row.addWidget(self.cancel_button)
        grid_form.addRow(calc_row)
        layout.addWidget(grid_box)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        surf_box = QGroupBox("3D Isosurface & Appearance")
        surf_form = QFormLayout(surf_box)

        self.show_check = QCheckBox("Show ELF isosurface in 3D view")
        self.show_check.setChecked(self.settings["show_surface"])
        self.show_check.toggled.connect(
            lambda on: self.change_settings({"show_surface": on})
        )
        surf_form.addRow(self.show_check)

        self.iso_spin = QDoubleSpinBox()
        self.iso_spin.setRange(0.05, 0.99)
        self.iso_spin.setDecimals(2)
        self.iso_spin.setSingleStep(0.05)
        self.iso_spin.setValue(self.settings["isovalue"])
        self.iso_spin.valueChanged.connect(
            lambda v: self.change_settings({"isovalue": v})
        )
        surf_form.addRow("ELF isovalue:", self.iso_spin)

        self.color_choice = QComboBox()
        for key, label in settings.ISOSURFACE_COLORS.items():
            self.color_choice.addItem(label, key)
        self.color_choice.setCurrentIndex(
            max(0, self.color_choice.findData(self.settings["surface_color"]))
        )
        self.color_choice.currentIndexChanged.connect(
            lambda _: self.change_settings(
                {"surface_color": self.color_choice.currentData()}
            )
        )
        surf_form.addRow("Surface color:", self.color_choice)

        self.opacity_spin = QDoubleSpinBox()
        self.opacity_spin.setRange(0.05, 1.0)
        self.opacity_spin.setDecimals(2)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(self.settings["opacity"])
        self.opacity_spin.valueChanged.connect(
            lambda v: self.change_settings({"opacity": v})
        )
        surf_form.addRow("Opacity:", self.opacity_spin)

        self.soft_check = SoftShadingCheck(self.context, (_OVERLAY,))
        surf_form.addRow(self.soft_check.row)

        self.smooth_check = QCheckBox("Smooth isosurface")
        self.smooth_check.setChecked(self.settings["smooth"])
        self.smooth_check.toggled.connect(
            lambda on: self.change_settings({"smooth": on})
        )
        surf_form.addRow(self.smooth_check)

        layout.addWidget(surf_box)

        bottom = QHBoxLayout()
        self.slice_button = QPushButton("2D Plane Slice...")
        self.slice_button.setAutoDefault(False)
        self.slice_button.setEnabled(False)
        self.slice_button.clicked.connect(self.open_slice)
        bottom.addWidget(self.slice_button)
        self.cube_button = QPushButton("Export Cube...")
        self.cube_button.setAutoDefault(False)
        self.cube_button.setEnabled(False)
        self.cube_button.clicked.connect(self.export_cube)
        bottom.addWidget(self.cube_button)
        self.results_button = ResultsButton(
            self, "ELF Analyzer", "elf", self.load_file, self._say, ("ELF",)
        )
        bottom.addWidget(self.results_button)
        bottom.addStretch(1)
        layout.addLayout(bottom)

        self.status = QLabel("Open a .wfn or .wfx file to start.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def change_settings(self, patch):
        old = self.settings
        self.settings = settings.sanitize({**self.settings, **patch})
        changed = {k: v for k, v in self.settings.items() if v != old[k]}
        if not changed:
            return
        settings.save_changes(changed)
        self._mark_modified()
        if self.grid is not None and any(
            self.settings[k] != old[k] for k in _SURFACE_KEYS
        ):
            self.draw()

    def _mark_modified(self):
        """Tell the host that the project would now be saved differently."""
        if self.wfn is not None and self.state_for_project():
            self.context.mark_project_modified()

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Wavefunction File",
            os.path.dirname(self.path) if self.path else "",
            "Wavefunction Files (*.wfn *.wfx);;All Files (*)",
        )
        if path:
            self.load_file(path)

    def _prepare_host_for_new_file(self):
        host = self.context.get_main_window()
        if host is None:
            return True
        if not host.state_manager.check_unsaved_changes():
            return False
        self._stop_worker()
        self.close_slice()
        self.clear_overlay()
        self.opening = True
        try:
            host.edit_actions_manager.clear_all(skip_check=True)
        finally:
            self.opening = False
        return True

    def _say(self, text):
        self.status.setText(text)

    def is_busy(self):
        return self._worker is not None

    def results_writer(self):
        """A function that saves the present result to a path, or None."""
        wfn, grid = self.wfn, self.grid
        if wfn is None or grid is None:
            return None
        options = {key: self.settings[key] for key in settings.PROJECT_KEYS}
        atoms = self._chosen_atoms()
        if atoms:
            options["slice_atoms"] = atoms
        data = {"settings": options}

        def write(path):
            save_results(path, _RESULTS, elf.to_results(wfn, grid, data))
            if self.wfn is wfn and _same_file(path, self.path):
                self._digest = file_digest(path)

        return write

    def load_cubes(self, paths):
        """Show the ELF of a cube file; WfnError if it holds something else."""
        self.load_file(paths[0], saved=elf.cube_results(read_cube(paths[0])))

    def load_file(self, path, expected=None, reread=False, saved=None):
        """Read *path* and show its molecule in a new document.

        It is a wavefunction or a result file, unless *saved* has its content.

        The document stays if *expected*, its molecule, is given, or if *reread*
        and the file still holds the molecule that is shown.
        """
        digest = file_digest(path)
        kind = "results" if is_result_file(path) else "wavefunction"
        try:
            if saved is None and is_result_file(path):
                saved = load_results(path, _RESULTS)
            wfn = read_wfn(path) if saved is None else saved.wfn
            if saved is None or has_orbitals(wfn):
                elf.validate_wavefunction(wfn)
            grid = None if saved is None else elf.from_results(saved)
        except IndexError:
            QMessageBox.critical(
                self,
                "ELF Analyzer",
                "Could not read wavefunction:\n"
                "The file has functions beyond g, which are not supported.",
            )
            return False
        except (OSError, WfnError, MemoryError) as exc:
            QMessageBox.critical(self, "ELF Analyzer", f"Could not read {kind}:\n{exc}")
            return False
        reread = reread or grid is not None
        shown = self.context.current_molecule if reread else None
        if same_geometry(build_molecule(wfn), shown):
            expected = shown
        if expected is not None and not same_geometry(build_molecule(wfn), expected):
            self.status.setText(
                f"{os.path.basename(path)} does not match the project molecule."
            )
            return False
        if expected is None and not self._prepare_host_for_new_file():
            return False
        self._stop_worker()
        self.close_slice()
        self.clear_overlay()
        if not reread or path != self.path:
            self.settings = {**self.settings, "slice_offset": 0.0}
        self._moved, self._other, self._host_file = False, None, None
        self.wfn = wfn
        self.path = path
        self.grid = None
        self._slice_atoms = None
        self._digest = digest
        self._reread_note = ""
        self.results_for = None
        orbitals = has_orbitals(wfn)
        self.calc_button.setEnabled(orbitals)
        self.slice_button.setEnabled(orbitals)
        self.cube_button.setEnabled(False)
        if not orbitals:
            shell_kind = "cube file"
        elif elf.is_open_shell(wfn):
            alpha, beta = (float(occ.sum()) for occ in wfn.spin_occupations())
            shell_kind = f"open-shell, {alpha:g} α + {beta:g} β"
        else:
            shell_kind = "closed-shell"
        has_edf = len(wfn.core_centers) > 0
        has_ecp = has_edf or (orbitals and bool(wfn.missing_cores()))
        if has_edf:
            core_note = ", valence ELF (EDF core excluded)"
            status_note = (
                " This file has an EDF core, so ELF is the valence ELF"
                " (EDF core excluded)."
            )
        elif has_ecp:
            core_note = ", valence ELF (ECP core absent)"
            status_note = (
                " This file uses an ECP without core densities, so ELF is the"
                " valence ELF."
            )
        else:
            core_note = ""
            status_note = ""
        missing = elf.missing_electrons_note(wfn)
        self._electron_note = f" {missing}" if missing else ""
        status_note += self._electron_note
        self.file_label.setText(
            f"{os.path.basename(path)} ({len(wfn.symbols)} atoms, "
            + (f"{wfn.all_electrons:g} e⁻, " if orbitals else "")
            + f"{shell_kind}{core_note})"
        )
        self.file_label.setToolTip(path)
        self.show_molecule(expected)
        if expected is None or reread:  # a project has its own history
            self._start_history(new_document=expected is None)
        self._grid_status = ""
        self._ready_status = (
            "Press Calculate ELF Grid for 3D isosurfaces or open 2D Plane Slice."
            + status_note
        )
        self.status.setText(self._ready_status)
        if grid is not None:
            self._show_saved(saved, grid)
        return True

    def _show_saved(self, saved, grid):
        """Show the *grid* of a result or cube file with the settings saved with it."""
        self._take_options(saved.options())
        # The host may still show the wavefunction file; the results belong to it.
        self.results_for = self._host_file = self.context.get_current_file()
        if has_orbitals(self.wfn):
            self._take_grid(grid, f", calculated with v{saved.version}")
        else:
            self._electron_note = CUBE_NOTE
            self._take_grid(grid)

    def _start_history(self, new_document):
        """Make the molecule the first undo state, so that Undo does not empty the host.

        In a document that was there before, only if the user has no steps to undo.
        """
        host = self.context.get_main_window()
        if host is None:
            return
        actions = host.edit_actions_manager
        unsaved = False
        if not new_document:
            if len(actions.undo_stack) > 1 or actions.redo_stack:
                return
            unsaved = host.state_manager.has_unsaved_changes
        actions.reset_history()
        host.set_has_unsaved_changes(unsaved)
        host.state_manager.update_window_title()

    def _file_changed(self):
        """Whether the file was rewritten since it was read."""
        return file_digest(self.path) not in (None, self._digest)

    def _read_again(self):
        """Read the rewritten file; return whether its content is loaded now."""
        atoms, before = self._chosen_atoms(), self._molecule
        if not self.load_file(self.path, reread=True):
            self.status.setText(
                "The wavefunction file changed and was not read again;"
                " nothing was calculated."
            )
            return False
        if same_geometry(before, self._molecule):
            self._slice_atoms = atoms
        self._reread_note = " The file had changed and was read again."
        self.status.setText(self.status.text() + self._reread_note)
        return True

    def _refresh_slice(self):
        """Draw the slice from the rewritten file, if it was rewritten."""
        if self.wfn is None or not self._file_changed():
            return False
        if self._read_again():
            self.open_slice()
        return True

    def show_molecule(self, present=None):
        from rdkit import Chem

        self._molecule = build_molecule(self.wfn)
        shown = present
        if shown is None:
            shown = Chem.Mol(self._molecule)
            share_molecule(self.context, shown)
        else:
            self.context.draw_molecule_3d(shown)
        self.timer.start()
        self.context.enter_3d_viewer_mode()
        self.context.reset_3d_camera()

    def is_shown(self):
        current = self.context.current_molecule
        return (
            self.wfn is not None
            and current is not None
            and same_geometry(self._molecule, current)
        )

    def follow_host(self):
        if self.wfn is None:
            self.timer.stop()
            return
        if not same_elements(self._molecule, self.context.current_molecule):
            self._stop_worker()
            self.clear_overlay()
            self.close_slice()
            self.wfn = None
            self.path = ""
            self.grid = None
            self._molecule = None
            self.file_label.setText("No file opened.")
            self.file_label.setToolTip("")
            self._actor = None
            self.calc_button.setEnabled(False)
            self.slice_button.setEnabled(False)
            self.cube_button.setEnabled(False)
            self.timer.stop()
            self.status.setText("Another molecule is shown; ELF results cleared.")
            return
        moved = not self.is_shown()
        other = self._other_wavefunction()
        if (moved, other) != (self._moved, self._other):
            self._moved, self._other = moved, other
            self.draw()
        elif self._actor is not None and self.context.plotter is not None:
            # Only the own actor counts: other analyzers redraw theirs as well.
            if self.context.plotter.actors.get(_OVERLAY) is not self._actor:
                self.draw()

    def _other_wavefunction(self):
        """Another wavefunction file that the host has open by now, or None.

        It stays the other one when the document is then saved as a project.
        """
        path = self.context.get_current_file()
        if path == self._host_file:
            return self._other
        self._host_file = path
        if (
            not isinstance(path, str)
            or os.path.splitext(path)[1].lower() not in (".wfn", ".wfx")
            or not os.path.isfile(path)
        ):
            return self._other
        same = os.path.normcase(os.path.abspath(path)) == os.path.normcase(
            os.path.abspath(self.path)
        )
        return None if same else path

    def _hidden_reason(self):
        """Why the result does not belong to the molecule shown, or ""."""
        name = os.path.basename(self.path)
        if self._other:
            other = os.path.basename(self._other)
            return (
                f"MoleditPy now shows {other}; this window still holds {name}, so its"
                " surface is hidden. Choose ELF Analyzer in the menu to load"
                f" {other}."
            )
        if self._moved:
            return (
                f"The atoms are not where {name} has them, so its ELF surface is"
                " hidden. Undo brings it back."
            )
        return ""

    def start_calculation(self):
        if self.wfn is None or self._worker is not None:
            return
        if self._hidden_reason():
            self.status.setText(self._hidden_reason())
            return
        spacing = self.spacing_spin.value()
        margin = self.margin_spin.value()
        if self._file_changed() and not self._read_again():
            return
        old = self.settings
        self.settings = settings.sanitize(
            {**self.settings, "grid_spacing": spacing, "grid_margin": margin}
        )
        settings.save_changes({k: v for k, v in self.settings.items() if v != old[k]})

        self.open_button.setEnabled(False)
        self.calc_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.status.setText("Calculating ELF grid...")

        self._calc_id += 1
        calc_id = self._calc_id
        worker = _GridWorker(self.wfn, spacing, margin, self)
        worker.progressed.connect(
            lambda text, frac, cid=calc_id: self._on_progress(text, frac, cid)
        )
        worker.finished_grid.connect(
            lambda grid, cid=calc_id: self._on_finished(grid, cid)
        )
        worker.failed.connect(lambda msg, cid=calc_id: self._on_failed(msg, cid))
        worker.finished.connect(lambda cid=calc_id: self._on_worker_done(cid))
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def _on_progress(self, text, frac, calc_id=None):
        if calc_id is not None and calc_id != self._calc_id:
            return
        self.status.setText(text)
        self.progress.setValue(round(100 * max(0.0, min(1.0, frac))))

    def _on_finished(self, grid, calc_id=None):
        if calc_id is not None and calc_id != self._calc_id:
            return
        self._take_grid(grid)
        self.context.mark_project_modified()

    def _take_grid(self, grid, tag=""):
        self.grid = grid
        self.cube_button.setEnabled(True)
        nx, ny, nz = grid.shape
        mode = "open-shell" if grid.open_shell else "closed-shell"
        if not has_orbitals(self.wfn):
            mode = "cube file"
        if len(self.wfn.core_centers):
            core_note = " Valence ELF (EDF core excluded)."
        elif grid.valence_elf:
            core_note = " Valence ELF (ECP core absent)."
        else:
            core_note = ""
        self._grid_status = (
            f"Done ({mode}{tag}): {nx} × {ny} × {nz} grid ({grid.n_points:,} points, "
            f"spacing {spacing_text(grid.spacing)} bohr).{core_note}{self._electron_note}"
            f"{self._reread_note}"
        )
        self.status.setText(self._grid_status)
        self.draw()

    def _on_failed(self, message, calc_id=None):
        if calc_id is not None and calc_id != self._calc_id:
            return
        self.status.setText(f"Calculation failed: {message}")
        QMessageBox.critical(self, "ELF Analyzer", f"Calculation failed:\n{message}")

    def _on_worker_done(self, calc_id=None):
        if calc_id is not None and calc_id != self._calc_id:
            return
        self._worker = None
        self.progress.setVisible(False)
        self.open_button.setEnabled(True)
        self.calc_button.setEnabled(has_orbitals(self.wfn))
        self.cancel_button.setEnabled(False)

    def cancel_calculation(self):
        if self._worker is None:
            return
        self._stop_worker()
        text = "Calculation cancelled."
        if self.grid is not None:
            text += (
                " Still showing the previous grid"
                f" (spacing {spacing_text(self.grid.spacing)} bohr)."
            )
        self.status.setText(text)

    def _stop_worker(self):
        self._calc_id += 1
        worker = self._worker
        if worker is not None:
            self._worker = None
            retire(worker, (worker.progressed, worker.finished_grid, worker.failed))
            self.progress.setVisible(False)
            self.open_button.setEnabled(True)
            self.calc_button.setEnabled(has_orbitals(self.wfn))
            self.cancel_button.setEnabled(False)

    def clear_overlay(self):
        plotter = self.context.plotter
        if plotter is not None:
            try:
                plotter.remove_actor(_OVERLAY, render=False)
                plotter.render()
            except RuntimeError:
                pass

    def draw(self):
        plotter = self.context.plotter
        if plotter is None:
            return
        plotter.remove_actor(_OVERLAY, render=False)
        self._actor, self._cut = None, False
        hidden = self._hidden_reason()
        if hidden or self.grid is None or not self.settings["show_surface"]:
            plotter.render()
            self.status.setText(hidden or self._grid_status or self._ready_status)
            return
        try:
            mesh = elf.isosurface_mesh(
                self.grid,
                isovalue=self.settings["isovalue"],
                smooth=self.settings["smooth"],
            )
            if mesh is not None:
                plotter.add_mesh(
                    mesh,
                    name=_OVERLAY,
                    color=self.settings["surface_color"],
                    opacity=self.settings["opacity"],
                    smooth_shading=True,
                    reset_camera=False,
                    render=False,
                )
                self._actor = plotter.actors.get(_OVERLAY)
                self.soft_check.apply()
                # An isosurface is closed unless the box ends it.
                self._cut = bool(mesh.n_open_edges)
        except (ValueError, RuntimeError, MemoryError, ArithmeticError) as exc:
            _LOG.warning("ELF Analyzer: drawing the surface failed", exc_info=True)
            plotter.render()
            reason = str(exc) or type(exc).__name__
            self.status.setText(
                f"{self._grid_status} The surface could not be drawn: {reason}"
            )
            return
        plotter.render()
        text = self._grid_status
        if mesh is None:
            text += (
                f" No ELF = {self.settings['isovalue']:.2f} isosurface where the"
                f" density reaches {elf.SURFACE_RHO_CUTOFF:g} a.u."
            )
        elif self._cut:
            text += " The surface is cut by the edge of the grid (see Margin)."
        self.status.setText(text)

    def open_slice(self):
        if self.wfn is None:
            return
        if self._slice is None:
            self._slice = SliceWindow(self.settings, self)
            self._slice.settings_changed.connect(self.change_settings)
            self._slice.atoms_changed.connect(self._mark_modified)
            self._slice.refresh = self._refresh_slice
        self._slice.set_wavefunction(
            self.wfn, self.settings, self.path, atoms=self._chosen_atoms()
        )
        self._slice.show()
        self._slice.raise_()
        self._slice.activateWindow()

    def _chosen_atoms(self):
        """A1-A3 of the slice of this file, or None if they were never chosen."""
        if self._slice is not None and self._slice.wfn is self.wfn:
            return self._slice.chosen_atoms()
        return self._slice_atoms

    def close_slice(self):
        if self._slice is not None:
            try:
                self._slice.stop()
                self._slice.close()
                self._slice.wfn = None
                self._slice.elf_slice = None
            except RuntimeError:
                self._slice = None

    def export_cube(self):
        wfn, grid = self.wfn, self.grid
        if wfn is None or grid is None:
            return
        stem = os.path.splitext(os.path.basename(self.path))[0] if self.path else "elf"
        default = (
            os.path.join(os.path.dirname(self.path), f"{stem}_elf.cube")
            if self.path
            else "elf.cube"
        )
        path, chosen = QFileDialog.getSaveFileName(
            self,
            "Export ELF 3D Cube File",
            default,
            "Gaussian Cube Files (*.cube *.cub);;All Files (*)",
        )
        if path:
            path = with_ending(self, path, chosen, ".cube")
        if not path or self.wfn is not wfn or self.grid is not grid:
            return
        try:
            elf.write_cube(path, wfn, grid)
        except OSError as exc:
            QMessageBox.critical(
                self, "ELF Analyzer", f"Could not export cube file:\n{exc}"
            )
            return
        text = f"Exported cube file: {os.path.basename(path)}."
        if elf.hides_outer_shells(grid, self.settings["isovalue"]):
            where = f"at densities below {elf.SURFACE_RHO_CUTOFF:g} a.u."
            if grid.rho is None:
                where = "far from the atoms"
            text += (
                f" It also holds high ELF {where}, where the 3D view leaves out"
                " separate shells."
            )
        if self._cut:
            text += (
                f" The ELF = {self.settings['isovalue']:.2f} surface is cut by the"
                " edge of the grid."
            )
        self.status.setText(text)

    def state_for_project(self):
        if not self.isVisible() or not self.path or self._other or not self.is_shown():
            return {}
        if not has_orbitals(self.wfn):
            return {}
        atoms = self._chosen_atoms()
        return {
            "wfn": self.path,
            "options": {
                **({"slice_atoms": atoms} if atoms else {}),
                **{k: self.settings[k] for k in settings.PROJECT_KEYS},
            },
        }

    def _sync_controls_from_settings(self):
        controls = (
            self.spacing_spin,
            self.margin_spin,
            self.show_check,
            self.iso_spin,
            self.color_choice,
            self.opacity_spin,
            self.smooth_check,
        )
        for ctrl in controls:
            ctrl.blockSignals(True)
        try:
            self.spacing_spin.setValue(self.settings["grid_spacing"])
            self.margin_spin.setValue(self.settings["grid_margin"])
            self.show_check.setChecked(self.settings["show_surface"])
            self.iso_spin.setValue(self.settings["isovalue"])
            self.color_choice.setCurrentIndex(
                max(0, self.color_choice.findData(self.settings["surface_color"]))
            )
            self.opacity_spin.setValue(self.settings["opacity"])
            self.smooth_check.setChecked(self.settings["smooth"])
        finally:
            for ctrl in controls:
                ctrl.blockSignals(False)

    def restore(self, path, options=None):
        expected = self.context.current_molecule
        if expected is None:
            self.status.setText("No molecule loaded; skipped restoring ELF session.")
            return False
        if not self.load_file(path, expected=expected):
            return False
        if isinstance(options, dict):
            self._take_options(options)
            if self.grid is not None:
                self.draw()
        return True

    def _take_options(self, options):
        """Use the settings of a project or result file, but not as new defaults."""
        if options:
            self.settings = settings.sanitize({**self.settings, **options})
            self._sync_controls_from_settings()
            atoms = options.get("slice_atoms")
            if (
                isinstance(atoms, list)
                and len(atoms) == 3
                and all(type(k) is int and 0 <= k < len(self.wfn.coords) for k in atoms)
            ):
                self._slice_atoms = atoms

    def _cleanup_on_close(self):
        self._stop_worker()
        self.close_slice()
        self.timer.stop()
        self.soft_check.reset()
        self.clear_overlay()
        self.grid = None
        self.wfn = None
        self.path = ""
        self._molecule = None
        self._actor = None

    def reject(self):
        self._cleanup_on_close()
        super().reject()

    def closeEvent(self, event):
        self._cleanup_on_close()
        super().closeEvent(event)
