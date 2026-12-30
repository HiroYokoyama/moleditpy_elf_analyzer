"""Interactive 2D ELF color-filled contour map window."""

from __future__ import annotations

import os
import threading

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

# PySide6 must be imported before matplotlib.backends.backend_qtagg so
# matplotlib's qt_compat selects PySide6 rather than PyQt6.
# isort: split
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
)
from matplotlib.backends.backend_qtagg import (
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager

from . import elf, settings
from .wavefunction import BOHR_TO_ANGSTROM
from .workers import retire

_ATOM_PROXIMITY = 0.5  # bohr; atoms within this height are annotated on the map
#: Points times primitives of a map that is calculated at once, in about 0.3 s.
_DIRECT = 3_000_000
#: Fonts of the three systems with Japanese, Chinese or Korean signs.
_CJK_FONTS = (
    "Yu Gothic",
    "Meiryo",
    "MS Gothic",
    "Hiragino Sans",
    "Noto Sans CJK JP",
    "IPAexGothic",
    "Microsoft YaHei",
    "Malgun Gothic",
    "PingFang SC",
)


def title_fonts(text):
    """Font families for *text*: only names beyond Latin need more than the default."""
    if text.isascii() or all(ord(sign) < 0x2E80 for sign in text):
        return ["sans-serif"]
    known = {font.name for font in fontManager.ttflist}
    return ["sans-serif", *(name for name in _CJK_FONTS if name in known)]


def with_ending(window, path, chosen="", default=""):
    """*path* with the ending of the file type *chosen* in the dialog if it has none.

    Not every file dialog adds it. Empty if that file exists and the user keeps it.
    """
    if os.path.splitext(path)[1]:
        return path
    kind = chosen.partition("(*")[2].strip(") ").split(" ")[0]
    path += kind if kind.startswith(".") and "*" not in kind else default
    if not os.path.exists(path):
        return path
    answer = QMessageBox.question(
        window,
        "ELF Analyzer",
        f"{os.path.basename(path)} exists already. Replace it?",
    )
    return path if answer == QMessageBox.StandardButton.Yes else ""


class _SliceWorker(QThread):
    progressed = Signal(float)
    finished_slice = Signal(object)
    failed = Signal(str)

    def __init__(self, calculate, parent=None):
        super().__init__(parent)
        self._calculate = calculate
        self._cancel = threading.Event()

    def requestInterruption(self):
        self._cancel.set()
        super().requestInterruption()

    def run(self):
        try:
            result = self._calculate(
                progress=lambda _text, fraction: self.progressed.emit(fraction),
                cancelled=self._cancel.is_set,
            )
        except (ValueError, RuntimeError, ArithmeticError, MemoryError) as exc:
            self.failed.emit(str(exc) or type(exc).__name__)
            return
        if result is not None:
            self.finished_slice.emit(result)


class SliceWindow(QDialog):
    """Interactive 2D ELF color-filled contour map on a molecular or coordinate plane."""

    settings_changed = Signal(dict)
    atoms_changed = Signal()

    def __init__(self, options, parent=None):
        super().__init__(parent)
        self.setWindowTitle("ELF 2D Plane Contour Map")
        self.resize(780, 620)
        self.options = dict(options)
        self.wfn = None
        self.source_name = ""
        self.elf_slice = None
        self.refresh = None  # called before a calculation; True if it replaces it
        self._worker = None
        self._mapped = None  # the plane controls the map was calculated with
        self._pending = None  # those of the running calculation

        layout = QVBoxLayout(self)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Plane:"))
        self.plane_combo = QComboBox()
        for key, label in settings.PLANE_MODES.items():
            self.plane_combo.addItem(label, key)
        self.plane_combo.setCurrentIndex(
            max(0, self.plane_combo.findData(self.options["slice_plane_mode"]))
        )
        self.plane_combo.currentIndexChanged.connect(self._on_plane_mode_changed)
        row1.addWidget(self.plane_combo)

        self.atom_combos = []
        for label in ("A1:", "A2:", "A3:"):
            row1.addWidget(QLabel(label))
            combo = QComboBox()
            combo.setMinimumWidth(68)
            combo.currentIndexChanged.connect(self._on_atom_changed)
            row1.addWidget(combo)
            self.atom_combos.append(combo)

        row1.addWidget(QLabel("Offset (bohr):"))
        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-20.0, 20.0)
        self.offset_spin.setDecimals(2)
        self.offset_spin.setSingleStep(0.25)
        self.offset_spin.setValue(self.options["slice_offset"])
        self.offset_spin.valueChanged.connect(self._show_state)
        row1.addWidget(self.offset_spin)
        row1.addStretch(1)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Margin (bohr):"))
        self.margin_spin = QDoubleSpinBox()
        self.margin_spin.setRange(0.5, 10.0)
        self.margin_spin.setDecimals(1)
        self.margin_spin.setSingleStep(0.5)
        self.margin_spin.setValue(self.options["slice_margin"])
        self.margin_spin.valueChanged.connect(self._show_state)
        row2.addWidget(self.margin_spin)

        row2.addWidget(QLabel("Grid:"))
        self.size_spin = QSpinBox()
        self.size_spin.setRange(20, 400)
        self.size_spin.setSingleStep(20)
        self.size_spin.setValue(self.options["slice_grid_size"])
        self.size_spin.valueChanged.connect(self._show_state)
        row2.addWidget(self.size_spin)

        row2.addWidget(QLabel("Colormap:"))
        self.cmap_combo = QComboBox()
        for key, label in settings.SLICE_COLORMAPS.items():
            self.cmap_combo.addItem(label, key)
        self.cmap_combo.setCurrentIndex(
            max(0, self.cmap_combo.findData(self.options["slice_colormap"]))
        )
        self.cmap_combo.currentIndexChanged.connect(self._on_style_changed)
        row2.addWidget(self.cmap_combo)

        self.contours_check = QCheckBox("Contours")
        self.contours_check.setChecked(self.options["slice_contours"])
        self.contours_check.toggled.connect(self._on_style_changed)
        row2.addWidget(self.contours_check)

        self.atoms_check = QCheckBox("Atoms")
        self.atoms_check.setChecked(self.options["slice_show_atoms"])
        self.atoms_check.toggled.connect(self._on_style_changed)
        row2.addWidget(self.atoms_check)

        row2.addStretch(1)
        self.update_button = QPushButton("Update Map")
        self.update_button.setAutoDefault(False)
        self.update_button.clicked.connect(self.recompute)
        row2.addWidget(self.update_button)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        row2.addWidget(self.cancel_button)

        self.save_button = QPushButton("Save Image...")
        self.save_button.setAutoDefault(False)
        self.save_button.clicked.connect(self.save_image)
        row2.addWidget(self.save_button)

        self.csv_button = QPushButton("Export CSV...")
        self.csv_button.setAutoDefault(False)
        self.csv_button.clicked.connect(self.export_csv)
        row2.addWidget(self.csv_button)
        layout.addLayout(row2)

        self.figure = Figure(figsize=(6.8, 5.0), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        layout.addWidget(self.canvas, 1)

        self._sync_atom_enabled()

    def _sync_atom_enabled(self):
        use_atoms = self.plane_combo.currentData() == "atoms"
        for combo in self.atom_combos:
            combo.setEnabled(use_atoms)

    def _plane_state(self):
        """What the plane controls say now; a map of anything else is out of date."""
        mode = self.plane_combo.currentData()
        return (
            mode,
            tuple(self.chosen_atoms()) if mode == "atoms" else None,
            self.offset_spin.value(),
            self.margin_spin.value(),
            self.size_spin.value(),
        )

    def _show_state(self, *_args):
        """Say whether the map belongs to the controls."""
        if self._worker is None:
            stale = self.elf_slice is not None and self._mapped != self._plane_state()
            self.note.setText(
                "Out of date: the plane settings were changed. The map, Save Image and"
                f" Export CSV still show {self.elf_slice.label}. Press Update Map."
                if stale
                else ""
            )

    def _on_atom_changed(self):
        self._show_state()
        self.atoms_changed.emit()

    def _on_plane_mode_changed(self):
        self._sync_atom_enabled()
        self._emit_settings()
        if self.wfn is not None:
            self.recompute()

    def _on_style_changed(self):
        self._emit_settings()
        if self.elf_slice is not None:
            self.redraw()

    def _emit_settings(self):
        patch = {
            "slice_plane_mode": self.plane_combo.currentData(),
            "slice_offset": self.offset_spin.value(),
            "slice_margin": self.margin_spin.value(),
            "slice_grid_size": self.size_spin.value(),
            "slice_colormap": self.cmap_combo.currentData(),
            "slice_contours": self.contours_check.isChecked(),
            "slice_show_atoms": self.atoms_check.isChecked(),
        }
        self.options.update(patch)
        self.settings_changed.emit(patch)

    def chosen_atoms(self):
        """Indices of the atoms chosen as A1, A2 and A3."""
        return [combo.currentData() for combo in self.atom_combos]

    def set_wavefunction(self, wfn, options, source_name="", atoms=None):
        """Show *wfn*; *atoms* are the indices for A1-A3 (default: chosen here)."""
        self.stop()
        self.wfn = wfn
        if len(wfn.core_centers):
            win_title = "ELF 2D Plane Contour Map (valence ELF, EDF core excluded)"
        elif elf.has_ecp(wfn):
            win_title = "ELF 2D Plane Contour Map (valence ELF, ECP core absent)"
        else:
            win_title = "ELF 2D Plane Contour Map"
        self.setWindowTitle(win_title)
        self.options = dict(options)
        self.source_name = source_name
        self.elf_slice = None

        for combo in self.atom_combos:
            combo.blockSignals(True)
            combo.clear()
            for i, sym in enumerate(wfn.symbols):
                combo.addItem(f"{sym}{i + 1}", i)

        if atoms is None:
            atoms = elf.default_plane_atoms(wfn.coords, wfn.charges)
        for combo, idx in zip(self.atom_combos, atoms):
            combo.setCurrentIndex(min(idx, max(0, combo.count() - 1)))
            combo.blockSignals(False)

        self.plane_combo.blockSignals(True)
        self.plane_combo.setCurrentIndex(
            max(0, self.plane_combo.findData(self.options["slice_plane_mode"]))
        )
        self.plane_combo.blockSignals(False)
        self.offset_spin.setValue(self.options["slice_offset"])
        self.margin_spin.setValue(self.options["slice_margin"])
        self.size_spin.setValue(self.options["slice_grid_size"])
        self.cmap_combo.blockSignals(True)
        self.cmap_combo.setCurrentIndex(
            max(0, self.cmap_combo.findData(self.options["slice_colormap"]))
        )
        self.cmap_combo.blockSignals(False)
        self.contours_check.blockSignals(True)
        self.contours_check.setChecked(self.options["slice_contours"])
        self.contours_check.blockSignals(False)
        self.atoms_check.blockSignals(True)
        self.atoms_check.setChecked(self.options["slice_show_atoms"])
        self.atoms_check.blockSignals(False)
        self._sync_atom_enabled()
        self.recompute()

    def _current_plane(self):
        mode = self.plane_combo.currentData()
        offset = self.offset_spin.value()
        if mode == "atoms":
            indices = [max(0, c.currentData() or 0) for c in self.atom_combos]
            return (
                elf.plane_through_atoms(
                    self.wfn.coords, indices[0], indices[1], indices[2], offset=offset
                ),
                indices,
            )
        return elf.coordinate_plane(self.wfn.coords, mode, offset=offset), None

    def recompute(self):
        if self.wfn is None:
            return
        self._emit_settings()
        if self.refresh is not None and self.refresh():
            if self.elf_slice is None:
                self.redraw()  # no map rather than that of the old file
            return
        self.stop()
        plane, chosen = self._current_plane()
        wfn, margin, size = self.wfn, self.margin_spin.value(), self.size_spin.value()
        label = elf.plane_label(
            wfn.symbols, self.plane_combo.currentData(), chosen, self.offset_spin.value()
        )
        self._pending = self._plane_state()

        def calculate(progress=None, cancelled=None):
            return elf.evaluate_plane(
                wfn,
                plane,
                margin=margin,
                size=size,
                chosen_atoms=chosen,
                progress=progress,
                cancelled=cancelled,
                label=label,
            )

        axes = elf.plane_axes(
            wfn.coords, plane, margin=margin, size=size, chosen_atoms=chosen
        )
        if len(axes[0]) * len(axes[1]) * len(wfn.exponents) <= _DIRECT:
            self._take(calculate())
            return
        if self.elf_slice is None:
            self.redraw()
        worker = _SliceWorker(calculate, self)

        def if_current(slot):  # a signal may arrive after its worker was stopped
            return lambda value: slot(value) if self._worker is worker else None

        worker.progressed.connect(if_current(self._on_progress))
        worker.finished_slice.connect(if_current(self._take))
        worker.failed.connect(if_current(self._on_failed))
        self._worker = worker
        self.cancel_button.setEnabled(True)
        self.note.setText("Calculating the map...")
        worker.start()

    def _on_progress(self, part):
        self.note.setText(f"Calculating the map: {part:.0%}")

    def _take(self, elf_slice):
        """Show a finished map."""
        self._end_worker()
        self.elf_slice, self._mapped = elf_slice, self._pending
        self.redraw()
        self._show_state()

    def _on_failed(self, message):
        self._end_worker()
        self._show_state()
        self.note.setText(f"The map could not be calculated: {message}")

    def _end_worker(self):
        worker, self._worker = self._worker, None
        self.cancel_button.setEnabled(False)
        if worker is not None:
            retire(worker, (worker.progressed, worker.finished_slice, worker.failed))

    def stop(self):
        """End a running calculation; its result is not shown."""
        self._end_worker()
        self.note.setText("")

    def cancel(self):
        """The Cancel button: keep the last map, if there is one."""
        if self._worker is None:
            return
        self.stop()
        self._show_state()
        self.note.setText(f"Calculation cancelled. {self.note.text()}".strip())

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)

    def reject(self):
        self.stop()
        super().reject()

    def redraw(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        if self.elf_slice is None:
            ax.text(0.5, 0.5, "No ELF slice computed.", ha="center", va="center")
            self.canvas.draw_idle()
            return

        u_ang = self.elf_slice.a1 * BOHR_TO_ANGSTROM
        v_ang = self.elf_slice.a2 * BOHR_TO_ANGSTROM
        plot_elf = self.elf_slice.elf
        levels = np.linspace(0.0, 1.0, 21)
        cf = ax.contourf(
            u_ang,
            v_ang,
            plot_elf,
            levels=levels,
            cmap=self.options["slice_colormap"],
            vmin=0.0,
            vmax=1.0,
        )
        if self.options["slice_contours"]:
            ax.contour(
                u_ang,
                v_ang,
                plot_elf,
                levels=np.linspace(0.1, 0.9, 9),
                colors="#222222",
                linewidths=0.5,
                alpha=0.6,
            )
        if self.options["slice_show_atoms"] and self.wfn is not None:
            proj = self.elf_slice.plane.project(self.wfn.coords)
            for idx, (sym, (pu, pv, pz)) in enumerate(zip(self.wfn.symbols, proj)):
                if abs(pz) <= _ATOM_PROXIMITY:
                    ux, vx = pu * BOHR_TO_ANGSTROM, pv * BOHR_TO_ANGSTROM
                    ax.plot(
                        ux,
                        vx,
                        "o",
                        color="white",
                        markeredgecolor="black",
                        markersize=5,
                    )
                    ax.annotate(
                        f"{sym}{idx + 1}",
                        (ux, vx),
                        textcoords="offset points",
                        xytext=(4, 4),
                        fontsize=8,
                        color="white",
                        bbox={
                            "boxstyle": "round,pad=0.15",
                            "facecolor": "black",
                            "alpha": 0.5,
                            "edgecolor": "none",
                        },
                    )

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("u (Å)")
        ax.set_ylabel("v (Å)")
        title = "ELF 2D Contour Map"
        if self.elf_slice.valence_elf:
            if self.elf_slice.edf_core:
                title += " (valence ELF, EDF core excluded)"
            else:
                title += " (valence ELF, ECP core absent)"
        if self.elf_slice.open_shell:
            title += " (spin-polarized)"
        if self.source_name:
            title += f" — {os.path.basename(self.source_name)}"
        if self.elf_slice.label:
            title += f"\n{self.elf_slice.label}"
        if self.elf_slice.plane.arbitrary:
            title += f"\n{elf.ARBITRARY_PLANE}"
        ax.set_title(title, fontfamily=title_fonts(title), parse_math=False)
        self.figure.colorbar(cf, ax=ax, label="ELF", ticks=np.linspace(0.0, 1.0, 11))
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _default_name(self, ending):
        """A file name beside the wavefunction file that names the molecule."""
        return os.path.splitext(self.source_name)[0] + "_elf_slice" + ending

    def save_image(self):
        elf_slice = self.elf_slice
        if elf_slice is None:
            return
        path, chosen = QFileDialog.getSaveFileName(
            self,
            "Save ELF 2D Contour Map",
            self._default_name(".png"),
            "PNG Image (*.png);;PDF Document (*.pdf);;SVG Image (*.svg)",
        )
        if path:
            path = with_ending(self, path, chosen, ".png")
        if not path or self.elf_slice is not elf_slice:
            return
        try:
            self.figure.savefig(path, dpi=self.options["slice_dpi"])
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "ELF Analyzer", f"Could not save image:\n{exc}")

    def export_csv(self):
        elf_slice, source_name = self.elf_slice, self.source_name
        if elf_slice is None:
            return
        path, chosen = QFileDialog.getSaveFileName(
            self,
            "Export ELF 2D Slice Data",
            self._default_name(".csv"),
            "CSV Files (*.csv);;All Files (*)",
        )
        if path:
            path = with_ending(self, path, chosen, ".csv")
        if not path or self.elf_slice is not elf_slice:
            return
        try:
            text = elf.slice_to_csv(elf_slice, source_name=source_name)
            with open(path, "w", encoding="utf-8", newline="") as handle:
                handle.write(text)
        except OSError as exc:
            QMessageBox.critical(self, "ELF Analyzer", f"Could not export CSV:\n{exc}")
