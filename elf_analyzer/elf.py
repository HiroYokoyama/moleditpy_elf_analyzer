"""Electron localization function (ELF) calculation on 3D grids and 2D planes.

No Qt here. Atomic units throughout; lengths become angstrom only when building
a 3D mesh for the viewer or exporting 2D slice coordinates.

References:
    A. D. Becke and K. E. Edgecombe, J. Chem. Phys. 92, 5397-5403 (1990).
    A. Savin et al., Angew. Chem. Int. Ed. Engl. 31, 187-188 (1992).
"""

from __future__ import annotations

import csv
import io
import math
import os
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from . import PLUGIN_VERSION
from .results import Results
from .wavefunction import (
    _ELEMENTS,
    BOHR_TO_ANGSTROM,
    WfnError,
    block_points,
    evaluate_blocks,
)

_ELEMENT_NUMBERS = {sym: idx for idx, sym in enumerate(_ELEMENTS) if idx > 0}

#: Uniform electron gas kinetic energy prefactor (3/10) * (3*pi^2)^(2/3) (closed-shell).
C_F_CLOSED = 0.3 * (3.0 * np.pi**2) ** (2.0 / 3.0)
#: Uniform electron gas kinetic energy prefactor (3/10) * (6*pi^2)^(2/3) (open-shell).
C_F_OPEN = 0.3 * (6.0 * np.pi**2) ** (2.0 / 3.0)
#: Density cutoff below which ELF is set to 0.0.
RHO_CUTOFF = 1e-10
#: Minimum peak electron density required on a 3D isosurface component
#: to keep it; lower-density disconnected shells are asymptotic vacuum tails.
SURFACE_RHO_CUTOFF = 1e-4
_SPIN_RHO_MIN = 1e-15
#: Said wherever a slice is shown or exported whose atoms do not fix the plane.
ARBITRARY_PLANE = "The atoms lie on a line; the plane through it was chosen freely."
_IN_PLANE = 1.0  # bohr; atoms within this distance are included in auto slice limits
_COLLINEAR = 0.02
_CHUNK = 4096
#: Points times primitives evaluated at once by one thread; bounds its memory.
_CHUNK_VALUES = 1_000_000
#: Relaxed post-HF densities have natural occupations slightly below zero.
#: Spin-contaminated UMP2 densities reach about -0.25; far below, the file is wrong.
_LOWEST_OCCUPATION = -0.5
#: Largest deviation of the number of electrons from a whole number.
_WHOLE_ELECTRONS = 0.05
#: Upper bound on 3D grid points. The grid retains two float64 arrays
#: (rho, elf) = 16 bytes/point, so 32M points retain ~512 MB; slab
#: futures and isosurface/PyVista copies add roughly another
#: 16-32 bytes/point transiently (~1-1.5 GB peak), still short of the
#: multi-GB allocation an unchecked fine grid would request (water at
#: spacing 0.05 / margin 10.0 is 78M points, benzene 133M).
MAX_GRID_POINTS = 32_000_000


class _Cancelled(Exception):
    """Internal signal to abort an in-progress evaluation chunk."""


def has_ecp(wfn):
    """Return True if *wfn* uses an ECP (EDF core density or missing core electrons)."""
    return bool(len(wfn.core_centers)) or bool(wfn.missing_cores())


def _is_paired(wfn):
    """Return True if every orbital of *wfn* is marked as shared by both spins."""
    if wfn.spins is None or any(spin != "ab" for spin in wfn.spins):
        return False
    if wfn.multiplicity not in (None, 1):
        return False
    alpha, beta = wfn.alpha_electrons, wfn.beta_electrons
    if alpha is not None and beta is not None and abs(alpha - beta) > 1e-3:
        return False
    total = wfn.electrons
    return not (abs(total - round(total)) < 0.05 and round(total) % 2 == 1)


def has_unresolved_open_shell(wfn):
    """Return True if *wfn* appears open-shell but alpha/beta spins are unresolved."""
    if wfn.spin_occupations() is not None:
        return False
    if wfn.spins is not None:
        # spin_occupations() gives up on any negative natural occupation.
        return not ((wfn.occupations < 0).any() and _is_paired(wfn))
    if wfn.multiplicity not in (None, 1):
        return True
    if (
        wfn.alpha_electrons is not None
        and wfn.beta_electrons is not None
        and abs(wfn.alpha_electrons - wfn.beta_electrons) > 1e-3
    ):
        return True
    total = wfn.electrons
    if abs(total - round(total)) < 0.05 and round(total) % 2 == 1:
        return True
    occ = wfn.occupations
    full = occ > 1e-6
    if wfn.multiplicity == 1:
        return bool(
            full.any()
            and occ[full].max() <= 1.0 + 1e-6
            and (np.abs(occ[full] - 1.0) < 0.1).any()
        )
    return bool(full.any() and (np.abs(occ[full] - 1.0) < 0.1).any())


def missing_electrons_note(wfn):
    """Say that the orbitals do not hold a whole number of electrons, or return ""."""
    total = wfn.electrons
    if abs(total - round(total)) <= _WHOLE_ELECTRONS:
        return ""
    return (
        f"The orbitals hold {total:.2f} electrons, not a whole number: the file may"
        " lack occupied orbitals, so density and ELF may be wrong."
    )


def validate_wavefunction(wfn):
    """Reject unphysical values in a loaded wavefunction.

    Kept outside the canonical wavefunction.py, which is shared verbatim
    across plugins; call right after loading. Primitive type numbers are
    not stored on the object (only their powers), so an out-of-range type
    surfaces as IndexError while reading; the GUI load path turns that
    into a clean message. Negative EDF core coefficients are legitimate
    Gaussian fit terms and are not rejected.
    """
    if len(wfn.coords) == 0:
        raise WfnError("The file has no atoms.")
    for name, values in (
        ("coordinates", wfn.coords),
        ("charges", wfn.charges),
        ("exponents", wfn.exponents),
        ("coefficients", wfn.coefficients),
        ("occupations", wfn.occupations),
        ("core exponents", wfn.core_exponents),
        ("core coefficients", wfn.core_coefficients),
    ):
        if not np.isfinite(values).all():
            raise WfnError(f"The {name} of the file are not finite numbers.")
    if (wfn.exponents <= 0).any():
        raise WfnError("The file has a Gaussian exponent that is not positive.")
    if (wfn.occupations < _LOWEST_OCCUPATION).any():
        raise WfnError("The file has a negative orbital occupation.")
    if (wfn.core_exponents <= 0).any():
        raise WfnError("The file has a core-density exponent that is not positive.")
    if len(wfn.centers) and (
        wfn.centers.min() < 0 or wfn.centers.max() >= len(wfn.coords)
    ):
        raise WfnError("A function of the file belongs to no atom.")
    if len(wfn.core_centers) and (
        wfn.core_centers.min() < 0 or wfn.core_centers.max() >= len(wfn.coords)
    ):
        raise WfnError("A core density of the file belongs to no atom.")
    if len(wfn.powers) and (wfn.powers < 0).any():
        raise WfnError("The file has functions beyond g, which are not supported.")
    if has_unresolved_open_shell(wfn):
        if (
            wfn.alpha_electrons is not None
            and wfn.beta_electrons is not None
            and "?" not in (wfn.spins or ["?"])
        ):
            stated = wfn.alpha_electrons + wfn.beta_electrons
            if abs(stated - wfn.electrons) > _WHOLE_ELECTRONS:
                raise WfnError(
                    f"The orbitals hold {wfn.electrons:.2f} electrons, but the file"
                    f" states {stated:g}: occupied orbitals are missing."
                )
        if wfn.spins is not None and (wfn.occupations < 0).any():
            raise WfnError(
                "The file has slightly negative natural occupations, and its"
                " alpha/beta spins are unresolved."
            )
        raise WfnError(
            "Open-shell wavefunction has unresolved alpha/beta spins; "
            "use a .wfx file with spin types."
        )
    return wfn


@dataclass
class ElfGrid:
    """Electron density and ELF on a 3D Cartesian grid (atomic units)."""

    origin: np.ndarray  # bohr, shape (3,)
    spacing: float | np.ndarray  # bohr; an array if a cube file has three
    rho: np.ndarray | None  # shape (nx, ny, nz); None if ELF is from a cube file
    elf: np.ndarray  # shape (nx, ny, nz)
    open_shell: bool = False
    valence_elf: bool = False  # EDF core present: ELF excludes the core
    version: str = PLUGIN_VERSION
    rho_guess: np.ndarray | None = None  # stands in for the missing rho of a cube

    @property
    def shape(self):
        return self.elf.shape

    @property
    def shell_rho(self):
        """The density that tells which separate shells of a surface are left out."""
        return self.rho_guess if self.rho is None else self.rho

    @property
    def n_points(self):
        return int(self.elf.size)


@dataclass
class Plane:
    """A 2D plane defined by an origin and two orthonormal in-plane unit axes (bohr)."""

    origin: np.ndarray
    axis1: np.ndarray
    axis2: np.ndarray
    arbitrary: bool = False
    _normal: np.ndarray | None = None

    @property
    def normal(self):
        if self._normal is not None:
            return self._normal
        return np.cross(self.axis1, self.axis2)

    def project(self, points):
        """Return (u, v, height) coordinates of *points* relative to the plane."""
        frame = np.stack([self.axis1, self.axis2, self.normal])
        return (np.asarray(points, dtype=float).reshape(-1, 3) - self.origin) @ frame.T


@dataclass
class ElfSlice:
    """ELF and density on a 2D plane grid; arrays are indexed [row a2, col a1]."""

    plane: Plane
    a1: np.ndarray  # bohr
    a2: np.ndarray  # bohr
    rho: np.ndarray  # shape (len(a2), len(a1))
    elf: np.ndarray  # shape (len(a2), len(a1))
    open_shell: bool = False
    valence_elf: bool = False  # ECP/EDF present: ELF excludes core electrons
    edf_core: bool = False  # EDF core density is included in rho
    label: str = ""  # which plane this is, for title and CSV
    version: str = PLUGIN_VERSION

    @property
    def points(self):
        """3D Cartesian coordinates of grid points in bohr, shape (len(a2), len(a1), 3)."""
        return plane_grid_points(self.plane, self.a1, self.a2)


def is_open_shell(wfn):
    """Return True if *wfn* has distinct alpha and beta spin occupations."""
    spin_occ = wfn.spin_occupations()
    if spin_occ is None:
        return False
    alpha_occ, beta_occ = spin_occ
    return not bool(np.allclose(alpha_occ, beta_occ, atol=1e-6))


def _channel_quantities(phi, first, occ):
    """Compute (rho, |grad rho|^2, G) for one set of orbital occupations."""
    weighted = phi * occ
    rho = (weighted * phi).sum(axis=1)
    grad_sq = sum((2.0 * (weighted * d).sum(axis=1)) ** 2 for d in first)
    g_kin = 0.5 * sum((d * d) @ occ for d in first)
    return rho, grad_sq, g_kin


def evaluate_points(
    wfn, points, chunk=_CHUNK, spin_polarized=None, _cancelled=None, _axes=None
):
    """Return (rho, elf) at *points* (bohr, shape (N, 3)).

    Uses the spin-polarized Savin ELF when alpha/beta spin occupations are known
    and distinct, otherwise uses the closed-shell Becke-Edgecombe/Savin formula.
    Points where the valence (orbital) rho < RHO_CUTOFF (1e-10) are assigned
    ELF = 0.0, even if the EDF core density there is larger.

    The EDF core density of an ECP wavefunction is included in the returned
    rho but not in ELF: it has no orbitals, so its kinetic energy density is
    unknown, and mixing it into rho/grad rho alone would inflate ELF near
    the core. ELF is therefore the valence (orbital) ELF in that case.

    Points that form a small grid are evaluated faster with its *_axes* (x, y, z).
    """
    if chunk <= 0:
        raise ValueError("Chunk size must be positive.")
    if spin_polarized is None and has_unresolved_open_shell(wfn):
        raise ValueError(
            "Open-shell wavefunction has unresolved alpha/beta spins; "
            "use a .wfx file with spin types."
        )
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    spin_occ = wfn.spin_occupations() if spin_polarized is not False else None
    if spin_polarized is True and spin_occ is None:
        raise ValueError("Spin occupations are not available for this wavefunction.")
    use_open = spin_occ is not None and (
        spin_polarized is True or not np.allclose(spin_occ[0], spin_occ[1], atol=1e-6)
    )
    has_core = len(wfn.core_centers) > 0
    chunk = min(chunk, max(1, _CHUNK_VALUES // max(1, len(wfn.exponents))))
    if _axes is not None:
        chunk = n

    rho_out = np.empty(n, dtype=float)
    elf_out = np.empty(n, dtype=float)

    for start in range(0, n, chunk):
        if _cancelled is not None and _cancelled():
            raise _Cancelled
        if wfn.before_chunk is not None:
            wfn.before_chunk()
        end = min(start + chunk, n)
        part = pts[start:end]
        if _axes is None:
            phi, first, _ = wfn._fast_terms(part, False)
        else:
            phi, *first = wfn.block_orbitals(*_axes, 1)
        core_rho = wfn._core(part)[0] if has_core else None

        elf = np.zeros(len(part), dtype=float)
        if use_open:
            alpha_occ, beta_occ = spin_occ
            rho_a, grad_sq_a, g_a = _channel_quantities(phi, first, alpha_occ)
            rho_b, grad_sq_b, g_b = _channel_quantities(phi, first, beta_occ)
            rho = rho_a + rho_b
            valid = rho >= RHO_CUTOFF
            if valid.any():
                ra = rho_a[valid]
                rb = rho_b[valid]
                ma = ra > _SPIN_RHO_MIN
                mb = rb > _SPIN_RHO_MIN
                da = np.where(
                    ma,
                    g_a[valid] - grad_sq_a[valid] / np.where(ma, 8.0 * ra, 1.0),
                    0.0,
                )
                db = np.where(
                    mb,
                    g_b[valid] - grad_sq_b[valid] / np.where(mb, 8.0 * rb, 1.0),
                    0.0,
                )
                d_val = np.maximum(da, 0.0) + np.maximum(db, 0.0)
                d0 = C_F_OPEN * (
                    np.maximum(ra, 0.0) ** (5.0 / 3.0)
                    + np.maximum(rb, 0.0) ** (5.0 / 3.0)
                )
                chi = d_val / d0
                elf[valid] = 1.0 / (1.0 + chi * chi)
        else:
            rho, grad_sq, g_kin = _channel_quantities(phi, first, wfn.occupations)
            valid = rho >= RHO_CUTOFF
            if valid.any():
                rv = rho[valid]
                d_val = np.maximum(g_kin[valid] - grad_sq[valid] / (8.0 * rv), 0.0)
                d0 = C_F_CLOSED * (rv ** (5.0 / 3.0))
                chi = d_val / d0
                elf[valid] = 1.0 / (1.0 + chi * chi)

        rho_out[start:end] = rho if core_rho is None else rho + core_rho
        elf_out[start:end] = elf

    return rho_out, elf_out


def grid_axes(wfn, spacing=0.20, margin=3.0):
    """Cartesian grid axes (x, y, z) in bohr covering *wfn* plus *margin*."""
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Grid spacing must be positive.")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Grid margin must be non-negative.")
    lo = wfn.coords.min(axis=0) - margin
    hi = wfn.coords.max(axis=0) + margin
    counts = np.maximum(np.ceil((hi - lo) / spacing).astype(int) + 1, 2)
    return [lo[i] + spacing * np.arange(counts[i]) for i in range(3)]


def compute_grid(wfn, spacing=0.20, margin=3.0, progress=None, cancelled=None):
    """Evaluate ELF on a regular 3D Cartesian grid covering *wfn*.

    *progress* receives (stage_text, fraction in [0, 1]).
    *cancelled* is an optional zero-argument callable returning True to abort.
    Returns an ElfGrid, or None if cancelled.
    """
    if has_unresolved_open_shell(wfn):
        raise ValueError(
            "Open-shell wavefunction has unresolved alpha/beta spins; "
            "use a .wfx file with spin types."
        )
    xs, ys, zs = grid_axes(wfn, spacing=spacing, margin=margin)
    nx, ny, nz = len(xs), len(ys), len(zs)
    if nx * ny * nz > MAX_GRID_POINTS:
        raise ValueError(
            f"Grid would hold {nx * ny * nz:,} points; increase the spacing "
            f"or reduce the margin (limit {MAX_GRID_POINTS:,})."
        )
    open_shell = is_open_shell(wfn)
    valence_elf = has_ecp(wfn)
    shape = (nx, ny, nz)
    rho_grid = np.empty(shape, dtype=float)
    elf_grid = np.empty(shape, dtype=float)

    def eval_block(block):
        axes = [axis[part] for axis, part in zip((xs, ys, zs), block)]
        size = [len(axis) for axis in axes]
        try:
            rho, elf_vals = evaluate_points(
                wfn, block_points(*axes), _cancelled=cancelled, _axes=axes
            )
        except _Cancelled:
            return False
        rho_grid[block] = rho.reshape(size)
        elf_grid[block] = elf_vals.reshape(size)
        return True

    def report(fraction):
        if progress is not None:
            progress("Evaluating ELF grid...", fraction)

    report(0.0)
    if not evaluate_blocks(shape, eval_block, report, cancelled):
        return None

    origin = np.array([xs[0], ys[0], zs[0]], dtype=float)
    return ElfGrid(
        origin=origin,
        spacing=float(spacing),
        rho=rho_grid,
        elf=elf_grid,
        open_shell=open_shell,
        valence_elf=valence_elf,
    )


def isosurface_mesh(grid, isovalue=0.80, smooth=True, rho_cutoff=SURFACE_RHO_CUTOFF):
    """Build a PyVista PolyData ELF isosurface in Angstrom.

    Contours the unmasked ELF field so outer valence basins (such as C-H) are
    not clipped by a hard density step, then drops any disconnected surface
    component whose peak electron density is below *rho_cutoff* to suppress
    spurious asymptotic vacuum-tail shells at large grid margins.
    Returns None if the isosurface is empty.
    """
    if not math.isfinite(isovalue):
        raise ValueError("ELF isovalue must be finite.")
    if not math.isfinite(rho_cutoff):
        raise ValueError("Density cutoff must be finite.")
    rho = grid.shell_rho
    if rho is None:
        rho_cutoff = 0.0
    import pyvista as pv

    vol = pv.ImageData(
        dimensions=grid.shape,
        spacing=tuple(np.broadcast_to(grid.spacing, 3) * BOHR_TO_ANGSTROM),
        origin=tuple(grid.origin * BOHR_TO_ANGSTROM),
    )
    vol.point_data["elf"] = grid.elf.ravel(order="F")
    if rho_cutoff > 0.0:
        vol.point_data["rho"] = rho.ravel(order="F")
    surf = vol.contour([float(isovalue)], scalars="elf")
    if surf.n_points == 0:
        return None
    if rho_cutoff > 0.0 and surf.n_cells > 0:
        conn = surf.connectivity()
        rids = np.asarray(conn.point_data["RegionId"], dtype=int)
        rhos = np.asarray(conn.point_data["rho"], dtype=float)
        if rids.size:
            n_regions = int(rids.max()) + 1
            max_rho = np.full(n_regions, -np.inf, dtype=float)
            np.maximum.at(max_rho, rids, rhos)
            keep_ids = np.flatnonzero(max_rho >= rho_cutoff)
            if len(keep_ids) == 0:
                return None
            if len(keep_ids) < n_regions:
                cell_rids = np.asarray(conn.cell_data["RegionId"], dtype=int)
                surf = conn.remove_cells(~np.isin(cell_rids, keep_ids))
                if surf.n_points == 0:
                    return None
        surf.point_data.pop("RegionId", None)
        surf.point_data.pop("rho", None)
        surf.cell_data.pop("RegionId", None)
        if "elf" in surf.point_data:
            surf.set_active_scalars("elf", preference="point")
    if smooth and surf.n_cells > 0:
        surf = surf.smooth_taubin(n_iter=15, pass_band=0.1)
    return surf


def plane_grid_points(plane, a1, a2):
    """3D Cartesian coordinates (len(a2), len(a1), 3) for grid axes on *plane*."""
    return (
        plane.origin + a1[None, :, None] * plane.axis1 + a2[:, None, None] * plane.axis2
    )


def _sine(a, b, c):
    """Sine of the angle at *a*; 0 if two points coincide."""
    u, v = b - a, c - a
    size = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.linalg.norm(np.cross(u, v)) / size) if size > 1e-12 else 0.0


def plane_through(a, b, c, offset=0.0):
    """Plane through three 3D points (bohr), shifted by *offset* along its normal."""
    if not math.isfinite(offset):
        raise ValueError("Plane offset must be finite.")
    a, b, c = (np.asarray(x, dtype=float) for x in (a, b, c))
    ab = b - a
    ac = c - a
    ab_norm = float(np.linalg.norm(ab))
    ac_norm = float(np.linalg.norm(ac))
    if ab_norm > 1e-6:
        axis1 = ab / ab_norm
        arbitrary = ac_norm <= 1e-6 or _sine(a, b, c) < _COLLINEAR
    elif ac_norm > 1e-6:
        axis1 = ac / ac_norm
        arbitrary = True
    else:
        axis1 = np.eye(3)[0]
        arbitrary = True
    second = np.eye(3)[int(np.abs(axis1).argmin())] if arbitrary else ac
    axis2 = second - (second @ axis1) * axis1
    axis2 /= np.linalg.norm(axis2)
    plane = Plane(a, axis1, axis2, arbitrary)
    plane.origin = a + float(offset) * plane.normal
    return plane


def plane_through_atoms(coords, idx_a, idx_b, idx_c, offset=0.0):
    """Plane through three atom indices of *coords* (bohr), shifted by *offset*."""
    pts = np.asarray(coords, dtype=float)
    return plane_through(pts[idx_a], pts[idx_b], pts[idx_c], offset=offset)


def coordinate_plane(coords, plane_name="XY", offset=0.0):
    """Coordinate plane ('XY', 'XZ', or 'YZ') through the molecular center + *offset*."""
    if not math.isfinite(offset):
        raise ValueError("Plane offset must be finite.")
    key = plane_name.upper()
    axes = {
        "XY": (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ),
        "XZ": (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 1.0, 0.0]),
        ),
        "YZ": (
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
        ),
    }
    if key not in axes:
        raise ValueError(f"Unsupported coordinate plane: {plane_name!r}")
    center = np.asarray(coords, dtype=float).mean(axis=0)
    axis1, axis2, normal = axes[key]
    return Plane(
        center + float(offset) * normal,
        axis1,
        axis2,
        arbitrary=False,
        _normal=normal,
    )


def plane_label(symbols, mode, atoms, offset):
    """Name a plane: "plane C1-C3-C5, offset +0.50 bohr"."""
    if mode == "atoms":
        name = "plane " + "-".join(f"{symbols[k]}{k + 1}" for k in atoms)
    else:
        name = f"{mode} plane through the mean atom position"
    return f"{name}, offset {offset:+.2f} bohr" if offset else f"{name}, no offset"


def hides_outer_shells(grid, isovalue):
    """Whether *grid* exceeds *isovalue* where isosurface_mesh() may leave parts out."""
    rho = grid.shell_rho
    if rho is None:
        return False
    return bool(((grid.elf > isovalue) & (rho < SURFACE_RHO_CUTOFF)).any())


def default_plane_atoms(coords, charges):
    """Pick three non-collinear atom indices (heavy atoms first), padded if < 3."""
    pts = np.asarray(coords, dtype=float)
    order = [int(k) for k in np.argsort(np.asarray(charges) <= 1, kind="stable")]
    for triple in combinations(order[:12], 3):
        if _sine(*pts[list(triple)]) >= _COLLINEAR:
            return triple
    atoms = list(order[:3])
    return tuple(atoms + atoms[-1:] * (3 - len(atoms)))


def plane_axes(coords, plane, margin=3.0, size=120, chosen_atoms=None):
    """Uniform in-plane axes (a1, a2) in bohr covering atoms near *plane* + *margin*."""
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Slice margin must be non-negative.")
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 2:
        raise ValueError("Slice grid size must be at least 2.")
    flat = plane.project(coords)
    inside = np.abs(flat[:, 2]) < _IN_PLANE
    if chosen_atoms is not None:
        for idx in chosen_atoms:
            if 0 <= idx < len(coords):
                inside[idx] = True
    if not inside.any():
        inside[:] = True
    low = flat[inside, :2].min(axis=0) - margin
    high = flat[inside, :2].max(axis=0) + margin
    span = high - low
    longest = float(span.max())
    if longest <= 1e-12:
        low = low - max(margin, 1.0)
        high = high + max(margin, 1.0)
        longest = float((high - low).max())
    spacing = longest / (size - 1)
    out = [
        a + spacing * np.arange(max(2, int(np.ceil((b - a) / spacing - 1e-9)) + 1))
        for a, b in zip(low, high)
    ]
    return out[0], out[1]


def evaluate_plane(
    wfn,
    plane,
    margin=3.0,
    size=120,
    chosen_atoms=None,
    progress=None,
    cancelled=None,
    label="",
):
    """Evaluate ELF on a 2D *plane* through *wfn*. Returns ElfSlice or None."""
    if has_unresolved_open_shell(wfn):
        raise ValueError(
            "Open-shell wavefunction has unresolved alpha/beta spins; "
            "use a .wfx file with spin types."
        )
    a1, a2 = plane_axes(
        wfn.coords, plane, margin=margin, size=size, chosen_atoms=chosen_atoms
    )
    pts = plane_grid_points(plane, a1, a2).reshape(-1, 3)
    n = len(pts)
    rho = np.empty(n, dtype=float)
    elf_vals = np.empty(n, dtype=float)
    if progress is not None:
        progress("Evaluating 2D ELF plane...", 0.0)
    for start in range(0, n, _CHUNK):
        if cancelled is not None and cancelled():
            return None
        end = min(start + _CHUNK, n)
        try:
            r_part, e_part = evaluate_points(wfn, pts[start:end], _cancelled=cancelled)
        except _Cancelled:
            return None
        rho[start:end] = r_part
        elf_vals[start:end] = e_part
        if progress is not None:
            progress("Evaluating 2D ELF plane...", end / n)
    shape = (len(a2), len(a1))
    return ElfSlice(
        plane=plane,
        a1=a1,
        a2=a2,
        rho=rho.reshape(shape),
        elf=elf_vals.reshape(shape),
        open_shell=is_open_shell(wfn),
        valence_elf=has_ecp(wfn),
        edf_core=len(wfn.core_centers) > 0,
        label=label,
    )


def slice_to_csv(elf_slice, source_name=""):
    """Format an ElfSlice as CSV (coordinates in Angstrom, rho and ELF in a.u.)."""
    out = io.StringIO()
    out.write(f"# ELF Analyzer v{PLUGIN_VERSION}\n")
    if source_name:
        out.write(f"# Source: {os.path.basename(source_name)}\n")
    if elf_slice.label:
        out.write(f"# Plane: {elf_slice.label}\n")
    if elf_slice.valence_elf:
        if elf_slice.edf_core:
            out.write("# Valence ELF (EDF core excluded); rho includes the core.\n")
        else:
            out.write("# Valence ELF (ECP core absent).\n")
    if elf_slice.plane.arbitrary:
        out.write(f"# {ARBITRARY_PLANE}\n")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "u_angstrom",
            "v_angstrom",
            "x_angstrom",
            "y_angstrom",
            "z_angstrom",
            "rho_au",
            "elf",
        ]
    )
    pts = elf_slice.points * BOHR_TO_ANGSTROM
    a1_ang = elf_slice.a1 * BOHR_TO_ANGSTROM
    a2_ang = elf_slice.a2 * BOHR_TO_ANGSTROM
    for j, v in enumerate(a2_ang):
        for i, u in enumerate(a1_ang):
            x, y, z = pts[j, i]
            writer.writerow(
                [
                    f"{u:.5f}",
                    f"{v:.5f}",
                    f"{x:.5f}",
                    f"{y:.5f}",
                    f"{z:.5f}",
                    f"{elf_slice.rho[j, i]:.8e}",
                    f"{elf_slice.elf[j, i]:.8f}",
                ]
            )
    return out.getvalue()


def write_cube(path, wfn, grid):
    """Write *grid* ELF values and *wfn* geometry in standard Gaussian .cube format."""
    nx, ny, nz = grid.shape
    origin = np.asarray(grid.origin, dtype=float)
    dx, dy, dz = (float(v) for v in np.broadcast_to(grid.spacing, 3))
    coords = np.asarray(wfn.coords, dtype=float)
    charges = np.asarray(wfn.charges, dtype=float)
    n_atoms = len(wfn.symbols)

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        title = (wfn.title or "").replace("\r", " ").replace("\n", " ").strip()
        handle.write(
            f"ELF Analyzer v{PLUGIN_VERSION}" + (f" - {title}" if title else "") + "\n"
        )
        has_edf = len(wfn.core_centers) > 0
        valence = grid.valence_elf or has_ecp(wfn)
        if has_edf:
            subtitle = (
                "Valence Electron Localization Function (ELF, EDF core excluded) "
                "3D grid (atomic units)\n"
            )
        elif valence:
            subtitle = (
                "Valence Electron Localization Function (ELF, ECP core absent) "
                "3D grid (atomic units)\n"
            )
        else:
            subtitle = "Electron Localization Function (ELF) 3D grid (atomic units)\n"
        handle.write(subtitle)
        handle.write(
            f"{n_atoms:5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}\n"
        )
        handle.write(f"{nx:5d}{dx:12.6f}{0.0:12.6f}{0.0:12.6f}\n")
        handle.write(f"{ny:5d}{0.0:12.6f}{dy:12.6f}{0.0:12.6f}\n")
        handle.write(f"{nz:5d}{0.0:12.6f}{0.0:12.6f}{dz:12.6f}\n")
        for sym, charge, (x, y, z) in zip(wfn.symbols, charges, coords):
            charge_val = float(charge)
            atomic_num = (
                0 if charge_val <= 0.0 else _ELEMENT_NUMBERS.get(sym, round(charge_val))
            )
            handle.write(
                f"{atomic_num:5d}{charge_val:12.6f}{x:12.6f}{y:12.6f}{z:12.6f}\n"
            )
        elf_vals = np.asarray(grid.elf, dtype=float)
        for ix in range(nx):
            for iy in range(ny):
                row = elf_vals[ix, iy]
                handle.writelines(
                    "".join(f"{float(val):14.5E}" for val in row[start : start + 6])
                    + "\n"
                    for start in range(0, nz, 6)
                )


def to_results(wfn, grid, data):
    """The Results that hold *grid* and what JSON knows of the window, *data*."""
    data = {**data, "open_shell": grid.open_shell, "valence_elf": grid.valence_elf}
    results = Results({"wfn": wfn}, data=data, version=grid.version)
    results.set_box(grid.origin, grid.spacing)
    results.arrays["elf"] = grid.elf
    if grid.rho is not None:
        results.arrays["rho"] = grid.rho
    return results


def guess_density(wfn, origin, spacing, shape):
    """A rough density on a grid that depends only on the distances from the atoms.

    A cube file of ELF has no density. This one falls below SURFACE_RHO_CUTOFF
    0.3 angstrom outside the van der Waals radii: surfaces of shells, bonds and lone
    pairs start well inside, and the separate shells of a density tail well outside.
    """
    from rdkit import Chem

    table = Chem.GetPeriodicTable()
    step = np.broadcast_to(spacing, 3)
    outside = np.full(shape, np.inf)
    for symbol, center in zip(wfn.symbols, wfn.coords):
        x, y, z = (
            (origin[i] + step[i] * np.arange(shape[i]) - center[i]) ** 2
            for i in range(3)
        )
        distance = np.sqrt(x[:, None, None] + y[:, None] + z)
        known = symbol in _ELEMENT_NUMBERS
        radius = table.GetRvdw(symbol) if known else 1.5
        np.minimum(outside, distance - (radius + 0.3) / BOHR_TO_ANGSTROM, out=outside)
    return SURFACE_RHO_CUTOFF * np.exp(-2.0 * outside)


def from_results(results):
    """The ElfGrid of a result file; WfnError if it is damaged."""
    origin, spacing = results.box()
    values = results.array("elf", None, None, None)
    rho = guess = None
    if "rho" in results.arrays:
        rho = results.array("rho", *values.shape)
    else:
        guess = guess_density(results.wfn, origin, spacing, values.shape)
    return ElfGrid(
        origin,
        spacing,
        rho,
        values,
        results.data.get("open_shell") is True,
        results.data.get("valence_elf") is True,
        results.version,
        guess,
    )


def cube_results(cube):
    """Results from a cube file of ELF."""
    if cube.values.min() < -1e-3 or cube.values.max() > 1.001:
        raise WfnError("The cube file does not hold ELF, which is between 0 and 1.")
    version = f"{PLUGIN_VERSION}, from a cube file"
    grid = ElfGrid(cube.origin, cube.spacing, None, cube.values, version=version)
    return to_results(cube.atoms, grid, {})
