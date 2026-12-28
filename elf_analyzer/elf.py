"""Electron localization function (ELF) calculation on 3D grids and 2D planes.

No Qt here. Atomic units throughout; lengths become angstrom only when building
a 3D mesh for the viewer or exporting 2D slice coordinates.

References:
    A. D. Becke and K. E. Edgecombe, J. Chem. Phys. 92, 5397-5403 (1990).
    A. Savin et al., Angew. Chem. Int. Ed. Engl. 31, 187-188 (1992).
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import os
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from . import PLUGIN_VERSION
from .wavefunction import _ELEMENTS, BOHR_TO_ANGSTROM

_LOG = logging.getLogger(__name__)
#: Default directory for cached 3D ELF grids.
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".moleditpy", "elf_analyzer", "cache")
_ELEMENT_NUMBERS = {sym: idx for idx, sym in enumerate(_ELEMENTS) if idx > 0}

#: Uniform electron gas kinetic energy prefactor (3/10) * (3*pi^2)^(2/3) (closed-shell).
C_F_CLOSED = 0.3 * (3.0 * np.pi**2) ** (2.0 / 3.0)
#: Uniform electron gas kinetic energy prefactor (3/10) * (6*pi^2)^(2/3) (open-shell).
C_F_OPEN = 0.3 * (6.0 * np.pi**2) ** (2.0 / 3.0)
#: Density cutoff below which ELF is set to 0.0 (matching Multiwfn).
RHO_CUTOFF = 1e-10
_SPIN_RHO_MIN = 1e-15
_IN_PLANE = 1.0  # bohr; atoms within this distance are included in auto slice limits
_COLLINEAR = 0.02
_CHUNK = 4096
_THREADS = min(4, max(1, os.cpu_count() or 1))


@dataclass
class ElfGrid:
    """Electron density and ELF on a 3D Cartesian grid (atomic units)."""

    origin: np.ndarray  # bohr, shape (3,)
    spacing: float  # bohr
    rho: np.ndarray  # shape (nx, ny, nz)
    elf: np.ndarray  # shape (nx, ny, nz)
    open_shell: bool = False
    version: str = PLUGIN_VERSION

    @property
    def shape(self):
        return self.rho.shape

    @property
    def n_points(self):
        return int(self.rho.size)


@dataclass
class Plane:
    """A 2D plane defined by an origin and two orthonormal in-plane unit axes (bohr)."""

    origin: np.ndarray
    axis1: np.ndarray
    axis2: np.ndarray
    arbitrary: bool = False

    @property
    def normal(self):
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


def _channel_quantities(phi, first, occ, core_rho=None, core_grad=None):
    """Compute (rho, |grad rho|^2, G) for one set of orbital occupations."""
    weighted = phi * occ
    rho = (weighted * phi).sum(axis=1)
    if core_rho is not None:
        rho = rho + core_rho
    if core_grad is None:
        grad_sq = sum((2.0 * (weighted * d).sum(axis=1)) ** 2 for d in first)
    else:
        grad_sq = sum(
            (2.0 * (weighted * d).sum(axis=1) + core_grad[:, axis]) ** 2
            for axis, d in enumerate(first)
        )
    g_kin = 0.5 * sum((d * d) @ occ for d in first)
    return rho, grad_sq, g_kin


def evaluate_points(wfn, points, chunk=_CHUNK, spin_polarized=None):
    """Return (rho, elf) at *points* (bohr, shape (N, 3)).

    Uses the spin-polarized Savin ELF when alpha/beta spin occupations are known
    and distinct, otherwise uses the closed-shell Becke-Edgecombe/Savin formula.
    Points with rho < RHO_CUTOFF (1e-10) are assigned ELF = 0.0.
    """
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

    rho_out = np.empty(n, dtype=float)
    elf_out = np.empty(n, dtype=float)

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        part = pts[start:end]
        phi, first, _ = wfn._fast_terms(part, False)
        core_rho, core_grad = (None, None)
        if has_core:
            core_rho, core_grad, _ = wfn._core(part)

        elf = np.zeros(len(part), dtype=float)
        if use_open:
            alpha_occ, beta_occ = spin_occ
            half_rho = 0.5 * core_rho if core_rho is not None else None
            half_grad = 0.5 * core_grad if core_grad is not None else None
            rho_a, grad_sq_a, g_a = _channel_quantities(
                phi, first, alpha_occ, half_rho, half_grad
            )
            rho_b, grad_sq_b, g_b = _channel_quantities(
                phi, first, beta_occ, half_rho, half_grad
            )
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
            rho, grad_sq, g_kin = _channel_quantities(
                phi, first, wfn.occupations, core_rho, core_grad
            )
            valid = rho >= RHO_CUTOFF
            if valid.any():
                rv = rho[valid]
                d_val = np.maximum(g_kin[valid] - grad_sq[valid] / (8.0 * rv), 0.0)
                d0 = C_F_CLOSED * (rv ** (5.0 / 3.0))
                chi = d_val / d0
                elf[valid] = 1.0 / (1.0 + chi * chi)

        rho_out[start:end] = rho
        elf_out[start:end] = elf

    return rho_out, elf_out


def grid_axes(wfn, spacing=0.20, margin=3.0):
    """Cartesian grid axes (x, y, z) in bohr covering *wfn* plus *margin*."""
    if spacing <= 0:
        raise ValueError("Grid spacing must be positive.")
    if margin < 0:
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
    xs, ys, zs = grid_axes(wfn, spacing=spacing, margin=margin)
    nx, ny, nz = len(xs), len(ys), len(zs)
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    yz = np.column_stack([yy.ravel(), zz.ravel()])
    plane_n = len(yz)
    open_shell = is_open_shell(wfn)

    def eval_slab(ix):
        if cancelled is not None and cancelled():
            return None
        pts = np.empty((plane_n, 3), dtype=float)
        pts[:, 0] = xs[ix]
        pts[:, 1:] = yz
        rho, elf_vals = evaluate_points(wfn, pts)
        return ix, rho.reshape(ny, nz), elf_vals.reshape(ny, nz)

    rho_grid = np.empty((nx, ny, nz), dtype=float)
    elf_grid = np.empty((nx, ny, nz), dtype=float)
    if progress is not None:
        progress("Evaluating ELF grid...", 0.0)

    done = 0
    with ThreadPoolExecutor(max_workers=_THREADS) as pool:
        futures = [pool.submit(eval_slab, ix) for ix in range(nx)]
        for fut in futures:
            if cancelled is not None and cancelled():
                for pending in futures:
                    pending.cancel()
                return None
            res = fut.result()
            if res is None:
                return None
            ix, r_s, e_s = res
            rho_grid[ix] = r_s
            elf_grid[ix] = e_s
            done += 1
            if progress is not None:
                progress("Evaluating ELF grid...", done / nx)

    origin = np.array([xs[0], ys[0], zs[0]], dtype=float)
    return ElfGrid(
        origin=origin,
        spacing=float(spacing),
        rho=rho_grid,
        elf=elf_grid,
        open_shell=open_shell,
    )


def isosurface_mesh(grid, isovalue=0.80, smooth=True):
    """Build a PyVista PolyData ELF isosurface in Angstrom.

    Returns None if the isosurface is empty.
    """
    import pyvista as pv

    vol = pv.ImageData(
        dimensions=grid.shape,
        spacing=(grid.spacing * BOHR_TO_ANGSTROM,) * 3,
        origin=tuple(grid.origin * BOHR_TO_ANGSTROM),
    )
    vol.point_data["elf"] = grid.elf.ravel(order="F")
    surf = vol.contour([float(isovalue)], scalars="elf")
    if surf.n_points == 0:
        return None
    if smooth and surf.n_cells > 0:
        surf = surf.smooth(n_iter=15, relaxation_factor=0.1)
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
    key = plane_name.upper()
    axes = {
        "XY": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        "XZ": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        "YZ": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    }
    if key not in axes:
        raise ValueError(f"Unsupported coordinate plane: {plane_name!r}")
    center = np.asarray(coords, dtype=float).mean(axis=0)
    axis1, axis2 = axes[key]
    plane = Plane(center, axis1, axis2, arbitrary=False)
    plane.origin = center + float(offset) * plane.normal
    return plane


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
    if margin < 0:
        raise ValueError("Slice margin must be non-negative.")
    if size < 2:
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
):
    """Evaluate ELF on a 2D *plane* through *wfn*. Returns ElfSlice or None."""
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
        r_part, e_part = evaluate_points(wfn, pts[start:end])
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
    )


def slice_to_csv(elf_slice, source_name=""):
    """Format an ElfSlice as CSV (coordinates in Angstrom, rho and ELF in a.u.)."""
    out = io.StringIO()
    out.write(f"# ELF Analyzer v{PLUGIN_VERSION}\n")
    if source_name:
        out.write(f"# Source: {os.path.basename(source_name)}\n")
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


def cache_key(path, spacing, margin, version=PLUGIN_VERSION):
    """SHA-256 cache key for *path*, grid *(spacing, margin)*, and *version*."""
    file_hash = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            file_hash.update(chunk)
    combined = hashlib.sha256()
    combined.update(file_hash.digest())
    combined.update(f"|{float(spacing):.6f}|{float(margin):.6f}|{version}".encode())
    return combined.hexdigest()


def cache_path(key, cache_dir=CACHE_DIR):
    """Path to the `.npz` cache file for *key* inside *cache_dir*."""
    return os.path.join(cache_dir, f"{key}.npz")


def load_cached_grid(
    path, spacing, margin, cache_dir=CACHE_DIR, version=PLUGIN_VERSION
):
    """Return a cached ElfGrid for *(path, spacing, margin, version)*, or None."""
    if not path:
        return None
    try:
        key = cache_key(path, spacing, margin, version=version)
    except OSError:
        return None
    target = cache_path(key, cache_dir=cache_dir)
    if not os.path.isfile(target):
        return None
    try:
        with np.load(target, allow_pickle=False) as data:
            cached_version = str(data["version"].item())
            if cached_version != str(version):
                return None
            origin = np.array(data["origin"], dtype=float)
            cached_spacing = float(data["spacing"].item())
            rho = np.array(data["rho"], dtype=float)
            elf_arr = np.array(data["elf"], dtype=float)
            open_shell = bool(data["open_shell"].item())
        if origin.shape != (3,) or rho.ndim != 3 or rho.shape != elf_arr.shape:
            return None
        return ElfGrid(
            origin=origin,
            spacing=cached_spacing,
            rho=rho,
            elf=elf_arr,
            open_shell=open_shell,
            version=cached_version,
        )
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        _LOG.warning("ELF Analyzer: ignoring unreadable cache %s: %s", target, exc)
        return None


def save_cached_grid(path, grid, margin, cache_dir=CACHE_DIR, version=PLUGIN_VERSION):
    """Persist *grid* into *cache_dir* keyed by *(path, grid.spacing, margin, version)*."""
    if not path:
        return None
    try:
        key = cache_key(path, grid.spacing, margin, version=version)
        os.makedirs(cache_dir, exist_ok=True)
        target = cache_path(key, cache_dir=cache_dir)
        fd, tmp_path = tempfile.mkstemp(prefix=f"{key}.", suffix=".npz", dir=cache_dir)
        try:
            with os.fdopen(fd, "wb") as handle:
                np.savez_compressed(
                    handle,
                    origin=np.asarray(grid.origin, dtype=float),
                    spacing=np.float64(grid.spacing),
                    rho=np.asarray(grid.rho, dtype=float),
                    elf=np.asarray(grid.elf, dtype=float),
                    open_shell=np.bool_(grid.open_shell),
                    version=np.array(str(version)),
                )
            os.replace(tmp_path, target)
        except BaseException:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
        return target
    except OSError as exc:
        _LOG.warning("ELF Analyzer: saving grid cache failed: %s", exc)
        return None


def write_cube(path, wfn, grid):
    """Write *grid* ELF values and *wfn* geometry in standard Gaussian .cube format."""
    nx, ny, nz = grid.shape
    origin = np.asarray(grid.origin, dtype=float)
    spacing = float(grid.spacing)
    coords = np.asarray(wfn.coords, dtype=float)
    charges = np.asarray(wfn.charges, dtype=float)
    n_atoms = len(wfn.symbols)

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        title = (wfn.title or "").replace("\r", " ").replace("\n", " ").strip()
        handle.write(
            f"ELF Analyzer v{PLUGIN_VERSION}" + (f" - {title}" if title else "") + "\n"
        )
        handle.write("Electron Localization Function (ELF) 3D grid (atomic units)\n")
        handle.write(
            f"{n_atoms:5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}\n"
        )
        handle.write(f"{nx:5d}{spacing:12.6f}{0.0:12.6f}{0.0:12.6f}\n")
        handle.write(f"{ny:5d}{0.0:12.6f}{spacing:12.6f}{0.0:12.6f}\n")
        handle.write(f"{nz:5d}{0.0:12.6f}{0.0:12.6f}{spacing:12.6f}\n")
        for sym, charge, (x, y, z) in zip(wfn.symbols, charges, coords):
            atomic_num = _ELEMENT_NUMBERS.get(sym, round(float(charge)))
            handle.write(
                f"{atomic_num:5d}{float(charge):12.6f}{x:12.6f}{y:12.6f}{z:12.6f}\n"
            )
        elf_vals = np.asarray(grid.elf, dtype=float)
        for ix in range(nx):
            for iy in range(ny):
                row = elf_vals[ix, iy]
                handle.writelines(
                    "".join(f"{val:13.5E}" for val in row[start : start + 6]) + "\n"
                    for start in range(0, nz, 6)
                )
