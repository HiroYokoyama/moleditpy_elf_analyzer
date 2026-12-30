"""Unit tests for ELF calculation, 3D grids, isosurfaces, 2D slices, and settings."""

import os

import numpy as np
import pytest

from elf_analyzer import elf, settings
from elf_analyzer.wavefunction import WfnError, read_wfn

FOLDER = os.path.join(os.path.dirname(__file__), "sample_outputs")


def load(name):
    return read_wfn(os.path.join(FOLDER, name))


def test_capital_label_of_an_ecp_atom_from_gamess():
    """GAMESS, BiH3, RHF/SBKJC: "BI" with charge 5 is bismuth, not boron."""
    wfn = load("gamess_bih3_sbkjc.wfn")
    assert wfn.symbols == ["Bi", "H", "H", "H"]
    assert wfn.missing_cores() == [0]


def test_single_orbital_heh_analytical_elf_is_unity():
    """For a 2-electron closed-shell system (1 spatial MO), D = 0 so ELF = 1.0."""
    wfn = load("heh_sto.wfn")
    assert len(wfn.occupations) == 1
    assert wfn.electrons == pytest.approx(2.0)
    assert not elf.is_open_shell(wfn)

    # Sample along the bond, off-axis, and far in vacuum
    mid = 0.5 * (wfn.coords[0] + wfn.coords[1])
    pts = np.vstack(
        [
            wfn.coords[0],
            wfn.coords[1],
            mid,
            mid + [0.4, 0.5, -0.3],
            mid + [1.2, -0.8, 0.6],
            [50.0, 50.0, 50.0],
        ]
    )
    rho, vals = elf.evaluate_points(wfn, pts)
    assert np.all(rho[:5] >= elf.RHO_CUTOFF)
    assert np.allclose(vals[:5], 1.0, atol=1e-12)
    # Vacuum point below RHO_CUTOFF is set to 0.0
    assert rho[5] < elf.RHO_CUTOFF
    assert vals[5] == 0.0


def test_closed_shell_matches_derivatives_and_spin_identity():
    """Verify closed-shell ELF against wfn.derivatives() and spin-polarized identity."""
    wfn = load("h2o_631gd.wfn")
    assert not elf.is_open_shell(wfn)

    o_pos = wfn.coords[0]
    h1, h2 = wfn.coords[1], wfn.coords[2]
    # Points in O-H bond, lone-pair region, and general off-plane point
    oh_mid = 0.5 * (o_pos + h1)
    bisector = (h1 - o_pos) + (h2 - o_pos)
    bisector /= np.linalg.norm(bisector)
    normal = np.cross(h1 - o_pos, h2 - o_pos)
    normal /= np.linalg.norm(normal)
    # Lone pairs lie behind O (-bisector) and out of the molecular plane (+/- normal)
    lp_pt = o_pos - 0.7 * bisector + 0.8 * normal
    pts = np.vstack([oh_mid, lp_pt, o_pos + [0.5, 0.3, 0.4]])

    rho, vals = elf.evaluate_points(wfn, pts)
    rho_sp, vals_sp = elf.evaluate_points(wfn, pts, spin_polarized=True)

    # Spin-polarized Savin formula reduces identically to closed-shell for alpha == beta
    assert np.allclose(rho, rho_sp, rtol=1e-12, atol=1e-12)
    assert np.allclose(vals, vals_sp, rtol=1e-12, atol=1e-12)

    # Independent check against wfn.derivatives()
    d_rho, d_grad, _, d_g = wfn.derivatives(pts)
    grad_sq = (d_grad**2).sum(axis=1)
    expected_d = np.maximum(d_g - grad_sq / (8.0 * d_rho), 0.0)
    expected_d0 = elf.C_F_CLOSED * (d_rho ** (5.0 / 3.0))
    expected_elf = 1.0 / (1.0 + (expected_d / expected_d0) ** 2)
    assert np.allclose(vals, expected_elf, rtol=1e-12, atol=1e-12)

    # Physical check: water lone-pair region has high localization (ELF > 0.85)
    assert vals[1] > 0.85
    assert np.all((vals >= 0.0) & (vals <= 1.0))


def test_open_shell_ch2_triplet_spin_polarized():
    """Verify spin-polarized ELF on open-shell triplet CH2."""
    wfn = load("ch2_triplet.wfn")
    assert elf.is_open_shell(wfn)
    spin_occ = wfn.spin_occupations()
    assert spin_occ is not None
    alpha_occ, beta_occ = spin_occ
    assert alpha_occ.sum() == pytest.approx(5.0)
    assert beta_occ.sum() == pytest.approx(3.0)

    c_pos = wfn.coords[0]
    h1 = wfn.coords[1]
    pts = np.vstack(
        [
            0.5 * (c_pos + h1),
            c_pos + [0.0, 0.0, 1.0],
            c_pos + [0.6, -0.4, 0.8],
            [60.0, 60.0, 60.0],
        ]
    )
    rho_open, elf_open = elf.evaluate_points(wfn, pts)
    rho_closed, elf_closed = elf.evaluate_points(wfn, pts, spin_polarized=False)

    assert np.allclose(rho_open, rho_closed, rtol=1e-12, atol=1e-12)
    assert np.all((elf_open >= 0.0) & (elf_open <= 1.0))
    assert elf_open[3] == 0.0
    # Open-shell spin-polarized ELF differs from naive closed-shell formula
    assert not np.allclose(elf_open[:3], elf_closed[:3], atol=1e-3)

    # Independent verification using explicit alpha/beta orbital evaluations
    phi, dx, dy, dz = wfn._orbitals(pts[:3], 1)
    first = [dx, dy, dz]
    ra = (phi * phi) @ alpha_occ
    rb = (phi * phi) @ beta_occ
    ga = 0.5 * sum((d * d) @ alpha_occ for d in first)
    gb = 0.5 * sum((d * d) @ beta_occ for d in first)
    gsa = sum((2.0 * (phi * alpha_occ * d).sum(axis=1)) ** 2 for d in first)
    gsb = sum((2.0 * (phi * beta_occ * d).sum(axis=1)) ** 2 for d in first)
    d_val = np.maximum(ga - gsa / (8.0 * ra), 0.0) + np.maximum(
        gb - gsb / (8.0 * rb), 0.0
    )
    d0 = elf.C_F_OPEN * (ra ** (5.0 / 3.0) + rb ** (5.0 / 3.0))
    expected = 1.0 / (1.0 + (d_val / d0) ** 2)
    assert np.allclose(elf_open[:3], expected, rtol=1e-12, atol=1e-12)


def test_grid_isosurface_and_cancellation():
    pytest.importorskip("pyvista")
    wfn = load("h2o_631gd.wfn")
    seen = []
    grid = elf.compute_grid(
        wfn, spacing=0.35, margin=2.0, progress=lambda _m, f: seen.append(f)
    )
    assert grid is not None
    assert not grid.open_shell
    assert seen and seen[-1] == pytest.approx(1.0)
    assert grid.rho.shape == grid.elf.shape
    assert grid.elf.min() >= 0.0
    assert grid.elf.max() > 0.85

    mesh = elf.isosurface_mesh(grid, isovalue=0.80, smooth=True)
    assert mesh is not None and mesh.n_points > 0

    assert (
        elf.compute_grid(wfn, spacing=0.35, margin=2.0, cancelled=lambda: True) is None
    )


def test_2d_plane_slice_and_csv_export():
    wfn = load("benzene.wfn")
    atoms = elf.default_plane_atoms(wfn.coords, wfn.charges)
    assert len(atoms) == 3

    plane = elf.plane_through_atoms(wfn.coords, *atoms, offset=0.0)
    sl = elf.evaluate_plane(wfn, plane, margin=2.0, size=30, chosen_atoms=atoms)
    assert sl is not None
    assert sl.elf.shape == (len(sl.a2), len(sl.a1))
    assert sl.elf.min() >= 0.0 and sl.elf.max() > 0.85

    # Coordinate plane
    xy = elf.coordinate_plane(wfn.coords, "XY", offset=0.5)
    sl_xy = elf.evaluate_plane(wfn, xy, margin=2.0, size=20)
    assert sl_xy is not None and sl_xy.elf.shape == (len(sl_xy.a2), len(sl_xy.a1))

    # Cancellation
    assert (
        elf.evaluate_plane(wfn, plane, margin=2.0, size=20, cancelled=lambda: True)
        is None
    )

    # CSV export
    csv_text = elf.slice_to_csv(sl_xy, source_name="benzene.wfn")
    lines = csv_text.strip().splitlines()
    assert lines[0].startswith("# ELF Analyzer v")
    assert lines[1] == "# Source: benzene.wfn"
    assert lines[2].startswith("u_angstrom,v_angstrom,")
    assert len(lines) == 3 + sl_xy.elf.size


def test_settings_sanitize(tmp_path):
    bad = {
        "grid_spacing": -1.0,
        "isovalue": 2.5,
        "surface_color": "invalid",
        "slice_plane_mode": "diagonal",
        "slice_colormap": "nonexistent",
        "opacity": 0.6,
    }
    clean = settings.sanitize(bad)
    assert clean["grid_spacing"] == settings.DEFAULTS["grid_spacing"]
    assert clean["isovalue"] == settings.DEFAULTS["isovalue"]
    assert clean["surface_color"] == settings.DEFAULTS["surface_color"]
    assert clean["slice_plane_mode"] == settings.DEFAULTS["slice_plane_mode"]
    assert clean["slice_colormap"] == settings.DEFAULTS["slice_colormap"]
    assert clean["opacity"] == 0.6

    p = tmp_path / "settings.json"
    settings.save_settings(clean, path=str(p))
    assert settings.load_settings(path=str(p)) == clean


def test_settings_sanitize_rejects_nan_and_inf():
    """Non-finite floats for int- or float-bounded settings must fall back to defaults."""
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        clean = settings.sanitize(
            {
                "grid_spacing": bad_val,
                "slice_grid_size": bad_val,
                "slice_dpi": bad_val,
            }
        )
        assert clean["grid_spacing"] == settings.DEFAULTS["grid_spacing"]
        assert clean["slice_grid_size"] == settings.DEFAULTS["slice_grid_size"]
        assert clean["slice_dpi"] == settings.DEFAULTS["slice_dpi"]


def test_plane_through_degenerate_and_collinear_cases():
    """Near-coincident, coincident, and collinear points produce orthonormal finite planes."""
    cases = [
        ([0.0, 0.0, 0.0], [1e-7, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1e-7, 1e-7, 0.0]),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
    ]
    for a, b, c in cases:
        plane = elf.plane_through(a, b, c, offset=0.5)
        assert plane.arbitrary
        assert np.all(np.isfinite(plane.axis1))
        assert np.all(np.isfinite(plane.axis2))
        assert np.all(np.isfinite(plane.origin))
        assert np.linalg.norm(plane.axis1) == pytest.approx(1.0)
        assert np.linalg.norm(plane.axis2) == pytest.approx(1.0)
        assert float(plane.axis1 @ plane.axis2) == pytest.approx(0.0, abs=1e-12)


def test_natural_orbitals_vacuum_and_empty_isosurface():
    """Natural orbitals (spin_occupations=None), pure vacuum, and empty isosurface."""
    wfn = load("h2o_631gd.wfn")
    # Simulate natural orbitals with fractional occupations so spin_occupations() is None
    wfn.occupations = wfn.occupations.copy()
    wfn.occupations[0] = 1.98
    wfn.occupations[1] = 1.97
    assert wfn.spin_occupations() is None
    assert not elf.is_open_shell(wfn)

    with pytest.raises(ValueError, match="Spin occupations"):
        elf.evaluate_points(wfn, [[0.0, 0.0, 0.0]], spin_polarized=True)

    # Pure vacuum chunk (all points far from nuclei)
    rho, vals = elf.evaluate_points(wfn, [[60.0, 60.0, 60.0], [70.0, 70.0, 70.0]])
    assert np.all(rho < elf.RHO_CUTOFF)
    assert np.all(vals == 0.0)

    # Empty isosurface returns None cleanly
    pytest.importorskip("pyvista")
    empty_grid = elf.ElfGrid(
        origin=np.zeros(3),
        spacing=0.5,
        rho=np.zeros((4, 4, 4)),
        elf=np.zeros((4, 4, 4)),
    )
    assert elf.isosurface_mesh(empty_grid, isovalue=0.80) is None


def test_edf_core_density_does_not_inflate_elf():
    """EDF core density counts in rho but must not enter the ELF formula.

    It has no orbitals, so its kinetic energy density is unknown; mixing it
    into rho/grad rho alone inflated ELF near the core (0.32 -> 0.94 in this
    setup before the fix).
    """
    wfn = load("h2o_631gd.wfn")
    pts = np.array([wfn.coords[0] + [d, 0.0, 0.0] for d in (0.1, 0.3, 0.5, 1.0)])
    rho0, elf0 = elf.evaluate_points(wfn, pts)
    # Synthetic 2-electron EDF core on oxygen.
    wfn.core_centers = np.array([0])
    wfn.core_exponents = np.array([5.0])
    wfn.core_coefficients = np.array([2.0 * (5.0 / np.pi) ** 1.5])
    rho1, elf1 = elf.evaluate_points(wfn, pts)
    assert np.all(rho1 > rho0)
    assert np.allclose(elf1, elf0, rtol=1e-12, atol=1e-12)


def test_grid_axes_reject_non_finite():
    wfn = load("h2o_631gd.wfn")
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            elf.grid_axes(wfn, spacing=bad)
        with pytest.raises(ValueError):
            elf.grid_axes(wfn, margin=bad)
        plane = elf.coordinate_plane(wfn.coords, "XY")
        with pytest.raises(ValueError):
            elf.plane_axes(wfn.coords, plane, margin=bad)


def test_write_cube_gaussian_format(tmp_path):
    """write_cube outputs valid Gaussian .cube format (Bohr, 6 values/line)."""
    wfn = load("h2o_631gd.wfn")
    grid = elf.compute_grid(wfn, spacing=0.50, margin=1.5)
    cube_path = tmp_path / "h2o_elf.cube"
    elf.write_cube(str(cube_path), wfn, grid)

    lines = cube_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("ELF Analyzer v")
    assert "ELF" in lines[1]

    header_atoms = lines[2].split()
    assert int(header_atoms[0]) == len(wfn.symbols)
    assert [float(v) for v in header_atoms[1:4]] == pytest.approx(
        grid.origin.tolist(), abs=1e-5
    )

    nx, ny, nz = grid.shape
    vx = lines[3].split()
    vy = lines[4].split()
    vz = lines[5].split()
    assert int(vx[0]) == nx and float(vx[1]) == pytest.approx(grid.spacing, abs=1e-5)
    assert int(vy[0]) == ny and float(vy[2]) == pytest.approx(grid.spacing, abs=1e-5)
    assert int(vz[0]) == nz and float(vz[3]) == pytest.approx(grid.spacing, abs=1e-5)

    atom_lines = lines[6 : 6 + len(wfn.symbols)]
    assert int(atom_lines[0].split()[0]) == 8  # Oxygen
    assert int(atom_lines[1].split()[0]) == 1  # Hydrogen
    assert [float(v) for v in atom_lines[0].split()[2:5]] == pytest.approx(
        wfn.coords[0].tolist(), abs=1e-5
    )

    data_lines = lines[6 + len(wfn.symbols) :]
    assert all(1 <= len(line.split()) <= 6 for line in data_lines)
    values = [float(tok) for line in data_lines for tok in line.split()]
    assert len(values) == grid.n_points
    assert np.allclose(np.array(values).reshape(grid.shape), grid.elf, atol=1e-5)


def _with_core(wfn):
    wfn.core_centers = np.array([0])
    wfn.core_exponents = np.array([5.0])
    wfn.core_coefficients = np.array([2.0 * (5.0 / np.pi) ** 1.5])
    return wfn


def test_evaluate_points_rejects_non_positive_chunk():
    """chunk=-1 used to return uninitialized np.empty values silently."""
    wfn = load("h2o_631gd.wfn")
    for bad in (0, -1):
        with pytest.raises(ValueError, match="Chunk size"):
            elf.evaluate_points(wfn, [[0.0, 0.0, 0.0]], chunk=bad)


def test_compute_grid_rejects_oversized_grid():
    """GUI-maximum settings (78M points for water) must be refused upfront."""
    wfn = load("h2o_631gd.wfn")
    with pytest.raises(ValueError, match="increase the spacing"):
        elf.compute_grid(wfn, spacing=0.05, margin=10.0)
    # Retained rho+elf at the cap stays at ~512 MB (16 bytes/point).
    assert elf.MAX_GRID_POINTS * 16 <= 512 * 1024 * 1024


def test_validate_wavefunction_rejects_unphysical_values():
    cases = [
        ("exponents", lambda w: w.exponents.__setitem__(0, -1.0)),
        ("occupations", lambda w: w.occupations.__setitem__(0, -1.0)),
        ("coefficients", lambda w: w.coefficients.__setitem__((0, 0), np.nan)),
        ("coords", lambda w: w.coords.__setitem__((0, 0), np.inf)),
        ("centers", lambda w: w.centers.__setitem__(0, 99)),
        ("core_exponents", lambda w: setattr(w, "core_exponents", np.array([-5.0]))),
        (
            "core_coefficients",
            lambda w: setattr(w, "core_coefficients", np.array([np.nan])),
        ),
        ("core_centers", lambda w: setattr(w, "core_centers", np.array([99]))),
    ]
    for _name, mutate in cases:
        wfn = _with_core(load("h2o_631gd.wfn"))
        mutate(wfn)
        with pytest.raises(WfnError):
            elf.validate_wavefunction(wfn)
    # Normal file and a negative EDF fit coefficient pass unchanged.
    wfn = _with_core(load("h2o_631gd.wfn"))
    assert elf.validate_wavefunction(wfn) is wfn
    wfn.core_coefficients = np.array([-1.0])
    assert elf.validate_wavefunction(wfn) is wfn


def test_valence_elf_noted_in_csv_and_cube(tmp_path):
    wfn = _with_core(load("h2o_631gd.wfn"))
    plane = elf.coordinate_plane(wfn.coords, "XY")
    sl = elf.evaluate_plane(wfn, plane, margin=1.0, size=10)
    assert sl.valence_elf
    assert "# Valence ELF (EDF core excluded)" in elf.slice_to_csv(sl)

    grid = elf.compute_grid(wfn, spacing=0.50, margin=1.5)
    assert grid.valence_elf
    cube_path = tmp_path / "valence.cube"
    elf.write_cube(str(cube_path), wfn, grid)
    lines = cube_path.read_text(encoding="utf-8").splitlines()
    assert "Valence" in lines[1] and "EDF core excluded" in lines[1]

    plain = load("h2o_631gd.wfn")
    sl_plain = elf.evaluate_plane(plain, plane, margin=1.0, size=10)
    assert not sl_plain.valence_elf
    assert "Valence ELF" not in elf.slice_to_csv(sl_plain)


def test_numerical_regression_points_and_full_grid():
    """Pinned point-wise and full-3D-grid ELF regression values across five molecules."""
    cases = [
        (
            "h2o_631gd.wfn",
            [[0.0, 0.0, 1.0], [0.5, 0.8, 0.0]],
            [0.6968970658, 0.4359688853],
            [0.8420835607, 0.8056974399],
        ),
        (
            "benzene.wfn",
            [[0.0, 0.0, 0.0], [0.0, 2.6, 0.0]],
            [0.0197884722, 0.2893812571],
            [0.0163834575, 0.9437084424],
        ),
        (
            "cubane.wfn",
            [[0.0, 0.0, 0.0], [1.4, 1.4, 0.0]],
            [0.0293997937, 0.2300788077],
            [0.0222522736, 0.9408243041],
        ),
        (
            "ch2_triplet.wfn",
            [[0.0, 0.0, 1.2], [1.0, 0.5, 0.0]],
            [0.1735126714, 0.1566197393],
            [0.7841262653, 0.7926252469],
        ),
        (
            "gaussian_hi_lanl2dz.wfx",
            [[0.0, 0.0, 2.0], [1.5, 0.0, 0.0]],
            [1.1605573552, 0.0218148230],
            [0.2071505213, 0.8465285161],
        ),
    ]
    for fname, pts, exp_rho, exp_elf in cases:
        wfn = load(fname)
        rho, val = elf.evaluate_points(wfn, np.asarray(pts, dtype=float))
        assert np.allclose(rho, exp_rho, rtol=1e-7, atol=1e-9), fname
        assert np.allclose(val, exp_elf, rtol=1e-7, atol=1e-9), fname

    # Full 3D grid regression on H2O, open-shell CH2 triplet, benzene, and ECP+EDF HI
    grid_cases = [
        ("h2o_631gd.wfn", 0.35, (10, 18, 13), 54.65059362, 0.54472197, 0.99936150, 631),
        (
            "ch2_triplet.wfn",
            0.35,
            (10, 21, 12),
            79.49793874,
            0.73578545,
            0.99993153,
            1304,
        ),
        ("benzene.wfn", 0.45, (29, 26, 8), 278.89857492, 0.50739645, 0.99994733, 1721),
        (
            "gaussian_hi_lanl2dz.wfx",
            0.35,
            (10, 10, 19),
            62.98827601,
            0.77321806,
            0.99997481,
            1122,
        ),
    ]
    for fname, sp, exp_shape, exp_int, exp_mean, exp_max, exp_gt08 in grid_cases:
        wfn = load(fname)
        grid = elf.compute_grid(wfn, spacing=sp, margin=1.5)
        assert grid is not None
        assert grid.shape == exp_shape, fname
        dv = grid.spacing**3
        assert float(grid.elf.sum() * dv) == pytest.approx(exp_int, rel=1e-6), fname
        assert float(grid.elf.mean()) == pytest.approx(exp_mean, rel=1e-6), fname
        assert float(grid.elf.max()) == pytest.approx(exp_max, rel=1e-6), fname
        assert int(np.sum(grid.elf > 0.8)) == exp_gt08, fname


def test_isosurface_masks_asymptotic_vacuum_shells():
    """Large-margin 3D isosurfaces mask vacuum-tail ELF inflation without altering evaluate_points."""
    pytest.importorskip("pyvista")
    from elf_analyzer.wavefunction import BOHR_TO_ANGSTROM

    wfn = load("h2o_631gd.wfn")
    grid = elf.compute_grid(wfn, spacing=0.35, margin=6.0)
    assert grid is not None
    coords_ang = wfn.coords * BOHR_TO_ANGSTROM

    unmasked = elf.isosurface_mesh(grid, isovalue=0.80, smooth=False, rho_cutoff=0.0)
    assert unmasked is not None
    unmasked_dist = (
        np.linalg.norm(
            unmasked.points[:, None, :] - coords_ang[None, :, :], axis=2
        ).min(axis=1)
        / BOHR_TO_ANGSTROM
    )
    assert unmasked_dist.max() > 5.0  # confirms vacuum shell exists without cutoff

    masked = elf.isosurface_mesh(grid, isovalue=0.80, smooth=False)
    assert masked is not None and masked.n_points > 0
    masked_dist = (
        np.linalg.norm(
            masked.points[:, None, :] - coords_ang[None, :, :], axis=2
        ).min(axis=1)
        / BOHR_TO_ANGSTROM
    )
    assert masked_dist.max() < 3.0


def test_isosurface_taubin_smoothing_preserves_volume_and_isovalue():
    """Taubin-smoothed ELF isosurface preserves enclosed volume and stays near target isovalue."""
    pytest.importorskip("pyvista")
    from elf_analyzer.wavefunction import BOHR_TO_ANGSTROM

    wfn = load("h2o_631gd.wfn")
    grid = elf.compute_grid(wfn, spacing=0.25, margin=2.0)
    assert grid is not None

    raw = elf.isosurface_mesh(grid, isovalue=0.80, smooth=False)
    smoothed = elf.isosurface_mesh(grid, isovalue=0.80, smooth=True)
    assert raw is not None and smoothed is not None

    # Volume-preserving smoothing avoids the >6% shrinkage of Laplacian smoothing
    assert smoothed.volume == pytest.approx(raw.volume, rel=0.02)

    _, elf_at_verts = elf.evaluate_points(wfn, smoothed.points / BOHR_TO_ANGSTROM)
    assert abs(float(elf_at_verts.mean()) - 0.80) < 0.01
    assert float(np.abs(elf_at_verts - 0.80).mean()) < 0.012


def test_unresolved_open_shell_rejected():
    """Open-shell wavefunctions with unresolved spins must not silently run as closed-shell."""
    # 1. Open-shell .wfx with multiplicity > 1 and spin types all "ab"
    wfn_mult = load("h2o_631gd.wfn")
    wfn_mult.multiplicity = 3
    wfn_mult.spins = ["ab"] * len(wfn_mult.occupations)
    assert wfn_mult.spin_occupations() is None
    assert elf.has_unresolved_open_shell(wfn_mult)

    # 2. Mismatched alpha/beta electron counts with unknown spins
    wfn_ab = load("h2o_631gd.wfn")
    wfn_ab.alpha_electrons = 5.0
    wfn_ab.beta_electrons = 3.0
    wfn_ab.spins = ["?"] * len(wfn_ab.occupations)
    assert wfn_ab.spin_occupations() is None
    assert elf.has_unresolved_open_shell(wfn_ab)

    # 3. UHF .wfn missing orbital energies (singly occupied occ == 1.0)
    wfn_no_e = load("ch2_triplet.wfn")
    wfn_no_e.energies = None
    assert wfn_no_e.spin_occupations() is None
    assert elf.has_unresolved_open_shell(wfn_no_e)

    # 4. Pure-alpha triplet .wfn (2 electrons, occ = [1, 1], increasing energies)
    wfn_pure_a = load("ch2_triplet.wfn")
    wfn_pure_a.occupations = np.array([1.0, 1.0])
    wfn_pure_a.coefficients = wfn_pure_a.coefficients[:2].copy()
    wfn_pure_a.energies = np.array([-1.0, -0.5])
    assert wfn_pure_a.spin_occupations() is None
    assert elf.has_unresolved_open_shell(wfn_pure_a)

    # 5. Odd electron count fractional NOs
    wfn_odd = load("h2o_631gd.wfn")
    wfn_odd.occupations = np.array([1.95, 1.95, 1.95, 1.95, 1.20])
    assert wfn_odd.spin_occupations() is None
    assert elf.has_unresolved_open_shell(wfn_odd)

    for bad in (wfn_mult, wfn_ab, wfn_no_e, wfn_pure_a, wfn_odd):
        with pytest.raises(WfnError, match="unresolved alpha/beta spins"):
            elf.validate_wavefunction(bad)
        with pytest.raises(ValueError, match="unresolved alpha/beta spins"):
            elf.evaluate_points(bad, [[0.0, 0.0, 0.0]])
        with pytest.raises(ValueError, match="unresolved alpha/beta spins"):
            elf.compute_grid(bad, spacing=0.5, margin=1.0)
        plane = elf.coordinate_plane(bad.coords, "XY")
        with pytest.raises(ValueError, match="unresolved alpha/beta spins"):
            elf.evaluate_plane(bad, plane, margin=1.0, size=5)

    # Explicit spin_polarized=False opt-in still succeeds
    rho, vals = elf.evaluate_points(
        wfn_no_e, [[0.0, 0.0, 0.0]], spin_polarized=False
    )
    assert np.isfinite(rho).all() and np.isfinite(vals).all()

    # Explicit closed-shell singlet NO .wfx (multiplicity == 1, occ = [2.0, 1.0, 1.0])
    wfn_singlet_no = load("h2o_631gd.wfn")
    wfn_singlet_no.multiplicity = 1
    wfn_singlet_no.occupations = np.array([2.0, 1.0, 1.0])
    wfn_singlet_no.coefficients = wfn_singlet_no.coefficients[:3].copy()
    assert wfn_singlet_no.spin_occupations() is None
    assert not elf.has_unresolved_open_shell(wfn_singlet_no)
    assert elf.validate_wavefunction(wfn_singlet_no) is wfn_singlet_no
    rho_s, vals_s = elf.evaluate_points(wfn_singlet_no, [[0.0, 0.0, 0.0]])
    assert np.isfinite(rho_s).all() and np.all((vals_s >= 0.0) & (vals_s <= 1.0))


def test_coordinate_plane_xz_offset_shifts_along_plus_y():
    """XZ plane keeps X horizontal, Z vertical, and shifts along +Y for positive offset."""
    coords = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 3.0]])
    center = coords.mean(axis=0)

    xz = elf.coordinate_plane(coords, "XZ", offset=1.5)
    assert np.allclose(xz.axis1, [1.0, 0.0, 0.0])
    assert np.allclose(xz.axis2, [0.0, 0.0, 1.0])
    assert np.allclose(xz.normal, [0.0, 1.0, 0.0])
    assert np.allclose(xz.origin, center + [0.0, 1.5, 0.0])
    proj = xz.project([[4.0, 5.0, 6.0]])
    assert np.allclose(proj[0], [4.0 - center[0], 6.0 - center[2], 5.0 - (center[1] + 1.5)])

    xy = elf.coordinate_plane(coords, "XY", offset=1.5)
    assert np.allclose(xy.normal, [0.0, 0.0, 1.0])
    assert np.allclose(xy.origin, center + [0.0, 0.0, 1.5])

    yz = elf.coordinate_plane(coords, "YZ", offset=1.5)
    assert np.allclose(yz.normal, [1.0, 0.0, 0.0])
    assert np.allclose(yz.origin, center + [1.5, 0.0, 0.0])


def test_ecp_without_edf_detected_as_valence_elf(tmp_path):
    """ECP wavefunctions without EDF densities are flagged as valence-only ELF."""
    wfn = load("gaussian_hi_lanl2dz.wfx")
    wfn.core_centers = np.zeros(0, dtype=int)
    wfn.core_exponents = np.zeros(0)
    wfn.core_coefficients = np.zeros(0)
    assert wfn.missing_cores() == [1]
    assert elf.has_ecp(wfn)

    plane = elf.coordinate_plane(wfn.coords, "XY")
    sl = elf.evaluate_plane(wfn, plane, margin=1.0, size=8)
    assert sl is not None and sl.valence_elf and not sl.edf_core
    assert "# Valence ELF (ECP core absent)." in elf.slice_to_csv(sl)

    grid = elf.compute_grid(wfn, spacing=0.60, margin=1.0)
    assert grid is not None and grid.valence_elf
    cube_path = tmp_path / "ecp_no_edf.cube"
    elf.write_cube(str(cube_path), wfn, grid)
    lines = cube_path.read_text(encoding="utf-8").splitlines()
    assert "Valence" in lines[1] and "ECP core absent" in lines[1]


def test_validate_wavefunction_rejects_zero_atoms():
    """Zero-atom wavefunctions are rejected by validate_wavefunction."""
    from elf_analyzer.wavefunction import Wavefunction

    empty = Wavefunction(
        symbols=[],
        coords=np.zeros((0, 3)),
        charges=np.zeros(0),
        centers=np.zeros(0, dtype=int),
        types=[],
        exponents=np.zeros(0),
        coefficients=np.zeros((0, 0)),
        occ=np.zeros(0),
    )
    with pytest.raises(WfnError, match="no atoms"):
        elf.validate_wavefunction(empty)


def test_write_cube_no_token_fusion_for_negative_three_digit_exponent(tmp_path):
    """Negative values with 3-digit exponents must not fuse into adjacent cube tokens."""
    wfn = load("h2o_631gd.wfn")
    arr = np.full((2, 2, 6), -1.23456e-100, dtype=float)
    grid = elf.ElfGrid(origin=np.zeros(3), spacing=0.5, rho=np.ones((2, 2, 6)), elf=arr)
    cube_path = tmp_path / "neg_exp.cube"
    elf.write_cube(str(cube_path), wfn, grid)

    lines = cube_path.read_text(encoding="utf-8").splitlines()
    data_lines = lines[6 + len(wfn.symbols) :]
    assert len(data_lines) == 4
    for line in data_lines:
        toks = line.split()
        assert len(toks) == 6
        assert [float(t) for t in toks] == pytest.approx([-1.23456e-100] * 6)


def test_compute_grid_cancellation_mid_slab_and_nonblocking_shutdown(monkeypatch):
    """Cancelled compute_grid aborts promptly and shuts down executor without waiting."""
    from concurrent.futures import ThreadPoolExecutor

    wfn = load("h2o_631gd.wfn")
    shutdown_calls = []
    real_shutdown = ThreadPoolExecutor.shutdown

    def tracking_shutdown(self, wait=True, *, cancel_futures=False):
        shutdown_calls.append((wait, cancel_futures))
        return real_shutdown(self, wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(ThreadPoolExecutor, "shutdown", tracking_shutdown)
    calls = 0

    def cancel_after_first():
        nonlocal calls
        calls += 1
        return calls > 1

    result = elf.compute_grid(
        wfn, spacing=0.35, margin=2.0, cancelled=cancel_after_first
    )
    assert result is None
    assert shutdown_calls == [(False, True)]


def test_broken_symmetry_singlet_and_unresolved_singlet_wfx_rejected():
    """Broken-symmetry UHF singlets and conflicting multiplicity=1 .wfx spins are rejected."""
    from elf_analyzer.wavefunction import Wavefunction

    # 2-electron stretched H2 BS-UHF singlet with unknown spins
    w_bs2 = Wavefunction(
        symbols=["H", "H"],
        coords=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        charges=[1.0, 1.0],
        centers=[0, 1],
        types=[1, 1],
        exponents=[0.5, 0.5],
        coefficients=[[1.0, 0.0], [0.0, 1.0]],
        occ=[1.0, 1.0],
    )
    w_bs2.multiplicity = 1
    w_bs2.alpha_electrons = 1.0
    w_bs2.beta_electrons = 1.0
    w_bs2.spins = ["?", "?"]
    assert w_bs2.spin_occupations() is None
    assert elf.has_unresolved_open_shell(w_bs2)
    with pytest.raises(WfnError, match="unresolved alpha/beta spins"):
        elf.validate_wavefunction(w_bs2)
    with pytest.raises(ValueError, match="unresolved alpha/beta spins"):
        elf.evaluate_points(w_bs2, [[1.5, 0.0, 0.0]])

    # Same 2e BS-UHF singlet without spins or energies
    w_bs2.spins = None
    w_bs2.energies = None
    assert w_bs2.spin_occupations() is None
    assert elf.has_unresolved_open_shell(w_bs2)

    # Once spins are known, it evaluates spin-polarized ELF cleanly (unity everywhere for 1a+1b)
    w_bs2.spins = ["a", "b"]
    assert not elf.has_unresolved_open_shell(w_bs2)
    _, elf_true = elf.evaluate_points(w_bs2, [[1.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert np.allclose(elf_true, 1.0, atol=1e-12)

    # 4-electron BS-UHF singlet (all singly occupied, no spins/energies)
    w_bs4 = load("h2o_631gd.wfn")
    w_bs4.multiplicity = 1
    w_bs4.alpha_electrons = 2.0
    w_bs4.beta_electrons = 2.0
    w_bs4.occupations = np.array([1.0, 1.0, 1.0, 1.0])
    w_bs4.coefficients = w_bs4.coefficients[:4].copy()
    w_bs4.energies = None
    w_bs4.spins = None
    assert w_bs4.spin_occupations() is None
    assert elf.has_unresolved_open_shell(w_bs4)

    # .wfx with multiplicity=1 but spins conflicting with alpha/beta electron counts
    w_conflict = load("h2o_631gd.wfn")
    w_conflict.multiplicity = 1
    w_conflict.alpha_electrons = 5.0
    w_conflict.beta_electrons = 5.0
    w_conflict.spins = ["a", "a", "a", "b", "b"]
    assert w_conflict.spin_occupations() is None
    assert elf.has_unresolved_open_shell(w_conflict)

    # Genuine closed-shell fractional singlet NOs (with core occ ~ 2.0) stay accepted
    w_no = load("h2o_631gd.wfn")
    w_no.multiplicity = 1
    w_no.occupations = np.array([1.98, 1.97, 1.96, 1.02, 0.98])
    w_no.spins = None
    assert w_no.spin_occupations() is None
    assert not elf.has_unresolved_open_shell(w_no)


def test_isosurface_preserves_outer_ch_basins_without_cliff_caps():
    """3D isosurface keeps full C-H valence basins without rho=1e-4 cliff artifacts."""
    pytest.importorskip("pyvista")
    from elf_analyzer.wavefunction import BOHR_TO_ANGSTROM

    for fname in ("cubane.wfn", "benzene.wfn"):
        wfn = load(fname)
        grid = elf.compute_grid(wfn, spacing=0.25, margin=3.0)
        assert grid is not None
        mesh = elf.isosurface_mesh(grid, isovalue=0.80, smooth=False)
        assert mesh is not None and mesh.n_points > 0
        assert "RegionId" not in mesh.point_data
        assert "RegionId" not in mesh.cell_data
        pts_bohr = mesh.points / BOHR_TO_ANGSTROM
        rho_v, elf_v = elf.evaluate_points(wfn, pts_bohr)
        cliff = np.sum((rho_v < 1e-3) & (np.abs(elf_v - 0.80) > 0.05))
        assert cliff == 0, fname

    # Single-orbital HeH+ has ELF == 1 everywhere: no artificial rho=1e-4 sphere
    w_heh = load("heh_sto.wfn")
    grid_heh = elf.compute_grid(w_heh, spacing=0.35, margin=3.0)
    assert grid_heh is not None
    assert elf.isosurface_mesh(grid_heh, isovalue=0.80, smooth=False) is None


def test_non_finite_plane_and_isosurface_parameters_rejected():
    """Non-finite offsets, isovalues, density cutoffs, and invalid slice sizes raise ValueError."""
    wfn = load("h2o_631gd.wfn")
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="offset"):
            elf.plane_through([0, 0, 0], [1, 0, 0], [0, 1, 0], offset=bad)
        with pytest.raises(ValueError, match="offset"):
            elf.coordinate_plane(wfn.coords, "XY", offset=bad)
        plane = elf.coordinate_plane(wfn.coords, "XY")
        with pytest.raises(ValueError, match="size"):
            elf.plane_axes(wfn.coords, plane, size=bad)
        empty = elf.ElfGrid(
            origin=np.zeros(3),
            spacing=0.5,
            rho=np.zeros((2, 2, 2)),
            elf=np.zeros((2, 2, 2)),
        )
        with pytest.raises(ValueError, match="isovalue"):
            elf.isosurface_mesh(empty, isovalue=bad)
        with pytest.raises(ValueError, match="cutoff"):
            elf.isosurface_mesh(empty, rho_cutoff=bad)


def test_write_cube_element_labeled_ghost_atom_writes_zero_atomic_number(tmp_path):
    """Element-labeled zero-charge ghost atoms must write Z=0 in Gaussian .cube files."""
    wfn = load("h2o_631gd.wfn")
    wfn.symbols = ["O", "H", "O"]
    wfn.charges = np.array([8.0, 1.0, 0.0])
    grid = elf.ElfGrid(
        origin=np.zeros(3),
        spacing=0.5,
        rho=np.ones((2, 2, 2)),
        elf=np.full((2, 2, 2), 0.5),
    )
    cube_path = tmp_path / "ghost.cube"
    elf.write_cube(str(cube_path), wfn, grid)
    lines = cube_path.read_text(encoding="utf-8").splitlines()
    atom_lines = [line.split() for line in lines[6:9]]
    assert [int(row[0]) for row in atom_lines] == [8, 1, 0]
    assert float(atom_lines[2][1]) == pytest.approx(0.0)


def _mp2():
    return read_wfn(os.path.join(FOLDER, "gaussian_h2o_mp2.wfn"))


def test_relaxed_mp2_natural_orbitals_use_the_closed_shell_formula():
    """Slightly negative occupations of a relaxed density are used as they are."""
    wfn = elf.validate_wavefunction(_mp2())
    assert wfn.occupations.min() == pytest.approx(-0.0004511)
    assert not elf.is_open_shell(wfn)

    points = np.random.default_rng(3).uniform(-4.0, 4.0, (400, 3))
    phi, *first = wfn._orbitals(points, 1)
    occ = wfn.occupations
    rho = (phi**2) @ occ
    grad = np.stack([2 * (phi * d) @ occ for d in first], axis=1)
    tau = 0.5 * sum(d**2 for d in first) @ occ
    excess = tau - (grad**2).sum(axis=1) / (8 * rho)
    expected = 1 / (1 + (excess / (elf.C_F_CLOSED * rho ** (5 / 3))) ** 2)
    found_rho, found = elf.evaluate_points(wfn, points)
    assert (excess > 0).all() and (rho > elf.RHO_CUTOFF).all()
    assert found_rho == pytest.approx(rho, rel=1e-10)
    assert found == pytest.approx(expected, abs=1e-9)
    clipped = (phi**2) @ np.maximum(occ, 0)
    assert abs(clipped - rho).max() > 1e-6

    # The same orbitals with the spin types of a .wfx file.
    wfn.spins = ["ab"] * len(occ)
    wfn.alpha_electrons = wfn.beta_electrons = 5.0
    wfn.multiplicity = 1
    elf.validate_wavefunction(wfn)
    assert (elf.evaluate_points(wfn, points)[1] == found).all()


def test_negative_occupations_do_not_hide_an_open_shell():
    wfn = _mp2()
    wfn.occupations[-1] = -0.51
    with pytest.raises(WfnError, match="negative orbital occupation"):
        elf.validate_wavefunction(wfn)

    triplet = _mp2()
    triplet.occupations[4:6] = 0.99, 0.98
    doublet = _mp2()
    doublet.occupations[4] = 0.96
    shared = _mp2()
    shared.spins, shared.multiplicity = ["ab"] * len(shared.occupations), 3
    split = _mp2()
    split.spins = ["a", "b"] * (len(split.occupations) // 2)
    for wfn in (triplet, doublet, shared, split):
        with pytest.raises(WfnError, match="unresolved"):
            elf.validate_wavefunction(wfn)
        with pytest.raises(ValueError, match="unresolved"):
            elf.evaluate_points(wfn, [[0.0, 0.0, 0.0]])


def test_evaluation_chunk_shrinks_with_the_number_of_primitives(monkeypatch):
    """The memory of a thread must not grow with the size of the basis."""
    wfn = read_wfn(os.path.join(FOLDER, "cubane.wfn"))
    points = np.random.default_rng(1).uniform(-5.0, 5.0, (300, 3))
    expected = elf.evaluate_points(wfn, points)
    sizes = []
    original = wfn._fast_terms

    def recorded(part, curved):
        sizes.append(len(part))
        return original(part, curved)

    monkeypatch.setattr(wfn, "_fast_terms", recorded)
    monkeypatch.setattr(elf, "_CHUNK_VALUES", 64 * len(wfn.exponents))
    found = elf.evaluate_points(wfn, points)
    assert max(sizes) == 64 and sum(sizes) == len(points)
    assert np.allclose(found, expected, rtol=1e-12, atol=1e-14)


def test_csv_says_when_the_atoms_do_not_fix_the_plane():
    wfn = read_wfn(os.path.join(FOLDER, "benzene.wfn"))
    for atoms, on_a_line in (((0, 1, 6), True), ((0, 2, 4), False)):
        plane = elf.plane_through_atoms(wfn.coords, *atoms)
        text = elf.slice_to_csv(elf.evaluate_plane(wfn, plane, size=5))
        assert (f"# {elf.ARBITRARY_PLANE}\n" in text) is on_a_line


def test_points_agree_with_multiwfn_without_its_constant():
    """Values printed by Multiwfn 3.8(dev), 8 December 2024, with ELF_addminimal= 0."""
    cases = {
        "benzene.wfn": (
            [[0, 0, 0], [0, 2.6, 0], [4.2, 0.7, 0.9]],
            [0.01638345752, 0.9437084424, 0.8967144647],
        ),
        "cubane.wfn": (
            [[1.4, 1.4, 0], [2.9, 2.5, 2.7], [0.3, -1.1, 2.2]],
            [0.9408243041, 0.9998125684, 0.8090992091],
        ),
        "ch2_triplet.wfn": (
            [[0, 0, 1.2], [1, 0.5, 0], [0.4, -1.9, -1.3]],
            [0.7841262653, 0.7926252469, 0.9970175821],
        ),
        "gaussian_h2o_mp2.wfn": (
            [[0, 0, 1.2], [0.9, 0.4, -0.6], [1.7, 1.1, 0.8]],
            [0.8926084040, 0.7459622961, 0.6216268106],
        ),
        "gaussian_hi_lanl2dz.wfx": (
            [[0, 0, 2], [1.5, 0, 0], [2, 1.5, 0]],
            [0.2071505213, 0.8465285161, 0.1984556304],
        ),
        "gamess_bih3_sbkjc.wfn": (
            [[1.2, 0.3, 0.5], [2, -1, 1.3], [0, 0, -2.4]],
            [0.6666479549, 0.9068832111, 0.9759281794],
        ),
    }
    for name, (points, expected) in cases.items():
        value = elf.evaluate_points(load(name), points)[1]
        assert np.allclose(value, expected, rtol=0, atol=1e-9), name


def test_missing_orbitals_are_named_as_the_reason():
    """orca_2aim leaves out the weakly occupied orbitals of a CASSCF singlet."""
    wfn = load("h2o_631gd.wfn")
    assert elf.missing_electrons_note(wfn) == ""
    wfn.occupations[-1] = 1.46997
    assert "9.47 electrons" in elf.missing_electrons_note(wfn)
    assert elf.validate_wavefunction(wfn) is wfn
    wfn.spins = ["ab"] * len(wfn.occupations)
    wfn.alpha_electrons = wfn.beta_electrons = 5.0
    wfn.multiplicity = 1
    with pytest.raises(WfnError, match=r"9\.47 electrons, but the file states 10"):
        elf.validate_wavefunction(wfn)


def test_only_the_box_opens_an_isosurface():
    """The outer C-H surfaces of cubane end 4.6 bohr from H, beyond the default margin."""
    wfn = load("cubane.wfn")
    cut, whole = (elf.compute_grid(wfn, 0.5, margin) for margin in (3.0, 6.0))
    assert elf.isosurface_mesh(cut, 0.80).n_open_edges > 0
    assert elf.isosurface_mesh(whole, 0.80).n_open_edges == 0


def test_default_box_holds_the_outer_ch_surfaces():
    margin = settings.DEFAULTS["grid_margin"]
    for name in ("benzene.wfn", "cubane.wfn", "ch2_triplet.wfn"):
        grid = elf.compute_grid(load(name), spacing=0.4, margin=margin)
        assert elf.isosurface_mesh(grid, 0.80).n_open_edges == 0, name


def test_saved_margin_of_the_user_is_kept(tmp_path):
    path = tmp_path / "settings.json"
    settings.save_settings({"grid_margin": 3.0}, path)
    settings.save_changes({"opacity": 0.5, "slice_offset": 1.0}, path)
    saved = settings.load_settings(path)
    assert saved["grid_margin"] == 3.0 and saved["opacity"] == 0.5
    assert saved["slice_offset"] == 0.0


def test_negative_occupations_are_named_as_the_reason():
    wfn = _mp2()
    wfn.spins = ["a", "b"] * (len(wfn.occupations) // 2)
    with pytest.raises(WfnError, match="negative natural occupations") as error:
        elf.validate_wavefunction(wfn)
    assert "use a .wfx file" not in str(error.value)


def test_a_spin_contaminated_density_is_refused_for_its_spins():
    """UMP2 of the pyridine cation reaches -0.25; the file is right, but has no spins."""
    wfn = _mp2()
    wfn.occupations[[0, -1]] += (-0.75, -0.25)
    with pytest.raises(WfnError, match="unresolved alpha/beta spins"):
        elf.validate_wavefunction(wfn)
