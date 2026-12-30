# ELF Analyzer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25703803.svg)](https://doi.org/10.5281/zenodo.25703803)
[![MoleditPy](https://img.shields.io/badge/MoleditPy->=5.0.0-3577F7)](https://github.com/HiroYokoyama/python_molecular_editor)
[![CI](https://github.com/HiroYokoyama/moleditpy_elf_analyzer/actions/workflows/test.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_elf_analyzer/actions/workflows/test.yml)
[![GitHub Release](https://img.shields.io/github/v/release/HiroYokoyama/moleditpy_elf_analyzer)](https://github.com/HiroYokoyama/moleditpy_elf_analyzer/releases)
[![GitHub Downloads](https://img.shields.io/github/downloads/HiroYokoyama/moleditpy_elf_analyzer/total)](https://github.com/HiroYokoyama/moleditpy_elf_analyzer/releases)
[![Python](https://img.shields.io/badge/python->=3.9-blue)](https://www.python.org/)
![License](https://img.shields.io/badge/license-LGPL--3.0--or--later-blue)

Electron localization function (ELF) analysis plugin for [MoleditPy](https://github.com/HiroYokoyama/python_molecular_editor).

Reads wavefunction files (`.wfn` / `.wfx` from ORCA, Gaussian, etc.), evaluates the
Becke–Edgecombe / Savin electron localization function ELF(r) ∈ [0, 1]
for both closed-shell and open-shell (spin-polarized) systems, renders 3D ELF isosurfaces
in the 3D viewer, and plots interactive 2D color-filled contour maps on arbitrary planes.

For an ECP wavefunction that carries an EDF core density, the displayed ELF is
the **valence ELF**: the EDF core density is excluded from ELF (it has no
orbitals, so its kinetic energy density is unknown), although it is included
in the returned total density. The dialog labels such files
"valence ELF (EDF core excluded)", so low ELF near an ECP core is expected
and is not a localization result for the core electrons.

## Screenshots

| 3D ELF Isosurface (H₂O, ELF = 0.82) | 2D ELF Contour Map (Benzene molecular plane) |
| :---: | :---: |
| ![3D ELF Isosurface](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_elf_analyzer/main/img/elf_3d.png) | ![2D ELF Contour Map](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_elf_analyzer/main/img/elf_2d.png) |

## Usage

1. Generate a `.wfn` or `.wfx` file (e.g. `orca_2aim name` for ORCA, `Output=WFN`/`Output=WFX` for Gaussian).
2. Choose **Analysis ▸ Wavefunction ▸ ELF Analyzer...** in MoleditPy.
3. Click **Open WFN/WFX File...**, adjust grid spacing/margin if desired, and click **Calculate ELF Grid**.
4. Adjust the ELF isovalue (default `0.80`), color, opacity, and smoothing interactively without recomputing the grid, or open **2D Plane Slice...** to inspect and export PNG/PDF/SVG/CSV contour maps through 3 atoms or XY/XZ/YZ planes.

## Development

Run tests with:

```bash
python run_tests.py
```

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md).

## Verification

The ELF was compared point by point with Multiwfn 3.8(dev), update of 8 December 2024, on
identical grids of about 45,000 points for 26 wavefunctions from ORCA, Gaussian, GAMESS and
PySCF: closed and open shells, ions, MP2 natural orbitals, ECPs with and without EDF, and
three metal compounds. With the constant that Multiwfn adds to D(r) switched off
(`ELF_addminimal= 0`), the largest difference is 5 × 10⁻⁷, the rounding of its cube files,
wherever ρ ≥ 10⁻¹⁰ a.u.; below that this plugin sets ELF to 0. With the default constant of
Multiwfn, its values are lower in the outer region (by up to 0.22 where ρ > 10⁻³, more
farther out), so outer isosurfaces are larger in this plugin. See
[tests/README.md](tests/README.md) for the full table and what was not compared.
