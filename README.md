# ELF Analyzer

Electron localization function (ELF) analysis plugin for [MoleditPy](https://github.com/HiroYokoyama/python_molecular_editor).

Reads wavefunction files (`.wfn` / `.wfx` from ORCA, Gaussian, etc.), evaluates the
Becke–Edgecombe / Savin electron localization function $\mathrm{ELF}(\mathbf{r}) \in [0, 1]$
for both closed-shell and open-shell (spin-polarized) systems, renders 3D ELF isosurfaces
in the 3D viewer, and plots interactive 2D color-filled contour maps on arbitrary planes.

## Usage

1. Generate a `.wfn` or `.wfx` file (e.g. `orca_2aim name` for ORCA, `Output=WFN`/`Output=WFX` for Gaussian).
2. Choose **Extensions ▸ ELF Analyzer...** in MoleditPy.
3. Click **Open WFN/WFX File...**, adjust grid spacing/margin if desired, and click **Calculate ELF Grid**.
4. Adjust the ELF isovalue (default `0.80`), color, opacity, and smoothing interactively without recomputing the grid, or open **2D Plane Slice...** to inspect and export PNG/PDF/SVG/CSV contour maps through 3 atoms or XY/XZ/YZ planes.

## Development

Run tests with:

```bash
python run_tests.py
```

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md).
