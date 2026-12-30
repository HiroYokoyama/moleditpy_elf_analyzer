# Test data and notices

## Sample outputs

The files in `sample_outputs/` come from calculations of small textbook molecules:

| Files | Origin |
|---|---|
| `h2o_631gd.wfn`, `ch2_triplet.wfn`, `benzene.wfn`, `cubane.wfn`, `heh_sto.wfn` | ORCA 6.1.1, written by `orca_2aim` from the converged orbitals |
| `gaussian_h2o_mp2.wfn` | Gaussian 16, natural orbitals of the relaxed MP2 density of water |
| `gaussian_hi_lanl2dz.wfx` | Gaussian 16, HI with an ECP and its EDF core density |
| `gamess_bih3_sbkjc.wfn` | GAMESS, BiH₃ with an ECP and no core density |

`test_fixture_privacy.py` checks that they name no user, machine or path.

The automated tests verify the exact analytical limit (ELF = 1 everywhere for
the two-electron closed-shell `heh_sto.wfn`), equivalence of closed-shell and
spin-polarized formulas for closed-shell wavefunctions, and open-shell spin-polarized ELF
for `ch2_triplet.wfn`. One test holds 18 single ELF values printed by Multiwfn for six of the
samples and requires agreement within 10⁻⁹; no test needs Multiwfn itself.

## Notice: comparison with Multiwfn

The ELF was compared with Multiwfn 3.8(dev), update of 8 December 2024 (main function 5, real
space function 9). No code of Multiwfn is included in or distributed with this plugin, and its
author has not reviewed or endorsed it.

### Formula

For open shells both programs use D = Σσ (τσ − |∇ρσ|²/8ρσ) and
D₀ = (3/10)(6π²)^(2/3) (ρα^(5/3) + ρβ^(5/3)) in one ELF = 1/(1 + (D/D₀)²), not one ELF per spin.
Natural orbitals of a closed shell enter the closed-shell formula with their occupations,
slightly negative ones included. An EDF core density is left out of ELF by both.

Two choices differ:

- Multiwfn adds 10⁻⁵ to D by default (`ELF_addminimal= 1`). This plugin evaluates the unmodified
  formula.
- This plugin sets ELF to 0 where the density of the orbitals is below 10⁻¹⁰ a.u. Multiwfn does
  not.

### Values on identical grids

Each grid has 43,000 to 47,600 points and reaches about 4 bohr beyond the nuclei. "Constant off" is the
largest |difference| with `ELF_addminimal= 0` where ρ ≥ 10⁻¹⁰ a.u. The last two columns are the
largest |difference| from Multiwfn with its default constant, everywhere and where ρ > 10⁻³ a.u.

| System | Wavefunction | Formula | Spacing (bohr) | Constant off | Default, all points | Default, ρ > 10⁻³ |
|---|---|---|---|---|---|---|
| Water | RHF/6-31G(d), ORCA | closed | 0.27 | 5.0 × 10⁻⁷ | 0.98 | 0.10 |
| Water dimer | B3LYP/6-311++G(d,p), Gaussian | closed | 0.34 | 5.0 × 10⁻⁷ | 0.25 | 0.15 |
| Water dimer | RHF/6-311++G(d,p), ORCA | closed | 0.34 | 5.0 × 10⁻⁷ | 0.32 | 0.17 |
| Benzene | RHF/6-31G(d), ORCA | closed | 0.38 | 5.0 × 10⁻⁷ | 0.87 | 0.22 |
| Cubane | RHF/6-31G(d), ORCA | closed | 0.39 | 5.0 × 10⁻⁷ | 0.92 | 0.22 |
| HCl | RHF/def2-TZVP, ORCA | closed | 0.26 | 5.0 × 10⁻⁷ | 0.47 | 0.21 |
| Li₂ | RHF/6-311G(d), ORCA | closed | 0.28 | 5.0 × 10⁻⁷ | 1.00 | 0.22 |
| Water, relaxed density | MP2(Full)/6-311++G(d,p), Gaussian | closed | 0.27 | 5.0 × 10⁻⁷ | 0.25 | 0.16 |
| O₃, relaxed density | MP2(Full)/6-311++G(d,p), Gaussian | closed | 0.28 | 5.0 × 10⁻⁷ | 0.23 | 0.10 |
| NO₂⁻ | RB3LYP/aug-cc-pVDZ, ORCA | closed | 0.28 | 5.0 × 10⁻⁷ | 0.21 | 0.16 |
| Water with a ghost water | RHF/def2-SVP, ORCA | closed | 0.32 | 5.0 × 10⁻⁷ | 0.91 | 0.21 |
| CH₂, triplet | UHF/6-31G(d), ORCA | open | 0.27 | 5.0 × 10⁻⁷ | 0.84 | 0.22 |
| CH₃ (`.wfn` and `.wfx`) | UB3LYP/6-31G(d), Gaussian | open | 0.29 | 5.0 × 10⁻⁷ | 0.90 | 0.22 |
| O₂, broken-symmetry singlet | UB3LYP/def2-SVP, ORCA | open | 0.25 | 5.0 × 10⁻⁷ | 0.05 | 0.04 |
| H₂CO⁺ | UB3LYP/6-31+G(d), PySCF | open | 0.30 | 5.0 × 10⁻⁷ | 0.70 | 0.21 |
| H₂CO⁻ | UB3LYP/6-31+G(d), PySCF | open | 0.30 | 5.0 × 10⁻⁷ | 0.94 | 0.15 |
| CH₃Br⁺ | UB3LYP/def2-SVP, PySCF | open | 0.34 | 5.0 × 10⁻⁷ | 0.62 | 0.21 |
| CH₃Br⁻ | UB3LYP/def2-SVP, PySCF | open | 0.34 | 5.0 × 10⁻⁷ | 1.00 | 0.18 |
| HI, ECP, `.wfn` without EDF | B3LYP/LANL2DZ, Gaussian | closed | 0.26 | 5.0 × 10⁻⁷ | 0.83 | 0.22 |
| HI, ECP, `.wfx` with EDF | B3LYP/LANL2DZ, Gaussian | closed | 0.26 | 5.0 × 10⁻⁷ | 0.83 | 0.22 |
| HI, small-core ECP, `.wfx` with EDF | B3LYP/def2-SVP, Gaussian | closed | 0.26 | 5.0 × 10⁻⁷ | 0.70 | 0.22 |
| BiH₃, ECP | RHF/SBKJC, GAMESS | closed | 0.34 | 5.0 × 10⁻⁷ | 0.97 | 0.22 |
| Ferrocene | RPBE0/def2-SVP, ORCA | closed | 0.45 | 5.0 × 10⁻⁷ | 0.55 | 0.21 |
| [Mn(H₂O)₆]²⁺, sextet | UPBE0/def2-SVP, ORCA | open | 0.54 | 5.0 × 10⁻⁷ | 0.22 | 0.18 |
| NpF₆, doublet, f functions | UPBE/DKH-def2-SVP, ORCA | open | 0.45 | 5.0 × 10⁻⁷ | 0.01 | 0.01 |

- 5.0 × 10⁻⁷ is the rounding of the six digits in the cube files of Multiwfn. At the 18 points of the
  automated test, printed with ten digits, the difference is below 6 × 10⁻¹¹.
- The default constant accounts for all of the last two columns: the formula with 10⁻⁵ added to D
  reproduces the default output of Multiwfn on every grid within 5.0 × 10⁻⁷. An earlier version of
  this file gave 10⁻⁵ to 2 × 10⁻⁴ (5.7 × 10⁻³ for HI) for this effect, which holds only for the few
  points near the nuclei listed there.
- Below ρ = 10⁻¹⁰ a.u., Multiwfn without its constant still gives values, up to 0.998 for
  [Mn(H₂O)₆]²⁺, where this plugin gives 0.

### Isosurfaces

The constant moves outer surfaces. Distance of the outermost ELF = 0.80 point:

| Ray | This plugin | Formula with 10⁻⁵ added to D |
|---|---|---|
| Cubane, from H along C–H | 4.63 bohr (ρ = 4 × 10⁻⁶) | 2.40 bohr (ρ = 1.3 × 10⁻³) |
| Benzene, from H along C–H | 4.11 bohr (ρ = 2 × 10⁻⁵) | 2.36 bohr (ρ = 1.4 × 10⁻³) |
| Triplet CH₂, from H along C–H | 4.03 bohr (ρ = 2 × 10⁻⁵) | 2.30 bohr (ρ = 1.5 × 10⁻³) |
| Water, lone-pair side, from O | 1.93 bohr | 1.93 bohr |
| Li₂, from the midpoint, perpendicular | none (ELF stays above 0.80) | 5.00 bohr (ρ = 8 × 10⁻⁴) |

The window says when the box cuts such a surface; a larger margin then shows the rest. For water,
Li₂, Li⁻, Na₂, NO₂⁻, H₂CO⁻, CH₃Br⁻, benzene, ferrocene and four others, the parts dropped because the density
stays below 10⁻⁴ a.u. were tail fragments (highest density 3 × 10⁻⁵) cut by the box, never a closed surface.
For water at the default spacing of 0.20 bohr the vertices of the ELF = 0.80 surface lie within 0.005 bohr
(median; 99th percentile 0.04) of the true surface, and 0.006 (0.04) after smoothing.

### 2D slice and exported files

ELF was calculated by Multiwfn (constant off) at the x, y, z coordinates of the exported CSV, for
planes through three atoms (cubane; water dimer, offset 0.5 bohr) and coordinate planes (benzene, triplet CH₂,
HI). The largest difference is 6.7 × 10⁻⁵; it comes from the five decimals of the coordinates, since the
formula at the same rounded coordinates agrees within 5 × 10⁻⁸. Exported cube files of benzene, triplet CH₂
and HI differ from those of Multiwfn on the same grid by at most 2 × 10⁻⁶, and Multiwfn opens them.

### Not compared

- ELF split by spin or by σ/π orbitals, ELF basins, and Tsirelson's approximate ELF; the plugin has none of them.
- Open-shell natural orbitals of post-HF densities, which the plugin refuses because they do not give the spins.
- Functions beyond g, periodic systems, and values against a third program.

A `.wfn` file with doubly and singly occupied orbitals is read as high spin by both programs. For an open-shell singlet
written that way, ELF is then that of the triplet: for twisted ethylene, up to 0.20 (where ρ > 10⁻³) from the
singlet formula. The window shows the α and β electrons it uses.

Multiwfn asks to be cited wherever it is used:

- T. Lu, F. Chen, *J. Comput. Chem.* **33**, 580–592 (2012),
  [doi:10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885)
- T. Lu, *J. Chem. Phys.* **161**, 082503 (2024),
  [doi:10.1063/5.0216272](https://doi.org/10.1063/5.0216272)
