# Test data and notices

## Sample outputs

The files in `sample_outputs/` come from calculations of small textbook molecules (water,
triplet CH₂, benzene, and HeH⁺) made with ORCA 6.1.1:

| Files | Origin |
|---|---|
| `*.wfn` | written by `orca_2aim` from the converged orbitals |

`test_fixture_privacy.py` checks that they name no user, machine or path.

The automated tests verify the exact analytical limit (ELF = 1 everywhere for
the two-electron closed-shell `heh_sto.wfn`), equivalence of closed-shell and
spin-polarized formulas for closed-shell wavefunctions, and open-shell spin-polarized ELF
for `ch2_triplet.wfn`. None of them needs or contains output of Multiwfn.

## Notice: comparison with Multiwfn

During development the closed-shell ELF of water (`h2o_631gd.wfn`, RHF/6-31G(d)) and the
open-shell spin-polarized ELF of triplet CH₂ (`ch2_triplet.wfn`, UHF/6-31G(d)) were also
compared, by hand, with Multiwfn 3.8(dev), update of 8 December 2024. No code of Multiwfn
is included in or distributed with this plugin, and its author has not reviewed or endorsed
it.

| System | Point (bohr) | This plugin (v0.0.4) | Multiwfn | |Δ| |
|---|---|---|---|---|
| Water, RHF/6-31G(d) | `(0.0, 0.0, -1.5)` | 0.46642554 | 0.46630514 | 1.2 × 10⁻⁴ |
| Water, RHF/6-31G(d) | `(0.0, 1.5, 1.0)` | 0.50447819 | 0.50425338 | 2.2 × 10⁻⁴ |
| Water, RHF/6-31G(d) | `(1.0, 0.5, -0.5)` | 0.76863935 | 0.76860398 | 3.5 × 10⁻⁵ |
| Triplet CH₂, UHF/6-31G(d) | `(0.0, 0.0, -1.0)` | 0.55187908 | 0.55182692 | 5.2 × 10⁻⁵ |
| Triplet CH₂, UHF/6-31G(d) | `(0.5, 0.5, 0.2)` | 0.17571550 | 0.17571204 | 3.5 × 10⁻⁶ |
| Benzene (`benzene.wfn`) | `(0.0, 0.0, 0.0)` | 0.016383 | 0.016373 | 1.0 × 10⁻⁵ |
| Benzene (`benzene.wfn`) | `(0.0, 0.0, 2.5)` | 0.006696 | 0.006648 | 4.8 × 10⁻⁵ |
| Benzene (`benzene.wfn`) | `(5.5, 0.0, 0.0)` | 0.999747 | 0.999736 | 1.1 × 10⁻⁵ |
| Cubane (`cubane.wfn`) | `(0.0, 0.0, 0.0)` | 0.022252 | 0.022244 | 8.2 × 10⁻⁶ |
| Cubane (`cubane.wfn`) | `(1.5, 0.0, 0.0)` | 0.154226 | 0.154200 | 2.6 × 10⁻⁵ |
| HI ECP+EDF (`gaussian_hi_lanl2dz.wfx`) | `(2.0, 1.5, 0.0)` | 0.198456 | 0.192741 | 5.7 × 10⁻³ |

The differences of ~10⁻⁵ to 2 × 10⁻⁴ come from the small regularization constant
(`ELF_add = 10⁻⁵`) that Multiwfn adds to D(r) by default; this plugin evaluates
the unmodified Becke–Edgecombe / Savin formula.

Multiwfn asks to be cited wherever it is used:

- T. Lu, F. Chen, *J. Comput. Chem.* **33**, 580–592 (2012),
  [doi:10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885)
- T. Lu, *J. Chem. Phys.* **161**, 082503 (2024),
  [doi:10.1063/5.0216272](https://doi.org/10.1063/5.0216272)
