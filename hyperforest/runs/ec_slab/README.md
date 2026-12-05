# Electron-cyclotron emission in a slab (`case=ec-slab`)

Cross-check of `rte_phase_space` against an exact solution for the synchrotron (EC) radiation
of a D-³He plasma slab between two partially reflecting walls (proposal figure "fig_ec_slab").

**Model.**
- Slab 0 < x < L, L = 1.2 m (2a); B = 10 T along the walls, with the 1/R gradient; T_e0 = 70 keV, β = 10 %.
- Emissivity j and absorption α of a relativistic Maxwellian (vacuum approximation, Kirchhoff).
- Both are piecewise constant in x on 128 cells and piecewise linear in |cos θ| between the
  8 positive Gauss nodes of the emissivity table (θ: angle to B), constant beyond the end nodes.
- Specular walls x = 0, L with reflectivity R_w. Mirrors at y = 0, 1 make the 2D domain an infinite slab.

**Solver.**
- Lengths are scaled by L: x' = x/L, β' = αL, q' = jL/s, with s a per-frequency scale.
- The binned net loss ∫(q − βI) dΩ is written to `ecloss-*.csv`. Each cell is split at the
  bin edges and the angular rule at the table nodes (`Optics::mu_breaks`), so the coefficient
  integrals are exact.
- `coarse=mirror` is needed for the light trapped between the mirrors. Without it, FGMRES takes
  250–400 iterations at R_w = 0.8 and does not converge in 500 iterations at R_w = 0.95; with
  it, 1 iteration.

**Reference.** Exact integration along each ray (two-stream per direction, exact in x), using a
composite Gauss rule in cos θ with breaks at the table nodes and 96 Gauss points in φ. It
changes by < 2e-5 when the rule is refined.

**Files.**
- `~/Documents/Project/d3he/figures/ec_slab_flexrt.py`:
  - `tables` writes `tables/`, `meta.json` and `reference.npz`;
  - `run <config>` runs the solver;
  - `compare <config>` compares with the reference;
  - `figure` makes `fig_ec_slab.pdf`.
- Production config `N64L1p4`: `mesh=layers:64 level=1 px=1 ps=4 uniform=1 coarse=mirror`.
  This is 409 600 dofs, about 2.4 s and 1.6 GB per frequency on 4 ranks; 48 frequencies × 10 R_w.

```bash
cd ~/Documents/Project/d3he/figures
python3 ec_slab_flexrt.py tables
python3 ec_slab_flexrt.py run N64L1p4 0:48 0.6,0.8,0.95,0,0.3,0.5,0.7,0.85,0.9,0.98
python3 ec_slab_flexrt.py figure
```

Every run goes through `runs/estimators/safe_run.sh` with `MEM_LIMIT_MB=4000`.

**Angular degree** (R_w = 0.8, relative deviation of the total loss per frequency, `layers:64 level=1`):

| ω/ω_c0 | ps=2 | ps=3 | ps=4 | ps=5 |
|---|---|---|---|---|
| 1.70 | -3.5e-2 | -1.4e-2 | -1.3e-2 | -8.9e-3 |
| 3.83 | -3.6e-4 | -1.2e-4 | -9.7e-5 | -9.7e-5 |
| 8.66 | +4.7e-4 | +2.3e-4 | +1.0e-4 | +5.0e-5 |
| 19.57 | +6.9e-3 | +3.5e-3 | +1.8e-3 | +8.8e-4 |
| 29.41 | +2.6e-3 | +2.1e-3 | +1.8e-3 | +1.5e-3 |

- The largest deviations occur at two kinds of frequency.
  - At the optically thick second harmonic, where the resonance layer lies inside the slab.
  - At the thin high harmonics, through grazing directions.
- Jump-indicator AMR does not reduce them at equal dofs.
