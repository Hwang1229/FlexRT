# FlexRT: adaptive space–angle discontinuous Galerkin solvers for the radiative transfer equation

FlexRT is a collection of deal.II-based discontinuous Galerkin (DG) solvers for the steady,
monochromatic radiative transfer equation (RTE),

$$\mathbf s\cdot\nabla I + \beta I = \frac{\sigma_s}{4\pi}\int_{\mathbb S^2} p(\mathbf s\cdot\mathbf s')\,I(\mathbf s')\,d\mathbf s' + q ,$$

discretized by upwind DG in **both space and angle** and adaptive in phase space:

- **Plane-parallel, axisymmetric and 2D space-adaptive programs** (the original codes, corrected and
  accelerated).
- **Route A**: an angular quadtree whose leaves ("slabs") carry their own adaptive spatial meshes
  (2D and 3D space).
- **Route B**: one spatial mesh, every spatial cell carries its own angular tree.
- **Route C**: isotropic refinement of the phase-space element K × S itself on **hyperforest**, a
  p4est-like MPI forest of 2^D-trees for any dimension D (4D and 5D phase space), with a parallel
  transport sweep, optics (graded index, Fresnel / specular / diffuse / BRDF walls),
  hp-adaptivity and a posteriori estimators (residual, dual-weighted residual for a detector,
  enrichment-based h / p_x / p_s decisions).

All discretizations are verified by exactness tests on nonconforming meshes and by exact or
independent reference solutions. A technical report with equations, discretization, implementation
and all results is in [`docs/report/`](docs/report/) (`report.pdf`, built by `docs/report/build.sh`).

## Contents

| Path | Content |
|---|---|
| `src/include/rte/parallel_tools.h` | transport-sweep preconditioner and parallel helpers |
| `kernel/include/rte/space_angle_common.h` | shared by A, B and C: spherical harmonics, 1D S_N reference, test cases and exact solutions (searchlight, slab, equilibrium, linear, source) |
| `examples/plane_parallel.cc`, `examples/plane_parallel_phase.cc` | 1D space × 1D angle slab; the second with anisotropic (F2) scattering and matrix-free low-rank scattering |
| `examples/axisymmetric.cc` | axisymmetric problem |
| `examples/hyper_RTE_space_adaptive_square.cc` | the original 2D space × 2D angle program, spatial adaptivity per angular slab |
| `examples/hyper_RTE_space_angle_adaptive.cc` | route A, 2D and 3D space |
| `examples/hyper_RTE_space_angle_adaptive_B.cc` | route B, 2D and 3D space |
| `examples/source_exact_check.cc` | verification of the exact uncollided flux of the box source |
| `examples/phase_space/` | route C: the 4D/5D phase-space solver `rte_phase_space.cc` with optics (`rte_optics.h`, `rte_brdf.h`), hp, a posteriori estimators and the frequency axis (`phase_space3.h`, `test_phase_space3.cc`) |
| `hyperforest/` | the hyperforest library (header-only) and its tests (D = 2–6, `PhaseSpace<dx,ds>` with ds = 2, 3) |
| `original/` | the four original programs, unchanged |
| `FlexRT/` | the earlier FlexRT program of this repository (Hang Wang, Ershadul, 2024), unchanged; needs the Hyper_deal version of deal.II 9.6 (`AngleExtrusion`) and is built in its own directory |
| `tools/` | reference solvers and plotting scripts |
| `hyperforest/tools/ec_multifreq.py`, `plot_ec_multifreq.py` | multi-frequency driver of `case=ec-slab` (one run per frequency, the spectrum with the per-frequency scale of `meta.json`) and its figures |
| `runs/`, `hyperforest/runs/` | results: figures, convergence tables, write-ups (large field output is not tracked; regenerate it with the commands below) |
| `docs/report/` | technical report (LaTeX) |
| `CHANGES.md` | changes to the original code: bug list, verification, performance (Chinese) |

## Requirements and build

- deal.II 9.5.2 with MPI, TBB, METIS and LAPACK (here installed in `~/opt/dealii-9.5.2`; otherwise
  pass `-DDEAL_II_DIR=...`), an MPI implementation (MPICH), CMake ≥ 3.13, Ninja (optional).
- Python 3 with NumPy and Matplotlib for the plots; pdflatex and bibtex for the report.

```bash
mkdir -p build-release && cd build-release
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release .. && ninja      # all programs and tests
ctest                                                       # 63 tests, about 15 minutes (the D = 6 forest check dominates)
```

`build-release/` then contains `plane_parallel`, `plane_parallel_phase`, `axisymmetric`,
`hyper_RTE_space_adaptive_square`, `hyper_RTE_space_angle_adaptive`,
`hyper_RTE_space_angle_adaptive_B`, `source_exact_check`, `rte_phase_space`, `test_forest` and
`test_dealii`. The threaded programs use all cores (`DEAL_II_NUM_THREADS=1` for a serial run);
`rte_phase_space` is parallelized with MPI only. `hyperforest/` can still be built on its own
(`cd hyperforest && mkdir -p build-release && cd build-release && cmake .. && ninja && ctest`),
which builds the library and its five tests.

The programs write their output into the current directory (`rte_phase_space`: into `output=`,
default `runs`). Unless a command changes directory, all sections are run from the repository root.

---

## 1. Plane-parallel slab (1D space × 1D angle)

```bash
(cd runs/plane_parallel       && ../../build-release/plane_parallel)        # no scattering, exact solution
(cd runs/plane_parallel_phase && ../../build-release/plane_parallel_phase)  # F2 scattering
python3 tools/sn_reference.py runs/plane_parallel_phase/solution-uniform-cycle4.csv   # independent S_N check
python3 tools/plot_readme_figures.py                                       # figures of sections 1-3, 5, 6.3
```

Each run computes a fine-mesh reference, then AMR and uniform refinement sequences
(`convergence_table_{amr,uniform}.csv`, `solution-*.csv/vtk`). The independent discrete-ordinates
solver confirms the corrected F2 solution to 1e-4 (level 6) and 2e-5 (level 7); the original code was
off by factors 0.8–10 (see `CHANGES.md`). With matrix-free scattering and sweeps the full F2 run takes
5.6 s on 8 threads (420 s for the original code with a coarser reference).

![plane parallel](runs/plane_parallel/plane_parallel.png)
![plane parallel with F2 scattering](runs/plane_parallel_phase/plane_parallel_phase.png)

## 2. Axisymmetric problem

```bash
cd runs/axisymmetric && ../../build-release/axisymmetric
```

Six adaptive cycles; every solve is a single transport sweep. Slices of the intensity at
μ = −0.5, 0, 0.5 of the last cycle:

![axisymmetric](runs/axisymmetric/axisymmetric.png)

## 3. Original 2D space-adaptive program

```bash
cd runs/hyper && ../../build-release/hyper_RTE_space_adaptive_square   # uses square.msh, else an 8x8 unit square
```

Hot walls, one spatial mesh per angular slab, spatial adaptivity only. Intensity of the first angular
slab over the adaptive cycles:

![original 2D program](runs/hyper/hyper_space_adaptive.png)

## 4. Route A: one spatial mesh per angular slab

```
hyper_RTE_space_angle_adaptive <space-angle|space-only|equilibrium> [cycles=8] [sigma=0]
    [phase=iso|f2|hg:<g>:<L>] [case=searchlight|slab|source] [level=2]
    [mesh=square|distorted:<f>|<file>.msh] [dim=2|3] [beta=1] [src=0.4375:0.5625]
```

`space-only` keeps the angular mesh fixed at `level` (S_N-like); `equilibrium` is the exactness test
I ≡ 1 with refinement, coarsening and slab merging.

```bash
cd runs/space_angle
../../build-release/hyper_RTE_space_angle_adaptive space-angle cycles=8                        # searchlight
for L in 1 2 3 4; do ../../build-release/hyper_RTE_space_angle_adaptive space-only level=$L cycles=6; done
../../build-release/hyper_RTE_space_angle_adaptive space-angle cycles=7 sigma=0.5               # isotropic scattering
../../build-release/hyper_RTE_space_angle_adaptive space-angle cycles=7 sigma=0.5 phase=hg:0.8:16
../../build-release/hyper_RTE_space_angle_adaptive equilibrium cycles=5 phase=f2                # exactness, max|I-1| <= 7e-11
python3 ../../tools/plot_space_angle.py
```

**Searchlight** (beam through x = 0, σ_s = 0, exact solution): space–angle adaptivity reaches 0.20 %
at 4.6M dofs in 2.3 s, whereas every fixed angular level stagnates (79 %, 22 %, 5.2 %, 0.90 % for
levels 1–4).

![route A searchlight](runs/space_angle/space_angle_searchlight.png)

**With scattering** (σ_s = 0.5, isotropic and Henyey–Greenstein g = 0.8, L = 16; log scale):

![route A scattering](runs/space_angle/searchlight_scattering_comparison.png)

**Unstructured and distorted quadrilateral meshes:**

```bash
cd runs/quad_meshes
../../build-release/hyper_RTE_space_angle_adaptive space-angle mesh=square_unstructured.msh   # gmsh, 128 quads
../../build-release/hyper_RTE_space_angle_adaptive space-angle mesh=distorted:0.25
```

0.12 % at 8.3M dofs on the gmsh mesh, 0.32 % at 3.7M on the distorted mesh (cycles of the flow graph are
lagged, up to 39 GMRES iterations per slab solve).

![route A unstructured quadrilaterals](runs/quad_meshes/searchlight_unstructured_quads.png)

**3D space × 2D angle** (full sphere):

```bash
cd runs/space_angle_3d
../../build-release/hyper_RTE_space_angle_adaptive space-angle dim=3 cycles=6                       # searchlight
../../build-release/hyper_RTE_space_angle_adaptive space-angle dim=3 case=slab sigma=0.5 phase=f2 cycles=5
```

Searchlight: 48 % → 2.0 % (16.5M dofs, 53 s); slab with F2: 1.9 % → 0.21 % (34M dofs). Note the
memory limit in the last section.

![route A 3D searchlight](runs/space_angle_3d/searchlight_3d.png)

**Slab test** (`case=slab`, exact 2D solution from a 1D S_N reference, see section 6.3 for the
comparison of all routes):

```bash
cd runs/slab_test && ../../build-release/hyper_RTE_space_angle_adaptive space-angle case=slab sigma=0.5 phase=f2
```

## 5. Route B: one angular tree per spatial cell

```
hyper_RTE_space_angle_adaptive_B <space-angle|space-only|equilibrium|consistency> [same options as route A]
```

`consistency` is the exactness test with the linear manufactured solution
I = (1 + a·x)(1 + 0.1φ + 0.2μ).

```bash
cd runs/route_B
../../build-release/hyper_RTE_space_angle_adaptive_B space-angle cycles=9                    # searchlight
../../build-release/hyper_RTE_space_angle_adaptive_B space-only level=3 cycles=7
../../build-release/hyper_RTE_space_angle_adaptive_B space-angle case=slab sigma=0.5 phase=f2
../../build-release/hyper_RTE_space_angle_adaptive_B consistency cycles=4 mesh=distorted:0.25
python3 ../../tools/plot_route_B.py
cd ../route_B_3d && ../../build-release/hyper_RTE_space_angle_adaptive_B space-angle dim=3 cycles=5
```

The angular trees refine only near the beam direction, and more strongly downstream (the angular
profile of the beam narrows with distance). In 2D route B needs 2–3× more dofs than route A
(4.5e-3 at 8.2M dofs vs 2.0e-3 at 4.6M); in 3D it is comparable or slightly better (3.0e-2 at 8.0M).

![route B searchlight](runs/route_B/route_B_searchlight.png)
![route B 3D](runs/route_B_3d/route_B_3d.png)

## 6. Route C: hyperforest phase-space AMR

```
mpirun -np <P> build-release/rte_phase_space [options]      # from the repository root; results in output= (default runs)
```

| Option | Meaning (default) |
|---|---|
| `mode=solve\|equilibrium\|linear` | solve a case, or the exactness tests I ≡ 1 / linear (solve) |
| `case=...` | `searchlight`, `slab`, `source`, `mirror-box`, `grin-searchlight[-x]`, `grin-layered`, `grin-radial`, `grin-slab`, `grin-slab2`, `mms`, `fresnel-eq`, `diffuse-box`, `diffuse-eq`, `brdf-box`, `brdf-eq`, `parabola` (searchlight), `ec-slab` (`ec=<table>`), `nu-slab` (frequency axis) |
| `dim=2\|3` | spatial dimension: 4D or 5D phase space (2) |
| `level`, `max_level`, `cycles`, `growth`, `uniform` | initial level, finest level, adaptive cycles, dof growth per cycle, uniform refinement (2, 8, 6, 1, 0) |
| `mesh=square\|layers:<N>\|distorted:<f>\|<file>.msh` | coarse spatial mesh (square) |
| `sigma`, `beta`, `phase=iso\|lin\|rayleigh\|f2\|hg:<g>:<L>`, `omega` | scattering, extinction, phase function, albedo of the graded-index cases (0, 1, iso, 0) |
| `walls=id:<s\|f\|d\|b>v,...`, `fresnel`, `brdf=norm\|literal`, `brdf_level` | walls: specular ρ_s, Fresnel n_ext, diffuse ρ_d, BRDF a_b[:ρ_b]; Fresnel at material interfaces (1); BRDF normalization; panel level (3) |
| `coarse=none\|mirror`, `coarse_tol` | coarse space for light trapped between two mirrors (none); with `dn=1` it is built and released per frequency box |
| `px`, `ps` | polynomial degree in space / angle (1, 1) |
| `dn=0\|1`, `pn`, `nnu`, `nu=<lo>:<hi>` | frequency axis of the phase space (section 6.9): number of frequency axes, polynomial degree in frequency, boxes per spatial tree, range of the log-uniform boxes (0, 0, 1, 1:2) |
| `nu_beta`, `nu_breaks` | frequency-dependent coefficients: piecewise-constant values and their kinks in ν (`case=nu-slab`) |
| `ec_dir`, `ec_meta`, `nu_tol` | `case=ec-slab` with all frequencies in one run: the table directory, its `meta.json` (XW, scale) and the tolerance of the per-box check (1e-10) |
| `hp=0\|1`, `degrees=uniform\|random`, `px_max`, `ps_min`, `ps_max`, `hp_smooth`, `hp_coarsen`, `hp_split`, `split_out` | per-element degrees and hp-adaptivity |
| `estimator=jump\|residual\|dwr` | marking indicator: face jumps, element residual + inflow jumps, dual-weighted residual (jump) |
| `qoi=disk:<x0>:<y0>:<r>\|ring:<r0>:<w>` | quantity of interest (4D only): smooth average of the scalar flux over a detector disk or a ring around the source; needed for `dwr` and `enrich-goal` (none) |
| `dwr_adjoint=local\|global` | enriched adjoint for DWR: element problems with downwind data z_h, or the global (p+1) adjoint by reverse sweeps (local; use global) |
| `hp_rule=modal\|enrich\|enrich-goal` | hp decision: smoothness of the modal coefficients, predicted error reduction from element problems in p_x+1 / p_s+1 / children, the same weighted by the adjoint (modal) |
| `est_out=0\|1` | per-element indicators and true local errors to `est-<tag>-cycle<k>.csv` (0) |
| `max_dofs` | stop before a refinement that would exceed this many dofs (0 = no limit; **always set it for hp or DWR runs**) |
| `tol`, `max_its`, `output` | FGMRES relative tolerance (1e-10), iterations (500), output directory (runs) |

The estimators, the adjoint and the element problems currently require a medium without graded
index, no reflecting walls or interfaces, σ_s = 0 and `coarse=none` (section 6.8).

### 6.1 Exactness tests

`ctest` in `build-release` runs 63 tests:

- the forest and the deal.II adapter against brute force;
- `linear` and `equilibrium` on nonconforming random meshes (square, distorted, gmsh with a hole, 5D with 64 moments);
- `mms`, `fresnel-eq`, `diffuse-eq` and `brdf-eq` (graded index, reflections, interfaces);
- higher and per-element degrees;
- the estimators for the linear solution: the residual and DWR contributions vanish, the enriched
  element problems reproduce u_h and the adjoint element problem reproduces z_h, and the duality
  j·u_h = z_h·b holds (distorted meshes, random degrees, both QoI weights; `estimators_*`);
- the frequency axis (`dn=1`): the three-factor phase space (`phase_space3_np*`) and the frequency
  boxes with walls, `pn=0` and `pn=1`, `coarse=mirror`, the solve per box and the `case=ec-slab`
  multi-frequency run (`phase_space_nu_*`).

All are exact to 1e-11…1e-15.

```bash
mpirun -np 3 build-release/rte_phase_space mode=equilibrium mesh=runs/quad_meshes/square_with_hole.msh cycles=3 level=1 tol=1e-14
mpirun -np 3 build-release/rte_phase_space case=mms mesh=layers:2 cycles=3 level=1 tol=1e-14
```

### 6.2 Searchlight in 4D and 5D

```bash
mpirun -np 8  build-release/rte_phase_space cycles=10 level=2 max_level=9 output=hyperforest/runs/searchlight4d
mpirun -np 10 build-release/rte_phase_space dim=3 cycles=10 level=1 max_level=8 output=hyperforest/runs/searchlight5d
python3 hyperforest/tools/plot_phase_space.py hyperforest/runs/searchlight4d 4d-solve-searchlight 9 \
        hyperforest/runs/searchlight4d/searchlight_4d.png runs/space_angle/convergence_space-angle.csv
```

4D: 6.8e-3 at 4.4M dofs, 4.0e-3 at 8.9M (6 s on 10 ranks); 5D: 3.4e-2 at 8.7M (14 s). Both resolutions
are local in phase space: at a point on the beam axis only directions near the beam are refined, and
for the beam direction only space near the beam.

![route C 4D searchlight](hyperforest/runs/searchlight4d/searchlight_4d.png)
![route C 5D searchlight](hyperforest/runs/searchlight5d/searchlight_5d.png)

### 6.3 Slab with F2 scattering: routes A, B and C

```bash
mpirun -np 8 build-release/rte_phase_space case=slab sigma=0.5 phase=f2 cycles=7 level=2 output=hyperforest/runs/slab4d
mpirun -np 8 build-release/rte_phase_space case=slab sigma=0.5 phase=f2 mesh=distorted:0.25 cycles=5 level=1 output=hyperforest/runs/slab4d
python3 tools/plot_readme_figures.py
```

Krylov iterations include scattering (8–17), no outer source iteration.

![slab comparison](hyperforest/runs/slab4d/slab_comparison.png)

### 6.4 Polynomial degrees

```bash
cd hyperforest/runs/degrees
for p in "1 1" "1 2" "2 1" "2 2"; do set -- $p
  mpirun -np 8 ../../../build-release/rte_phase_space px=$1 ps=$2 cycles=8 level=2 max_level=9 output=.
  mpirun -np 8 ../../../build-release/rte_phase_space case=source px=$1 ps=$2 cycles=8 level=2 max_level=9 output=.
done
python3 ../../tools/plot_degrees.py . degrees.png
```

At about 5M dofs spatial degree 2 lowers the searchlight error 3.5×; angular degree 2 gives no gain,
also not for ray effects.

![polynomial degrees](hyperforest/runs/degrees/degrees.png)

### 6.5 hp-adaptivity

```bash
cd hyperforest/runs/hp && ./run_all.sh   # 8 ranks, about 5 minutes
python3 ../../tools/plot_hp.py . ../../../runs/ray_effect/exact/phi_exact_2d_beta1.csv hp.png
python3 ../../tools/plot_split.py split split.png
```

hp removes redundant near-field angular dofs (78 % of the elements end with p_s = 0 for the box source),
but 45–70 % of the error is transported from upstream and invisible to element-wise criteria, so no
local hp criterion beats a well-chosen uniform degree on both problems.

![hp](hyperforest/runs/hp/hp.png)
![direction split](hyperforest/runs/hp/split.png)

### 6.6 Optics

```bash
mpirun -np 8 build-release/rte_phase_space case=mirror-box walls=1:s1,2:s1,3:s1 cycles=8 level=2 max_level=9
mpirun -np 8 build-release/rte_phase_space case=grin-searchlight cycles=8 level=2 max_level=9
mpirun -np 8 build-release/rte_phase_space case=grin-layered omega=0.5 phase=lin uniform=1 cycles=3 level=2
mpirun -np 8 build-release/rte_phase_space case=grin-slab2 mesh=layers:2 fresnel=0 uniform=1 cycles=3 level=2
mpirun -np 8 build-release/rte_phase_space case=grin-slab2 mesh=layers:2 fresnel=1 uniform=1 cycles=3 level=2 coarse=mirror
mpirun -np 8 build-release/rte_phase_space case=brdf-box walls=2:b0.1 cycles=10 level=2 max_level=9
mpirun -np 8 build-release/rte_phase_space case=parabola mesh=runs/quad_meshes/parabola.msh cycles=11 level=0 max_level=9
python3 hyperforest/tools/plot_optics.py hyperforest/runs hyperforest/runs/optics/optics
```

- **Exact ray tracing.** Phase-space errors drop from about 65 % to 2–5 % at about 2M dofs, with
  mirrors and graded index n = 1 + y/2 or n = 2/(1+2x) (rays turn back).

  ![optics against exact ray tracing](hyperforest/runs/optics/optics_exact.png)

- **Graded-index benchmarks** (layered and radial enclosures, slabs in radiative equilibrium,
  two-layer slab with and without a Fresnel interface) against the values quoted by Haque et al.
  Peak flux 14.19 (MC 14.20); slab temperatures within 1 K of the closed form; temperature jump ratio
  1.1178 (analytic 1.11803).

  ![graded-index benchmarks](hyperforest/runs/optics/optics_enclosures.png)

- **Directionally diffuse (Phong BRDF) wall.** The beam is reflected by a BRDF floor. The literal
  kernel of the JQSRT 2023 paper is not energy conserving (dashed); the default kernel is normalized
  per incidence.

  ![BRDF](hyperforest/runs/optics/optics_brdf.png)

- **Parabolic reflector.** 64-segment mirror. The peak of G at the focus is 2.373 (exact ray
  tracing 2.375); 25M dofs, 107 s on 8 ranks.

  ![parabolic reflector](hyperforest/runs/optics/optics_parabola.png)

- **Trapped light** (total internal reflection + mirrors). With `coarse=mirror` FGMRES needs 1 outer
  iteration at levels 2–4, instead of 126 / 374 iterations; level 4 (8.4M dofs) takes 9.3 s.

### 6.7 Parallel performance

```bash
for P in 1 2 4 8; do mpirun -np $P build-release/rte_phase_space cycles=9 level=2 max_level=9 output=hyperforest/runs/scaling > hyperforest/runs/scaling_np$P.log; done
```

Adaptive 4D searchlight, 4.4M dofs: 7.65 s → 1.36 s from 1 to 8 ranks, one FGMRES iteration per cycle
for any number of ranks (pipelined parallel sweep). Meshes and errors are identical for 1–8 ranks.

### 6.8 A posteriori estimators and goal-oriented adaptivity

```bash
# DWR for a detector in the ray-effect region of the box source (global enriched adjoint)
mpirun -np 8 build-release/rte_phase_space case=source qoi=disk:0.93:0.633:0.04 estimator=dwr dwr_adjoint=global max_dofs=5e6 cycles=30 level=2 max_level=9
# hp with the enrichment prediction (searchlight)
mpirun -np 8 build-release/rte_phase_space hp=1 hp_rule=enrich qoi=disk:0.85:0.6:0.05 max_dofs=5e6 cycles=30 level=2 max_level=9
# all comparisons below (8 ranks, about 15 minutes; every run goes through safe_run.sh)
cd hyperforest/runs/estimators && ./run_all.sh
python3 ../../tools/plot_estimators.py . ../../../runs/ray_effect/exact/phi_exact_2d_beta1.csv   # figures + tables.md
```

- **Where to refine** (`estimator=`): the jump indicator, a residual estimator
  η_K² = h_K²‖R‖²_K + h_K‖|s·n|^{1/2}[u_h]‖²_{∂K⁻}, and the dual-weighted residual
  η_K = r_K(u_h)(z̃ − z_h) for a detector or ring average J. Upwind DG is adjoint consistent, so
  J(I) − J(u_h) = r(u_h)(z − z_h). The discrete adjoint z_h is solved with the transposed block
  operator (FGMRES, reverse sweep). The enriched adjoint z̃ (degrees +1) comes from element problems
  (`local`) or from reverse sweeps of them (`global`, the true (p+1) adjoint for an acyclic flow graph).
- **How to refine** (`hp_rule=enrich`): with the upwind inflow data of u_h fixed, each marked element is
  re-solved with p_x + 1, with p_s + 1 and on its 2^D children; the option with the largest
  ‖u_o − u_0‖² per added dof wins. `enrich-goal` weights this by the same element problems for the
  adjoint.

Comparison at equal dofs (4D, Q1 × Q1 start, 8 ranks): searchlight with a detector on the beam axis,
and the box source (β = 1) with a detector at r = 0.45 in the ray-effect region and a ring average.

| \|J − J_h\| / J | searchlight 1.1M | searchlight 4.4M | box-source detector 1.1–1.3M | box-source detector 2.2–2.8M | box-source detector 4.4M |
|---|---|---|---|---|---|
| jump marking | 3.6e-3 | 1.2e-4 | 6.1e-3 | 6.9e-3 | 1.5e-3 |
| residual marking | 3.1e-3 | 1.8e-4 | 4.7e-2 | 4.4e-3 | 1.6e-2 |
| DWR, local z̃ | 2.6e-3 | 1.9e-4 | 7.2e-3 | 1.7e-3 | – |
| DWR, global z̃ | 1.1e-3 | 3.5e-4 | **3.0e-4** | **4.9e-4** | – |

- **Ray effects need non-local information.** For the box-source detector, DWR with the global
  enriched adjoint reaches 1.6e-3 at 0.65M dofs, which jump marking reaches only at 4.4M (about 7×
  fewer dofs). It refines the adjoint cone between source and detector, while jump marking refines
  near the source (figure below). The far-field error of the DWR runs does not decrease: one
  quantity of interest targets one detector, and a ring average is insensitive to ray effects
  (no gain from DWR).
- **The enriched adjoint must be global.** With local element problems the effectivity is off by
  ±60 % on the searchlight and has the wrong sign on the box-source detector: the adjoint error is
  transported too. With the global z̃ the effectivity is close to 1 once the mesh resolves the adjoint.
- The residual estimator is the most reliable global L² estimator (effectivity 0.89–1.15 on the
  searchlight). Local indicators correlate with the local phase-space error (ρ 0.7–0.9) but not with
  the far-field error of the scalar flux (ρ ≤ 0.35 by cycle 6).
- **hp:** `enrich` is the first hp rule that beats uniform p_x = 2 on the searchlight (4.9M dofs:
  φ 1.8e-3, I 5.5e-3; uniform p_x = 2 at 5.0M: 2.1e-3, 1.8e-2). With DWR marking, `enrich-goal`
  reduces the DWR bound 10–17× on the searchlight (detector error 9.2e-5 at 1.4M). On the box source
  the hp rules cannot be distinguished at these sizes.
- **Cost:** the global enriched adjoint costs 6–25× the forward solve; peak memory ≤ 5.5 GB at
  `max_dofs=5e6`.

Full tables: [`hyperforest/runs/estimators/tables.md`](hyperforest/runs/estimators/tables.md); analysis
(Chinese): [`hyperforest/README.md`](hyperforest/README.md), section "后验估计子"; report section 7.8.

![estimators: where to refine](hyperforest/runs/estimators/estimators.png)
![estimators: angular resolution of jump and DWR marking](hyperforest/runs/estimators/angular_resolution.png)
![estimators: hp decision rules](hyperforest/runs/estimators/hp.png)

### 6.9 Frequency axis (`dn=1`)

```bash
# the synthetic test: the extinction is piecewise constant in nu, every box must
# reproduce the two-factor phase space with the same coefficients
mpirun -np 2 build-release/rte_phase_space case=nu-slab dn=1 nnu=2 pn=0 nu=0.5:4 nu_beta=0.5:2.0 \
        cycles=1 level=1 tol=1e-14 output=hyperforest/runs/nu_slab
# all 48 frequencies of the ec-slab in one run (one table per frequency box)
mpirun -np 16 build-release/rte_phase_space case=ec-slab dn=1 nnu=48 pn=0 coarse=mirror \
        ec_dir=hyperforest/runs/ec_slab/tables ec_meta=hyperforest/runs/ec_slab/meta.json \
        mesh=layers:64 level=1 px=1 ps=4 uniform=1 cycles=1 max_level=1 vtk=0 \
        walls=0:s0.8,1:s0.8,2:s1,3:s1 output=hyperforest/runs/ec_slab/nu48
# the same spectrum by 48 separate runs (driver, check against the stored runs, figures)
python3 hyperforest/tools/ec_multifreq.py --config N64L1p4 --rw 0.8 --np 4 \
        --solver build-release/rte_phase_space --out hyperforest/runs/ec_slab/out48 --verify
python3 hyperforest/tools/plot_ec_multifreq.py --out-dir hyperforest/runs/ec_slab/out48 --rw 0.8
```

`dn=1` adds a frequency axis to the phase space: X × S × N with N = ν, so 2D space
gives 5D and 3D space 6D. The axis is the axis of ln ν (`nu=<lo>:<hi>` gives
log-uniform boxes, `nnu` of them per spatial tree) and the polynomial degree in
frequency is `pn` (0: the solution is constant in a box, which is exact as long as
the coefficients are constant there). The frequency faces carry no flux and no
inflow data, so the boxes are independent transport problems: they are solved one
after another, each with its own Krylov space, its own tolerance and its own
mirror coarse space (`coarse=mirror` is built and released per box).

- **What is disabled with `dn=1`.** No scattering (hence no moment mesh and no
  scalar flux φ), no graded index or Fresnel interfaces, no diffuse or BRDF walls,
  `estimator=jump`, `hp=0`, `degrees=uniform`, and `D·level ≤ 62`.
- **Frequency-dependent coefficients.** `case=nu-slab` is the synthetic test: the
  extinction is piecewise constant in ν (`nu_beta=<v0>:<v1>:...`, kinks
  `nu_breaks=`), and the net loss of every box is compared with the two-factor
  phase space.
- **All frequencies in one run.** `case=ec-slab` with `ec_dir=<tables>` and
  `ec_meta=<meta.json>`: 48 log-uniform boxes with the `XW` of `meta.json` as the
  box centres, one table per box.
- **Outputs per frequency box.** `ecloss-nu-<tag>.csv` (net loss, wall outflow, F0,
  F1, ratio, dofs; the `*_norm` columns are densities per unit ν) and
  `ecloss-nuprof-<tag>.csv` (the profile per box).
- **Production case** (`case=ec-slab` N64L1p4, 48 frequencies, 16 ranks): 12 288
  trees, 393 216 elements, 39 321 600 dofs, one FGMRES iteration per box, about 10
  minutes wall clock, 3.6 GB per rank. The per-box net losses agree with 48
  separate single-frequency runs to 4.55e-11 relative, which is the print precision
  of the reference.
- **Cost of the axis.** With `pn=0` a leaf has the same number of dofs as without
  the axis (the 48 frequencies are 48 independent blocks), so the axis costs the
  extra dimension only; a single factor X × (S, N) would multiply the dofs of a
  leaf by `ps + 1`. The boxes are solved one after another: the forest cannot be
  partitioned along the frequency trees and deal.II's partitioner needs a non-empty
  owned range on every rank.

![ec-slab spectrum over the 48 frequencies](hyperforest/runs/ec_slab/b_line_spectrum_N64L1p4_R0.80.png)

---

## 7. Ray-effect benchmark (box source)

An isotropic source on [0.4375, 0.5625]² in a purely absorbing medium with vacuum walls has an exact
uncollided scalar flux (Bickley functions; verified by three independent methods). Ray effects are
measured on circles around the source (relative l2 error and excess azimuthal total variation).

```bash
cd runs/ray_effect && ./run_all.sh               # routes A (adaptive and fixed levels), B, C; beta = 1 and 1e-3; about 25 min
python3 ../../tools/plot_ray_effect.py beta=1
python3 ../../tools/plot_ray_effect.py beta=0.001
../../build-release/source_exact_check grid 2 1 256 exact/phi_exact_2d_beta1.csv   # exact flux on a grid
```

- Q1 angular DG produces two rays per angular cell, at its Gauss directions, much like S_N.
- With a fixed angular resolution, spatial refinement makes the far-field error larger.
- Local indicators cannot see the ray error: it lies between the rays and is transported. See
  [`runs/ray_effect/README.md`](runs/ray_effect/README.md) (Chinese) for the full analysis.
- Goal-oriented refinement can target it: for a detector at r = 0.45 in the ray-effect region, DWR
  marking with a globally enriched adjoint needs about 7× fewer dofs than jump marking and puts the
  angular resolution on the cone between source and detector (section 6.8). Suppressing ray effects
  everywhere needs several detectors (multi-target DWR) or a first-collision decomposition (next step).

![ray effects: fields](runs/ray_effect/fields_beta1.png)
![ray effects: error measures](runs/ray_effect/metrics_beta1.png)
![ray effects: flux on the circle r = 0.45](runs/ray_effect/circle_beta1.png)
![ray effects: indicators](runs/ray_effect/indicators_beta1.png)
![ray effects, near vacuum](runs/ray_effect/fields_beta0.001.png)

---

## Plotting scripts

| Script | Figure |
|---|---|
| `tools/plot_readme_figures.py` | plane-parallel, axisymmetric, original 2D program, slab comparison, route B 3D |
| `tools/plot_space_angle.py` | route A searchlight (run in the output directory) |
| `tools/plot_route_B.py` | route B searchlight |
| `tools/plot_ray_effect.py` | ray-effect benchmark |
| `tools/sn_reference.py` | independent 1D S_N solver for the plane-parallel F2 case |
| `hyperforest/tools/plot_phase_space.py` | route C 4D / 5D searchlight |
| `hyperforest/tools/plot_degrees.py`, `plot_hp.py`, `plot_split.py`, `hp_table.py`, `analyze_split.py` | polynomial degrees, hp, direction split |
| `hyperforest/tools/plot_optics.py` | optics |
| `hyperforest/tools/plot_estimators.py` | estimators and hp decision rules (figures and `tables.md`) |
| `hyperforest/tools/plot_ec_multifreq.py` | spectrum of the multi-frequency `case=ec-slab` runs (`ec_multifreq.py`): the net loss against the exact reference, the profile P(x, ν) and the energy check |

## Memory and run time

On a 24 GB machine:

- **Per-element memory.** Route C stores about 3 KB per element in 4D and 14 KB in 5D
  (Q1 × Q1). With higher degrees the diagonal blocks grow with (dofs per element)².
- **Practical limits.** About 10–15M dofs in 3D for routes A/B, and about 25M dofs in 4D for
  route C on 8 ranks.
- **Frequency axis.** The 48 frequencies of the `case=ec-slab` production case (5D,
  39.3M dofs) take about 10 minutes on 16 ranks with 3.6 GB per rank; the boxes are
  solved one after another (the forest cannot be partitioned along the frequency
  trees, and deal.II's partitioner needs a non-empty owned range on every rank).
- **Running large cases.**
  - Run large cases one at a time.
  - Limit them with `max_level` / `cycles`.
  - Do not leave long MPI runs running unattended in the background. On 2026-10-14 an 8-rank run
    with adjoint-based estimators exhausted memory and swap, and the machine rebooted.
  - Set `max_dofs=` for adaptive runs of `rte_phase_space`, in particular with hp or DWR (a Q2 × Q2
    diagonal LU block costs about 650 bytes per dof, five times Q1 × Q1).
  - `hyperforest/runs/estimators/safe_run.sh <command>` kills the solver as soon as the total
    resident memory of its processes exceeds `MEM_LIMIT_MB` (default 6000).

## Documentation

- [`docs/report/`](docs/report/): technical report (English, LaTeX): model, discretization,
  solvers, adaptivity, the hyperforest library, all results, references.
- [`CHANGES.md`](CHANGES.md): bug fixes of the original code, routes A and B (Chinese).
- [`hyperforest/README.md`](hyperforest/README.md): route C, optics, hp, estimators, scaling (Chinese).
- [`runs/ray_effect/README.md`](runs/ray_effect/README.md): ray-effect benchmark (Chinese).
- The hyperforest library is also available as a standalone repository (core + deal.II adapter +
  a free-streaming example in 2D/4D/6D phase space).

## Related publications

- H. Wang, Space-Angle Discontinuous Galerkin Finite Element Method for Radiative Transfer
  Equation, PhD thesis, University of Tennessee, 2023.
- H. Wang, R. Abedi, S. Mudaliar, J. Quant. Spectrosc. Radiat. Transfer 309 (2023) 108647
  (reflective boundary conditions).
- H. Wang, E. Haque, R. Abedi, S. Mudaliar, J. Quant. Spectrosc. Radiat. Transfer 329 (2024) 109208
  (angular and domain decomposition).
- E. Haque, H. Wang, R. Abedi, S. Mudaliar, graded-index space–angle DG with Fresnel interfaces
  (under review).
