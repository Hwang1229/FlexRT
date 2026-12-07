## tools/gpu_bench

CUDA micro-benchmark for the three dense kernels of the route-C solver
(`examples/phase_space/rte_phase_space.cc`), plus a CPU reference measured on
the same machine. Nothing here is part of the solver; the files are standalone
and are not built by the repository.

## What is measured

| kernel | production source | production size |
|---|---|---|
| batched LU | `lu_factor` (:183-205) | n = 100, 393216 elements |
| block triangular apply | `lu_vmult_block` (:251-292) | n = 100, nb = 50 |
| local matrix fill | six-fold loop of `assemble()` (:2196-2219) | nX = 4, nS = 25, nN = 1, 36 angles, 4 quad points |

`ref_kernels.h` contains **verbatim** copies of `lu_factor` and
`lu_vmult_block`, with the deal.II `AssertThrow`/`ExcMessage` replaced by a
three-line shim. `fill_model.h` contains a model of the volume part of
`assemble()` (the `(ix,is) x (jx,js) x (in,jn)` loop), shared by the GPU and
the CPU version so that both run the same arithmetic and are counted with the
same FLOP convention.

## Files

- `bench.cu`     CUDA benchmark (cuBLAS + hand-written kernels)
- `cpu_ref.cc`   CPU reference (OpenMP), uses the verbatim production kernels
- `ref_kernels.h`, `fill_model.h`   shared kernel sources
- `Makefile`

## Build and run (on the GPU machine)

    make                      # both binaries
    make bench && ./bench --nlu 100000 --ntr 50000 --nfill 100000 --reps 3
    make cpu_ref && ./cpu_ref 20000 100 50 1,16

`bench` options: `--nlu N` (batched LU batch), `--ntr N` (triangular apply
batch), `--nfill N` (fill batch), `--n`, `--nb`, `--reps`.

The defaults (N_lu = 100000 = 8 GiB of factors, N_tr = 50000, N_fill = 100000)
fit in a 24 GiB card; the production batch of 393216 matrices would need
29.3 GiB for the factors alone and does not fit.

Data are generated from a fixed seed (splitmix64 hash), so repeated runs of the
same command agree to within a few tenths of a percent.

## Correctness

`bench` verifies every kernel against a host reference on a 64-matrix batch
before timing:

- `lu_custom`      `max|P A - L U| / max|A|`, and against the production
                   `lu_factor` (factors and pivots)
- `vmult_custom`   against a dense `A X` product, and against the production
                   `lu_vmult_block` on the same factors
- cuBLAS chain     `max|A^T Z - B| / max|B|` end-to-end, plus one check after
                   each of the two `trsm` calls
- `fill_kernel`    against the host six-fold loop

## Caveats

- cuBLAS 12.2 has **no** `cublasDtrmmBatched`, so the multiply form of
  `lu_vmult_block` (`Y = A X`) has no direct cuBLAS counterpart. The cuBLAS
  number reported for that kernel is the *solve* form `C Z = B`
  (`cublasDtrsmBatched` twice plus a permutation kernel), which has the same
  FLOP count (2 n^2 nb) and the same memory traffic.
- The RTX 3090 has FP64 at 1/64 of FP32 (~0.56 TFLOPS peak), so the GPU numbers
  must be read against the measured CPU numbers, not against A100 numbers.
- The CPU reference runs the production kernels unchanged; it is not tuned.
