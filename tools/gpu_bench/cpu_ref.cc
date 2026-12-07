// CPU reference for the three route-C kernels: the production lu_factor and
// lu_vmult_block of examples/phase_space/rte_phase_space.cc (copied verbatim in
// ref_kernels.h) and the six-fold fill loop of assemble() (fill_model.h),
// timed on the same machine as the CUDA benchmark.
//
// build:  g++ -O3 -march=native -fopenmp -o cpu_ref cpu_ref.cc
// usage:  ./cpu_ref [N] [n] [nb] [threads,threads,...]
// default: N = 20000, n = 100, nb = 50, threads = 1,16

#include "ref_kernels.h"
#include "fill_model.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <string>
#include <vector>

// ---- deterministic data, identical to the CUDA benchmark -------------------
static inline uint64_t splitmix64(uint64_t x)
{
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}
// uniform in [-1,1)
static inline double rnd(uint64_t seed, uint64_t idx)
{
  const uint64_t h = splitmix64(seed ^ (idx * 0x100000001B3ULL));
  return (double(h >> 11) / 9007199254740992.0) * 2.0 - 1.0;
}
// row-major n x n, entries in [-1,1), strictly diagonally dominant
static void gen_matrix(double *A, unsigned n, uint64_t seed, uint64_t m)
{
  const uint64_t base = m * uint64_t(n) * n;
  for (unsigned i = 0; i < n; ++i)
  {
    double s = 0.0;
    for (unsigned j = 0; j < n; ++j)
    {
      const double v = rnd(seed, base + uint64_t(i) * n + j);
      A[size_t(i) * n + j] = v;
      s += std::abs(v);
    }
    A[size_t(i) * n + i] = s + 1.0;
  }
}

int main(int argc, char **argv)
{
  const size_t       N    = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20000;
  const unsigned int n    = argc > 2 ? unsigned(std::atoi(argv[2])) : 100;
  const unsigned int nb   = argc > 3 ? unsigned(std::atoi(argv[3])) : 50;
  const std::string  ths  = argc > 4 ? argv[4] : "1,16";
  const uint64_t     seed = 20240607ULL;

  std::vector<std::string> tl;
  for (size_t p = 0; p < ths.size();)
  {
    size_t q = ths.find(',', p);
    if (q == std::string::npos)
      q = ths.size();
    tl.push_back(ths.substr(p, q - p));
    p = q + 1;
  }

  const double lu_flops = (2.0 / 3.0) * double(n) * n * n; // per matrix
  const double vm_flops = 2.0 * double(n) * n * nb;        // U X + L Z
  const double vm_bytes = double(n) * n * 8 + 2.0 * double(n) * nb * 8;
  const double fl_flops = fill_flops_per_element();
  const double fl_bytes = double(kFillN) * kFillN * 8;

  std::printf("# cpu_ref: N = %zu, n = %u, nb = %u, fill n = %d\n", N, n, nb,
              kFillN);
  std::printf("# %-8s %-10s %12s %12s %10s %10s\n", "threads", "kernel",
              "time[s]", "per-elem[us]", "GFLOP/s", "GB/s");

  // ---- data ---------------------------------------------------------------
  std::vector<double> A(size_t(N) * n * n);
  std::vector<int>    piv(N * n);
  std::vector<double> X(size_t(N) * n * nb), Y(size_t(N) * n * nb);
  std::vector<double> F(size_t(N) * kFillN * kFillN);
#pragma omp parallel for schedule(static)
  for (int64_t m = 0; m < int64_t(N); ++m)
  {
    gen_matrix(&A[size_t(m) * n * n], n, seed, uint64_t(m));
    for (unsigned i = 0; i < n; ++i)
      for (unsigned d = 0; d < nb; ++d)
        X[(size_t(m) * n + i) * nb + d] =
          rnd(seed + 1, (uint64_t(m) * n + i) * nb + d);
  }

  // ---- residual of one factorisation (sanity) ------------------------------
  {
    std::vector<double> A0(A.begin(), A.begin() + size_t(n) * n), L(A0);
    std::vector<int>    pv(n), perm(n);
    lu_factor(L.data(), pv.data(), n);
    for (unsigned i = 0; i < n; ++i)
      perm[i] = int(i);
    for (unsigned k = 0; k < n; ++k) // P A = L U, P = the swaps in order
      std::swap(perm[k], perm[pv[k]]);
    double err = 0.0, nrm = 0.0;
    for (unsigned i = 0; i < n; ++i)
      for (unsigned j = 0; j < n; ++j)
      {
        double s = 0.0;
        for (unsigned k = 0; k < n; ++k)
        {
          const double l = (k < i) ? L[size_t(i) * n + k] : (k == i ? 1.0 : 0.0);
          const double u = (k <= j) ? L[size_t(k) * n + j] : 0.0;
          s += l * u;
        }
        err = std::max(err, std::abs(s - A0[size_t(perm[i]) * n + j]));
        nrm = std::max(nrm, std::abs(A0[size_t(perm[i]) * n + j]));
      }
    std::printf("# lu_factor residual  max|P A - L U| / max|A| = %.3e\n",
                err / nrm);
  }

  FillData fd;
  fill_data_init(fd, seed);

  for (const std::string &t : tl)
  {
    const int nt = std::atoi(t.c_str());
    omp_set_num_threads(nt);

    // ---- lu_factor --------------------------------------------------------
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep)
    {
      std::vector<double> B(A); // fresh copy, the factorisation is in place
      const double        t0 = omp_get_wtime();
#pragma omp parallel for schedule(static)
      for (int64_t m = 0; m < int64_t(N); ++m)
        lu_factor(&B[size_t(m) * n * n], &piv[size_t(m) * n], n);
      best = std::min(best, omp_get_wtime() - t0);
    }
    std::printf("  %-8d %-10s %12.4f %12.3f %10.2f %10s\n", nt, "lu_factor", best,
                best / double(N) * 1e6, double(N) * lu_flops / best / 1e9, "-");

    // ---- lu_vmult_block ---------------------------------------------------
    best = 1e30;
    for (int rep = 0; rep < 3; ++rep)
    {
      const double t0 = omp_get_wtime();
#pragma omp parallel for schedule(static)
      for (int64_t m = 0; m < int64_t(N); ++m)
        lu_vmult_block(&A[size_t(m) * n * n], &piv[size_t(m) * n], n, nb,
                       &X[size_t(m) * n * nb], &Y[size_t(m) * n * nb]);
      best = std::min(best, omp_get_wtime() - t0);
    }
    std::printf("  %-8d %-10s %12.4f %12.3f %10.2f %10.1f\n", nt, "vmult_blk",
                best, best / double(N) * 1e6, double(N) * vm_flops / best / 1e9,
                double(N) * vm_bytes / best / 1e9);

    // ---- six-fold fill of assemble() --------------------------------------
    best = 1e30;
    for (int rep = 0; rep < 3; ++rep)
    {
      const double t0 = omp_get_wtime();
#pragma omp parallel for schedule(static)
      for (int64_t m = 0; m < int64_t(N); ++m)
        fill6_host(&F[size_t(m) * kFillN * kFillN], fd);
      best = std::min(best, omp_get_wtime() - t0);
    }
    std::printf("  %-8d %-10s %12.4f %12.3f %10.2f %10.1f\n", nt, "fill6", best,
                best / double(N) * 1e6, double(N) * fl_flops / best / 1e9,
                double(N) * fl_bytes / best / 1e9);
  }

  // ---- extrapolation to the production batch -------------------------------
  const size_t Nprod = 393216;
  std::printf("# production extrapolation (N = %zu, n = %u, nb = %u):\n", Nprod,
              n, nb);
  std::printf("#   lu_factor       flops = %.4e\n", double(Nprod) * lu_flops);
  std::printf("#   lu_vmult_block  flops = %.4e\n", double(Nprod) * vm_flops);
  std::printf("#   fill6           flops = %.4e\n", double(Nprod) * fl_flops);
  return 0;
}
