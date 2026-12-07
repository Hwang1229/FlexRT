// CUDA micro-benchmark for the three dense kernels of the route-C solver
// (examples/phase_space/rte_phase_space.cc):
//   1. batched LU            lu_factor        (n = 100, 393216 elements in production)
//   2. block triangular apply lu_vmult_block  (n = 100, nb = 50)
//   3. local matrix fill      the six-fold loop of assemble() (nX=4, nS=25, nN=1)
//
// build:  make bench        (see Makefile)
// usage:  ./bench [--nlu N] [--ntr N] [--nfill N] [--n 100] [--nb 50] [--reps 3]
//
// All data are generated from a fixed seed (splitmix64 hash), so two runs of
// the same command give the same numbers to within a few percent.

#include "ref_kernels.h"
#include "fill_model.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                  \
  do                                                                           \
    {                                                                          \
      const cudaError_t e_ = (x);                                              \
      if (e_ != cudaSuccess)                                                   \
        {                                                                      \
          std::printf("CUDA error at %d: %s (%s)\n", __LINE__,                 \
                      cudaGetErrorString(e_), #x);                             \
          std::exit(1);                                                        \
        }                                                                      \
    }                                                                          \
  while (false)

#define CB(x)                                                                  \
  do                                                                           \
    {                                                                          \
      const cublasStatus_t s_ = (x);                                           \
      if (s_ != CUBLAS_STATUS_SUCCESS)                                         \
        {                                                                      \
          std::printf("cuBLAS error at %d: %s (%s)\n", __LINE__,               \
                      cublasGetStatusString(s_), #x);                          \
          std::exit(1);                                                        \
        }                                                                      \
    }                                                                          \
  while (false)

// ---------------------------------------------------------------------------
// deterministic data, identical to cpu_ref.cc
// ---------------------------------------------------------------------------
__host__ __device__ inline uint64_t splitmix64(uint64_t x)
{
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}
__host__ __device__ inline double rnd(uint64_t seed, uint64_t idx)
{
  const uint64_t h = splitmix64(seed ^ (idx * 0x100000001B3ULL));
  return (double(h >> 11) / 9007199254740992.0) * 2.0 - 1.0;
}

__global__ void gen_matrices(double *A, int n, uint64_t seed)
{
  double *M = A + (size_t)blockIdx.x * n * n;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
      double s = 0.0;
      for (int j = 0; j < n; ++j)
        {
          const double v =
            rnd(seed, (uint64_t)blockIdx.x * n * n + (uint64_t)i * n + j);
          M[(size_t)i * n + j] = v;
          s += fabs(v);
        }
      M[(size_t)i * n + i] = s + 1.0; // strictly diagonally dominant
    }
}

__global__ void gen_x(double *X, int n, int nb, uint64_t seed)
{
  double *M = X + (size_t)blockIdx.x * n * nb;
  for (int idx = threadIdx.x; idx < n * nb; idx += blockDim.x)
    M[idx] = rnd(seed, (uint64_t)blockIdx.x * n * nb + idx);
}

// ---------------------------------------------------------------------------
// 1. batched LU, one block per matrix, partial pivoting (production layout:
//    row-major, in place, piv 0-based)
// ---------------------------------------------------------------------------
__global__ void lu_custom(double *A, int *piv, int n)
{
  double *M = A + (size_t)blockIdx.x * n * n;
  int *   P = piv + (size_t)blockIdx.x * n;
  __shared__ double sbest[32];
  __shared__ int    sidx[32];
  __shared__ int    spiv;
  __shared__ double sinv;

  for (int k = 0; k < n; ++k)
    {
      // pivot search over rows k..n-1 (as lu_factor: p = k initially)
      double best = -1.0;
      int    bi   = k;
      for (int r = k + threadIdx.x; r < n; r += blockDim.x)
        {
          const double v = fabs(M[(size_t)r * n + k]);
          if (v > best)
            {
              best = v;
              bi   = r;
            }
        }
      for (int off = 16; off > 0; off >>= 1)
        {
          const double ov = __shfl_down_sync(0xffffffffu, best, off);
          const int    oi = __shfl_down_sync(0xffffffffu, bi, off);
          if (ov > best)
            {
              best = ov;
              bi   = oi;
            }
        }
      const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
      if (lane == 0)
        {
          sbest[wid] = best;
          sidx[wid]  = bi;
        }
      __syncthreads();
      if (threadIdx.x == 0)
        {
          double b  = -1.0;
          int    b2 = k;
          for (int w = 0; w < (int(blockDim.x) + 31) / 32; ++w)
            if (sbest[w] > b)
              {
                b  = sbest[w];
                b2 = sidx[w];
              }
          spiv  = b2;
          P[k]  = b2;
        }
      __syncthreads();
      const int p = spiv;
      if (p != k)
        for (int j = threadIdx.x; j < n; j += blockDim.x)
          {
            const double t     = M[(size_t)k * n + j];
            M[(size_t)k * n + j] = M[(size_t)p * n + j];
            M[(size_t)p * n + j] = t;
          }
      __syncthreads();
      if (threadIdx.x == 0)
        sinv = 1.0 / M[(size_t)k * n + k];
      __syncthreads();
      const double inv = sinv;
      for (int r = k + 1 + threadIdx.x; r < n; r += blockDim.x)
        M[(size_t)r * n + k] *= inv;
      __syncthreads();
      const int m = n - k - 1;
      for (int idx = threadIdx.x; idx < m * m; idx += blockDim.x)
        {
          const int r = k + 1 + idx / m, j = k + 1 + idx % m;
          M[(size_t)r * n + j] -= M[(size_t)r * n + k] * M[(size_t)k * n + j];
        }
      __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2a. Y = A X with A = P^T L U, one block per element, one thread per column
//     of the nb right-hand sides (the production multiply form)
// ---------------------------------------------------------------------------
__global__ void vmult_custom(const double *LU,
                             const int *   piv,
                             int           n,
                             int           nb,
                             const double *X,
                             double *      Y)
{
  const double *M  = LU + (size_t)blockIdx.x * n * n;
  const int *   P  = piv + (size_t)blockIdx.x * n;
  const double *Xm = X + (size_t)blockIdx.x * n * nb;
  double *      Ym = Y + (size_t)blockIdx.x * n * nb;
  for (int d = threadIdx.x; d < nb; d += blockDim.x)
    {
      for (int r = 0; r < n; ++r) // Z = U X
        {
          double s = 0.0;
          for (int j = r; j < n; ++j)
            s += M[(size_t)r * n + j] * Xm[(size_t)j * nb + d];
          Ym[(size_t)r * nb + d] = s;
        }
      for (int r = n - 1; r >= 1; --r) // Y = L Z (rows j < r must still hold Z)
        {
          double s = Ym[(size_t)r * nb + d];
          for (int j = 0; j < r; ++j)
            s += M[(size_t)r * n + j] * Ym[(size_t)j * nb + d];
          Ym[(size_t)r * nb + d] = s;
        }
      for (int k = n - 1; k >= 0; --k) // Y = P^T Y
        {
          const int p = P[k];
          if (p != k)
            {
              const double t          = Ym[(size_t)k * nb + d];
              Ym[(size_t)k * nb + d] = Ym[(size_t)p * nb + d];
              Ym[(size_t)p * nb + d] = t;
            }
        }
    }
}

// 2b. column permutation of the col-major nb x n view (rows of the row-major
//     n x nb block), used after the two cuBLAS trsm calls
__global__ void perm_cols(const double *Xin, double *Xout, const int *ipiv,
                          int n, int nb, int reverse)
{
  const double *S  = Xin + (size_t)blockIdx.x * n * nb;
  double *      D  = Xout + (size_t)blockIdx.x * n * nb;
  const int *   P  = ipiv + (size_t)blockIdx.x * n;
  for (int d = threadIdx.x; d < nb; d += blockDim.x)
    {
      double v[1024];
      // (d,i) of the col-major nb x n view lives at i * nb + d
      for (int i = 0; i < n; ++i)
        v[i] = S[(size_t)i * nb + d];
      if (reverse)
        for (int k = n - 1; k >= 0; --k)
          if (P[k] - 1 != k)
            {
              const double t = v[k];
              v[k]           = v[P[k] - 1];
              v[P[k] - 1]    = t;
            }
      else
        for (int k = 0; k < n; ++k)
          if (P[k] - 1 != k)
            {
              const double t = v[k];
              v[k]           = v[P[k] - 1];
              v[P[k] - 1]    = t;
            }
      for (int i = 0; i < n; ++i)
        D[(size_t)i * nb + d] = v[i];
    }
}

// row-major n x nb -> col-major n x nb with ld = n (a true transpose)
__global__ void transpose_x(const double *Xrm, double *Xc, int n, int nb)
{
  const double *S = Xrm + (size_t)blockIdx.x * n * nb;
  double *      D = Xc + (size_t)blockIdx.x * n * nb;
  for (int idx = threadIdx.x; idx < n * nb; idx += blockDim.x)
    {
      const int i = idx / nb, d = idx % nb;
      D[(size_t)d * n + i] = S[idx];
    }
}

// row permutation of a col-major n x nb block (ld = n): the swaps of getrf
// applied in the order k = 0..n-1
__global__ void perm_rows(const double *Xin, double *Xout, const int *ipiv,
                          int n, int nb)
{
  const double *S = Xin + (size_t)blockIdx.x * n * nb;
  double *      D = Xout + (size_t)blockIdx.x * n * nb;
  const int *   P = ipiv + (size_t)blockIdx.x * n;
  for (int d = threadIdx.x; d < nb; d += blockDim.x)
    {
      double v[1024];
      for (int i = 0; i < n; ++i)
        v[i] = S[(size_t)d * n + i];
      for (int k = 0; k < n; ++k)
        if (P[k] - 1 != k)
          {
            const double t = v[k];
            v[k]           = v[P[k] - 1];
            v[P[k] - 1]    = t;
          }
      for (int i = 0; i < n; ++i)
        D[(size_t)d * n + i] = v[i];
    }
}

// ---------------------------------------------------------------------------
// 3. local matrix fill: the six-fold loop of assemble()
// ---------------------------------------------------------------------------
__constant__ FillData cfd;

__global__ void fill_kernel(double *A)
{
  const int nX = kFillNX, nS = kFillNS, nN = kFillNN, n = kFillN;
  double *  M = A + (size_t)blockIdx.x * n * n;
  __shared__ double G[kFillNX * kFillNX];
  for (int i = threadIdx.x; i < n * n; i += blockDim.x)
    M[i] = 0.0;
  __syncthreads();
  for (int a = 0; a < kFillNA; ++a)
    {
      if (threadIdx.x < nX * nX)
        {
          const int ix = threadIdx.x / nX, jx = threadIdx.x % nX;
          double    g  = 0.0;
          for (int q = 0; q < kFillNQ; ++q)
            {
              const double vi = cfd.qx_val[q][ix] * cfd.JxW[q];
              g += vi * (cfd.s[a] * cfd.grad[q][jx][0] +
                         cfd.bq[a][q] * cfd.qx_val[q][jx]);
            }
          G[threadIdx.x] = g;
        }
      __syncthreads();
      for (int idx = threadIdx.x; idx < n * n; idx += blockDim.x)
        {
          const int i = idx / n, j = idx % n;
          const int in = i % nN, is = (i / nN) % nS, ix = i / (nN * nS);
          const int jn = j % nN, js = (j / nN) % nS, jx = j / (nN * nS);
          const double gij =
            cfd.w[a] * cfd.psi[a][is] * G[ix * nX + jx] * cfd.dnu;
          M[idx] += gij * cfd.psi[a][js] * cfd.nu_mass;
        }
      __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
template <class F>
static double time_ms(F f, int reps)
{
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  f(); // warm up
  CK(cudaDeviceSynchronize());
  double best = 1e30;
  for (int r = 0; r < reps; ++r)
    {
      CK(cudaEventRecord(a));
      f();
      CK(cudaEventRecord(b));
      CK(cudaEventSynchronize(b));
      float ms = 0.f;
      CK(cudaEventElapsedTime(&ms, a, b));
      best = std::min(best, double(ms));
    }
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  return best;
}

static void mem_report(const char *tag)
{
  size_t fr = 0, tot = 0;
  CK(cudaMemGetInfo(&fr, &tot));
  std::printf("#   mem %-22s used %7.2f GiB / %6.2f GiB\n", tag,
              double(tot - fr) / 1073741824.0, double(tot) / 1073741824.0);
}

static double *dptr_at(double *base, size_t i, size_t stride)
{
  return base + i * stride;
}

int main(int argc, char **argv)
{
  long nlu = 100000, ntr = 50000, nfill = 100000;
  int  n = 100, nb = 50, reps = 3;
  for (int i = 1; i < argc; ++i)
    {
      const std::string a = argv[i];
      auto              nx = [&](const char *k, long &v) {
        if (a == k && i + 1 < argc)
          v = std::atol(argv[++i]);
      };
      nx("--nlu", nlu);
      nx("--ntr", ntr);
      nx("--nfill", nfill);
      long t = 0;
      nx("--n", t);
      if (t)
        n = int(t);
      nx("--nb", t);
      if (t)
        nb = int(t);
      nx("--reps", t);
      if (t)
        reps = int(t);
    }

  int dev = 0;
  CK(cudaSetDevice(dev));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, dev));
  int rt = 0, drv = 0;
  CK(cudaRuntimeGetVersion(&rt));
  CK(cudaDriverGetVersion(&drv));
  cublasHandle_t cub;
  CB(cublasCreate(&cub));
  int cbv = 0;
  CB(cublasGetVersion(cub, &cbv));

  std::printf("== toolchain ==\n");
  std::printf("device      : %s (%2d SMs, %zu MiB, cc %d.%d)\n", prop.name,
              prop.multiProcessorCount, prop.totalGlobalMem >> 20, prop.major,
              prop.minor);
  std::printf("memory clock: %d kHz, bus width %d bit -> %.0f GB/s peak\n",
              prop.memoryClockRate, prop.memoryBusWidth,
              2.0 * prop.memoryClockRate * 1e3 * prop.memoryBusWidth / 8.0 / 1e9);
  std::printf("CUDA runtime %d.%d, driver %d.%d, cuBLAS %d.%d.%d\n", rt / 1000,
              (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10, cbv / 10000,
              (cbv / 100) % 100, cbv % 100);
  std::printf("config      : n = %d, nb = %d, N_lu = %ld, N_tr = %ld, "
              "N_fill = %ld, reps = %d\n",
              n, nb, nlu, ntr, nfill, reps);

  const double lu_flops = (2.0 / 3.0) * double(n) * n * n;
  const double vm_flops = 2.0 * double(n) * n * nb;
  const double vm_bytes = double(n) * n * 8 + 2.0 * double(n) * nb * 8;
  const double fl_flops = fill_flops_per_element();
  const double fl_bytes = double(kFillN) * kFillN * 8;

  FillData fd;
  fill_data_init(fd, 20240607ULL);
  CK(cudaMemcpyToSymbol(cfd, &fd, sizeof(FillData)));

  // =========================================================================
  // verification on a small batch
  // =========================================================================
  std::printf("\n== verification (N = 64) ==\n");
  {
    const int    NV = 64;
    const size_t ms = size_t(n) * n, xs = size_t(n) * nb;
    std::vector<double> hA0(ms * NV), hA(ms * NV), hX(xs * NV), hY(xs * NV),
        hZ(xs * NV);
    std::vector<int> hp(size_t(n) * NV);
    double *dA, *dA2, *dX, *dY, *dZ;
    int *   dp, *dinfo;
    CK(cudaMalloc(&dA, ms * 8 * NV));
    CK(cudaMalloc(&dA2, ms * 8 * NV));
    CK(cudaMalloc(&dX, xs * 8 * NV));
    CK(cudaMalloc(&dY, xs * 8 * NV));
    CK(cudaMalloc(&dZ, xs * 8 * NV));
    CK(cudaMalloc(&dp, size_t(n) * 4 * NV));
    CK(cudaMalloc(&dinfo, 4 * NV));
    gen_matrices<<<NV, 256>>>(dA, n, 20240607ULL);
    gen_x<<<NV, 256>>>(dX, n, nb, 20240608ULL);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hA0.data(), dA, ms * 8 * NV, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hX.data(), dX, xs * 8 * NV, cudaMemcpyDeviceToHost));

    // --- custom LU: P A = L U ---------------------------------------------
    CK(cudaMemcpy(dA2, dA, ms * 8 * NV, cudaMemcpyDeviceToDevice));
    lu_custom<<<NV, 256>>>(dA2, dp, n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hA.data(), dA2, ms * 8 * NV, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hp.data(), dp, size_t(n) * 4 * NV, cudaMemcpyDeviceToHost));
    {
      double err = 0, nrm = 0;
      for (int m = 0; m < NV; ++m)
        {
          const double *A0 = &hA0[ms * m], *L = &hA[ms * m];
          const int *   pv = &hp[size_t(n) * m];
          for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
              {
                double s = 0;
                for (int k = 0; k < n; ++k)
                  {
                    const double l = (k < i) ? L[size_t(i) * n + k]
                                             : (k == i ? 1.0 : 0.0);
                    const double u = (k <= j) ? L[size_t(k) * n + j] : 0.0;
                    s += l * u;
                  }
                // row i of P A, P = the row swaps applied in order k = 0..n-1
                int r = i;
                {
                  std::vector<int> perm(n);
                  for (int t = 0; t < n; ++t)
                    perm[t] = t;
                  for (int k = 0; k < n; ++k)
                    std::swap(perm[k], perm[pv[k]]);
                  r = perm[i];
                }
                err = std::max(err, std::abs(s - A0[size_t(r) * n + j]));
                nrm = std::max(nrm, std::abs(A0[size_t(r) * n + j]));
              }
        }
      std::printf("  lu_custom   max|P A - L U| / max|A| = %.3e\n", err / nrm);
    }

    // --- custom LU factors vs the production lu_factor (host) -------------
    {
      std::vector<double> L(hA0.begin(), hA0.begin() + ms);
      std::vector<int>    pv(n);
      lu_factor(L.data(), pv.data(), unsigned(n));
      double err = 0, nrm = 0;
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          {
            err = std::max(err,
                           std::abs(L[size_t(i) * n + j] - hA[size_t(i) * n + j]));
            nrm = std::max(nrm, std::abs(L[size_t(i) * n + j]));
          }
      int ndiff = 0;
      for (int i = 0; i < n; ++i)
        if (pv[i] != hp[i])
          ++ndiff;
      std::printf("  lu_custom vs host lu_factor: max|dLU| / max|LU| = %.3e, "
                  "%d pivot differences\n",
                  err / nrm, ndiff);
    }

    // --- custom vmult: Y = A X (dense reference) ---------------------------
    vmult_custom<<<NV, 64>>>(dA2, dp, n, nb, dX, dY);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hY.data(), dY, xs * 8 * NV, cudaMemcpyDeviceToHost));
    {
      double err = 0, nrm = 0;
      for (int m = 0; m < NV; ++m)
        {
          const double *A0 = &hA0[ms * m], *X = &hX[xs * m], *Y = &hY[xs * m];
          for (int i = 0; i < n; ++i)
            for (int d = 0; d < nb; ++d)
              {
                double s = 0;
                for (int j = 0; j < n; ++j)
                  s += A0[size_t(i) * n + j] * X[size_t(j) * nb + d];
                err = std::max(err, std::abs(s - Y[size_t(i) * nb + d]));
                nrm = std::max(nrm, std::abs(s));
              }
        }
      std::printf("  vmult_custom max|Y - A X| / max|A X| = %.3e\n", err / nrm);
    }
    // --- custom vmult vs the production lu_vmult_block on the same factors --
    {
      double              err = 0, nrm = 0;
      std::vector<double> Yref(xs);
      for (int m = 0; m < NV; ++m)
        {
          lu_vmult_block(&hA[ms * m], &hp[size_t(n) * m], unsigned(n),
                         unsigned(nb), &hX[xs * m], Yref.data());
          for (size_t i = 0; i < xs; ++i)
            {
              err = std::max(err, std::abs(Yref[i] - hY[xs * m + i]));
              nrm = std::max(nrm, std::abs(Yref[i]));
            }
        }
      std::printf("  vmult_custom vs host lu_vmult_block: max|dY| / max|Y| = "
                  "%.3e\n",
                  err / nrm);
    }

    // --- cuBLAS: getrf + 2 x trsm + permutation, checked on the residual ---
    CK(cudaMemcpy(dA2, dA, ms * 8 * NV, cudaMemcpyDeviceToDevice));
    std::vector<double *> hpA(NV), hpB(NV);
    double **             dAptr, **dBptr;
    CK(cudaMalloc(&dAptr, sizeof(double *) * NV));
    CK(cudaMalloc(&dBptr, sizeof(double *) * NV));
    for (int m = 0; m < NV; ++m)
      {
        hpA[m] = dptr_at(dA2, m, ms);
        hpB[m] = dptr_at(dY, m, xs);
      }
    CK(cudaMemcpy(dAptr, hpA.data(), sizeof(double *) * NV,
                  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dBptr, hpB.data(), sizeof(double *) * NV,
                  cudaMemcpyHostToDevice));
    CB(cublasDgetrfBatched(cub, n, dAptr, n, dp, dinfo, NV));
    CK(cudaDeviceSynchronize());
    // B = X^T as a col-major n x nb block with ld = n (side = LEFT form)
    transpose_x<<<NV, 256>>>(dX, dY, n, nb);
    CK(cudaDeviceSynchronize());
    // C = Q^{-1} L U with Q = the getrf row swaps applied in the order
    // k = 0..n-1, so C^{-1} = U^{-1} L^{-1} Q: the permutation acts on B first
    perm_rows<<<NV, 64>>>(dY, dZ, dp, n, nb);
    CK(cudaMemcpy(dY, dZ, xs * 8 * NV, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());
    const double one = 1.0;
    CB(cublasDtrsmBatched(cub, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                          CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, nb, &one,
                          (const double *const *)dAptr, n, dBptr, n, NV));
    // stepwise check: after the L solve, L * W must be B again
    {
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(hY.data(), dY, xs * 8 * NV, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(hA.data(), dA2, ms * 8 * NV, cudaMemcpyDeviceToHost));
      double e1 = 0, n1 = 0;
      for (int m = 0; m < NV; ++m)
        {
          const double *C = &hA[ms * m], *X = &hX[xs * m], *W = &hY[xs * m];
          for (int d = 0; d < nb; ++d)
            for (int i = 0; i < n; ++i)
              {
                double s = 0;
                for (int j = 0; j <= i; ++j) // L: col-major lower, unit diag
                  s += (j == i ? 1.0 : C[size_t(i) + size_t(j) * n]) *
                       W[size_t(d) * n + j];
                e1 = std::max(e1, std::abs(s - X[size_t(i) * nb + d]));
                n1 = std::max(n1, std::abs(X[size_t(i) * nb + d]));
              }
        }
      std::printf("  cublas trsm#1 (L):  max|L W - B| / max|B| = %.3e\n", e1 / n1);
    }
    CB(cublasDtrsmBatched(cub, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                          CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, nb, &one,
                          (const double *const *)dAptr, n, dBptr, n, NV));
    // stepwise check: after the U solve, U * Z must be W
    {
      CK(cudaDeviceSynchronize());
      std::vector<double> Z2(xs * NV);
      CK(cudaMemcpy(Z2.data(), dY, xs * 8 * NV, cudaMemcpyDeviceToHost));
      double e2 = 0, n2 = 0;
      for (int m = 0; m < NV; ++m)
        {
          const double *C = &hA[ms * m], *W = &hY[xs * m], *Z = &Z2[xs * m];
          for (int d = 0; d < nb; ++d)
            for (int i = 0; i < n; ++i)
              {
                double s = 0;
                for (int j = i; j < n; ++j) // U: col-major upper
                  s += C[size_t(i) + size_t(j) * n] * Z[size_t(d) * n + j];
                e2 = std::max(e2, std::abs(s - W[size_t(d) * n + i]));
                n2 = std::max(n2, std::abs(W[size_t(d) * n + i]));
              }
        }
      std::printf("  cublas trsm#2 (U):  max|U Z - W| / max|W| = %.3e\n",
                  e2 / n2);
    }
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hZ.data(), dY, xs * 8 * NV, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hA.data(), dA2, ms * 8 * NV, cudaMemcpyDeviceToHost));
    {
      // end-to-end residual of the solved system A^T Z = B, with A^T the
      // col-major view of the original row-major matrix (the factor array is
      // packed L\U storage and must not be used as a matrix here)
      double err = 0, nrm = 0;
      for (int m = 0; m < NV; ++m)
        {
          const double *A0 = &hA0[ms * m], *X = &hX[xs * m], *Z = &hZ[xs * m];
          for (int d = 0; d < nb; ++d)
            for (int i = 0; i < n; ++i)
              {
                double s = 0;
                for (int j = 0; j < n; ++j)
                  s += A0[size_t(j) * n + i] * Z[size_t(d) * n + j];
                err = std::max(err, std::abs(s - X[size_t(i) * nb + d]));
                nrm = std::max(nrm, std::abs(X[size_t(i) * nb + d]));
              }
        }
      std::printf("  cublas getrf+perm+trsm  max|A^T Z - B| / max|B| = %.3e\n",
                  err / nrm);
    }

    // --- fill kernel vs the host six-fold loop ----------------------------
    fill_kernel<<<NV, 256>>>(dA);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hA.data(), dA, ms * 8 * NV, cudaMemcpyDeviceToHost));
    {
      double              err = 0, nrm = 0;
      std::vector<double> ref(ms);
      for (int m = 0; m < NV; ++m)
        {
          fill6_host(ref.data(), fd);
          for (size_t i = 0; i < ms; ++i)
            {
              err = std::max(err, std::abs(ref[i] - hA[ms * m + i]));
              nrm = std::max(nrm, std::abs(ref[i]));
            }
        }
      std::printf("  fill_kernel max|A_gpu - A_host| / max|A| = %.3e\n",
                  err / nrm);
    }

    CK(cudaFree(dA));
    CK(cudaFree(dA2));
    CK(cudaFree(dX));
    CK(cudaFree(dY));
    CK(cudaFree(dZ));
    CK(cudaFree(dp));
    CK(cudaFree(dinfo));
    CK(cudaFree(dAptr));
    CK(cudaFree(dBptr));
  }

  // =========================================================================
  // 1. batched LU
  // =========================================================================
  std::printf("\n== 1. batched LU, n = %d, N = %ld ==\n", n, nlu);
  {
    const size_t ms = size_t(n) * n;
    double *     dA, *dA2;
    int *        dp, *dinfo;
    double **    dAptr, **dAptr2;
    CK(cudaMalloc(&dA, ms * 8 * nlu));
    CK(cudaMalloc(&dA2, ms * 8 * nlu));
    CK(cudaMalloc(&dp, size_t(n) * 4 * nlu));
    CK(cudaMalloc(&dinfo, 4 * nlu));
    CK(cudaMalloc(&dAptr, sizeof(double *) * nlu));
    CK(cudaMalloc(&dAptr2, sizeof(double *) * nlu));
    mem_report("after alloc");
    std::vector<double *> h1(nlu), h2(nlu);
    for (long m = 0; m < nlu; ++m)
      {
        h1[m] = dptr_at(dA, m, ms);
        h2[m] = dptr_at(dA2, m, ms);
      }
    CK(cudaMemcpy(dAptr, h1.data(), sizeof(double *) * nlu,
                  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dAptr2, h2.data(), sizeof(double *) * nlu,
                  cudaMemcpyHostToDevice));
    gen_matrices<<<nlu, 256>>>(dA, n, 20240607ULL);
    CK(cudaMemcpy(dA2, dA, ms * 8 * nlu, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());

    double t_cub = time_ms(
      [&] { CB(cublasDgetrfBatched(cub, n, dAptr2, n, dp, dinfo, int(nlu))); },
      reps);
    std::printf("  cublasDgetrfBatched  %9.3f ms  %8.2f GFLOP/s  "
                "%7.3f us/matrix\n",
                t_cub, double(nlu) * lu_flops / (t_cub * 1e-3) / 1e9,
                t_cub * 1e3 / double(nlu));

    // custom kernel on the same data (in place on dA)
    CK(cudaMemcpy(dA2, dA, ms * 8 * nlu, cudaMemcpyDeviceToDevice));
    double t_cus = time_ms([&] { lu_custom<<<nlu, 256>>>(dA, dp, n); }, reps);
    std::printf("  lu_custom kernel     %9.3f ms  %8.2f GFLOP/s  "
                "%7.3f us/matrix\n",
                t_cus, double(nlu) * lu_flops / (t_cus * 1e-3) / 1e9,
                t_cus * 1e3 / double(nlu));
    mem_report("peak");
    std::printf("  production N = 393216: cublas %.2f s, custom %.2f s\n",
                t_cub * 1e-3 * 393216.0 / double(nlu),
                t_cus * 1e-3 * 393216.0 / double(nlu));
    std::printf("  production memory    : %.1f GiB for the factors alone\n",
                393216.0 * ms * 8 / 1073741824.0);
    CK(cudaFree(dA));
    CK(cudaFree(dA2));
    CK(cudaFree(dp));
    CK(cudaFree(dinfo));
    CK(cudaFree(dAptr));
    CK(cudaFree(dAptr2));
  }

  // =========================================================================
  // 2. block triangular apply
  // =========================================================================
  std::printf("\n== 2. block triangular apply, n = %d, nb = %d, N = %ld ==\n", n,
              nb, ntr);
  {
    const size_t ms = size_t(n) * n, xs = size_t(n) * nb;
    double *     dA, *dA2, *dX, *dY, *dZ;
    int *        dp, *dinfo;
    double **    dAptr, **dBptr;
    CK(cudaMalloc(&dA, ms * 8 * ntr));
    CK(cudaMalloc(&dA2, ms * 8 * ntr));
    CK(cudaMalloc(&dX, xs * 8 * ntr));
    CK(cudaMalloc(&dY, xs * 8 * ntr));
    CK(cudaMalloc(&dZ, xs * 8 * ntr));
    CK(cudaMalloc(&dp, size_t(n) * 4 * ntr));
    CK(cudaMalloc(&dinfo, 4 * ntr));
    CK(cudaMalloc(&dAptr, sizeof(double *) * ntr));
    CK(cudaMalloc(&dBptr, sizeof(double *) * ntr));
    mem_report("after alloc");
    std::vector<double *> h1(ntr), h2(ntr), h3(ntr);
    for (long m = 0; m < ntr; ++m)
      {
        h1[m] = dptr_at(dA, m, ms);
        h2[m] = dptr_at(dA2, m, ms);
        h3[m] = dptr_at(dY, m, xs);
      }
    // dA keeps the custom LU factors, dA2 the pristine matrix for cuBLAS
    CK(cudaMemcpy(dAptr, h2.data(), sizeof(double *) * ntr,
                  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dBptr, h3.data(), sizeof(double *) * ntr,
                  cudaMemcpyHostToDevice));
    gen_matrices<<<ntr, 256>>>(dA, n, 20240607ULL);
    gen_x<<<ntr, 256>>>(dX, n, nb, 20240608ULL);
    CK(cudaMemcpy(dA2, dA, ms * 8 * ntr, cudaMemcpyDeviceToDevice));
    lu_custom<<<ntr, 256>>>(dA, dp, n); // factors for the custom path
    CK(cudaDeviceSynchronize());
    // cuBLAS factors: getrf needs its own pivot array, reuse dp after the
    // custom factors are no longer needed by the cuBLAS path
    int *dp2;
    CK(cudaMalloc(&dp2, size_t(n) * 4 * ntr));
    CB(cublasDgetrfBatched(cub, n, dAptr, n, dp2, dinfo, int(ntr)));
    CK(cudaDeviceSynchronize());

    // custom: Y = A X (the production multiply form)
    double t_cus = time_ms(
      [&] { vmult_custom<<<ntr, 64>>>(dA, dp, n, nb, dX, dY); }, reps);
    std::printf("  vmult_custom (Y = A X)      %9.3f ms  %8.2f GFLOP/s  "
                "%7.1f GB/s  %7.3f us/elem\n",
                t_cus, double(ntr) * vm_flops / (t_cus * 1e-3) / 1e9,
                double(ntr) * vm_bytes / (t_cus * 1e-3) / 1e9,
                t_cus * 1e3 / double(ntr));

    // cuBLAS: the solve form C Z = B (cuBLAS 12.2 has no batched trmm, so
    // the multiply form of lu_vmult_block has no direct cuBLAS counterpart;
    // the solve has the same FLOPs and the same memory traffic)
    transpose_x<<<ntr, 256>>>(dX, dY, n, nb); // B = X^T, col-major n x nb
    CK(cudaDeviceSynchronize());
    const double one = 1.0;
    double       t_tr = time_ms(
      [&] {
        CB(cublasDtrsmBatched(cub, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER,
                              CUBLAS_OP_N, CUBLAS_DIAG_UNIT, n, nb, &one,
                              (const double *const *)dAptr, n, dBptr, n,
                              int(ntr)));
        CB(cublasDtrsmBatched(cub, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                              CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, nb, &one,
                              (const double *const *)dAptr, n, dBptr, n,
                              int(ntr)));
      },
      reps);
    double t_pm = time_ms(
      [&] { perm_rows<<<ntr, 64>>>(dY, dZ, dp2, n, nb); }, reps);
    std::printf("  cublasDtrsmBatched x2       %9.3f ms  %8.2f GFLOP/s  "
                "%7.1f GB/s  %7.3f us/elem\n",
                t_tr, double(ntr) * vm_flops / (t_tr * 1e-3) / 1e9,
                double(ntr) * vm_bytes / (t_tr * 1e-3) / 1e9,
                t_tr * 1e3 / double(ntr));
    std::printf("  permutation kernel          %9.3f ms  %7.1f GB/s\n", t_pm,
                double(ntr) * (2.0 * xs * 8) / (t_pm * 1e-3) / 1e9);
    mem_report("peak");
    std::printf("  production N = 393216: custom %.2f s, cublas %.2f s\n",
                t_cus * 1e-3 * 393216.0 / double(ntr),
                (t_tr + t_pm) * 1e-3 * 393216.0 / double(ntr));
    CK(cudaFree(dA));
    CK(cudaFree(dA2));
    CK(cudaFree(dX));
    CK(cudaFree(dY));
    CK(cudaFree(dZ));
    CK(cudaFree(dp));
    CK(cudaFree(dp2));
    CK(cudaFree(dinfo));
    CK(cudaFree(dAptr));
    CK(cudaFree(dBptr));
  }

  // =========================================================================
  // 3. local matrix fill
  // =========================================================================
  std::printf("\n== 3. local matrix fill (assemble six-fold loop), N = %ld ==\n",
              nfill);
  {
    const size_t ms = size_t(kFillN) * kFillN;
    double *     dA;
    CK(cudaMalloc(&dA, ms * 8 * nfill));
    mem_report("after alloc");
    double t = time_ms([&] { fill_kernel<<<nfill, 256>>>(dA); }, reps);
    std::printf("  fill_kernel  %9.3f ms  %8.2f GFLOP/s  %7.1f GB/s  "
                "%7.3f us/elem\n",
                t, double(nfill) * fl_flops / (t * 1e-3) / 1e9,
                double(nfill) * fl_bytes / (t * 1e-3) / 1e9,
                t * 1e3 / double(nfill));
    std::printf("  flops/element = %.0f, production N = 393216 -> %.2f s "
                "(one pass over the elements)\n",
                fl_flops, t * 1e-3 * 393216.0 / double(nfill));
    mem_report("peak");
    CK(cudaFree(dA));
  }

  CB(cublasDestroy(cub));
  return 0;
}
