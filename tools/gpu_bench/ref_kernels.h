// Verbatim copies of the two production kernels of
//   examples/phase_space/rte_phase_space.cc
//     lu_factor        (lines 183-205)
//     lu_vmult_block   (lines 251-292)
// with the deal.II AssertThrow / ExcMessage replaced by a three-line shim so
// that the file compiles standalone (host g++ and nvcc both).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <utility>

struct ExcMessage
{
  const char *m;
  explicit ExcMessage(const char *s) : m(s) {}
};

#define AssertThrow(cond, exc)                                                 \
  do                                                                           \
    {                                                                          \
      if (!(cond))                                                             \
        {                                                                      \
          std::fprintf(stderr, "AssertThrow failed: %s\n", (exc).m);            \
          std::abort();                                                        \
        }                                                                      \
    }                                                                          \
  while (false)

// small dense LU with partial pivoting, in place: P A = L U
inline void lu_factor(double *A, int *piv, const unsigned int n)
{
  for (unsigned int k = 0; k < n; ++k)
  {
    unsigned int p = k;
    for (unsigned int r = k + 1; r < n; ++r)
      if (std::abs(A[r * n + k]) > std::abs(A[p * n + k]))
        p = r;
    piv[k] = p;
    if (p != k)
      for (unsigned int j = 0; j < n; ++j)
        std::swap(A[k * n + j], A[p * n + j]);
    AssertThrow(A[k * n + k] != 0.0, ExcMessage("singular diagonal block"));
    const double inv = 1.0 / A[k * n + k];
    for (unsigned int r = k + 1; r < n; ++r)
    {
      const double l = (A[r * n + k] *= inv);
      if (l != 0.0)
        for (unsigned int j = k + 1; j < n; ++j)
          A[r * n + j] -= l * A[k * n + j];
    }
  }
}
// Y = A X with the nb right-hand sides of X stored row-major (n x nb, the
// rows of X are the vectors): A = P^T L U is applied to the columns of X
// without forming A (the factors are applied to the nb vectors at once,
// so the inner loops run over contiguous rows of length nb)
inline void lu_vmult_block(const double *   LU,
                           const int *      piv,
                           const unsigned int n,
                           const unsigned int nb,
                           const double *   X,
                           double *         Y)
{
  for (unsigned int r = 0; r < n; ++r) // Z = U X
  {
    double *yr = Y + size_t(r) * nb;
    for (unsigned int d = 0; d < nb; ++d)
      yr[d] = 0.0;
    for (unsigned int j = r; j < n; ++j)
    {
      const double u = LU[r * n + j];
      if (u != 0.0)
      {
        const double *xj = X + size_t(j) * nb;
        for (unsigned int d = 0; d < nb; ++d)
          yr[d] += u * xj[d];
      }
    }
  }
  for (int r = int(n) - 1; r >= 1; --r) // Y = L Z (unit diagonal, in place: the
  {                                     // rows j < r must still hold Z)
    double *yr = Y + size_t(r) * nb;
    for (unsigned int j = 0; j < unsigned(r); ++j)
    {
      const double l = LU[r * n + j];
      if (l != 0.0)
      {
        const double *yj = Y + size_t(j) * nb;
        for (unsigned int d = 0; d < nb; ++d)
          yr[d] += l * yj[d];
      }
    }
  }
  for (int k = n - 1; k >= 0; --k) // Y = P^T Y
    if (piv[k] != k)
      for (unsigned int d = 0; d < nb; ++d)
        std::swap(Y[size_t(k) * nb + d], Y[piv[k] * nb + d]);
}
