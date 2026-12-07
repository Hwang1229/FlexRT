// Model of the volume part of assemble() (examples/phase_space/rte_phase_space.cc,
// the "else" branch at lines 2196-2219): per element, per angle a, a small
// nX x nX matrix G is accumulated over the spatial quadrature points and then
// scattered into the dense n x n local matrix by the six-fold
// (ix,is) x (jx,js) x (in,jn) loop.
//
// Production configuration of the ec-slab case: nX = 4, nS = 25, nN = 1
// (n = 100 dof per element), 36 angles per group, 4 spatial quadrature points
// (QGauss<2>(2)), 1 nu point.  Shared by bench.cu (GPU) and cpu_ref.cc (CPU)
// so that both run the same arithmetic and are counted with the same FLOP
// convention.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

constexpr int kFillNX = 4;   // spatial dofs per element
constexpr int kFillNS = 25;  // angular dofs per element
constexpr int kFillNN = 1;   // frequency dofs per element
constexpr int kFillNA = 36;  // angles per group (6 x 6 rule)
constexpr int kFillNQ = 4;   // spatial quadrature points (QGauss<2>(2))
constexpr int kFillN  = kFillNX * kFillNS * kFillNN; // 100 dof per element

struct FillData
{
  double qx_val[kFillNQ][kFillNX];      // basis values at the quad points
  double grad[kFillNQ][kFillNX][2];     // basis gradients
  double JxW[kFillNQ];                  // quadrature weights
  double bq[kFillNA][kFillNQ];          // extinction at (angle, quad point)
  double s[kFillNA];                    // AD.s[a]
  double w[kFillNA];                    // AD.w[a]
  double psi[kFillNA][kFillNS];         // AD.psi[a * nS + is]
  double nu_mass;                       // nu_mass[0] (nN = 1)
  double dnu;                           // frequency width
};

inline unsigned fill_dof(unsigned ix, unsigned is, unsigned in)
{
  return (ix * kFillNS + is) * kFillNN + in;
}

// FLOPs per element, counted identically for the CPU and the GPU version:
//   six-fold loop : 2 * n * n            (one multiply-add per entry per angle)
//   gij           : 3 * nX * nS * nX     (the (ix,is,jx) prefactor)
//   G accumulation: 6 * nq * nX * nX
inline double fill_flops_per_element()
{
  return double(kFillNA) *
         (2.0 * kFillN * kFillN + 3.0 * kFillNX * kFillNS * kFillNX +
          6.0 * kFillNQ * kFillNX * kFillNX);
}

// deterministic, fixed seed, values in [-1,1) scaled into a plausible range
inline void fill_data_init(FillData &f, uint64_t seed)
{
  uint64_t c = 0;
  auto       nx = [&]() {
    uint64_t x = seed + 0x9E3779B97F4A7C15ULL * (++c);
    x          = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x          = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return (double(x >> 11) / 9007199254740992.0) * 2.0 - 1.0;
  };
  for (int q = 0; q < kFillNQ; ++q)
    for (int i = 0; i < kFillNX; ++i)
      f.qx_val[q][i] = 0.5 + 0.4 * nx();
  for (int q = 0; q < kFillNQ; ++q)
    for (int i = 0; i < kFillNX; ++i)
      for (int d = 0; d < 2; ++d)
        f.grad[q][i][d] = 0.8 * nx();
  for (int q = 0; q < kFillNQ; ++q)
    f.JxW[q] = 0.25 * (1.0 + 0.1 * nx());
  for (int a = 0; a < kFillNA; ++a)
    for (int q = 0; q < kFillNQ; ++q)
      f.bq[a][q] = 1.0 + 0.2 * nx();
  for (int a = 0; a < kFillNA; ++a)
    f.s[a] = 0.9 * nx();
  for (int a = 0; a < kFillNA; ++a)
    f.w[a] = 0.05 * (1.0 + 0.2 * nx());
  for (int a = 0; a < kFillNA; ++a)
    for (int is = 0; is < kFillNS; ++is)
      f.psi[a][is] = 0.3 * nx();
  f.nu_mass = 1.0;
  f.dnu     = 1.0;
}

// CPU version of the six-fold loop (assemble(), rte_phase_space.cc:2196-2219)
inline void fill6_host(double *A, const FillData &f)
{
  const unsigned nX = kFillNX, nS = kFillNS, nN = kFillNN, n = kFillN;
  double         G[kFillNX * kFillNX];
  for (unsigned i = 0; i < n * n; ++i)
    A[i] = 0.0;
  for (unsigned a = 0; a < unsigned(kFillNA); ++a)
    {
      for (unsigned i = 0; i < nX * nX; ++i)
        G[i] = 0.0;
      for (unsigned q = 0; q < unsigned(kFillNQ); ++q)
        for (unsigned ix = 0; ix < nX; ++ix)
          {
            const double vi = f.qx_val[q][ix] * f.JxW[q];
            for (unsigned jx = 0; jx < nX; ++jx)
              G[ix * nX + jx] +=
                vi * (f.s[a] * f.grad[q][jx][0] + f.bq[a][q] * f.qx_val[q][jx]);
          }
      for (unsigned ix = 0; ix < nX; ++ix)
        for (unsigned is = 0; is < nS; ++is)
          for (unsigned jx = 0; jx < nX; ++jx)
            {
              const double gij = f.w[a] * f.psi[a][is] * G[ix * nX + jx] * f.dnu;
              for (unsigned js = 0; js < nS; ++js)
                for (unsigned in = 0; in < nN; ++in)
                  for (unsigned jn = 0; jn < nN; ++jn)
                    A[fill_dof(ix, is, in) * n + fill_dof(jx, js, jn)] +=
                      gij * f.psi[a][js] * f.nu_mass;
            }
    }
}
