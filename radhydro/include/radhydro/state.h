/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: conserved / primitive state layout and limiters.
 *
 * Conserved (n_var = D + 2):  rho, rho u_0 .. rho u_{D-1}, rho E
 * Primitive (n_prim = D + 2): rho, u_0 .. u_{D-1}, p
 * Both are stored flat, one cell after the other, so that the whole
 * array can be handed to hyperforest::Forest::exchange_ghost_data().
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_state_h
#define radhydro_state_h

#include <radhydro/eos.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace radhydro
{
  template <int D>
  struct Layout
  {
    static constexpr int n_var  = D + 2; // conserved
    static constexpr int n_prim = D + 2; // primitive
    static constexpr int momentum(const int d)
    {
      return 1 + d;
    }
    static constexpr int energy = D + 1;
    static constexpr int velocity(const int d)
    {
      return 1 + d;
    }
    static constexpr int pressure = D + 1;
  };


  template <int D>
  inline void cons_to_prim(const double *U, const EquationOfState &eos, double *W)
  {
    const double rho = U[0];
    W[0]             = rho;
    double ke        = 0;
    for (int d = 0; d < D; ++d)
    {
      W[1 + d] = U[1 + d] / rho;
      ke += 0.5 * W[1 + d] * W[1 + d];
    }
    const double e = U[D + 1] / rho - ke;
    W[D + 1]       = eos.pressure(rho, e);
  }

  template <int D>
  inline void prim_to_cons(const double *W, const EquationOfState &eos, double *U)
  {
    const double rho = W[0];
    U[0]             = rho;
    double ke        = 0;
    for (int d = 0; d < D; ++d)
    {
      U[1 + d] = rho * W[1 + d];
      ke += 0.5 * W[1 + d] * W[1 + d];
    }
    U[D + 1] = rho * (eos.internal_energy(rho, W[D + 1]) + ke);
  }


  // minmod of two slopes
  inline double minmod2(const double a, const double b)
  {
    if (a > 0 && b > 0)
      return std::min(a, b);
    if (a < 0 && b < 0)
      return std::max(a, b);
    return 0.0;
  }

  // generalized minmod (theta = 1: plain minmod of the two one-sided
  // slopes; theta = 2: the monotonized central-difference limiter). The
  // central slope is always kept as the third argument, so the result is
  // TVD and never larger than the central slope.
  inline double gen_minmod(const double a, const double b, const double c)
  {
    if (a > 0 && b > 0 && c > 0)
      return std::min(std::min(a, b), c);
    if (a < 0 && b < 0 && c < 0)
      return std::max(std::max(a, b), c);
    return 0.0;
  }
} // namespace radhydro

#endif
