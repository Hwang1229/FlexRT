/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: flux limited electron heat conduction.
 *
 * Model
 *   Spitzer-Haerm conductivity, kappa = kappa0 T^{5/2} / lnLambda, with the
 *   Coulomb logarithm of plasma.h (clamped). The face conductivity is the
 *   harmonic mean of the two cell values, so the flux is limited by the
 *   more resistive side. The heat flux is limited by the free streaming
 *   value
 *
 *       q_fs = f n_e k_B T sqrt(k_B T / m_e)
 *
 *   with the smooth limiter q_eff = q / (1 + |q| / q_fs), which never
 *   exceeds q_fs.
 *
 * Discretization (FluidSolver, radhydro/fluid_solver.h)
 *   The operator is a conservative face flux on the fluid forest, with the
 *   r-weighted face areas and volumes of the axisymmetric option, exactly
 *   like the Euler fluxes: the two cells of a face compute the same number
 *   in a canonical order, so the total energy is conserved to round-off
 *   and the result does not depend on the MPI partition. Boundary faces are
 *   adiabatic (zero conductive flux).
 *
 *   Face flux (Options::conduction_kirchhoff):
 *     false (default): q = -harmonic_mean(kappa_L, kappa_R) (T_R - T_L) / d
 *     true:            q = -(J(T_R) - J(T_L)) / d, the exact flux of a
 *                      piecewise linear temperature profile (the integral
 *                      mean of kappa over the interval).
 *   The harmonic mean is the standard choice for a diffusion coefficient
 *   that jumps between two cells, but kappa ~ T^{5/2} varies by orders of
 *   magnitude across a steep front, and there the harmonic mean is dominated
 *   by the cold cell and under-estimates the flux: a thermal front then
 *   stalls. The Kirchhoff form has no such bias and is the one to use for
 *   ablation fronts; it is measured against the self similar solution in
 *   radhydro/driver/radhydro_selftest.cc.
 *
 * Time integration
 *   Operator splitting: the conduction is applied AFTER the SSP-RK2 hydro
 *   step, in explicit subcycles. With
 *
 *       D_f   = harmonic mean of kappa / (rho c_v) of the two cells
 *       rate_i = sum_f A_f D_f / d_f   (d_f = distance of the centres)
 *       dt_lim = min_i V_i / rate_i
 *
 *   an explicit substep is monotone (and stable) for h <= 0.5 dt_lim, so the
 *   solver takes h = conduction_cfl * dt_lim with conduction_cfl <= 0.5
 *   (default 0.25) and
 *
 *       n_sub = ceil(dt / h),  capped by conduction_max_subcycles.
 *
 *   When the cap binds, the step is under-resolved: reduce the hydro time
 *   step (compute_dt() already returns min(dt_hydro, conduction_cfl dt_lim)).
 *
 * Requirements
 *   The EOS has to provide a specific heat (specific_heat() > 0) and the
 *   mean ion charge has to be known (eos.ion_charge() or set_ion_charge()),
 *   otherwise the free streaming limit is not defined and the flux is not
 *   limited.
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_conduction_h
#define radhydro_conduction_h

#include <radhydro/plasma.h>

#include <algorithm>
#include <cmath>

namespace radhydro
{
  struct ConductionOptions
  {
    bool   enabled = false;
    double flux_limit = 0.1;   // f of the free streaming flux; <= 0: no limiter
    double cfl = 0.25;         // fraction of dt_lim; must be <= 0.5
    int    max_subcycles = 64;
    double ln_lambda_min = 2.0;
    double ln_lambda_max = 20.0;
  };

  // Spitzer-Haerm conductivity of a cell: kappa = kappa0 T^{5/2} / lnLambda
  inline double spitzer_kappa(const double kappa0, const double T, const double ln_lambda)
  {
    if (!(kappa0 > 0.0) || !(T > 0.0) || !(ln_lambda > 0.0))
      return 0.0;
    return kappa0 * std::pow(T, 2.5) / ln_lambda;
  }

  // Kirchhoff potential of a cell: the integral of the conductivity over
  // the temperature, J(T) = int_0^T kappa dT = kappa0 (2/7) T^{7/2} / lnLambda
  inline double kirchhoff_potential(const double kappa0, const double T, const double ln_lambda)
  {
    if (!(kappa0 > 0.0) || !(T > 0.0) || !(ln_lambda > 0.0))
      return 0.0;
    return kappa0 * (2.0 / 7.0) * std::pow(T, 3.5) / ln_lambda;
  }

  // harmonic mean of two face values
  inline double harmonic_mean(const double a, const double b)
  {
    if (!(a > 0.0) || !(b > 0.0))
      return 0.0;
    return 2.0 * a * b / (a + b);
  }

  // thermal diffusivity of a cell, D = kappa / (rho c_v)
  inline double thermal_diffusivity(const double kappa, const double rho, const double cv)
  {
    if (!(kappa > 0.0) || !(rho > 0.0) || !(cv > 0.0))
      return 0.0;
    return kappa / (rho * cv);
  }

  // free streaming heat flux q_fs = f n_e k_B T sqrt(k_B T / m_e)
  inline double free_streaming_flux(const PlasmaConstants &c, const double n_e, const double T, const double f)
  {
    if (!(f > 0.0) || !(n_e > 0.0) || !(T > 0.0) || !(c.m_e > 0.0) || !(c.k_B > 0.0))
      return 0.0;
    return f * n_e * c.k_B * T * std::sqrt(c.k_B * T / c.m_e);
  }

  // flux limiter: q_eff = q / (1 + |q| / q_fs); q_fs <= 0 switches it off
  inline double limited_flux(const double q, const double q_fs)
  {
    if (!(q_fs > 0.0))
      return q;
    return q / (1.0 + std::abs(q) / q_fs);
  }

  // fraction of the free streaming limit reached by a flux (diagnostics)
  inline double flux_limit_ratio(const double q, const double q_fs)
  {
    return q_fs > 0.0 ? std::abs(q) / q_fs : 0.0;
  }
} // namespace radhydro

#endif
