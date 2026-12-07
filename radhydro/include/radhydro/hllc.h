/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: HLLC numerical flux, dimension-generic.
 *
 * The flux is evaluated from the two primitive states on a face and the
 * unit normal n pointing from the left to the right state. Everything is
 * written in terms of the normal velocity u . n, so the same code serves
 * D = 2 and D = 3 (and any other D the forest supports).
 *
 * The solver always calls this with the two states in a canonical order
 * (the cell with the smaller global leaf number is the left state and the
 * normal points from it to the other one), so that the two cells sharing
 * a face compute the very same floating point number.
 *
 * Reference: E. F. Toro, Riemann Solvers and Numerical Methods for Fluid
 * Dynamics, section 10.4.
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_hllc_h
#define radhydro_hllc_h

#include <radhydro/eos.h>
#include <radhydro/state.h>

#include <array>
#include <cmath>

namespace radhydro
{
  // physical flux of the primitive state W through a face of normal n
  template <int D>
  inline void physical_flux(const double *W, const std::array<double, D> &n, const EquationOfState &eos,
                            double *F)
  {
    const double rho = W[0], p = W[D + 1];
    double       un = 0, ke = 0;
    for (int d = 0; d < D; ++d)
    {
      un += W[1 + d] * n[d];
      ke += 0.5 * W[1 + d] * W[1 + d];
    }
    const double E = eos.internal_energy(rho, p) + ke;
    F[0]           = rho * un;
    for (int d = 0; d < D; ++d)
      F[1 + d] = rho * W[1 + d] * un + p * n[d];
    F[D + 1] = (rho * E + p) * un;
  }


  // wave speed estimates and the contact speed of the two states
  template <int D>
  struct HllcWaves
  {
    double unL, unR, cL, cR, SL, SR, Sstar;
  };

  template <int D>
  inline HllcWaves<D> hllc_waves(const double *WL, const double *WR, const std::array<double, D> &n,
                                 const EquationOfState &eos)
  {
    HllcWaves<D> w;
    const double rhoL = WL[0], pL = WL[D + 1], rhoR = WR[0], pR = WR[D + 1];
    w.unL = w.unR = 0;
    for (int d = 0; d < D; ++d)
    {
      w.unL += WL[1 + d] * n[d];
      w.unR += WR[1 + d] * n[d];
    }
    w.cL = eos.sound_speed(rhoL, pL);
    w.cR = eos.sound_speed(rhoR, pR);
    w.SL = std::min(w.unL - w.cL, w.unR - w.cR);
    w.SR = std::max(w.unL + w.cL, w.unR + w.cR);
    const double denom = rhoL * (w.SL - w.unL) - rhoR * (w.SR - w.unR);
    if (std::abs(denom) < 1e-300)
      w.Sstar = 0.5 * (w.unL + w.unR);
    else
      w.Sstar = (pR - pL + rhoL * w.unL * (w.SL - w.unL) - rhoR * w.unR * (w.SR - w.unR)) / denom;
    return w;
  }

  // pressure in the star region (the wall pressure of a reflecting wall
  // with the mirrored interior state)
  template <int D>
  inline double hllc_star_pressure(const double *WL, const double *WR, const std::array<double, D> &n,
                                   const EquationOfState &eos)
  {
    const HllcWaves<D> w = hllc_waves<D>(WL, WR, n, eos);
    if (w.SL >= 0)
      return WL[D + 1];
    if (w.SR <= 0)
      return WR[D + 1];
    if (w.Sstar >= 0)
      return WL[D + 1] + WL[0] * (w.SL - w.unL) * (w.Sstar - w.unL);
    return WR[D + 1] + WR[0] * (w.SR - w.unR) * (w.Sstar - w.unR);
  }


  // HLLC flux through a face of normal n (pointing from WL to WR)
  template <int D>
  inline void hllc_flux(const double *WL, const double *WR, const std::array<double, D> &n,
                        const EquationOfState &eos, double *F)
  {
    const HllcWaves<D> w = hllc_waves<D>(WL, WR, n, eos);
    if (w.SL >= 0)
    {
      physical_flux<D>(WL, n, eos, F);
      return;
    }
    if (w.SR <= 0)
    {
      physical_flux<D>(WR, n, eos, F);
      return;
    }
    // the star state of the side the contact lies on
    const bool   left = w.Sstar >= 0;
    const double *W   = left ? WL : WR;
    const double SK   = left ? w.SL : w.SR;
    const double unK  = left ? w.unL : w.unR;
    const double rhoK = W[0], pK = W[D + 1];

    const double denom = SK - w.Sstar;
    if (std::abs(denom) < 1e-300)
    {
      physical_flux<D>(W, n, eos, F);
      return;
    }
    const double rhoS = rhoK * (SK - unK) / denom;
    const double pS   = pK + rhoK * (SK - unK) * (w.Sstar - unK);
    double       keK  = 0;
    for (int d = 0; d < D; ++d)
      keK += 0.5 * W[1 + d] * W[1 + d];
    const double EK = eos.internal_energy(rhoK, pK) + keK;

    // conserved star state U*_K and the flux F*_K = F_K + S_K (U*_K - U_K)
    double Us[Layout<D>::n_var], Uk[Layout<D>::n_var], Fk[Layout<D>::n_var];
    Us[0] = rhoS;
    for (int d = 0; d < D; ++d)
      Us[1 + d] = rhoS * (w.Sstar * n[d] + (W[1 + d] - unK * n[d]));
    Us[D + 1] = rhoS * (EK + (w.Sstar - unK) * (w.Sstar + pS / (rhoK * (SK - unK))));

    Uk[0] = rhoK;
    for (int d = 0; d < D; ++d)
      Uk[1 + d] = rhoK * W[1 + d];
    Uk[D + 1] = rhoK * EK;

    physical_flux<D>(W, n, eos, Fk);
    for (int v = 0; v < Layout<D>::n_var; ++v)
      F[v] = Fk[v] + SK * (Us[v] - Uk[v]);
  }
} // namespace radhydro

#endif
