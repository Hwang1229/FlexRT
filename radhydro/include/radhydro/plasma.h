/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: plasma microphysics shared by the volumetric laser
 * deposition (laser.h) and the electron heat conduction (conduction.h).
 *
 * The code is unit agnostic: every constant below has to be supplied in
 * the units of the run. The defaults are the CGS set with the temperature
 * in eV (cm, g, s, eV), which is the set the coupling/units presets are
 * written for; a run in other units must overwrite them (the coupling
 * driver does that from coupling/units/).
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_plasma_h
#define radhydro_plasma_h

#include <algorithm>
#include <cmath>

namespace radhydro
{
  struct PlasmaConstants
  {
    double e2 = 2.30707755e-19;      // e^2 (Gaussian): energy * length
    double m_e = 9.1093837015e-28;   // electron mass
    double k_B = 1.602176634e-12;    // energy per temperature unit
    double hbar = 1.054571817e-27;   // action (energy * time)
    double c_light = 2.99792458e10;  // speed of light
    double m_atom = 1.6605390666e-24; // mass of one atom
    double um = 1.0e-4;              // code length of one micrometre
  };

  constexpr double plasma_pi = 3.14159265358979323846;

  // number density of the ions
  inline double ion_density(const PlasmaConstants &c, const double rho)
  {
    return rho / c.m_atom;
  }

  // number density of the free electrons (Zbar = mean ion charge)
  inline double electron_density(const PlasmaConstants &c, const double rho, const double Zbar)
  {
    return Zbar * rho / c.m_atom;
  }

  // critical density of a wavelength given in code units:
  //   n_c = m_e omega^2 / (4 pi e^2),   omega = 2 pi c / lambda
  inline double critical_density(const PlasmaConstants &c, const double lambda)
  {
    if (!(lambda > 0.0) || !(c.e2 > 0.0))
      return 0.0;
    return plasma_pi * c.m_e * c.c_light * c.c_light / (c.e2 * lambda * lambda);
  }

  // Coulomb logarithm of a classical plasma, clamped to [ln_min, ln_max]:
  //   lnLambda = ln(lambda_D / b_min)
  //   lambda_D = sqrt(k_B T / (4 pi n_e e^2))     (electron term only)
  //   b_min    = max(Zbar e^2 / (k_B T), hbar / sqrt(2 m_e k_B T))
  // Returns 0 for a state without free electrons or for invalid constants
  // (the callers then switch the process off).
  inline double coulomb_log(const PlasmaConstants &c, const double rho, const double T, const double Zbar,
                            const double ln_min, const double ln_max)
  {
    if (!(c.e2 > 0.0) || !(c.m_e > 0.0) || !(c.k_B > 0.0) || !(c.m_atom > 0.0))
      return 0.0;
    const double n_e = electron_density(c, rho, Zbar);
    if (!(n_e > 0.0) || !(T > 0.0))
      return 0.0;
    const double lambda_D = std::sqrt(c.k_B * T / (4.0 * plasma_pi * n_e * c.e2));
    const double b_cl     = Zbar * c.e2 / (c.k_B * T);
    const double b_q      = c.hbar / std::sqrt(2.0 * c.m_e * c.k_B * T);
    const double lnL      = std::log(lambda_D / std::max(b_cl, b_q));
    if (!(lnL == lnL)) // NaN
      return 0.0;
    return std::min(std::max(lnL, ln_min), ln_max);
  }
} // namespace radhydro

#endif
