/* ---------------------------------------------------------------------
 *
 * coupling/units.h: the unit layer of the coupled driver.
 *
 * A preset file (coupling/units/<preset>.cfg) contains the FOUR base
 * units of the code system and nothing else:
 *
 *   L0_cm      length      [cm]
 *   t0_s       time        [s]
 *   rho0_gcm3  density     [g/cm^3]
 *   T0_eV      temperature [eV]
 *
 * Every other scale is derived from these four (and from exact physical
 * constants) by the functions below; no derived constant is ever read from
 * a file or typed in by hand. The driver writes what it derived into
 * coupling/units/<preset>.derived (key = value) so that the Python side
 * can cross check it.
 *
 * ---------------------------------------------------------------------
 * One power scale (read this before converting a budget)
 * ---------------------------------------------------------------------
 * The transport solver is STEADY (one quasi-static solve per fluid step):
 * its equation s . grad I + kappa I = q carries no c and no time
 * derivative, so the unit of the intensity is a free choice. This driver
 * chooses the FLUID power scale, i.e. the flux unit is u0 * v0 and
 *
 *   I_code = I_phys / (u0 * v0),   B_code = B_phys / (u0 * v0).
 *
 * That is the only choice for which all three couplings are consistent
 * with the fluid, which works in the units v0 = L0 / t0:
 *
 *   1. the net power density of the solver
 *        q_net = kappa_a (int I dOmega - 4 pi B)
 *      is directly a power density of the fluid (u0 / t0), which is how
 *      coupling::RadiationCell::q is used;
 *   2. the radiation force kappa_ext F / c_light is a force density of the
 *      fluid with c_light = c_code = c_light / v0 (what the driver passes);
 *   3. the Fleck-Cummings factor
 *        f = 1 / (1 + 4 pi kappa_a dt (dB/dT) / (rho c_v))
 *      is dimensionless with the FLUID dt: kappa_a [1/L0] * dt [t0] *
 *      dB/dT [u0 v0 / T] / (rho c_v [u0 / T]) = t0 v0 / L0 = 1. With the
 *      c = 1 (energy density) convention the same expression would be
 *      t0 / L0 = 1 / v0, i.e. dimensionally wrong.
 *
 * Consequently every radiation power / flux / q of the solver converts
 * with the fluid power scale
 *
 *   P0_fluid = u0 * v0 * L0^2      (energy / t0)
 *
 * and the stefan of the gray model is
 *
 *   stefan_code = sigma_SB (K_per_eV T0)^4 / (u0 v0).
 *
 * The price: int I dOmega is NOT the radiation energy density in code
 * units but c_code times it (u_code = c_code * u_phys / u0), so every
 * energy density diagnostic of the radiation field has to divide by
 * c_code. The escaping POWER needs no such factor: F_code * L0^2 *
 * P0_fluid is the physical power.
 *
 * ---------------------------------------------------------------------
 */
#ifndef coupling_units_h
#define coupling_units_h

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace coupling
{
  // Exact SI definitions in cgs, plus the constant the transport solver
  // already uses (k_B in eV/K), so that the derived temperature
  // conversion is the one of rte_material_grid.h.
  namespace units_constants
  {
    constexpr double c_light_cgs  = 2.99792458e10;     // cm / s
    constexpr double k_B_cgs      = 1.380649e-16;      // erg / K
    constexpr double N_A          = 6.02214076e23;     // 1 / mol
    constexpr double m_u_cgs      = 1.66053906660e-24; // g
    constexpr double sigma_SB_cgs = 5.670374419e-5;    // erg cm^-2 s^-1 K^-4
    constexpr double k_B_eV_per_K = 8.617333262e-5;    // eV / K
    constexpr double erg_per_J    = 1.0e7;             // erg / J
    // derived from the above
    constexpr double K_per_eV  = 1.0 / k_B_eV_per_K;              // K per eV
    constexpr double a_rad_cgs = 4.0 * sigma_SB_cgs / c_light_cgs; // erg cm^-3 K^-4
    constexpr double R_gas_cgs = k_B_cgs * N_A;                   // erg / (mol K)
    // The CGS / eV set of radhydro/plasma.h (PlasmaConstants), which the
    // laser deposition and the electron heat conduction use. A run in other
    // units has to overwrite PlasmaConstants with the code values derived
    // from them (see UnitSystem::plasma_* below).
    constexpr double e2_gauss_cgs = 2.30707755e-19;    // e^2 (Gaussian): erg cm
    constexpr double m_e_cgs      = 9.1093837015e-28;  // g
    constexpr double k_B_eV_cgs   = 1.602176634e-12;   // erg / eV
    constexpr double hbar_cgs     = 1.054571817e-27;   // erg s
    constexpr double m_atom_cgs   = 1.6605390666e-24;  // g (as in plasma.h)
    constexpr double um_cgs       = 1.0e-4;            // cm
  } // namespace units_constants


  // The unit system of one preset: the four base units and everything
  // derived from them. All conversions are X_code = X_phys / scale(X).
  class UnitSystem
  {
  public:
    UnitSystem() = default;
    UnitSystem(const double L0_cm, const double t0_s, const double rho0_gcm3,
               const double T0_eV)
      : L0(L0_cm)
      , t0(t0_s)
      , rho0(rho0_gcm3)
      , T0(T0_eV)
    {
      if (!(L0 > 0.0) || !(t0 > 0.0) || !(rho0 > 0.0) || !(T0 > 0.0))
        throw std::runtime_error("coupling::UnitSystem: the four base units must be positive");
    }

    // ---- the four base units: the only inputs ----
    double L0   = 1.0; // length      [cm]
    double t0   = 1.0; // time        [s]
    double rho0 = 1.0; // density     [g/cm^3]
    double T0   = 1.0; // temperature [eV]

    // ---- derived scales ----
    double v0() const // velocity [cm/s]
    {
      return L0 / t0;
    }
    double u0() const // energy density, pressure [erg/cm^3]
    {
      return rho0 * v0() * v0();
    }
    double e0() const // specific energy [erg/g]
    {
      return v0() * v0();
    }
    double E0() const // energy [erg]
    {
      return u0() * L0 * L0 * L0;
    }
    // the power scale of the fluid sector [erg/s]
    double P0_fluid() const
    {
      return u0() * v0() * L0 * L0;
    }
    // The radiation sector uses the fluid power scale (see the header):
    // there is no separate radiation power scale in this driver.
    // the speed of light in code units
    double c_code() const
    {
      return units_constants::c_light_cgs / v0();
    }
    // The Stefan-Boltzmann constant of the gray model in code units. The
    // model is B(T) = stefan T^4 / pi, the frequency integrated Planck
    // INTENSITY, and with the flux unit u0 * v0 (see the header) it is
    //   stefan_code = sigma_SB (K_per_eV T0)^4 / (u0 v0),
    // so that the emission 4 pi kappa_a B is a power density of the fluid.
    // The c = 1 (energy density) value a (K_per_eV T0)^4 / (4 u0) is smaller
    // by exactly c_code and must NOT be used with this coupling.
    double stefan_code() const
    {
      const double kT = units_constants::K_per_eV * T0;
      return units_constants::sigma_SB_cgs * kT * kT * kT * kT / (u0() * v0());
    }
    // the same, for the c = 1 (energy density) convention: the value the
    // solver would need if the coupling used u_code = u_phys / u0
    double stefan_code_c1() const
    {
      const double kT = units_constants::K_per_eV * T0;
      return units_constants::a_rad_cgs * kT * kT * kT * kT / (4.0 * u0());
    }

    // ---- physical -> code ----
    double length_to_code(const double cm) const
    {
      return cm / L0;
    }
    double rho_to_code(const double gcm3) const
    {
      return gcm3 / rho0;
    }
    double T_to_code(const double eV) const
    {
      return eV / T0;
    }
    // The gray model is kappa_a = kappa0 rho^a T^-b with kappa_a in
    // 1/length, rho in the density unit and T in the temperature unit, so
    // that kappa_a,code = kappa0_code rho_code^a T_code^-b with
    //   kappa0_code = kappa0_phys * rho0^a * T0^-b * L0
    // and sigma_s = sigma0 rho:
    //   sigma0_code = sigma0_phys * rho0 * L0.
    // kappa0_phys / sigma0_phys are the coefficients of the SAME formula
    // evaluated in physical units (kappa_a in cm^-1, rho in g/cm^3, T in
    // eV); a mass opacity in cm^2/g has to be multiplied by rho first (or
    // used with a -> a + 1).
    double kappa0_to_code(const double kappa0_phys, const double a, const double b) const
    {
      return kappa0_phys * std::pow(rho0, a) * std::pow(T0, -b) * L0;
    }
    double sigma0_to_code(const double sigma0_phys) const
    {
      return sigma0_phys * rho0 * L0;
    }
    // The ideal gas constant: e_phys = R_phys T_K, T_K = K_per_eV T_eV, and
    // in code units e_code = e_phys / e0, T_code = T_eV / T0, so that
    //   R_code = R_phys * K_per_eV * T0 / e0   (R_phys in erg/(g K)).
    double gas_constant_to_code(const double R_erg_g_K) const
    {
      return R_erg_g_K * units_constants::K_per_eV * T0 / e0();
    }
    // R_phys of an ideal gas of the species (A [g/mol], Zbar):
    //   R = (Zbar + 1) k_B / (A m_u).
    static double gas_constant_phys(const double A_g_mol, const double Zbar)
    {
      if (!(A_g_mol > 0.0))
        throw std::runtime_error("coupling::UnitSystem: the atomic mass A must be positive");
      return (Zbar + 1.0) * units_constants::R_gas_cgs / A_g_mol;
    }

    // ---- the plasma microphysics (radhydro::PlasmaConstants) ----
    // PlasmaConstants is unit agnostic and its defaults are the CGS / eV
    // set; a run in the units of a preset has to overwrite every entry with
    // the code value derived from the four base units. The unit of every
    // entry follows from how it is used:
    //   n = rho / m_atom          -> the mass unit is rho0 * L0^3 (a mass,
    //                                not a density), so that n is 1 / L0^3.
    //                                plasma_m_atom_code() is the code mass of
    //                                ONE ATOMIC MASS UNIT: the caller
    //                                multiplies it by A (the atomic mass of
    //                                the species) to get the mass of one atom.
    //   e2 = energy * length       -> E0 * L0 = u0 * L0^4
    //   k_B = energy / temperature -> E0 / T0
    //   hbar = energy * time       -> E0 * t0
    //   c_light, um                -> v0, L0
    // With these the critical density pi m_e c^2 / (e^2 lambda^2) and the
    // number densities rho / m_atom are both in 1 / L0^3.
    double plasma_e2_code() const
    {
      return units_constants::e2_gauss_cgs / (E0() * L0);
    }
    double plasma_m_e_code() const
    {
      return units_constants::m_e_cgs / (rho0 * L0 * L0 * L0);
    }
    // the code mass of one ATOMIC MASS UNIT (multiply by A for one atom)
    double plasma_m_atom_code() const
    {
      return units_constants::m_atom_cgs / (rho0 * L0 * L0 * L0);
    }
    double plasma_k_B_code() const
    {
      return units_constants::k_B_eV_cgs * T0 / E0();
    }
    double plasma_hbar_code() const
    {
      return units_constants::hbar_cgs / (E0() * t0);
    }
    double plasma_um_code() const
    {
      return units_constants::um_cgs / L0;
    }
    // The laser intensity enters the FLUID sector (the deposition is a fluid
    // energy source), so it converts with the fluid power scale:
    //   I_code = I_phys / (u0 * v0),  I_phys in erg/(cm^2 s) = W/cm^2 * 1e7.
    double intensity_Wcm2_to_code(const double I_Wcm2) const
    {
      return I_Wcm2 * units_constants::erg_per_J / (u0() * v0());
    }

    // ---- code -> physical ----
    double energy_to_erg(const double code) const
    {
      return code * E0();
    }
    double energy_to_J(const double code) const
    {
      return energy_to_erg(code) / units_constants::erg_per_J;
    }
    double power_fluid_to_erg_s(const double code) const
    {
      return code * P0_fluid();
    }
    // the radiation sector converts with the fluid power scale (header)
    double power_fluid_to_W(const double code) const
    {
      return power_fluid_to_erg_s(code) / units_constants::erg_per_J;
    }
    // the radiation ENERGY DENSITY diagnostic of the solver is c_code times
    // the physical one in code units
    double radiation_energy_density_to_code(const double u_code) const
    {
      return u_code / c_code();
    }
  };


  // Read a preset file. Only the four base units are accepted: a preset
  // that carries a derived constant would break the contract that both
  // sides derive the same numbers from the same four inputs.
  inline UnitSystem load_preset(const std::string &path)
  {
    std::ifstream in(path.c_str());
    if (!in)
      throw std::runtime_error("coupling::load_preset: cannot open " + path);
    double      L0 = 0.0, t0 = 0.0, rho0 = 0.0, T0 = 0.0;
    bool        have[4] = {false, false, false, false};
    std::string line;
    while (std::getline(in, line))
      {
        const auto hash = line.find('#');
        if (hash != std::string::npos)
          line.erase(hash);
        std::istringstream ls(line);
        std::string        key;
        if (!(ls >> key))
          continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos)
          continue;
        std::istringstream vs(line.substr(eq + 1));
        double             v = 0.0;
        if (!(vs >> v))
          throw std::runtime_error("coupling::load_preset: " + path + ": the value of " + key +
                                   " is not a number");
        if (key == "L0_cm")
          {
            L0      = v;
            have[0] = true;
          }
        else if (key == "t0_s")
          {
            t0      = v;
            have[1] = true;
          }
        else if (key == "rho0_gcm3")
          {
            rho0    = v;
            have[2] = true;
          }
        else if (key == "T0_eV")
          {
            T0      = v;
            have[3] = true;
          }
        else
          throw std::runtime_error(
            "coupling::load_preset: " + path +
            ": a preset defines the four base units only (L0_cm, t0_s, rho0_gcm3, T0_eV); "
            "found the key " + key);
      }
    if (!have[0] || !have[1] || !have[2] || !have[3])
      throw std::runtime_error("coupling::load_preset: " + path +
                               ": L0_cm, t0_s, rho0_gcm3 and T0_eV are all required");
    return UnitSystem(L0, t0, rho0, T0);
  }


  // Write what was derived from the four base units, as key = value, for
  // the cross check of the Python side. The extra list carries the run
  // specific material conversions (they are not part of the preset).
  inline void write_derived(const std::string &path, const std::string &preset,
                            const UnitSystem &u,
                            const std::vector<std::pair<std::string, double>> &extra)
  {
    std::ofstream out(path.c_str());
    if (!out)
      throw std::runtime_error("coupling::write_derived: cannot open " + path);
    out.precision(17);
    out << "# derived by radhydro_transport from coupling/units/" << preset << ".cfg\n"
        << "# every value below is a function of the four base units only\n"
        << "preset = " << preset << "\n"
        << "L0_cm = " << u.L0 << "\n"
        << "t0_s = " << u.t0 << "\n"
        << "rho0_gcm3 = " << u.rho0 << "\n"
        << "T0_eV = " << u.T0 << "\n"
        << "v0_cm_s = " << u.v0() << "\n"
        << "u0_erg_cm3 = " << u.u0() << "\n"
        << "e0_erg_g = " << u.e0() << "\n"
        << "E0_erg = " << u.E0() << "\n"
        << "P0_fluid_erg_s = " << u.P0_fluid() << "\n"
        << "stefan_code_c1 = " << u.stefan_code_c1() << "\n"
        << "c_code = " << u.c_code() << "\n"
        << "K_per_eV = " << units_constants::K_per_eV << "\n"
        << "a_rad_erg_cm3_K4 = " << units_constants::a_rad_cgs << "\n"
        << "sigma_SB_erg_cm2_s_K4 = " << units_constants::sigma_SB_cgs << "\n"
        << "c_light_cm_s = " << units_constants::c_light_cgs << "\n"
        << "R_gas_erg_mol_K = " << units_constants::R_gas_cgs << "\n"
        << "erg_per_J = " << units_constants::erg_per_J << "\n"
        << "stefan_code = " << u.stefan_code() << "\n"
        << "plasma_e2_code = " << u.plasma_e2_code() << "\n"
        << "plasma_m_e_code = " << u.plasma_m_e_code() << "\n"
        << "plasma_m_atom_code = " << u.plasma_m_atom_code() << "\n"
        << "plasma_k_B_code = " << u.plasma_k_B_code() << "\n"
        << "plasma_hbar_code = " << u.plasma_hbar_code() << "\n"
        << "plasma_um_code = " << u.plasma_um_code() << "\n"
        << "intensity_Wcm2_to_code_factor = " << u.intensity_Wcm2_to_code(1.0) << "\n";
    if (!extra.empty())
      {
        out << "# run specific material conversions (not part of the preset)\n";
        for (const auto &e : extra)
          out << e.first << " = " << e.second << "\n";
      }
  }
} // namespace coupling

#endif
