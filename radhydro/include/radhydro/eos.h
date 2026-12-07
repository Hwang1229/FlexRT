/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: equation of state.
 *
 * The solver only talks to the EOS through this interface, so that a
 * tabulated EOS (e.g. Sn) can be plugged in later without touching the
 * discretization: everything the scheme needs is pressure(rho, e),
 * internal_energy(rho, p) and sound_speed(rho, p). Temperature is optional
 * (has_temperature() == false means "not available").
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_eos_h
#define radhydro_eos_h

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace radhydro
{
  class EquationOfState
  {
  public:
    virtual ~EquationOfState() = default;

    virtual std::string name() const = 0;

    // pressure from density and specific internal energy
    virtual double pressure(const double rho, const double e) const = 0;
    // specific internal energy from density and pressure
    virtual double internal_energy(const double rho, const double p) const = 0;
    // adiabatic sound speed
    virtual double sound_speed(const double rho, const double p) const = 0;

    // specific heat at constant volume (per unit mass); 0 if unknown
    virtual double specific_heat(const double /*rho*/, const double /*p*/) const
    {
      return 0.0;
    }

    // mean ion charge of a state (0 if unknown). An EOS with ionization
    // overrides this; export_material() then fills MaterialCell::Z with it
    // instead of the constant FluidSolver::ion_charge().
    virtual bool has_ion_charge() const
    {
      return false;
    }
    virtual double ion_charge(const double /*rho*/, const double /*p*/) const
    {
      return 0.0;
    }

    virtual bool has_temperature() const
    {
      return false;
    }
    virtual double temperature(const double /*rho*/, const double /*p*/) const
    {
      return 0.0;
    }
  };


  // p = (gamma - 1) rho e
  class IdealGas : public EquationOfState
  {
  public:
    explicit IdealGas(const double gamma = 1.4, const double gas_constant = 1.0)
      : gamma_(gamma)
      , R_(gas_constant)
    {}

    std::string name() const override
    {
      return "ideal gas (gamma = " + std::to_string(gamma_) + ")";
    }
    double pressure(const double rho, const double e) const override
    {
      return (gamma_ - 1.0) * rho * e;
    }
    double internal_energy(const double rho, const double p) const override
    {
      return p / ((gamma_ - 1.0) * rho);
    }
    double sound_speed(const double rho, const double p) const override
    {
      return std::sqrt(gamma_ * p / rho);
    }
    double specific_heat(const double /*rho*/, const double /*p*/) const override
    {
      return R_ / (gamma_ - 1.0);
    }
    bool has_temperature() const override
    {
      return true;
    }
    double temperature(const double rho, const double p) const override
    {
      return p / (rho * R_);
    }

    double gamma() const
    {
      return gamma_;
    }

  private:
    double gamma_, R_;
  };


  // ------------------------------------------------------------ ionization
  // Smooth average-atom model with ionization. Everything is in code units.
  //
  //   Zbar(rho, T) = Z_nuc S(x),    x = ln(T / T0(rho)) / width
  //   T0(rho)      = T_ref / (1 + rho / rho_ref)^gamma_pi
  //   S(x)         = 1 / (1 + exp(-x))            (logistic)
  //
  //   n_i = rho / m_atom,  n_e = Zbar n_i
  //   p   = (1 + Zbar) n_i k_B T
  //   e   = [ (3/2)(1 + Zbar) k_B T + (I_1 / 3) Zbar^3 ] / m_atom
  //   c_v = d e / d T |_rho                       (analytic, always > 0)
  //   c^2 = (dp/drho)_T + (dp/dT)_rho^2 / (rho^2 c_v)
  //
  // Zbar grows with T (thermal ionization) and with rho (pressure
  // ionization: T0 decreases with the density); it stays in [0, Z_nuc].
  // The ionization energy (I_1 / 3) Zbar^3 is the hydrogenic estimate
  // I(k) = I_1 k^2 summed over the charge states, I_1 being the first
  // ionization potential; the total binding energy of the neutral atom is
  // therefore I_1 Z_nuc^3 / 3.
  //
  // c_v is exactly d e / d T at constant density by construction, so the
  // energy round trip e -> T -> e is exact to the tolerance of the
  // inversion. p and e are modelled independently (ideal pressure of the
  // ions and the free electrons, ionization energy from the sequence
  // above): this is a fitting model, not a thermodynamically complete EOS
  // (the Maxwell relations are not enforced).
  class IonizingGas : public EquationOfState
  {
  public:
    struct Parameters
    {
      double Z_nuc = 1.0;    // atomic number
      double m_atom = 1.0;   // mass of one atom
      double k_B = 1.0;      // energy per temperature unit
      double T_ref = 1.0;    // half ionization temperature at rho -> 0
      double rho_ref = 1.0;  // pressure ionization density
      double gamma_pi = 1.0; // exponent of the pressure ionization shift
      double width = 1.5;   // width of the ionization front in ln T
      double I_1 = 1.0;      // first ionization potential (energy)
    };

    explicit IonizingGas(const Parameters &p)
      : p_(p)
    {
      if (!(p_.Z_nuc > 0.0) || !(p_.m_atom > 0.0) || !(p_.k_B > 0.0) || !(p_.T_ref > 0.0) ||
          !(p_.rho_ref > 0.0) || !(p_.width > 0.0) || !(p_.gamma_pi >= 0.0) || !(p_.I_1 >= 0.0))
        throw std::runtime_error("radhydro: IonizingGas: invalid parameters");
    }

    const Parameters &parameters() const
    {
      return p_;
    }

    // mean ion charge of the state (rho, T)
    double mean_charge(const double rho, const double T) const
    {
      if (!(T > 0.0) || !(rho > 0.0))
        return 0.0;
      return p_.Z_nuc * logistic(x_of(rho, T));
    }
    double dmean_charge_dT(const double rho, const double T) const
    {
      if (!(T > 0.0) || !(rho > 0.0))
        return 0.0;
      const double S = logistic(x_of(rho, T));
      return p_.Z_nuc * S * (1.0 - S) / (p_.width * T);
    }
    double dmean_charge_drho(const double rho, const double T) const
    {
      if (!(T > 0.0) || !(rho > 0.0))
        return 0.0;
      const double S = logistic(x_of(rho, T));
      return p_.Z_nuc * S * (1.0 - S) * p_.gamma_pi / (p_.width * (rho + p_.rho_ref));
    }

    // specific internal energy, pressure and specific heat of (rho, T)
    double e_of_T(const double rho, const double T) const
    {
      const double Z = mean_charge(rho, T);
      return (1.5 * (1.0 + Z) * p_.k_B * T + p_.I_1 * Z * Z * Z / 3.0) / p_.m_atom;
    }
    double p_of_T(const double rho, const double T) const
    {
      if (!(rho > 0.0) || !(T > 0.0))
        return 0.0;
      return (1.0 + mean_charge(rho, T)) * (rho / p_.m_atom) * p_.k_B * T;
    }
    double cv_of_T(const double rho, const double T) const
    {
      const double Z    = mean_charge(rho, T);
      const double dZdT = dmean_charge_dT(rho, T);
      return (1.5 * (1.0 + Z) * p_.k_B + (1.5 * p_.k_B * T + p_.I_1 * Z * Z) * dZdT) / p_.m_atom;
    }
    double dp_dT(const double rho, const double T) const
    {
      if (!(rho > 0.0))
        return 0.0;
      return (rho / p_.m_atom) * p_.k_B * ((1.0 + mean_charge(rho, T)) + T * dmean_charge_dT(rho, T));
    }
    double dp_drho(const double rho, const double T) const
    {
      if (!(rho > 0.0))
        return 0.0;
      return (p_.k_B * T / p_.m_atom) * ((1.0 + mean_charge(rho, T)) + rho * dmean_charge_drho(rho, T));
    }

    // inverse functions (e and p are increasing in T at fixed rho)
    double T_of_e(const double rho, const double e) const
    {
      if (!(e > 0.0))
        return 0.0;
      const double guess = e * p_.m_atom / (1.5 * p_.k_B); // Zbar = 0: an upper bound
      return solve([&](const double T) { return e_of_T(rho, T) - e; },
                   [&](const double T) { return cv_of_T(rho, T); }, guess);
    }
    double T_of_p(const double rho, const double p) const
    {
      if (!(p > 0.0) || !(rho > 0.0))
        return 0.0;
      const double guess = p * p_.m_atom / (rho * p_.k_B); // Zbar = 0: an upper bound
      return solve([&](const double T) { return p_of_T(rho, T) - p; },
                   [&](const double T) { return dp_dT(rho, T); }, guess);
    }

    // ------------------------------------------------- EquationOfState
    std::string name() const override
    {
      return "ionizing gas (Z_nuc = " + std::to_string(p_.Z_nuc) + ", T_ref = " + std::to_string(p_.T_ref) + ")";
    }
    double pressure(const double rho, const double e) const override
    {
      return p_of_T(rho, T_of_e(rho, e));
    }
    double internal_energy(const double rho, const double p) const override
    {
      return e_of_T(rho, T_of_p(rho, p));
    }
    double sound_speed(const double rho, const double p) const override
    {
      if (!(rho > 0.0))
        return 0.0;
      const double T  = T_of_p(rho, p);
      const double cv = cv_of_T(rho, T);
      if (!(cv > 0.0))
        return 0.0;
      const double dpdT = dp_dT(rho, T);
      const double c2   = dp_drho(rho, T) + dpdT * dpdT / (rho * rho * cv);
      return c2 > 0.0 ? std::sqrt(c2) : 0.0;
    }
    double specific_heat(const double rho, const double p) const override
    {
      return cv_of_T(rho, T_of_p(rho, p));
    }
    bool has_temperature() const override
    {
      return true;
    }
    double temperature(const double rho, const double p) const override
    {
      return T_of_p(rho, p);
    }
    bool has_ion_charge() const override
    {
      return true;
    }
    double ion_charge(const double rho, const double p) const override
    {
      return mean_charge(rho, T_of_p(rho, p));
    }

  private:
    static double logistic(const double x)
    {
      return 1.0 / (1.0 + std::exp(-x));
    }
    double x_of(const double rho, const double T) const
    {
      const double T0 = p_.T_ref / std::pow(1.0 + rho / p_.rho_ref, p_.gamma_pi);
      return std::log(T / T0) / p_.width;
    }

    // Newton with a bisection safeguard on a bracket of an increasing f
    template <class F, class DF>
    static double solve(F f, DF df, const double guess)
    {
      double lo = guess, hi = guess;
      for (int it = 0; it < 200 && f(lo) > 0.0; ++it)
      {
        hi = lo;
        lo *= 0.5;
        if (!(lo > 0.0))
          return 0.0;
      }
      for (int it = 0; it < 200 && f(hi) < 0.0; ++it)
      {
        lo = hi;
        hi *= 2.0;
        if (!std::isfinite(hi))
          return hi;
      }
      double T = 0.5 * (lo + hi);
      for (int it = 0; it < 200; ++it)
      {
        const double g = f(T);
        if (g == 0.0)
          return T;
        if (g > 0.0)
          hi = T;
        else
          lo = T;
        double Tn = T - g / df(T);
        if (!(Tn > lo && Tn < hi))
          Tn = 0.5 * (lo + hi);
        if (std::abs(Tn - T) <= 1e-15 * T)
          return Tn;
        T = Tn;
      }
      return T;
    }

    Parameters p_;
  };
} // namespace radhydro

#endif
