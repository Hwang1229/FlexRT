/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: volumetric laser energy deposition.
 *
 * Geometry: the beam enters at the top of the domain (z = z_top) and
 * travels along -z. Version 1 does NOT trace rays: the deposition is
 * marched column by column along z, every cell uses its own inverse
 * bremsstrahlung coefficient and there is no refraction, no reflection and
 * no ponderomotive effect.
 *
 * Absorption: Kramers inverse bremsstrahlung in code units,
 *
 *   alpha_IB = K0 e^6 lambda^2 Zbar^2 n_e n_i lnLambda
 *              / (c^3 (m_e k_B)^{3/2} T^{3/2} sqrt(1 - n_e / n_c))
 *   K0       = 4 / (3 (2 pi)^{3/2})
 *   n_c      = m_e omega^2 / (4 pi e^2),  omega = 2 pi c / lambda
 *
 * i.e. alpha_IB ~ n_e n_i Zbar^2 T^{-3/2} lnLambda with the stimulated
 * emission factor (1 - n_e / n_c)^{-1/2}. The factor is clamped at
 * n_e / n_c = nc_ratio_max.
 *
 * Critical surface: a cell with n_e >= n_c does not absorb (alpha_IB = 0),
 * so the deposition stops at the critical surface. The beam is not
 * reflected; the power that reaches the critical surface is lost and is
 * reported as P_incident - P_absorbed.
 *
 * The cell value is the exact cell average of alpha * I over the cell
 * thickness (I decays exponentially inside the cell), so the column sum
 * telescopes: sum_cells q dz = I_0 (1 - exp(-tau)).
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_laser_h
#define radhydro_laser_h

#include <coupling/exchange.h>

#include <radhydro/plasma.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace radhydro
{
  // Named wavelengths (micrometres). Any other value can be set directly.
  constexpr double wavelength_CO2_um = 10.6;  // CO2
  constexpr double wavelength_Nd_um = 1.064; // Nd:glass / Nd:YAG
  constexpr double wavelength_188_um = 1.88;

  enum class LaserEnvelope
  {
    gaussian, // exp(-4 ln2 (t - t_centre)^2 / pulse_width^2), pulse_width = FWHM
    flat_top, // 1 on [t_centre, t_centre + pulse_width], cosine edges of rise_time
    table     // linear interpolation of (table_t, table_f), 0 outside the table
  };

  struct LaserParameters
  {
    bool   enabled = false;   // master switch
    double wavelength_um = wavelength_CO2_um;
    double intensity = 0.0;   // peak intensity at the entry plane (code power / area)
    // spot: gaussian with 1/e intensity radius spot_radius, or a flat top of
    // that radius; spot_radius <= 0: uniform over the whole radial range
    double spot_radius = 0.0;
    bool   gaussian_spot = true;
    double spot_centre = 0.0; // radius of the beam axis
    // time envelope
    LaserEnvelope envelope = LaserEnvelope::gaussian;
    double t_centre = 0.0;    // centre of the gaussian / start of the flat top
    double pulse_width = 0.0; // FWHM of the gaussian / duration of the flat top;
                              // <= 0: constant in time
    double rise_time = 0.0;   // flat top only: length of the cosine edges
    std::vector<double> table_t, table_f; // envelope == table
    // physics
    bool   attenuate = true;          // false: optically thin (no column attenuation)
    bool   stimulated_emission = true; // (1 - n_e / n_c)^{-1/2}
    double ln_lambda_min = 2.0;
    double ln_lambda_max = 20.0;
    double nc_ratio_max = 0.999;      // clamp of n_e / n_c in the stimulated emission factor
    double z_top = std::numeric_limits<double>::infinity(); // entry plane; infinite: top of the domain
  };


  class LaserModel
  {
  public:
    LaserModel() = default;

    LaserModel(const LaserParameters &p, const PlasmaConstants &c)
      : p_(p)
      , c_(c)
    {
      if (!(p_.wavelength_um > 0.0))
        throw std::runtime_error("radhydro: the laser wavelength must be positive");
      if (!(c_.um > 0.0))
        throw std::runtime_error("radhydro: PlasmaConstants::um must be positive");
      if (!(p_.ln_lambda_max >= p_.ln_lambda_min))
        throw std::runtime_error("radhydro: ln_lambda_max < ln_lambda_min");
      if (p_.envelope == LaserEnvelope::table && (p_.table_t.empty() || p_.table_t.size() != p_.table_f.size()))
        throw std::runtime_error("radhydro: the laser table needs table_t and table_f of equal length");
      lambda_ = p_.wavelength_um * c_.um;
      nc_     = radhydro::critical_density(c_, lambda_);
      // alpha_IB = ib_prefactor * Zbar^2 n_e n_i lnLambda T^{-3/2}
      ib_prefactor_ = 4.0 / (3.0 * std::pow(2.0 * plasma_pi, 1.5)) * c_.e2 * c_.e2 * c_.e2 * lambda_ * lambda_ /
                      (c_.c_light * c_.c_light * c_.c_light * std::pow(c_.m_e * c_.k_B, 1.5));
    }

    const LaserParameters &parameters() const
    {
      return p_;
    }
    const PlasmaConstants &constants() const
    {
      return c_;
    }
    bool enabled() const
    {
      return p_.enabled;
    }
    // wavelength in code units
    double wavelength() const
    {
      return lambda_;
    }
    // critical density of the wavelength (code density)
    double critical_density() const
    {
      return nc_;
    }

    // time envelope, peak value 1
    double envelope(const double t) const
    {
      switch (p_.envelope)
      {
        case LaserEnvelope::gaussian:
          {
            if (!(p_.pulse_width > 0.0))
              return 1.0;
            const double x = (t - p_.t_centre) / p_.pulse_width;
            return std::exp(-4.0 * std::log(2.0) * x * x);
          }
        case LaserEnvelope::flat_top:
          {
            const double a = t - p_.t_centre;
            if (!(p_.pulse_width > 0.0))
              return 1.0;
            if (a < 0.0 || a > p_.pulse_width)
              return 0.0;
            if (!(p_.rise_time > 0.0))
              return 1.0;
            if (a < p_.rise_time)
              return 0.5 * (1.0 - std::cos(plasma_pi * a / p_.rise_time));
            if (a > p_.pulse_width - p_.rise_time)
              return 0.5 * (1.0 - std::cos(plasma_pi * (p_.pulse_width - a) / p_.rise_time));
            return 1.0;
          }
        case LaserEnvelope::table:
          {
            const std::vector<double> &tt = p_.table_t, &ff = p_.table_f;
            if (t <= tt.front())
              return t == tt.front() ? ff.front() : 0.0;
            if (t >= tt.back())
              return t == tt.back() ? ff.back() : 0.0;
            std::size_t k = 0;
            while (k + 2 < tt.size() && tt[k + 1] < t)
              ++k;
            const double s = (t - tt[k]) / (tt[k + 1] - tt[k]);
            return ff[k] + s * (ff[k + 1] - ff[k]);
          }
      }
      return 0.0;
    }

    // radial profile, 1 on the axis
    double beam_profile(const double r) const
    {
      if (!(p_.spot_radius > 0.0))
        return 1.0;
      const double d = std::abs(r - p_.spot_centre);
      if (!p_.gaussian_spot)
        return d <= p_.spot_radius ? 1.0 : 0.0;
      const double x = d / p_.spot_radius;
      return std::exp(-x * x);
    }

    // intensity entering at the plane z = z_top (only the radius matters)
    double intensity_incident(const std::array<double, 2> &x, const double t) const
    {
      return p_.intensity * envelope(t) * beam_profile(x[0]);
    }

    // free electron density of a state
    double electron_density(const double rho, const double Zbar) const
    {
      return radhydro::electron_density(c_, rho, Zbar);
    }

    // clamped Coulomb logarithm of a state
    double coulomb_log(const double rho, const double T, const double Zbar) const
    {
      return radhydro::coulomb_log(c_, rho, T, Zbar, p_.ln_lambda_min, p_.ln_lambda_max);
    }

    // inverse bremsstrahlung absorption coefficient (1 / code length);
    // 0 above the critical density
    double alpha_IB(const double rho, const double T, const double Zbar) const
    {
      if (!(rho > 0.0) || !(T > 0.0) || !(Zbar > 0.0))
        return 0.0;
      const double n_i = ion_density(c_, rho);
      const double n_e = Zbar * n_i;
      if (!(nc_ > 0.0) || !(n_e < nc_)) // critical surface: no deposition
        return 0.0;
      const double lnL = coulomb_log(rho, T, Zbar);
      if (!(lnL > 0.0))
        return 0.0;
      double a = ib_prefactor_ * Zbar * Zbar * n_e * n_i * lnL / std::pow(T, 1.5);
      if (p_.stimulated_emission)
        a /= std::sqrt(1.0 - std::min(n_e / nc_, p_.nc_ratio_max));
      return a;
    }

    // Local power density of a cell, WITHOUT the attenuation of the column
    // above it: q = alpha_IB * I_incident(x, t).
    double q_L(const std::array<double, 2> &x, const double t, const double rho, const double T,
               const double Zbar) const
    {
      return alpha_IB(rho, T, Zbar) * intensity_incident(x, t);
    }

    // Power density of a cell of thickness dz whose column has the optical
    // depth tau_above between the entry plane and the top of the cell: the
    // exact cell average of alpha * I over dz.
    double q_L(const std::array<double, 2> &x, const double t, const double tau_above, const double dz,
               const double rho, const double T, const double Zbar) const
    {
      const double a = alpha_IB(rho, T, Zbar);
      if (!(a > 0.0) || !(dz > 0.0))
        return 0.0;
      const double I = intensity_incident(x, t);
      if (!p_.attenuate)
        return a * I;
      return I * std::exp(-tau_above) * (1.0 - std::exp(-a * dz)) / dz;
    }

    // Result of one deposition on a uniform grid.
    struct Deposit
    {
      std::vector<double> q;   // power density of every cell, flat index order
      std::vector<double> tau; // optical depth between the entry plane and the cell centre
      double P_incident = 0.0; // physical units (the 2 pi of the axisymmetric case included)
      double P_absorbed = 0.0;
      double tau_total_max = 0.0; // largest optical depth of a column
      std::size_t n_critical = 0; // cells at or above the critical density
    };

    // March the columns of the grid from the top (largest z) to the bottom.
    // rho, T, Zbar are one value per grid cell in flat index order.
    void deposit(const coupling::Grid &grid, const double t, const std::vector<double> &rho,
                 const std::vector<double> &T, const std::vector<double> &Zbar, Deposit &out) const
    {
      const int         n0 = grid.n0(), n1 = grid.n1();
      const std::size_t nc = grid.size();
      if (rho.size() != nc || T.size() != nc || Zbar.size() != nc)
        throw std::runtime_error("radhydro: LaserModel::deposit: wrong number of cells");
      out.q.assign(nc, 0.0);
      out.tau.assign(nc, 0.0);
      out.P_incident = 0.0;
      out.P_absorbed = 0.0;
      out.tau_total_max = 0.0;
      out.n_critical = 0;
      if (!p_.enabled || !(p_.intensity > 0.0))
        return;

      // the highest row that lies completely below the entry plane
      const double z_lo = grid.get_brick().lo[1], z_hi = grid.get_brick().hi[1];
      int          j0 = n1 - 1;
      if (p_.z_top < z_hi)
      {
        j0 = -1;
        const double scale = std::max(std::abs(z_hi - z_lo), 1e-300);
        for (int j = n1 - 1; j >= 0; --j)
          if (grid.lo_corner(0, j)[1] >= p_.z_top - 1e-12 * scale)
          {
            j0 = j;
            break;
          }
      }
      const double dz = grid.h(1);

      for (int i = 0; i < n0; ++i)
      {
        const double r = grid.center(i, 0)[0];
        const double z_entry = j0 >= 0 ? grid.hi_corner(i, j0)[1] : z_hi;
        const double I0 = intensity_incident({{r, z_entry}}, t);
        // cross section of the column (2 pi r dr, or dr)
        const double area = grid.physical_volume(i, j0 >= 0 ? j0 : 0) / dz;
        out.P_incident += I0 * area;
        if (j0 < 0)
          continue;

        double I = I0, tau = 0.0;
        for (int j = j0; j >= 0; --j)
        {
          const std::size_t c = grid.index(i, j);
          const double      a = alpha_IB(rho[c], T[c], Zbar[c]);
          if (!(a > 0.0))
          {
            out.tau[c] = tau;
            if (nc_ > 0.0 && electron_density(rho[c], Zbar[c]) >= nc_)
              ++out.n_critical;
            continue;
          }
          const double dtau = a * dz;
          if (p_.attenuate)
          {
            out.q[c]   = I * (1.0 - std::exp(-dtau)) / dz;
            out.tau[c] = tau + 0.5 * dtau;
            tau += dtau;
            I *= std::exp(-dtau);
          }
          else
          {
            out.q[c]   = I0 * a;
            out.tau[c] = 0.0;
          }
          out.P_absorbed += out.q[c] * grid.physical_volume(i, j);
        }
        out.tau_total_max = std::max(out.tau_total_max, tau);
      }
    }

  private:
    LaserParameters p_;
    PlasmaConstants c_;
    double          lambda_ = 0.0, nc_ = 0.0, ib_prefactor_ = 0.0;
  };
} // namespace radhydro

#endif
