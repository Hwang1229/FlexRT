/* ---------------------------------------------------------------------
 *
 * rte/rte_material_grid.h: the material grid of the fluid solver as the
 * coefficients of the transport solver (the coupling layer).
 *
 * The transport solver (examples/phase_space/rte_phase_space.cc) takes its
 * extinction, its scattering coefficient, its volume source and its
 * boundary inflow from this class when it is given a coupling grid. The
 * grid and the record layouts are those of coupling/exchange.h, which is
 * the contract with the fluid solver (radhydro); nothing else is shared.
 *
 * ---------------------------------------------------------------------
 * The gray model
 * ---------------------------------------------------------------------
 * Unknown: the frequency integrated intensity I(x, s), with x = (r, z) in
 * the axisymmetric geometry. In the units of the solver
 *
 *   r xi dI/dr + r mu dI/dz - eta dI/dphi + r kappa I = r q + r (S I),
 *
 * i.e. kappa is the extinction (1/length), q the volume source per unit
 * solid angle and S the scattering operator. The model is
 *
 *   kappa_a(rho, T) = kappa0 rho^a T^-b          (absorption, Kramers type)
 *   sigma_s(rho, T) = sigma0 rho                  (scattering, isotropic)
 *   kappa           = kappa_a + sigma_s          (extinction)
 *   B(T)            = stefan T^4 / pi            (Planck, frequency integrated)
 *
 * and, with these, the coefficients of the solver are
 *
 *   extinction    kappa(x)   = kappa_a + sigma_s  of the coupling cell of x
 *   volume source q(x)       = kappa_a f B(T)     of the coupling cell of x
 *   scattering    sigma(x)   = sigma_s + kappa_a (1 - f)
 *   inflow        g(x, s)    = 0 (vacuum) or B(T) of the cell adjacent to x
 *
 * q is the emission per unit solid angle: the solver integrates
 * int r q v, so that the power emitted per unit volume is
 * int q dOmega = 4 pi kappa_a f B.
 *
 * Self-consistency: in a uniform isothermal medium I = B(T) solves the
 * equation for every f (all transport terms vanish, and
 * kappa B = kappa_a f B + (sigma_s + kappa_a (1 - f)) B), and it solves the
 * discrete problem as well, because the source, the extinction and the
 * scattering of a constant intensity are integrated exactly. With the
 * blackbody inflow the boundary terms of the upwind flux vanish too, so
 * the discrete solution is I = B up to the tolerance of the solver; with
 * a vacuum boundary the boundary layer of the finite domain is physical
 * (I -> B at distances >> 1/kappa from the boundary).
 *
 * ---------------------------------------------------------------------
 * The Fleck-Cummings factor (set_time_step)
 * ---------------------------------------------------------------------
 * The material energy equation is coupled implicitly to the transport
 * equation: with a time step dt, the emission of a cell is linearized in
 * the energy density it receives,
 *
 *   f = 1 / (1 + 4 pi kappa_a dt (dB/dT) / (rho c_v)),
 *   dB/dT = 4 B / T   (gray: B = stefan T^4 / pi),
 *
 * and the coefficients of the solver become
 *
 *   volume source  q   = kappa_a f B                      (per unit solid angle)
 *   scattering     sigma = sigma_s + kappa_a (1 - f)      (isotropic)
 *   extinction     kappa = kappa_a + sigma_s              (unchanged)
 *
 * so that the power the fluid actually receives is
 *
 *   q_net = kappa_a f (u - 4 pi B),   u = int I dOmega,
 *
 * i.e. the exchange is damped by f: f -> 1 is the explicit coupling
 * (dt -> 0, the behaviour of the first version), f -> 0 is the stiff limit
 * (kappa_a dt large: the radiation and the matter barely exchange energy
 * during the step, the radiation field is close to its scattering
 * equilibrium). Integrating the transport equation over the directions,
 *
 *   div F + kappa u = 4 pi kappa_a f B + (sigma_s + kappa_a (1 - f)) u
 *   => div F = - kappa_a f (u - 4 pi B) = -q_net,
 *
 * so the energy balance int q_net dV + (escaping power) = 0 holds for
 * every f, exactly as for f = 1.
 *
 * dt = 0 switches the factor off: f = 1 everywhere and every coefficient
 * is bitwise the one of the first version. c_v comes from
 * coupling::MaterialCell::cv; a cell with rho c_v <= 0 keeps f = 1 and
 * prints one warning per MaterialField (once per rank).
 *
 * ---------------------------------------------------------------------
 * The multi-group model (groups, group_emin, group_emax)
 * ---------------------------------------------------------------------
 * The frequency axis is NOT a fifth dimension of the phase space here:
 * the transport solver solves one group at a time (its 4D phase space,
 * dn = 0), with the coefficients of that group, and the coupling layer
 * accumulates the results over the groups (CouplingTransport::solve()).
 *
 * The model is SYNTHETIC: there is no real opacity table behind it, no
 * Sn data, no line broadening. It is an analytic caricature that has the
 * right structure and the right limits, and it is meant to be replaced by
 * a table later:
 *
 *   groups      G: number of photon energy groups, log-uniform in energy
 *               between group_emin and group_emax (eV). groups = 0 or 1 is
 *               the gray model of the first version (identical numbers).
 *   E_g         group edges, E_g = emin (emax / emin)^(g / G), g = 0 .. G
 *   kappa_a,g   = kappa0 shape_g rho^a T^-b,  shape_g = (E_c / E_g)^shape_exp
 *               with E_g the geometric centre of the group and E_c the
 *               geometric centre of the whole range (shape_exp = 3: a
 *               Kramers type nu^-3). shape_0 = 1 for G = 1.
 *   sigma_s,g   = sigma0 rho (E_c / E_g)^sigma_shape_exp (default 0: the
 *               same scattering in every group)
 *   B_g(T)      = w_g(T) stefan T^4 / pi, with the Planck weights
 *               w_g = int_g b dE / int_{emin}^{emax} b dE,
 *               b(E, T) = E^3 / (exp(E / (k T)) - 1),
 *               computed by a composite Gauss-Legendre rule in log E. The
 *               weights are normalized, so that
 *                 sum_g B_g(T) = stefan T^4 / pi
 *               holds to round-off for every T (the Planck function of the
 *               finite range [emin, emax] is renormalized to the total; a
 *               group outside the range is not represented).
 *   dB_g/dT     = (dw_g/dT) stefan T^4 / pi + w_g 4 stefan T^3 / pi,
 *               used by the Fleck-Cummings factor of the group.
 *   group_kb    k_B in eV per unit temperature (8.617333262e-5 eV/K: T in
 *               Kelvin). It is the only constant that relates the photon
 *               energies of the groups to the temperature of the fluid
 *               solver; change it if the fluid solver works in another
 *               temperature unit.
 *
 * If the whole group range lies so deep in the Wien tail that the shape
 * integrals are not representable (E / (k T) > 1e100), the weights fall
 * back to the Rayleigh-Jeans limit (w_g ~ E_{g+1}^3 - E_g^3, dw_g = 0)
 * instead of producing NaN.
 *
 * The in-band window (inband=<lo>:<hi>, eV; default 90.9:92.8 eV, i.e.
 * 13.5 nm +- 1 %): inband_fraction_group(g) is the fraction of the Planck
 * function of group g that lies inside the window, evaluated at the
 * volume weighted mean temperature of the grid. The escaping power of the
 * window is the sum over the groups of that fraction times the escaping
 * power of the group: the solver only knows group integrated intensities,
 * so this is an estimate that assumes the escaping spectrum of a group has
 * the Planck shape at the mean temperature; it is exact when the window
 * contains whole groups.
 *
 * Fixed group edges (group_edges / inband_group): the log-uniform grid
 * above is not the only choice. group_edges = <e_0>:<e_1>:...:<e_G> (eV,
 * strictly ascending) replaces it by an explicit list of edges; the number
 * of groups is then the number of edges minus one and `groups` is ignored.
 * inband_group = 1 builds that list from the log-uniform grid of `groups`
 * groups by forcing the in-band window [inband_lo, inband_hi] to be exactly
 * one group: the edges inside the window are dropped and the two window
 * edges are inserted (an edge closer than 1e-12 relative to a window edge
 * counts as that edge, so no group is degenerate). The window is then a
 * group of the transport solver: inband_fraction_group() is exactly 1 for
 * that group and exactly 0 for every other one, and the in-band escaping
 * power is a group solve instead of an estimate. The window must lie
 * strictly inside (group_emin, group_emax).
 *
 * ---------------------------------------------------------------------
 * The radiation force (set_light_speed)
 * ---------------------------------------------------------------------
 * The radiation pressure force density handed to the fluid is
 *
 *   force = kappa_ext * F / c_light,   kappa_ext = kappa_a + sigma_s,
 *
 * per unit r-weighted volume, with F the radiation flux of the cell. Units:
 * F = int I s dOmega has the units of I (energy per area and time), kappa
 * 1/length, so force has the units of (energy / volume) / (length / time),
 * i.e. a momentum density per time (a force density) when c_light is the
 * speed of light in the units of the system. The solver works in the units
 * in which the speed of light is 1 (the transport operator is
 * s . grad I + kappa I = q with no 1/c in front of the time derivative:
 * the steady equation carries no c at all), so the default c_light = 1 is
 * consistent with it; set_light_speed(c) makes the conversion explicit if
 * the fluid solver works in units where c != 1.
 *
 * ---------------------------------------------------------------------
 * Units
 * ---------------------------------------------------------------------
 * The model is unit agnostic: kappa in 1/length, rho and T in the units of
 * the fluid solver, stefan the Stefan-Boltzmann constant of that system.
 * In cgs: length cm, rho g/cm^3, T K, stefan = 5.670374419e-5
 * erg cm^-2 s^-1 K^-4, kappa0 in cm^2/g-ish (kappa_a = kappa0 rho^a T^-b),
 * I in erg cm^-2 s^-1 sr^-1, q in erg cm^-3 s^-1 sr^-1.
 *
 * All exchanged quantities are densities per unit r-weighted volume
 * (coupling::Grid::volume()); the factor 2 pi appears only in the
 * diagnostics of the fluid solver.
 *
 * ---------------------------------------------------------------------
 */
#ifndef rte_material_grid_h
#define rte_material_grid_h

#include <coupling/exchange.h>

#include <rte/rte_material_model.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace rte_coupling
{
  inline constexpr double pi_ = 3.14159265358979323846;

  // 8-point Gauss-Legendre rule on [0, 1]
  inline constexpr double gl8_x[8] = {0.019855071751231884, 0.10166676129318663,
                                      0.2372337950418355,  0.4082826787521751,
                                      0.5917173212478249,   0.7627662049581645,
                                      0.8983332387068134,  0.9801449282487681};
  inline constexpr double gl8_w[8] = {0.05061426814518813, 0.11119051722668723,
                                      0.15685332293894364, 0.181341891689181,
                                      0.181341891689181,   0.15685332293894364,
                                      0.11119051722668723, 0.05061426814518813};

  // Fixed group edges: the log-uniform grid of G groups between emin and
  // emax (eV) with the window [lo, hi] forced to be exactly one group. The
  // edges strictly inside the window are dropped and the two window edges
  // are inserted; an edge closer than 1e-12 (relative) to a window edge
  // counts as that edge, so no group is degenerate. The result has G + 1
  // groups when both window edges fall into the same group of the
  // log-uniform grid and at most G + 2 otherwise.
  inline std::vector<double> group_edges_with_inband(const int G, const double emin,
                                                    const double emax, const double lo,
                                                    const double hi)
  {
    if (!(G >= 1) || !(emin > 0.0) || !(emax > emin) || !(lo > emin) || !(hi > lo) ||
        !(hi < emax))
      throw std::runtime_error(
        "rte_coupling: group_edges_with_inband needs G >= 1 and emin < lo < hi < emax");
    std::vector<double> e, out;
    for (int g = 0; g <= G; ++g)
      e.push_back(g == 0 ? emin
                         : (g == G ? emax : emin * std::pow(emax / emin, double(g) / G)));
    for (int g = 0; g <= G; ++g)
      if (e[std::size_t(g)] < lo * (1.0 - 1e-12))
        out.push_back(e[std::size_t(g)]);
    out.push_back(lo);
    out.push_back(hi);
    for (int g = 0; g <= G; ++g)
      if (e[std::size_t(g)] > hi * (1.0 + 1e-12))
        out.push_back(e[std::size_t(g)]);
    return out;
  }


  // ------------------------------------------------------------ the model
  // The gray model of the first version implements the MaterialModel
  // interface of rte_material_model.h: it is the Kirchhoff special case
  // j_g = kappa_a,g B_g, and every formula below is the one of the first
  // version (the interface methods at the end of the struct only call
  // them, in the same order, so that the numbers are bitwise the ones of
  // the gray path).
  struct GrayModel : public MaterialModel
  {
    // kappa_a = kappa0 rho^a T^-b
    double kappa0 = 1.0;
    double a      = 1.0;
    double b      = 0.0;
    // sigma_s = sigma0 rho
    double sigma0 = 0.0;
    // B(T) = stefan T^4 / pi
    double stefan = 1.0;
    // floors: the powers of rho and T are evaluated at these values
    double rho_min = 1e-30;
    double T_min   = 1e-30;

    // ---- the synthetic multi-group extension (see the header comment) ----
    int    groups          = 0;   // 0 or 1: the gray model
    double group_emin      = 1.0; // eV
    double group_emax      = 1e4; // eV
    double shape_exp       = 3.0; // kappa_a,g ~ (E_c / E_g)^shape_exp
    double sigma_shape_exp = 0.0; // sigma_s,g ~ (E_c / E_g)^sigma_shape_exp
    double group_kb        = 8.617333262e-5; // k_B, eV per unit temperature
    // fixed group edges (eV, strictly ascending, G + 1 values). Not empty:
    // they replace the log-uniform grid of `groups` (see the header
    // comment); empty: the log-uniform grid, bitwise the first version.
    std::vector<double> group_edges;

    double kappa_a(const double rho, const double T) const
    {
      const double r = std::max(rho, rho_min), t = std::max(T, T_min);
      return kappa0 * std::pow(r, a) * std::pow(t, -b);
    }
    double sigma_s(const double rho) const
    {
      return sigma0 * std::max(rho, rho_min);
    }
    // the frequency integrated Planck intensity (isotropic)
    double planck(const double T) const
    {
      const double t = std::max(T, T_min);
      return stefan * t * t * t * t / pi_;
    }
    // dB/dT of the frequency integrated Planck intensity
    double dplanck(const double T) const
    {
      const double t = std::max(T, T_min);
      return 4.0 * stefan * t * t * t / pi_;
    }

    // ------------------------------------------------------ the groups
    // fixed group edges (eV, strictly ascending, at least two values): the
    // number of groups becomes edges.size() - 1 and `groups` is ignored
    void set_group_edges(const std::vector<double> &edges)
    {
      if (edges.size() < 2)
        throw std::runtime_error("rte_coupling: group_edges needs at least two edges");
      for (std::size_t g = 0; g < edges.size(); ++g)
        {
          if (!(edges[g] > 0.0) || !std::isfinite(edges[g]))
            throw std::runtime_error(
              "rte_coupling: the group edges must be positive and finite");
          if (g > 0 && !(edges[g] > edges[g - 1]))
            throw std::runtime_error(
              "rte_coupling: the group edges must be strictly ascending");
        }
      group_edges = edges;
    }
    int n_groups() const override
    {
      if (!group_edges.empty())
        return int(group_edges.size()) - 1;
      return groups <= 1 ? 1 : groups;
    }
    // the photon energy (eV) of the edge g, g = 0 .. G
    double group_edge(const int g) const override
    {
      if (!group_edges.empty())
        return group_edges[std::size_t(g)];
      const int G = n_groups();
      if (G == 1)
        return g == 0 ? group_emin : group_emax;
      return group_emin * std::pow(group_emax / group_emin, double(g) / G);
    }
    // the geometric centre of the whole group range (eV): the reference
    // energy of the spectral shapes below
    double range_centre() const
    {
      if (!group_edges.empty())
        return std::sqrt(group_edges.front() * group_edges.back());
      return std::sqrt(group_emin * group_emax);
    }
    // the geometric centre of the group (eV)
    double group_energy(const int g) const
    {
      return std::sqrt(group_edge(g) * group_edge(g + 1));
    }
    // the shape of the absorption coefficient of the group
    double group_shape(const int g) const
    {
      if (n_groups() == 1)
        return 1.0;
      const double Ec = range_centre();
      return std::pow(Ec / group_energy(g), shape_exp);
    }
    // the shape of the scattering coefficient of the group
    double sigma_shape(const int g) const
    {
      if (n_groups() == 1 || sigma_shape_exp == 0.0)
        return 1.0;
      const double Ec = range_centre();
      return std::pow(Ec / group_energy(g), sigma_shape_exp);
    }
    double kappa_a_group(const int g, const double rho, const double T) const
    {
      const double r = std::max(rho, rho_min), t = std::max(T, T_min);
      return kappa0 * group_shape(g) * std::pow(r, a) * std::pow(t, -b);
    }
    double sigma_s_group(const int g, const double rho) const
    {
      return sigma_s(rho) * sigma_shape(g);
    }

    // The integrals of the Planck shape b(E, T) = E^3 / (exp(E / k T) - 1)
    // over [Ea, Eb], scaled by exp(x_ref) with x = E / (k T):
    //   G = int b dx   (proportional to int b dE)
    //   H = int (x / T) b / (1 - exp(-x)) dx   (proportional to d/dT int b dE)
    // false if the scaled shape is not representable (overflow).
    bool planck_shape_integrals(const double Ea, const double Eb, const double T,
                                const double x_ref, double &G, double &H) const
    {
      G = 0.0;
      H = 0.0;
      const double t = std::max(T, T_min);
      if (!(Ea > 0.0) || !(Eb > Ea) || !(t > 0.0) || !(group_kb > 0.0))
        return false;
      const double xl = Ea / (group_kb * t), xh = Eb / (group_kb * t);
      if (!(xl > 0.0) || !std::isfinite(xh))
        return false;
      const double ul = std::log(xl), uh = std::log(xh);
      const int    nsub = 16;
      for (int s = 0; s < nsub; ++s)
        {
          const double ua = ul + (uh - ul) * (double(s) / nsub);
          const double ub = ul + (uh - ul) * (double(s + 1) / nsub);
          for (int q = 0; q < 8; ++q)
            {
              const double u = ua + (ub - ua) * gl8_x[q];
              const double x = std::exp(u);
              if (!(x > 0.0) || !std::isfinite(x))
                continue;
              const double den = -std::expm1(-x); // 1 - exp(-x) > 0
              if (!(den > 0.0))
                continue;
              // the scaled shape: x^3 exp(-(x - x_ref)) / (1 - exp(-x))
              const double lg = 3.0 * std::log(x) - (x - x_ref) - std::log(den);
              if (lg > 700.0)
                return false; // overflow of the scaled shape
              if (lg < -700.0)
                continue; // negligible against the reference group
              const double w  = (ub - ua) * gl8_w[q];
              G += w * std::exp(lg + std::log(x)); // dx = x du
              const double lh = lg + 2.0 * std::log(x) - std::log(t) - std::log(den);
              if (lh > 700.0)
                return false;
              if (lh > -700.0)
                H += w * std::exp(lh);
            }
        }
      return std::isfinite(G) && std::isfinite(H);
    }

    // The weights of the groups in the Planck function at T:
    //   w[g]  = B_g / (stefan T^4 / pi),   sum_g w[g] = 1
    //   dw[g] = d w[g] / dT
    void planck_group_weights(const double T, std::vector<double> &w,
                              std::vector<double> &dw) const
    {
      const int G = n_groups();
      w.assign(std::size_t(G), 0.0);
      dw.assign(std::size_t(G), 0.0);
      if (G == 1)
        {
          w[0] = 1.0;
          return;
        }
      const double t    = std::max(T, T_min);
      const double xref = group_edge(0) / (group_kb * t);
      std::vector<double> Gi, Hi;
      Gi.assign(std::size_t(G), 0.0);
      Hi.assign(std::size_t(G), 0.0);
      double S = 0.0, Sh = 0.0;
      bool                ok = true;
      for (int g = 0; g < G && ok; ++g)
        {
          ok = planck_shape_integrals(group_edge(g), group_edge(g + 1), t, xref,
                                      Gi[std::size_t(g)], Hi[std::size_t(g)]);
          S += Gi[std::size_t(g)];
          Sh += Hi[std::size_t(g)];
        }
      if (!ok || !(S > 0.0) || !std::isfinite(S) || !std::isfinite(Sh))
        {
          // the whole range is too deep in the Wien tail for the scaled
          // shape: the Rayleigh-Jeans limit b ~ E^2 (w_g ~ E_{g+1}^3 - E_g^3)
          double tot = 0.0;
          for (int g = 0; g < G; ++g)
            {
              const double e0 = group_edge(g), e1 = group_edge(g + 1);
              w[std::size_t(g)] = e1 * e1 * e1 - e0 * e0 * e0;
              tot += w[std::size_t(g)];
            }
          for (int g = 0; g < G; ++g)
            w[std::size_t(g)] /= tot;
          return; // dw = 0: the relative weights do not depend on T
        }
      for (int g = 0; g < G; ++g)
        {
          w[std::size_t(g)]  = Gi[std::size_t(g)] / S;
          dw[std::size_t(g)] = (Hi[std::size_t(g)] * S - Gi[std::size_t(g)] * Sh) / (S * S);
        }
    }

    // the Planck intensity of the group (per unit solid angle)
    double planck_group(const int g, const double T) const override
    {
      if (n_groups() == 1)
        return planck(T);
      std::vector<double> w, dw;
      planck_group_weights(T, w, dw);
      return w[std::size_t(g)] * planck(T);
    }
    // d B_g / dT (the Fleck-Cummings factor of the group)
    double dplanck_group(const int g, const double T) const
    {
      if (n_groups() == 1)
        return dplanck(T);
      std::vector<double> w, dw;
      planck_group_weights(T, w, dw);
      return dw[std::size_t(g)] * planck(T) + w[std::size_t(g)] * dplanck(T);
    }

    // --------------------------------------- the MaterialModel interface
    // (rte_material_model.h; the formulas are the ones above, in the same
    // order, so that the gray path is bitwise unchanged)
    void coefficients(const int g, const std::size_t, const double rho, const double T,
                      GroupCoefficients &out) const override
    {
      out.kappa_a   = kappa_a_group(g, rho, T);
      out.sigma_s   = sigma_s_group(g, rho);
      // Kirchhoff: j = kappa_a B_g. The temperature derivative is taken at
      // frozen kappa_a (the convention of the Fleck-Cummings factor of the
      // first version), i.e. dj/dT = kappa_a dB_g/dT.
      out.j         = out.kappa_a * planck_group(g, T);
      out.dj_dT     = out.kappa_a * dplanck_group(g, T);
      out.has_dj_dT = true;
    }
    bool kirchhoff() const override
    {
      return true;
    }
    // D = 4 pi kappa_a dt (dB_g/dT) / (rho c_v): the expression of the
    // first version, evaluated in the same order
    bool fleck_cummings_denominator(const int g, const std::size_t, const double rho,
                                    const double T, const double dt, const double rcv,
                                    double &D) const override
    {
      D = 4.0 * pi_ * kappa_a_group(g, rho, T) * dt * dplanck_group(g, T) / rcv;
      return true;
    }
    // the fraction of the Planck function of the group that lies in the
    // window [inband_lo, inband_hi] at the temperature T (the estimate of
    // the first version, see the header comment)
    double inband_fraction(const int g, const double T, const double inband_lo,
                           const double inband_hi) const override
    {
      if (n_groups() == 1 && (inband_lo <= group_emin) && (inband_hi >= group_emax))
        return 1.0;
      const double e0  = group_edge(g), e1 = group_edge(g + 1);
      const double lo  = std::max(inband_lo, e0), hi = std::min(inband_hi, e1);
      if (!(hi > lo))
        return 0.0;
      if (lo <= e0 && hi >= e1)
        return 1.0;
      const double xref = e0 / (group_kb * std::max(T, T_min));
      double       Gg = 0.0, Hg = 0.0, Go = 0.0, Ho = 0.0;
      if (!planck_shape_integrals(e0, e1, T, xref, Gg, Hg) || !(Gg > 0.0))
        return (hi - lo) / (e1 - e0); // not representable: the geometric fraction
      if (!planck_shape_integrals(lo, hi, T, xref, Go, Ho))
        return (hi - lo) / (e1 - e0);
      return std::min(1.0, std::max(0.0, Go / Gg));
    }
    const char * name() const override
    {
      return "gray model";
    }
  };


  // -------------------------------------------------- the material field
  // The coefficients of the transport solver on a coupling grid: one value
  // per coupling cell, located from the point x = (r, z).
  //
  // The transport mesh must be at least as fine as the coupling grid and
  // aligned with it, so that every transport leaf lies inside one coupling
  // cell (checked by the solver, which owns the mesh).
  class MaterialField
  {
  public:
    enum class Boundary
    {
      vacuum,   // nothing comes in (the physical boundary of a source)
      blackbody // the boundary radiates like the adjacent cell: I = B(T)
    };

    explicit MaterialField(const GrayModel &model = GrayModel())
      : model(model)
    {}

    // any other model (a table, an NLTE model): the coefficients of the
    // field come from it through the MaterialModel interface
    explicit MaterialField(std::shared_ptr<MaterialModel> m)
      : mat_model(std::move(m))
    {
      model_changed();
    }

    // the gray model of the first version; this also removes a model
    // installed with set_material_model()
    void set_model(const GrayModel &m)
    {
      model = m;
      mat_model.reset();
      model_changed();
    }
    // a model that is not the gray one: the coefficients of the field are
    // asked from it, group by group and cell by cell
    void set_material_model(std::shared_ptr<MaterialModel> m)
    {
      mat_model = std::move(m);
      model_changed();
    }
    // The gray model. NOTE: when a model has been installed with
    // set_material_model(), this is the gray model of the constructor and
    // it is NOT the model of the coefficients (see uses_gray_model()).
    const GrayModel & get_model() const
    {
      return model;
    }
    // the model the coefficients come from
    const MaterialModel & material_model() const
    {
      return mat_model ? *mat_model : static_cast<const MaterialModel &>(model);
    }
    bool uses_gray_model() const
    {
      return !mat_model;
    }
    void set_boundary(const Boundary b)
    {
      bc = b;
    }
    Boundary get_boundary() const
    {
      return bc;
    }
    // an explicit inflow g(x, phi, mu, boundary id) (takes precedence over
    // the boundary mode; used by the verification cases with an analytic
    // boundary value)
    void set_inflow(std::function<double(const std::array<double, 2> &, double, double, int)> fn)
    {
      inflow_fn = std::move(fn);
    }

    // fluid -> transport: the material of every cell of the coupling grid
    void set(const coupling::Grid &g, const std::vector<coupling::MaterialCell> &cells)
    {
      if (cells.size() != g.size())
        throw std::runtime_error("rte_coupling: the material grid has the wrong number of cells");
      grid_ = g;
      rho_.resize(cells.size());
      T_.resize(cells.size());
      cv_.resize(cells.size());
      for (std::size_t c = 0; c < g.size(); ++c)
        {
          rho_[c] = cells[c].rho;
          T_[c]   = cells[c].T;
          cv_[c]  = cells[c].cv;
        }
      update_coefficients();
    }

    // ---- the Fleck-Cummings factor: dt = 0 switches it off (f = 1) ----
    void set_time_step(const double dt)
    {
      dt_ = dt;
      if (active())
        update_coefficients();
    }
    double time_step() const
    {
      return dt_;
    }
    double fc_factor(const std::size_t c) const
    {
      return fc[c];
    }

    // ---- the groups: set_group(g) rebuilds the coefficients of group g ----
    int n_groups() const
    {
      return material_model().n_groups();
    }
    void set_group(const int g)
    {
      if (g < 0 || g >= n_groups())
        throw std::runtime_error("rte_coupling: set_group: the group does not exist");
      group_ = g;
      if (active())
        update_coefficients();
    }
    int group() const
    {
      return group_;
    }

    // ---- the speed of light of the radiation force (default 1, the unit
    // system of the solver; see the header comment) ----
    void set_light_speed(const double c)
    {
      if (!(c > 0.0))
        throw std::runtime_error("rte_coupling: set_light_speed: c must be positive");
      c_light_ = c;
    }
    double light_speed() const
    {
      return c_light_;
    }

    // ---- the in-band window (eV) ----
    void set_inband(const double lo, const double hi)
    {
      inband_lo_ = lo;
      inband_hi_ = hi;
    }
    double inband_lo() const
    {
      return inband_lo_;
    }
    double inband_hi() const
    {
      return inband_hi_;
    }

    bool active() const
    {
      return !ka.empty();
    }
    const coupling::Grid & grid() const
    {
      return grid_;
    }

    // the coupling cell (flat index) containing x = (r, z)
    std::size_t locate(const std::array<double, 2> &x) const
    {
      if (!active())
        throw std::runtime_error("rte_coupling: no material grid");
      const coupling::Brick &b     = grid_.get_brick();
      const int               n[2] = {grid_.n0(), grid_.n1()};
      int                     c[2];
      for (int d = 0; d < 2; ++d)
        {
          const double h = grid_.h(d);
          const double s = (x[d] - b.lo[d]) / h;
          if (!(s >= -1e-9) || !(s <= double(n[d]) + 1e-9))
            throw std::runtime_error("rte_coupling: the point is outside the coupling grid");
          int i = int(std::floor(s));
          if (i < 0)
            i = 0;
          if (i >= n[d])
            i = n[d] - 1;
          c[d] = i;
        }
      return grid_.index(c[0], c[1]);
    }

    // true if the box [lo, hi] lies inside the cell c (up to a tolerance)
    bool contains(const std::size_t            c,
                  const std::array<double, 2> &lo,
                  const std::array<double, 2> &hi) const
    {
      const int  i = int(c % std::size_t(grid_.n0())), j = int(c / std::size_t(grid_.n0()));
      const auto cl = grid_.lo_corner(i, j), ch = grid_.hi_corner(i, j);
      for (int d = 0; d < 2; ++d)
        {
          const double tol = 1e-9 * grid_.h(d);
          if (lo[d] < cl[d] - tol || hi[d] > ch[d] + tol)
            return false;
        }
      return true;
    }

    // ---- the coefficients of the solver, per coupling cell ----
    double kappa_a(const std::size_t c) const
    {
      return ka[c];
    }
    double sigma_s(const std::size_t c) const
    {
      return ss[c];
    }
    double extinction(const std::size_t c) const
    {
      return ka[c] + ss[c];
    }
    double planck(const std::size_t c) const
    {
      return B[c];
    }
    // The volume source of the solver (per unit solid angle):
    //   Kirchhoff models (the gray model, a table flagged kirchhoff):
    //     q = kappa_a f B   (bitwise the gray path of the first version)
    //   every other model (NLTE: j is not kappa_a B):
    //     q = f j
    double emission(const std::size_t c) const
    {
      if (kirchhoff_)
        return ka[c] * fc[c] * B[c];
      return fc[c] * j[c];
    }
    // the emission source j_g of the model, per unit solid angle, without
    // the Fleck-Cummings factor, and its temperature derivative (only
    // meaningful if has_emission_derivative())
    double emission_source(const std::size_t c) const
    {
      return j[c];
    }
    double emission_source_derivative(const std::size_t c) const
    {
      return dj[c];
    }
    bool has_emission_derivative(const std::size_t c) const
    {
      return has_dj[c] != 0;
    }
    // the scattering coefficient of the solver: sigma_s + kappa_a (1 - f)
    double sigma_eff(const std::size_t c) const
    {
      return ss[c] + ka[c] * (1.0 - fc[c]);
    }
    // The net power density added to the fluid: absorbed - emitted
    //   Kirchhoff models: q_net = kappa_a f (u - 4 pi B)   (the gray path)
    //   every other model: q_net = f (kappa_a u - 4 pi j)
    // With the coefficients of the solver (source f j, scattering
    // sigma_s + kappa_a (1 - f)) this gives div F = -q_net for every f.
    double net(const std::size_t c, const double energy_density) const
    {
      if (kirchhoff_)
        return ka[c] * fc[c] * (energy_density - 4.0 * pi_ * B[c]);
      return fc[c] * (ka[c] * energy_density - 4.0 * pi_ * j[c]);
    }
    // the radiation force density: kappa_ext F / c_light
    std::array<double, 2> force(const std::size_t c, const std::array<double, 2> &flux) const
    {
      const double k = extinction(c) / c_light_;
      return {{k * flux[0], k * flux[1]}};
    }

    // ---- the same, at a point of the domain ----
    double extinction_at(const std::array<double, 2> &x) const
    {
      return extinction(locate(x));
    }
    double emission_at(const std::array<double, 2> &x) const
    {
      return emission(locate(x));
    }
    double planck_at(const std::array<double, 2> &x) const
    {
      return B[locate(x)];
    }
    // the inflow intensity on the boundary with the given id, for the
    // direction (phi, mu)
    double inflow_at(const std::array<double, 2> &x, const double phi, const double mu,
                     const int bid) const
    {
      if (inflow_fn)
        return inflow_fn(x, phi, mu, bid);
      if (bc == Boundary::vacuum)
        return 0.0;
      return B[locate(x)];
    }

    // the volume weighted mean temperature of the grid (the reference
    // temperature of the in-band fractions)
    double mean_temperature() const
    {
      if (!active())
        throw std::runtime_error("rte_coupling: no material grid");
      double s = 0.0, v = 0.0;
      for (std::size_t c = 0; c < T_.size(); ++c)
        {
          const int    ci = int(c % std::size_t(grid_.n0()));
          const int    cj = int(c / std::size_t(grid_.n0()));
          const double w  = grid_.volume(ci, cj);
          s += w * T_[c];
          v += w;
        }
      return v > 0.0 ? s / v : 0.0;
    }
    // the fraction of the Planck function of the group that lies in the
    // in-band window, at the mean temperature of the grid (see the header
    // comment: an estimate for a window that cuts a group)
    double inband_fraction_group(const int g) const
    {
      return material_model().inband_fraction(g, mean_temperature(), inband_lo_, inband_hi_);
    }

    // ---- the in-band group averaged opacity ----
    // The weights of the groups in the in-band window:
    //   w_g = inband_fraction_group(g), normalized so that sum_g w_g = 1.
    // All zero when no group overlaps the window (the band opacity is then
    // 0 and the caller has to say so).
    //
    // band_extinction() / band_absorption() are the weighted means of the
    // extinction kappa_a + sigma_s and of the absorption kappa_a over the
    // groups, with those weights. This is a GROUP AVERAGE of the opacity
    // over the in-band window, NOT the opacity at the line centre: the
    // transport solver only knows group integrated coefficients, so the
    // band optical depth is a group averaged estimate. With
    // inband_group=1 the window is exactly one group (w = 1 for it, 0 for
    // every other one) and the average is that group's opacity.
    void band_weights(std::vector<double> &w) const
    {
      const int G = n_groups();
      w.assign(std::size_t(G), 0.0);
      double s = 0.0;
      for (int g = 0; g < G; ++g)
        {
          w[std::size_t(g)] = inband_fraction_group(g);
          s += w[std::size_t(g)];
        }
      if (s > 0.0)
        for (int g = 0; g < G; ++g)
          w[std::size_t(g)] /= s;
    }
    double band_extinction(const std::size_t c, const std::vector<double> &w) const
    {
      const MaterialModel &m = material_model();
      GroupCoefficients     gc;
      double                s = 0.0;
      for (int g = 0; g < n_groups(); ++g)
        {
          const double wg = w[std::size_t(g)];
          if (wg == 0.0)
            continue;
          m.coefficients(g, c, rho_[c], T_[c], gc);
          s += wg * (gc.kappa_a + gc.sigma_s);
        }
      return s;
    }
    double band_absorption(const std::size_t c, const std::vector<double> &w) const
    {
      const MaterialModel &m = material_model();
      GroupCoefficients     gc;
      double                s = 0.0;
      for (int g = 0; g < n_groups(); ++g)
        {
          const double wg = w[std::size_t(g)];
          if (wg == 0.0)
            continue;
          m.coefficients(g, c, rho_[c], T_[c], gc);
          s += wg * gc.kappa_a;
        }
      return s;
    }

  private:
    // the model changed (or the group / the time step): rebuild
    void model_changed()
    {
      kirchhoff_ = material_model().kirchhoff();
      if (group_ >= n_groups())
        group_ = 0;
      if (active())
        update_coefficients();
    }
    // The coefficients of the current group, from the material of the cells
    // and the model: kappa_a, sigma_s, j, dj/dT and the Planck function of
    // the group (the boundary inflow), then the Fleck-Cummings factor.
    void update_coefficients()
    {
      const std::size_t n = T_.size();
      ka.resize(n);
      ss.resize(n);
      B.resize(n);
      j.resize(n);
      dj.resize(n);
      has_dj.resize(n);
      fc.resize(n);
      const MaterialModel &m = material_model();
      kirchhoff_             = m.kirchhoff();
      GroupCoefficients gc;
      for (std::size_t c = 0; c < n; ++c)
        {
          m.coefficients(group_, c, rho_[c], T_[c], gc);
          ka[c]     = gc.kappa_a;
          ss[c]     = gc.sigma_s;
          j[c]      = gc.j;
          dj[c]     = gc.dj_dT;
          has_dj[c] = gc.has_dj_dT ? 1 : 0;
          B[c]      = m.planck_group(group_, T_[c]);
          fc[c]     = fc_of(c);
        }
    }
    // f = 1 / (1 + D) with D = 4 pi dt (dj/dT) / (rho c_v) asked from the
    // model (the gray model: 4 pi kappa_a dt (dB/dT) / (rho c_v), the
    // expression of the first version); 1 if dt = 0 or if the model cannot
    // linearize its emission
    double fc_of(const std::size_t c)
    {
      if (!(dt_ > 0.0))
        return 1.0;
      const double rcv = rho_[c] * cv_[c];
      if (!(rcv > 0.0))
        {
          warn_once("rho c_v <= 0: the Fleck-Cummings factor is 1 in this cell");
          return 1.0;
        }
      double D = 0.0;
      if (!material_model().fleck_cummings_denominator(group_, c, rho_[c], T_[c], dt_, rcv, D))
        {
          warn_once("the material model has no temperature derivative of its emission "
                    "(no dj/dT): the Fleck-Cummings factor is 1 in this cell (explicit coupling)");
          return 1.0;
        }
      if (!(D >= 0.0) || !std::isfinite(D))
        {
          warn_once("4 pi dt (dj/dT) / (rho c_v) is not a finite positive number: "
                    "the Fleck-Cummings factor is 1 in this cell");
          return 1.0;
        }
      return 1.0 / (1.0 + D);
    }
    void warn_once(const char *msg)
    {
      if (warned_)
        return;
      warned_ = true;
      std::cerr << "rte_coupling: warning: " << msg << " (printed once per rank)" << std::endl;
    }

    GrayModel                                                model;
    std::shared_ptr<MaterialModel>                           mat_model;
    Boundary                                                 bc = Boundary::vacuum;
    std::function<double(const std::array<double, 2> &, double, double, int)> inflow_fn;
    coupling::Grid                                           grid_;
    std::vector<double>                                      rho_, T_, cv_;
    std::vector<double>                                      ka, ss, B, j, dj, fc;
    std::vector<char>                                        has_dj;
    bool                                                     kirchhoff_ = true;
    double                                                   dt_       = 0.0;
    double                                                   c_light_  = 1.0;
    double                                                   inband_lo_ = 90.9, inband_hi_ = 92.8;
    int                                                      group_    = 0;
    bool                                                     warned_   = false;
  };
} // namespace rte_coupling

#endif
