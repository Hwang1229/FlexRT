/* ---------------------------------------------------------------------
 *
 * radhydro_transport: the coupled radiation-hydrodynamics driver.
 *
 * Operator splitting, one fluid step at a time:
 *
 *   1. the fluid solver exports (rho, T, c_v, Z) onto the coupling grid
 *      (radhydro::export_material, conservative in the r-weighted measure)
 *   2. the transport solver solves the steady (quasi-static) transport
 *      equation on that material grid, in process, without rebuilding its
 *      mesh (PhaseSpaceRTE::CouplingTransport)
 *   3. the net radiative power density q = absorbed - emitted goes back
 *      into the total energy equation of the fluid, in every RK stage
 *   4. the fluid advances by dt
 *
 * The transport solver is rte_phase_space.cc, included here with its main()
 * renamed: it is a template class in a .cc file, so the driver and the
 * solver share one translation unit. The fluid solver is the header-only
 * library radhydro.
 *
 * The exchange (grid, records, units) is the contract coupling/exchange.h:
 * every exchanged quantity is a density per unit r-weighted volume
 * (r_c dr dz, no factor 2 pi); the factor 2 pi appears only in the
 * diagnostics of this driver (physical totals).
 *
 * Verification printed at the end:
 *   L3  energy budget of the coupling
 *         dE_fluid            = injected radiation (hydrodynamics conserves
 *                               the total energy of the closed box)
 *         injected            = -escaped radiation (the steady transport
 *                               equation balances emission/absorption
 *                               against the boundary flux)
 *   L4  escape factor = escaping power / total emission (the optically
 *       thin limit would be 1)
 *
 * ---------------------------------------------------------------------
 * Keys added for the main pulse case. None of them changes the numbers of
 * the verified baseline when it is absent:
 *
 *   init=<file>            the initial (rho, T) field of
 *                          coupling/INIT_FIELD_FORMAT.md instead of the
 *                          hard-coded hot blob
 *   freeze_hydro=1         the driver owns (rho, T): no fluid step, rho and
 *                          the velocity frozen, T advanced by
 *                          dT = dt q / (rho c_v) (explicit, subcycled)
 *   freeze_temperature=1   T frozen as well: pure transport on a frozen
 *                          background (implies freeze_hydro=1)
 *   dt_freeze=<dt>         the time step of the frozen mode (default: the
 *                          acoustic time step of the initial state)
 *   units=<preset>         the unit preset coupling/units/<preset>.cfg (the
 *                          four base units only; see coupling/units.h)
 *   units_dir=<dir>        where the presets are (default coupling/units)
 *   kappa0_phys, sigma0_phys   the gray model coefficients in physical
 *                          units (see coupling/units.h for the convention)
 *   gas_constant_phys      R in erg/(g K); or A=<g/mol> and Zbar=<Z>
 *   domain_r, domain_z     the size of the box in code units (default 1)
 *   collector=<...>        a solid angle window for the in-band power:
 *                          <phi_lo>:<phi_hi>:<mu_lo>:<mu_hi>[:<bid>] or
 *                          cone:<half angle in degrees>[:<bid>]
 *   laser_power=<W>, laser_energy=<J>, laser_duration=<s>
 *                          the denominator of the conversion efficiency
 *   laser=1                volumetric inverse-bremsstrahlung deposition into
 *                          the fluid (radhydro/laser.h); needs units=<preset>
 *                          and Zbar>0. The beam enters at the top of the
 *                          domain and travels along -z; no ray tracing, no
 *                          refraction, no reflection: the power that reaches
 *                          the critical surface is lost.
 *   laser_wavelength_um=<um>       wavelength (default 10.6)
 *   laser_I0_Wcm2=<W/cm^2>         peak intensity at the entry plane
 *   laser_spot_um=<um>             1/e radius (gaussian) or radius (flat
 *                                  top); <= 0: uniform over the radial range
 *   laser_spot_flat=1              flat top spot instead of a gaussian one
 *   laser_spot_centre_um=<um>      radius of the beam axis (default 0)
 *   laser_envelope=gaussian|flat_top
 *   laser_t_centre_ns, laser_pulse_ns, laser_rise_ns
 *                                  envelope timing; pulse <= 0: constant
 *   laser_attenuate=0              optically thin deposition (no column
 *                                  attenuation)
 *   laser_stimulated=0             no (1 - n_e/n_c)^-1/2 factor
 *   laser_ln_lambda_min, laser_ln_lambda_max, laser_nc_ratio_max
 *   laser_level=<level>            deposition grid (default: the fluid level)
 *
 * ---------------------------------------------------------------------
 */
#define main rte_phase_space_main
#include "rte_phase_space.cc"
#undef main

#include <coupling/exchange.h>
#include <coupling/units.h>

#include <radhydro/boundary.h>
#include <radhydro/coupling.h>
#include <radhydro/coupling_grid.h>
#include <radhydro/eos.h>
#include <radhydro/fluid_solver.h>
#include <radhydro/geometry.h>
#include <radhydro/state.h>

#include <hyperforest/connectivity.h>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
  constexpr double pi = 3.14159265358979323846;

  // the box in (r, z): the brick the transport mesh is built on. The size
  // is a command line key (domain_r / domain_z, code units); the default
  // is the unit box of the first version.
  std::array<int, 2>    brick_trees()
  {
    return {{1, 1}};
  }
  std::array<double, 2> brick_lo()
  {
    return {{0.0, 0.0}};
  }
  std::array<double, 2> brick_hi(const double r, const double z)
  {
    return {{r, z}};
  }

  // total emission of the material grid (optically thin limit of the
  // escaping power), physical units
  double total_emission(const coupling::Grid &g, const std::vector<coupling::MaterialCell> &cells,
                        const rte_coupling::GrayModel &model)
  {
    double s = 0;
    for (int j = 0; j < g.n1(); ++j)
      for (int i = 0; i < g.n0(); ++i)
        {
          const auto &c = cells[g.index(i, j)];
          // summed over the groups: for one group this is the gray model
          double e = 0.0;
          for (int k = 0; k < model.n_groups(); ++k)
            e += model.kappa_a_group(k, c.rho, c.T) * model.planck_group(k, c.T);
          s += 4.0 * pi * e * g.volume(i, j);
        }
    return 2.0 * pi * s;
  }

  // integral of q over the coupling grid (r-weighted measure, no 2 pi)
  double integral_q(const coupling::Grid &g, const std::vector<coupling::RadiationCell> &rad)
  {
    double s = 0;
    for (int j = 0; j < g.n1(); ++j)
      for (int i = 0; i < g.n0(); ++i)
        s += rad[g.index(i, j)].q * g.volume(i, j);
    return s;
  }


  // --------------------------------------------------------------- init
  // The initial (rho, T) field of coupling/INIT_FIELD_FORMAT.md (v1):
  // layout A (a 2D regular grid) or layout B (a 1D profile along z,
  // extended in r). The extents are in the units of the file header;
  // sample() works in the units of the file, so the caller converts them
  // to code units first.
  struct InitField
  {
    bool                physical = false; // "units physical" in the header
    bool                profile  = false; // layout B
    int                 nr = 0, nz = 0;
    double              r0 = 0.0, r1 = 0.0, z0 = 0.0, z1 = 0.0;
    std::vector<double> rho, T; // A: nr * nz (z outer, r inner); B: nz
    std::string         radial  = "uniform";
    double              r_scale = 1.0;

    std::size_t idx(const int i, const int j) const
    {
      return std::size_t(i) + std::size_t(nr) * std::size_t(j);
    }
    // cell centred data, bilinear in r and z, clamped at the border
    double interp2(const std::vector<double> &f, const double r, const double z) const
    {
      const double hr = (r1 - r0) / nr, hz = (z1 - z0) / nz;
      double       s  = (r - r0) / hr - 0.5, t = (z - z0) / hz - 0.5;
      s = std::min(std::max(s, 0.0), double(nr - 1));
      t = std::min(std::max(t, 0.0), double(nz - 1));
      const int    i  = nr > 1 ? std::min(int(s), nr - 2) : 0;
      const int    j  = nz > 1 ? std::min(int(t), nz - 2) : 0;
      const double a  = s - i, b = t - j;
      const int    i1 = std::min(i + 1, nr - 1), j1 = std::min(j + 1, nz - 1);
      return (1.0 - a) * (1.0 - b) * f[idx(i, j)] + a * (1.0 - b) * f[idx(i1, j)] +
             (1.0 - a) * b * f[idx(i, j1)] + a * b * f[idx(i1, j1)];
    }
    // cell centred profile along z, linear, clamped at the border
    double interp1(const std::vector<double> &f, const double z) const
    {
      const double hz = (z1 - z0) / nz;
      double       t  = (z - z0) / hz - 0.5;
      t               = std::min(std::max(t, 0.0), double(nz - 1));
      const int    j  = nz > 1 ? std::min(int(t), nz - 2) : 0;
      const double b  = t - j;
      const int    j1 = std::min(j + 1, nz - 1);
      return (1.0 - b) * f[std::size_t(j)] + b * f[std::size_t(j1)];
    }
    // (rho, T) at the point (r, z), in the units of the file
    void sample(const double r, const double z, double &rho_out, double &T_out) const
    {
      if (!profile)
        {
          rho_out = interp2(rho, r, z);
          T_out   = interp2(T, r, z);
          return;
        }
      const double rz = interp1(rho, z), Tz = interp1(T, z);
      if (radial == "uniform")
        {
          rho_out = rz;
          T_out   = Tz;
        }
      else if (radial == "exponential")
        {
          rho_out = rz * std::exp(-r / r_scale);
          T_out   = Tz;
        }
      else if (radial == "selfsimilar")
        {
          // isothermal self-similar expansion (Mora): an ESTIMATE
          const double q = 1.0 + (r / r_scale) * (r / r_scale);
          rho_out        = rz * std::pow(q, -1.5);
          T_out          = Tz / q;
        }
      else
        throw std::runtime_error("init: unknown radial extension " + radial);
    }
  };


  // Read an init file. The format is fixed (coupling/INIT_FIELD_FORMAT.md)
  // and is NOT modified here; the parser only accepts what it documents.
  InitField read_init_field(const std::string &path)
  {
    std::ifstream in(path.c_str());
    if (!in)
      throw std::runtime_error("init: cannot open " + path);
    // the tokens of the file, comments removed
    std::vector<std::string> tok;
    {
      std::string line;
      while (std::getline(in, line))
        {
          const auto hash = line.find('#');
          if (hash != std::string::npos)
            line.erase(hash);
          std::istringstream ls(line);
          std::string        w;
          while (ls >> w)
            tok.push_back(w);
        }
    }
    if (tok.size() < 2 || tok[0] != "radhydro-init" || tok[1] != "v1")
      throw std::runtime_error("init: " + path +
                               " does not start with the header radhydro-init v1");

    InitField   f;
    bool        grid2d = false, profile_z = false;
    bool        have_nr = false, have_nz = false;
    bool        have_r0 = false, have_r1 = false, have_z0 = false, have_z1 = false;
    std::size_t k       = 2;
    while (k < tok.size())
      {
        const std::string &w = tok[k];
        // the keys of the format; every one of them takes a fixed number
        // of arguments, so the scan stays unambiguous
        const std::size_t n_args =
          (w == "units" || w == "grid" || w == "profile" || w == "nr" || w == "nz" ||
           w == "r0" || w == "r1" || w == "z0" || w == "z1" || w == "radial" ||
           w == "r_scale")
            ? 1
            : 0;
        if (n_args == 1 && k + 1 >= tok.size())
          throw std::runtime_error("init: " + path + ": the key " + w + " has no argument");
        if (w == "units")
          {
            if (tok[k + 1] == "physical")
              f.physical = true;
            else if (tok[k + 1] == "code")
              f.physical = false;
            else
              throw std::runtime_error("init: " + path + ": units must be code or physical");
          }
        else if (w == "grid")
          {
            if (tok[k + 1] != "2d")
              throw std::runtime_error("init: " + path + ": only grid 2d is defined");
            grid2d = true;
          }
        else if (w == "profile")
          {
            if (tok[k + 1] != "z")
              throw std::runtime_error("init: " + path + ": only profile z is defined");
            profile_z = true;
          }
        else if (w == "nr")
          {
            f.nr    = std::stoi(tok[k + 1]);
            have_nr = true;
          }
        else if (w == "nz")
          {
            f.nz    = std::stoi(tok[k + 1]);
            have_nz = true;
          }
        else if (w == "r0")
          {
            f.r0    = std::stod(tok[k + 1]);
            have_r0 = true;
          }
        else if (w == "r1")
          {
            f.r1    = std::stod(tok[k + 1]);
            have_r1 = true;
          }
        else if (w == "z0")
          {
            f.z0    = std::stod(tok[k + 1]);
            have_z0 = true;
          }
        else if (w == "z1")
          {
            f.z1    = std::stod(tok[k + 1]);
            have_z1 = true;
          }
        else if (w == "radial")
          f.radial = tok[k + 1];
        else if (w == "r_scale")
          f.r_scale = std::stod(tok[k + 1]);
        else
          {
            // data: a (rho, T) pair
            if (k + 1 >= tok.size())
              throw std::runtime_error("init: " + path + ": an odd number of data values");
            f.rho.push_back(std::stod(tok[k]));
            f.T.push_back(std::stod(tok[k + 1]));
            k += 2;
            continue;
          }
        k += 2;
      }
    if (grid2d == profile_z)
      throw std::runtime_error("init: " + path +
                               ": exactly one of grid 2d and profile z is required");
    f.profile = profile_z;
    if (!have_nz || !have_z0 || !have_z1 || !(f.nz >= 1) || !(f.z1 > f.z0))
      throw std::runtime_error("init: " + path + ": nz, z0 and z1 are required (z1 > z0)");
    if (!f.profile)
      {
        if (!have_nr || !have_r0 || !have_r1 || !(f.nr >= 1) || !(f.r1 > f.r0))
          throw std::runtime_error("init: " + path + ": nr, r0 and r1 are required (r1 > r0)");
        if (f.rho.size() != std::size_t(f.nr) * std::size_t(f.nz))
          throw std::runtime_error("init: " + path + ": expected nr * nz = " +
                                   std::to_string(std::size_t(f.nr) * std::size_t(f.nz)) +
                                   " data pairs, found " + std::to_string(f.rho.size()));
      }
    else
      {
        if (f.rho.size() != std::size_t(f.nz))
          throw std::runtime_error("init: " + path + ": expected nz = " + std::to_string(f.nz) +
                                   " data pairs, found " + std::to_string(f.rho.size()));
        if (!(f.r_scale > 0.0))
          throw std::runtime_error("init: " + path + ": r_scale must be positive");
      }
    return f;
  }


  // ---------------------------------------------------------- collector
  // A solid angle window of the escaping radiation, in the (phi, mu) of
  // the histogram: phi in [0, pi], mu in [-1, 1] (mu is the cosine of the
  // angle with the +z axis). A cone around +z of half angle alpha is the
  // slab mu >= cos(alpha), every phi.
  struct Collector
  {
    bool   on     = false;
    double phi_lo = 0.0, phi_hi = pi;
    double mu_lo  = -1.0, mu_hi = 1.0;
    int    bid    = -1; // -1: every boundary id
  };

  Collector parse_collector(const std::string &s)
  {
    Collector                c;
    std::vector<std::string> tok;
    {
      std::size_t pos = 0;
      for (;;)
        {
          const auto        colon = s.find(':', pos);
          const std::string t =
            s.substr(pos, colon == std::string::npos ? std::string::npos : colon - pos);
          if (!t.empty())
            tok.push_back(t);
          if (colon == std::string::npos)
            break;
          pos = colon + 1;
        }
    }
    if (tok.empty())
      return c;
    c.on = true;
    if (tok[0] == "cone")
      {
        if (tok.size() < 2 || tok.size() > 3)
          throw std::runtime_error("collector=cone:<half angle in degrees>[:<boundary id>]");
        const double alpha = std::stod(tok[1]) * pi / 180.0;
        if (!(alpha > 0.0) || !(alpha <= pi))
          throw std::runtime_error("collector: the half angle must be in (0, 180] degrees");
        c.mu_lo = std::cos(alpha);
        c.mu_hi = 1.0;
        if (tok.size() == 3)
          c.bid = std::stoi(tok[2]);
      }
    else
      {
        if (tok.size() < 4 || tok.size() > 5)
          throw std::runtime_error(
            "collector=<phi_lo>:<phi_hi>:<mu_lo>:<mu_hi>[:<boundary id>] or cone:<deg>[:<bid>]");
        c.phi_lo = std::stod(tok[0]);
        c.phi_hi = std::stod(tok[1]);
        c.mu_lo  = std::stod(tok[2]);
        c.mu_hi  = std::stod(tok[3]);
        if (tok.size() == 5)
          c.bid = std::stoi(tok[4]);
        if (!(c.phi_hi > c.phi_lo) || !(c.mu_hi > c.mu_lo))
          throw std::runtime_error("collector: the window must be non empty");
      }
    return c;
  }

  // The power of a histogram [bid][iphi][imu] inside the window. The
  // measure of the histogram is dphi dmu, so the fraction of a bin inside
  // the window is the product of the overlaps in phi and in mu: exact for
  // a window that is a rectangle in (phi, mu) (a cone around +z is one).
  double collector_power(const std::vector<double> &h, const int nphi, const int nmu,
                         const int nb, const Collector &c)
  {
    double s = 0.0;
    for (int bid = 0; bid < nb; ++bid)
      {
        if (c.bid >= 0 && bid != c.bid)
          continue;
        for (int ip = 0; ip < nphi; ++ip)
          {
            const double p0  = pi * double(ip) / nphi, p1 = pi * double(ip + 1) / nphi;
            const double fph =
              std::max(0.0, std::min(p1, c.phi_hi) - std::max(p0, c.phi_lo)) / (p1 - p0);
            if (fph <= 0.0)
              continue;
            for (int im = 0; im < nmu; ++im)
              {
                const double m0 = -1.0 + 2.0 * double(im) / nmu,
                             m1 = -1.0 + 2.0 * double(im + 1) / nmu;
                const double fmu =
                  std::max(0.0, std::min(m1, c.mu_hi) - std::max(m0, c.mu_lo)) / (m1 - m0);
                if (fmu <= 0.0)
                  continue;
                s += fph * fmu * h[(std::size_t(bid) * nphi + ip) * nmu + im];
              }
          }
      }
    return s;
  }
} // namespace


int main(int argc, char **argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  try
    {
      // The keys of the driver itself. Every other key=value pair of the
      // command line is forwarded to the transport solver, which reads its
      // own keys (px, ps, tol, max_its, kappa0, kappa_a, kappa_b, sigma0,
      // stefan, bc, hist_phi, hist_mu, groups, group_emin, group_emax,
      // inband); unknown keys are ignored there.
      std::map<std::string, std::string> arg = {
        // fluid
        {"fluid_level", "4"}, {"gamma", "1.4"}, {"gas_constant", "1"},
        {"cfl", "0.4"}, {"order", "2"}, {"rad_sink_fraction", "0.9"},
        {"t_end", "0.05"}, {"max_steps", "0"},
        // coupling grid and transport mesh
        {"coupling_level", "3"}, {"rte_level", "3"},
        // physics of the coupling
        {"fc", "0"}, {"c_light", "1"}, {"radiation_pressure", "1"},
        // the kappa0 of the verified baseline: the transport solver itself
        // defaults to 1, which is a different (much more opaque) problem
        {"kappa0", "0.05"},
        // initial condition: a hot blob in a cold medium
        {"rho", "1"}, {"T_hot", "1"}, {"T_cold", "0.1"}, {"R", "0.3"}, {"z0", "0.5"},
        // rho_cold < 0: the density of the blob is used outside as well
        {"rho_cold", "-1"},
        // skip_fluid=1: one transport solve on the initial state, no fluid step
        // (the L4 quantities are taken before the fluid step anyway)
        {"skip_fluid", "0"},
        // output
        {"verbose", "1"},
        // dump=<prefix>: the field dump of the last transport solve (off when
        // empty). Listed here so that keys=1 reports it.
        {"dump", ""},
        // ---- main pulse case (see the header comment) ----
        {"init", ""}, {"freeze_hydro", "0"}, {"freeze_temperature", "0"},
        {"dt_freeze", ""},
        {"units", ""}, {"units_dir", "coupling/units"},
        {"kappa0_phys", ""}, {"sigma0_phys", ""},
        {"gas_constant_phys", ""}, {"A", ""}, {"Zbar", ""},
        {"domain_r", "1"}, {"domain_z", "1"},
        {"collector", ""},
        {"laser_power", ""}, {"laser_energy", ""}, {"laser_duration", ""},
        // volumetric laser deposition (needs units=<preset> and Zbar)
        {"laser", "0"}, {"laser_wavelength_um", "10.6"}, {"laser_I0_Wcm2", ""},
        {"laser_spot_um", "0"}, {"laser_spot_flat", "0"}, {"laser_spot_centre_um", "0"},
        {"laser_envelope", "gaussian"},
        {"laser_t_centre_ns", "0"}, {"laser_pulse_ns", "0"}, {"laser_rise_ns", "0"},
        {"laser_attenuate", "1"}, {"laser_stimulated", "1"},
        {"laser_ln_lambda_min", "2"}, {"laser_ln_lambda_max", "20"},
        {"laser_nc_ratio_max", "0.999"}, {"laser_level", "-1"}};

      for (int i = 1; i < argc; ++i)
        {
          const std::string a   = argv[i];
          const auto        pos = a.find('=');
          AssertThrow(pos != std::string::npos,
                      dealii::ExcMessage("arguments are key=value pairs: " + a));
          arg[a.substr(0, pos)] = a.substr(pos + 1);
        }
      // the keys the transport solver needs from the driver
      if (!arg.count("mesh"))
        arg["mesh"] = "square";
      // the gray model exponents and the scattering coefficient are keys of
      // the transport solver (its defaults are used when they are absent);
      // the unit layer needs them here as well, without inserting empty
      // values into the map
      const auto getd = [&](const char *key, const char *def) -> double {
        const auto it = arg.find(key);
        return std::stod(it == arg.end() ? std::string(def) : it->second);
      };
      // std::to_string prints a double with six decimals, which destroys
      // every small value (3.43e-13 -> "0.000000", i.e. a blackbody that
      // emits nothing). The keys handed to the transport solver and the
      // numbers of the messages need the full precision.
      const auto num = [](const double v) {
        std::ostringstream os;
        os << std::setprecision(17) << v;
        return os.str();
      };
      if (!arg.count("output"))
        arg["output"] = "runs";
      arg["level"] = arg["rte_level"];
      const bool fc_on = arg["fc"] != "0";

      const int    fluid_level    = std::stoi(arg["fluid_level"]);
      const int    coupling_level = std::stoi(arg["coupling_level"]);
      const double gamma          = std::stod(arg["gamma"]);
      double       gas_constant   = std::stod(arg["gas_constant"]);
      const double t_end          = std::stod(arg["t_end"]);
      const int    max_steps      = std::stoi(arg["max_steps"]);
      const double rho0           = std::stod(arg["rho"]);
      const double rho_cold       = std::stod(arg["rho_cold"]) >= 0.0 ? std::stod(arg["rho_cold"]) : rho0;
      const bool   skip_fluid     = arg["skip_fluid"] != "0";
      const double T_hot          = std::stod(arg["T_hot"]);
      const double T_cold         = std::stod(arg["T_cold"]);
      const double R              = std::stod(arg["R"]);
      const double z0             = std::stod(arg["z0"]);
      const bool   verbose        = arg["verbose"] != "0";

      const int rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
      const int n_ranks = dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);

      // keys=1: print the keys this driver understands and exit. The frontend
      // uses it as a capability probe: the strings of a binary are NOT a
      // reliable source (the compiler merges adjacent literals, so
      // "freeze_hydro" shows up as "!freeze_hydro", and a one letter key like
      // "A" is never emitted by `strings -n 2`).
      for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "keys=1")
          {
            if (rank == 0)
              {
                std::cout << "driver-keys" << std::endl;
                for (const auto &kv : arg)
                  std::cout << kv.first << std::endl;
                // the keys the transport solver reads itself (rte_phase_space.cc)
                std::cout << "transport-keys" << std::endl;
                for (const char *k : {"bc", "c_light", "domain_r", "domain_z", "dt",
                                      "group_edges", "group_emax", "group_emin", "group_kb",
                                      "groups", "hist_mu", "hist_phi", "inband", "inband_group",
                                      "kappa0", "kappa_a", "kappa_b", "level", "material_table",
                                      "max_its", "mesh", "output", "ps", "px", "shape_exp",
                                      "sigma0", "sigma_shape_exp", "stefan", "tol"})
                  std::cout << k << std::endl;
              }
            return 0;
          }

      // ------------------------------------------------- the domain
      // domain_r / domain_z: the size of the box in CODE units (default 1,
      // the unit box of the verified baseline). The fluid geometry, the
      // coupling grid and the transport mesh all use this box.
      const double domain_r = std::stod(arg["domain_r"]);
      const double domain_z = std::stod(arg["domain_z"]);
      AssertThrow(domain_r > 0.0 && domain_z > 0.0,
                  dealii::ExcMessage("domain_r and domain_z must be positive"));

      // ------------------------------------------------- the units
      // units=<preset>: the four base units of coupling/units/<preset>.cfg
      // and everything derived from them (coupling/units.h). Nothing is
      // applied when the key is absent.
      const bool           units_on = !arg["units"].empty();
      coupling::UnitSystem units;
      std::vector<std::pair<std::string, double>> derived_extra;
      if (units_on)
        {
          const std::string preset = arg["units"];
          const std::string dir    = arg["units_dir"];
          units = coupling::load_preset(dir + "/" + preset + ".cfg");
          const double ka = getd("kappa_a", "1"), kb = getd("kappa_b", "0");
          // the radiation constants are fully determined by the preset
          arg["stefan"]  = num(units.stefan_code());
          arg["c_light"] = num(units.c_code());
          // The Planck weights of the groups use b(E, T) = E^3 / (exp(E / (group_kb T)) - 1)
          // with E in eV and T in the temperature unit of the run, so group_kb is k_B in
          // eV per code temperature unit: 1 code T = T0 eV -> group_kb = T0. The default
          // of the transport solver (8.617333262e-5) is eV per KELVIN and would put the
          // whole spectrum into the lowest group.
          arg["group_kb"] = num(units.T0);
          // the value has to survive the round trip through the key map
          AssertThrow(std::stod(arg["stefan"]) > 0.0,
                      dealii::ExcMessage("units: stefan_code did not survive the conversion"));
          if (!arg["kappa0_phys"].empty())
            arg["kappa0"] =
              num(units.kappa0_to_code(std::stod(arg["kappa0_phys"]), ka, kb));
          if (!arg["sigma0_phys"].empty())
            arg["sigma0"] = num(units.sigma0_to_code(std::stod(arg["sigma0_phys"])));
          // the gas constant: erg/(g K) directly, or from (A, Zbar)
          if (!arg["gas_constant_phys"].empty())
            gas_constant = units.gas_constant_to_code(std::stod(arg["gas_constant_phys"]));
          else if (!arg["A"].empty() && !arg["Zbar"].empty())
            gas_constant = units.gas_constant_to_code(
              coupling::UnitSystem::gas_constant_phys(std::stod(arg["A"]), std::stod(arg["Zbar"])));
          else
            throw std::runtime_error("units=<preset> needs the gas constant: "
                                     "gas_constant_phys=<erg/(g K)> or A=<g/mol> and Zbar=<Z>");
          derived_extra.push_back({"stefan_code", units.stefan_code()});
          derived_extra.push_back({"c_code", units.c_code()});
          derived_extra.push_back({"kappa0_code", getd("kappa0", "1")});
          derived_extra.push_back({"sigma0_code", getd("sigma0", "0")});
          derived_extra.push_back({"gas_constant_code", gas_constant});
        }

      // ------------------------------------------------------------ fluid
      auto conn = std::make_shared<hyperforest::Connectivity<2>>(
        hyperforest::Connectivity<2>::brick(brick_trees(), {{false, false}}));
      conn->check();
      const radhydro::BoxGeometry<2> geo =
        radhydro::BoxGeometry<2>::brick(brick_trees(), brick_lo(), brick_hi(domain_r, domain_z));

      radhydro::FluidSolver<2>::Options opt;
      opt.cfl               = std::stod(arg["cfl"]);
      opt.second_order      = std::stoi(arg["order"]) != 1;
      opt.axisymmetric      = true;
      opt.initial_level     = fluid_level;
      opt.rad_sink_fraction = std::stod(arg["rad_sink_fraction"]);
      opt.radiation_pressure = arg["radiation_pressure"] != "0";
      // The plasma microphysics (laser deposition, electron heat conduction)
      // uses radhydro::PlasmaConstants, whose defaults are the CGS / eV set.
      // With units=<preset> every entry is overwritten by its code value.
      if (units_on)
        {
          opt.plasma.e2      = units.plasma_e2_code();
          opt.plasma.m_e     = units.plasma_m_e_code();
          // plasma_m_atom_code() is the code mass of ONE ATOMIC MASS UNIT; the
          // ion density is rho / m_atom, so m_atom has to be the mass of one
          // atom of the species (A = 118.71 for tin). With A absent the value
          // of 1 u is kept, which is only right for hydrogen.
          opt.plasma.m_atom  = (arg["A"].empty() ? 1.0 : std::stod(arg["A"])) *
                               units.plasma_m_atom_code();
          opt.plasma.k_B     = units.plasma_k_B_code();
          opt.plasma.hbar    = units.plasma_hbar_code();
          opt.plasma.c_light = units.c_code();
          opt.plasma.um      = units.plasma_um_code();
        }

      auto eos = std::make_shared<radhydro::IdealGas>(gamma, gas_constant);
      radhydro::FluidSolver<2> solver(MPI_COMM_WORLD, conn, geo, opt, eos);
      for (int f = 0; f < 4; ++f)
        solver.set_boundary(f, radhydro::BoundaryCondition<2>{radhydro::BCType::wall});

      // The initial condition. init=<file> (coupling/INIT_FIELD_FORMAT.md)
      // replaces the hot blob; without the key the hot blob is used, bit
      // for bit as before.
      const bool freeze_temperature = arg["freeze_temperature"] != "0";
      const bool freeze_hydro       = arg["freeze_hydro"] != "0" || freeze_temperature;
      const bool have_init           = !arg["init"].empty();
      InitField  init;
      if (have_init)
        {
          init = read_init_field(arg["init"]);
          // units physical: rho in g/cm^3, T in eV, lengths in cm
          if (init.physical)
            {
              AssertThrow(units_on,
                          dealii::ExcMessage("init: the file is in physical units, but no "
                                             "units=<preset> was given"));
              init.r0      = units.length_to_code(init.r0);
              init.r1      = units.length_to_code(init.r1);
              init.z0      = units.length_to_code(init.z0);
              init.z1      = units.length_to_code(init.z1);
              init.r_scale = units.length_to_code(init.r_scale);
              for (double &v : init.rho)
                v = units.rho_to_code(v);
              for (double &v : init.T)
                v = units.T_to_code(v);
            }
          // the field must cover the domain: no silent clamping
          const double tol = 1e-9 * std::max(domain_r, domain_z);
          AssertThrow(std::abs(init.z0) <= tol && std::abs(init.z1 - domain_z) <= tol,
                      dealii::ExcMessage("init: the z range of the file [" +
                                         num(init.z0) + ", " +
                                         num(init.z1) + "] is not the domain [0, " +
                                         num(domain_z) + "]"));
          if (!init.profile)
            AssertThrow(std::abs(init.r0) <= tol && std::abs(init.r1 - domain_r) <= tol,
                        dealii::ExcMessage("init: the r range of the file [" +
                                           num(init.r0) + ", " +
                                           num(init.r1) + "] is not the domain [0, " +
                                           num(domain_r) + "]"));
        }

      if (!have_init)
        // a hot blob: T = T_hot inside the sphere of radius R around (0, z0)
        solver.initialize([&](const std::array<double, 2> &x, double *W) {
          const double r2 = x[0] * x[0] + (x[1] - z0) * (x[1] - z0);
          const double T  = (r2 <= R * R) ? T_hot : T_cold;
          W[0]            = (r2 <= R * R) ? rho0 : rho_cold;
          W[1]            = 0.0;
          W[2]            = 0.0;
          W[3]            = W[0] * gas_constant * T;
        });
      else
        solver.initialize([&](const std::array<double, 2> &x, double *W) {
          double rho = 0.0, T = 0.0;
          init.sample(x[0], x[1], rho, T);
          W[0] = rho;
          W[1] = 0.0;
          W[2] = 0.0;
          W[3] = W[0] * gas_constant * T;
        });

      // ------------------------------------------------------------- laser
      // laser=1: volumetric inverse-bremsstrahlung deposition into the fluid
      // (radhydro/laser.h). The physical keys need units=<preset>; without
      // laser=1 nothing of this is evaluated, so the run is unchanged.
      const bool laser_on = arg["laser"] != "0";
      if (!arg["Zbar"].empty())
        solver.set_ion_charge(std::stod(arg["Zbar"]));
      if (laser_on)
        {
          AssertThrow(units_on,
                      dealii::ExcMessage("laser=1 needs units=<preset>: the intensity, the "
                                         "wavelength and the plasma constants are physical "
                                         "quantities"));
          AssertThrow(!arg["Zbar"].empty() && std::stod(arg["Zbar"]) > 0.0,
                      dealii::ExcMessage("laser=1 needs Zbar=<mean ion charge> > 0"));
          AssertThrow(!freeze_hydro,
                      dealii::ExcMessage("laser=1 needs the fluid energy equation: it cannot "
                                         "be combined with freeze_hydro / freeze_temperature"));
          const double ns = 1.0e-9 / units.t0;          // one nanosecond, code time
          const double um = units.plasma_um_code();     // one micrometre, code length
          radhydro::LaserParameters lp;
          lp.enabled             = true;
          lp.wavelength_um       = std::stod(arg["laser_wavelength_um"]);
          lp.intensity           = units.intensity_Wcm2_to_code(std::stod(arg["laser_I0_Wcm2"]));
          lp.spot_radius         = std::stod(arg["laser_spot_um"]) * um;
          lp.gaussian_spot       = arg["laser_spot_flat"] == "0";
          lp.spot_centre         = std::stod(arg["laser_spot_centre_um"]) * um;
          lp.envelope            = arg["laser_envelope"] == "flat_top"
                                     ? radhydro::LaserEnvelope::flat_top
                                     : radhydro::LaserEnvelope::gaussian;
          lp.t_centre            = std::stod(arg["laser_t_centre_ns"]) * ns;
          lp.pulse_width         = std::stod(arg["laser_pulse_ns"]) * ns;
          lp.rise_time           = std::stod(arg["laser_rise_ns"]) * ns;
          lp.attenuate           = arg["laser_attenuate"] != "0";
          lp.stimulated_emission = arg["laser_stimulated"] != "0";
          lp.ln_lambda_min       = std::stod(arg["laser_ln_lambda_min"]);
          lp.ln_lambda_max       = std::stod(arg["laser_ln_lambda_max"]);
          lp.nc_ratio_max        = std::stod(arg["laser_nc_ratio_max"]);
          AssertThrow(lp.intensity > 0.0,
                      dealii::ExcMessage("laser_I0_Wcm2 must be positive"));
          solver.set_laser(radhydro::LaserModel(lp, opt.plasma), std::stoi(arg["laser_level"]));
          if (rank == 0)
            {
              const double nc_code = solver.laser().critical_density();
              std::cout << "  laser: wavelength " << lp.wavelength_um << " um, I0 = "
                        << arg["laser_I0_Wcm2"] << " W/cm^2, spot " << arg["laser_spot_um"]
                        << " um (" << (lp.gaussian_spot ? "gaussian" : "flat top")
                        << "), envelope " << arg["laser_envelope"] << ", Zbar = " << arg["Zbar"]
                        << ", n_c = " << nc_code << " (code) = "
                        << nc_code / (units.L0 * units.L0 * units.L0) << " cm^-3" << std::endl;
            }
        }

      // --------------------------------------------------------- coupling
      const coupling::Brick brick = radhydro::make_coupling_brick(geo, true);
      const coupling::Grid  grid(brick, coupling_level);

      PhaseSpaceRTE::CouplingTransport tr(arg);
      tr.material().set_light_speed(std::stod(arg["c_light"]));
      const auto &model = tr.material().get_model();

      if (rank == 0)
        {
          std::cout << "radhydro_transport: fluid level " << fluid_level << " ("
                    << (1 << fluid_level) << " x " << (1 << fluid_level) << " cells), coupling grid "
                    << grid.n0() << " x " << grid.n1() << ", transport level " << arg["rte_level"]
                    << ", " << n_ranks << " ranks" << std::endl;
          std::cout << "  gray model: kappa_a = " << model.kappa0 << " rho^" << model.a << " T^-"
                    << model.b << ", sigma_s = " << model.sigma0 << " rho, stefan = "
                    << model.stefan << ", bc = " << arg["bc"] << std::endl;
          std::cout << "  groups = " << tr.n_groups() << ", Fleck-Cummings = " << (fc_on ? 1 : 0)
                    << ", c_light = " << arg["c_light"]
                    << ", radiation pressure = " << (opt.radiation_pressure ? 1 : 0) << std::endl;
          if (domain_r != 1.0 || domain_z != 1.0)
            std::cout << "  domain: r in [0, " << domain_r << "], z in [0, " << domain_z
                      << "] (code units)" << std::endl;
          if (have_init)
            std::cout << "  init: " << arg["init"] << " ("
                      << (init.profile ? "profile z, radial " + init.radial : "grid 2d") << ", "
                      << (init.physical ? "physical" : "code") << " units)" << std::endl;
          if (freeze_hydro)
            std::cout << "  frozen hydrodynamics: rho and velocity frozen, temperature "
                      << (freeze_temperature ? "frozen" : "advanced by dT = dt q / (rho c_v)")
                      << std::endl;
          if (units_on)
            std::cout << "  units: preset " << arg["units"] << " (L0 = " << units.L0
                      << " cm, t0 = " << units.t0 << " s, rho0 = " << units.rho0
                      << " g/cm^3, T0 = " << units.T0 << " eV)" << std::endl;
        }

      std::vector<coupling::MaterialCell>  mat;
      std::vector<coupling::RadiationCell> rad;

      // ------------------------------------------------------------- loop
      double t         = 0.0;
      int    step      = 0;
      double E_escaped = 0.0; // physical units (2 pi included)
      double E_inband  = 0.0; // the same, inside the in-band window
      double esc_last  = 0.0, emi_last = 0.0, inband_last = 0.0;
      auto   d         = solver.diagnostics(t, 0.0);
      const double E0  = d.energy, mass0 = d.mass;

      if (rank == 0)
        {
          std::cout << std::endl
                    << "initial: mass = " << std::setprecision(12) << d.mass << ", energy = " << d.energy
                    << std::endl;
          if (verbose)
            std::cout << "step        t          dt      E_fluid   dE_fluid   injected   escaped_cum"
                         "   GMRES  balance_defect   max|force|" << std::endl;
        }

      // freeze_hydro: the driver owns (rho, T). The fluid solver is
      // initialized but never advanced, so one export is the initial state.
      if (freeze_hydro)
        radhydro::export_material(solver, grid, mat);
      double max_rel_dT = 0.0;
      int    n_clamped  = 0;

      while (t < t_end - 1e-14 && (max_steps <= 0 || step < max_steps))
        {
          double dt = freeze_hydro && !arg["dt_freeze"].empty() ? std::stod(arg["dt_freeze"])
                                                              : solver.compute_dt();
          if (t + dt > t_end)
            dt = t_end - t;

          // 1. fluid -> transport. The FC factor of this step is set first:
          // the material field recomputes its coefficients in set_material_grid
          // freeze_hydro advances T explicitly, so the Fleck-Cummings
          // linearization is switched off (f = 1) there.
          tr.set_time_step(freeze_hydro ? 0.0 : (fc_on ? dt : 0.0));
          if (!freeze_hydro)
            radhydro::export_material(solver, grid, mat);

          // 2. steady transport on the material grid
          tr.set_material_grid(grid, mat);
          tr.solve();
          rad = tr.radiation();

          // 3. transport -> fluid: the net radiative power density
          if (!freeze_hydro)
            {
              if (!solver.has_radiation_source())
                solver.set_radiation_source(grid, rad);
              else
                solver.update_radiation_source(rad);
            }

          // the escaping power of this step (physical units)
          double esc = 0.0;
          for (const double v : tr.escape())
            esc += v;
          esc_last = 2.0 * pi * esc;
          emi_last = total_emission(grid, mat, model);
          inband_last = 2.0 * pi * tr.inband_escape();
          E_escaped += esc_last * dt;
          E_inband += inband_last * dt;

          // the steady transport balance of this step (r-weighted measure):
          //   integral of q + escaping power = 0
          const double balance = (integral_q(grid, rad) + esc) / std::max(esc, 1e-300);

          if (skip_fluid)
            {
              ++step;
              break;
            }

          // 4. the fluid step (frozen: only the material temperature moves)
          if (freeze_hydro)
            {
              max_rel_dT = 0.0;
              n_clamped  = 0;
              if (!freeze_temperature)
                for (std::size_t c = 0; c < mat.size(); ++c)
                  {
                    const double rho = mat[c].rho;
                    const double T0c = mat[c].T;
                    if (!(rho > 0.0) || !(T0c > 0.0))
                      continue;
                    const double q = rad[c].q;
                    // dT = dt q / (rho c_v), explicit; subcycled so that no
                    // sub-step changes T by more than half of it
                    double cv = eos->specific_heat(rho, rho * gas_constant * T0c);
                    if (!(cv > 0.0))
                      continue;
                    const double dT   = dt * q / (rho * cv);
                    int          nsub = 1;
                    if (!(std::abs(dT) <= 0.5 * T0c))
                      nsub = int(std::min(64.0, std::ceil(std::abs(dT) / (0.5 * T0c))));
                    const double dts = dt / nsub;
                    double       T   = T0c;
                    for (int s = 0; s < nsub; ++s)
                      {
                        cv = eos->specific_heat(rho, rho * gas_constant * T);
                        if (!(cv > 0.0))
                          break;
                        T += dts * q / (rho * cv);
                        if (!(T > 1e-6 * T0c))
                          {
                            T = 1e-6 * T0c;
                            ++n_clamped;
                            break;
                          }
                      }
                    max_rel_dT = std::max(max_rel_dT, std::abs(T - T0c) / T0c);
                    mat[c].T   = T;
                    mat[c].cv  = eos->specific_heat(rho, rho * gas_constant * T);
                  }
              t += dt;
              ++step;
              if (rank == 0 && verbose)
                std::cout << std::setw(4) << step << " " << std::setw(10) << std::setprecision(6) << t
                          << " " << std::setw(10) << dt << " " << std::setw(12)
                          << std::setprecision(10) << (freeze_temperature ? 0.0 : max_rel_dT)
                          << " " << std::setw(10) << 0.0 << " " << std::setw(10) << 0.0 << " "
                          << std::setw(12) << E_escaped << " " << std::setw(6) << tr.iterations()
                          << " " << std::setw(14) << std::setprecision(3) << balance << " "
                          << std::setw(12) << std::setprecision(6) << n_clamped << std::endl;
              continue;
            }

          solver.step(dt);
          t += dt;
          ++step;

          const auto b = solver.radiation_budget();
          d            = solver.diagnostics(t, dt);
          double max_force = 0.0;
          for (const auto &c : rad)
            max_force = std::max(max_force, std::abs(c.force[0]) + std::abs(c.force[1]));
          if (rank == 0 && verbose)
            std::cout << std::setw(4) << step << " " << std::setw(10) << std::setprecision(6) << t
                      << " " << std::setw(10) << dt << " " << std::setw(12) << std::setprecision(10)
                      << d.energy << " " << std::setw(10) << (d.energy - E0) << " " << std::setw(10)
                      << b.injected << " " << std::setw(12) << E_escaped << " " << std::setw(6)
                      << tr.iterations() << " " << std::setw(14) << std::setprecision(3) << balance
                      << " " << std::setw(12) << std::setprecision(6) << max_force << std::endl;
        }

      // ------------------------------------------------------ verification
      const auto   budget = solver.radiation_budget();
      const double dE     = d.energy - E0;
      // laser_budget() is collective: every rank has to call it
      double  laser_P_inc = 0.0, laser_P_abs = 0.0, laser_E_inc = 0.0, laser_E_abs = 0.0,
          laser_E_abs_grid = 0.0, laser_tau_max = 0.0;
      int64_t laser_n_crit = 0;
      if (laser_on)
        {
          const auto lb     = solver.laser_budget();
          laser_P_inc       = lb.P_incident;
          laser_P_abs       = lb.P_absorbed;
          laser_E_inc       = lb.E_incident;
          laser_E_abs       = lb.E_absorbed;
          laser_E_abs_grid  = lb.E_absorbed_grid;
          laser_tau_max     = lb.tau_max;
          laser_n_crit      = lb.n_critical;
        }
      if (rank == 0)
        {
          std::cout << std::endl << "steps = " << step << ", t = " << std::setprecision(12) << t
                    << std::endl;
          if (!freeze_hydro)
            {
              std::cout << std::endl << "L3  energy budget of the coupling (physical units)" << std::endl;
              std::cout << "  fluid energy: initial " << E0 << ", final " << d.energy << ", change "
                        << dE << std::endl;
              std::cout << "  radiation injected into the fluid (time integral of q): " << budget.injected
                        << std::endl;
              std::cout << "  radiation escaped through the boundary (time integral):    " << E_escaped
                        << std::endl;
              std::cout << "  radiation work of the force (time integral of force.u): " << budget.work_injected
                        << std::endl;
              std::cout << "  (1) dE_fluid - injected - work = " << (dE - budget.injected - budget.work_injected)
                        << "   (hydrodynamics conserves the energy of the box)" << std::endl;
              if (laser_on)
                std::cout << "  (1') dE_fluid - injected - work - laser absorbed = "
                          << (dE - budget.injected - budget.work_injected - laser_E_abs)
                          << "   (the laser is an energy source of the fluid)" << std::endl;
              std::cout << "  (2) injected + escaped       = " << (budget.injected + E_escaped)
                        << "   (steady transport: emission/absorption vs boundary flux)" << std::endl;
              std::cout << "  (3) dE_fluid + escaped       = " << (dE + E_escaped)
                        << "   (total energy of fluid + radiation)" << std::endl;
              std::cout << "  limiter: clipped = " << budget.clipped << ", limited (leaf, stage) pairs = "
                        << budget.n_limited << ", max clip fraction = " << budget.max_clip_fraction
                        << std::endl;
              std::cout << "  force: momentum (r, z) = (" << budget.momentum[0] << ", "
                        << budget.momentum[1] << "), work requested = " << budget.work_requested
                        << ", work clipped = " << budget.work_clipped << ", limited pairs = "
                        << budget.n_work_limited << std::endl;
              std::cout << "  mass: initial " << mass0 << ", final " << d.mass << ", rel change "
                        << std::abs(d.mass - mass0) / std::abs(mass0) << std::endl;
            }
          else
            {
              std::cout << std::endl
                        << "L3  energy budget of the coupling (frozen hydrodynamics)" << std::endl;
              std::cout << "  rho and the velocity are frozen; the material temperature is "
                        << (freeze_temperature ? "frozen" : "advanced by dT = dt q / (rho c_v)")
                        << std::endl;
              std::cout << "  radiation escaped through the boundary (time integral):    " << E_escaped
                        << std::endl;
              std::cout << "  in-band escaped (time integral):                           " << E_inband
                        << std::endl;
              if (!freeze_temperature)
                std::cout << "  material temperature: max relative change of the last step = "
                          << max_rel_dT << ", cells clamped at 1e-6 T = " << n_clamped << std::endl;
            }

          if (laser_on)
            {
              std::cout << std::endl << "laser budget (run units, 2 pi included)" << std::endl;
              std::cout << "  P_incident = " << laser_P_inc << ", P_absorbed = " << laser_P_abs
                        << std::endl;
              std::cout << "  E_incident = " << laser_E_inc << ", E_absorbed = " << laser_E_abs
                        << " (grid totals " << laser_E_abs_grid << ")" << std::endl;
              std::cout << "  tau_max = " << laser_tau_max << ", cells at or above n_c = "
                        << laser_n_crit << std::endl;
              if (units_on)
                {
                  std::cout << "  P_absorbed = " << units.power_fluid_to_erg_s(laser_P_abs)
                            << " erg/s (" << units.power_fluid_to_erg_s(laser_P_abs) / 1.0e7
                            << " W)" << std::endl;
                  std::cout << "  E_absorbed = " << units.energy_to_erg(laser_E_abs)
                            << " erg (" << units.energy_to_J(laser_E_abs) << " J)" << std::endl;
                }
            }

          std::cout << std::endl << "L4  escape factor of the last step" << std::endl;
          std::cout << "  escaping power " << esc_last << ", total emission " << emi_last
                    << ", ratio " << (emi_last > 0 ? esc_last / emi_last : 0.0)
                    << "   (optically thin limit: 1)" << std::endl;
          std::cout << "  per boundary id (physical units):";
          for (std::size_t b = 0; b < tr.escape().size(); ++b)
            std::cout << "  id " << b << " = " << 2.0 * pi * tr.escape()[b];
          std::cout << std::endl;

          if (tr.n_groups() > 1)
            {
              const int    nb    = int(tr.escape().size());
              double       total = 0.0;
              std::cout << std::endl
                        << "multigroup (" << tr.n_groups() << " groups), escaping power in physical units"
                        << std::endl;
              for (int g = 0; g < tr.n_groups(); ++g)
                {
                  double s = 0.0;
                  for (int b = 0; b < nb; ++b)
                    s += tr.escape_group()[std::size_t(g) * std::size_t(nb) + std::size_t(b)];
                  total += s;
                  std::cout << "  group " << g << ": " << 2.0 * pi * s << std::endl;
                }
              const double inband = tr.inband_escape();
              std::cout << "  in band: " << 2.0 * pi * inband << "  (fraction of the total "
                        << (total > 0 ? inband / total : 0.0) << ")" << std::endl;
            }

          // ------------------------------------------- physical totals
          // Only with units=<preset>: everything is converted with the fluid
          // power scale (see coupling/units.h).
          if (units_on)
            {
              std::cout << std::endl << "physical totals (preset " << arg["units"] << ")" << std::endl;
              std::cout << "  v0 = " << units.v0() << " cm/s, u0 = " << units.u0()
                        << " erg/cm^3, e0 = " << units.e0() << " erg/g, c_code = "
                        << units.c_code() << std::endl;
              std::cout << "  fluid energy: initial " << units.energy_to_erg(E0) << " erg ("
                        << units.energy_to_J(E0) << " J)" << std::endl;
              std::cout << "  escaping power of the last step: " << units.power_fluid_to_erg_s(esc_last)
                        << " erg/s (" << units.power_fluid_to_W(esc_last) << " W)" << std::endl;
              std::cout << "  in-band escaping power:            "
                        << units.power_fluid_to_erg_s(inband_last) << " erg/s ("
                        << units.power_fluid_to_W(inband_last) << " W)" << std::endl;
              std::cout << "  in-band escaped energy (time integral): "
                        << units.energy_to_erg(E_inband) << " erg ("
                        << units.energy_to_J(E_inband) << " J)" << std::endl;
              std::cout << "  NOTE: the radiation sector uses the fluid power scale"
                        << " P0_fluid = u0 v0 L0^2 (the steady transport equation carries no c;"
                        << " see coupling/units.h), so stefan = sigma_SB (K/eV T0)^4 / (u0 v0)"
                        << " and c_light = c_code for the radiation force. The radiation energy"
                        << " density of the dumps is c_code times the physical one in code units."
                        << std::endl;
            }

          // ------------------------------------ collector and CE
          const Collector coll = parse_collector(arg["collector"]);
          const bool      want_ce =
            coll.on || !arg["laser_power"].empty() || !arg["laser_energy"].empty();
          if (want_ce)
            {
              const int    np = tr.hist_nphi(), nm = tr.hist_nmu();
              const int    nb = int(tr.escape().size());
              const auto & hi = tr.inband_histogram();
              double       tot = 0.0;
              for (const double v : hi)
                tot += v;
              std::cout << std::endl << "main pulse diagnostics" << std::endl;
              std::cout << "  solid angle convention: phi in [0, pi] x mu in [-1, 1] with the"
                        << " mirror factor 2, i.e. the full 2 pi of azimuth; the powers below"
                        << " carry the factor 2 pi of the axisymmetric volume and are integrated"
                        << " over ALL directions, not over a cone." << std::endl;
              std::cout << "  in-band power (2 pi): " << 2.0 * pi * tot << " (code units)"
                        << std::endl;
              double coll_p = 0.0;
              if (coll.on)
                {
                  coll_p = collector_power(hi, np, nm, nb, coll);
                  std::cout << "  collector: phi in [" << coll.phi_lo << ", " << coll.phi_hi
                            << "], mu in [" << coll.mu_lo << ", " << coll.mu_hi
                            << "], boundary id "
                            << (coll.bid < 0 ? std::string("all") : std::to_string(coll.bid))
                            << std::endl;
                  std::cout << "  in-band power in the collector (2 pi): " << 2.0 * pi * coll_p
                            << "  (fraction of the in-band 2 pi power: "
                            << (tot > 0 ? coll_p / tot : 0.0) << ")" << std::endl;
                }
              const double P_inband =
                units_on ? units.power_fluid_to_W(2.0 * pi * tot) : 2.0 * pi * tot;
              const double P_coll =
                units_on ? units.power_fluid_to_W(2.0 * pi * coll_p) : 2.0 * pi * coll_p;
              std::cout << "  in-band power (physical): " << P_inband
                        << (units_on ? " W" : " (code units)") << std::endl;
              if (coll.on)
                std::cout << "  in-band power in the collector (physical): " << P_coll
                          << (units_on ? " W" : " (code units)") << std::endl;
              if (!arg["laser_power"].empty())
                {
                  const double Pl = std::stod(arg["laser_power"]);
                  std::cout << "  laser power (absorbed): " << Pl << " W" << std::endl;
                  std::cout << "  CE = in-band 2 pi power / laser power = "
                            << (Pl > 0 ? P_inband / Pl : 0.0) << std::endl;
                  if (coll.on)
                    std::cout << "  CE (collector) = collector in-band power / laser power = "
                              << (Pl > 0 ? P_coll / Pl : 0.0) << std::endl;
                }
              else if (!arg["laser_energy"].empty())
                {
                  const double El = std::stod(arg["laser_energy"]);
                  if (!arg["laser_duration"].empty())
                    {
                      const double Pl = El / std::stod(arg["laser_duration"]);
                      std::cout << "  laser energy " << El << " J over " << arg["laser_duration"]
                                << " s -> laser power " << Pl << " W" << std::endl;
                      std::cout << "  CE = in-band 2 pi power / laser power = "
                                << (Pl > 0 ? P_inband / Pl : 0.0) << std::endl;
                    }
                  else
                    {
                      const double E_ib = units_on ? units.energy_to_J(E_inband) : E_inband;
                      std::cout << "  laser energy (absorbed): " << El << " J" << std::endl;
                      std::cout << "  in-band escaped energy (time integral): " << E_ib
                                << (units_on ? " J" : " (code units)") << std::endl;
                      if (step > 0)
                        std::cout << "  CE = in-band escaped energy / laser energy = "
                                  << (El > 0 ? E_ib / El : 0.0) << std::endl;
                      else
                        std::cout << "  CE = undefined: no time step was taken (the energy ratio"
                                  << " needs a time integral)" << std::endl;
                    }
                }
              else
                std::cout << "  CE: no laser_power / laser_energy given" << std::endl;
              if (laser_on && laser_E_abs > 0.0)
                std::cout << "  CE (absorbed) = in-band escaped energy / laser energy absorbed = "
                          << (E_inband / laser_E_abs) << std::endl;
            }
        }

      // write what the unit layer derived, for the cross check of Python
      if (units_on && rank == 0)
        coupling::write_derived(arg["units_dir"] + "/" + arg["units"] + ".derived", arg["units"],
                               units, derived_extra);

      // ------------------------------------------------- field dump
      // dump=<prefix> (off by default): the state of the last transport
      // solve -- the material it was solved on and the radiation it
      // produced -- the angular histogram of the escaping power and the
      // escaping power of every group, as text files for post processing.
      // Every power is in physical units (the factor 2 pi included).
      const std::string dump = arg.count("dump") ? arg["dump"] : "";
      if (!dump.empty() && rank == 0 && !mat.empty())
        {
          std::ofstream fm(dump + "_material.txt"), fr(dump + "_radiation.txt"),
            fh(dump + "_hist.txt"), fg(dump + "_groups.txt");
          fm << std::setprecision(17);
          fr << std::setprecision(17);
          fh << std::setprecision(17);
          fg << std::setprecision(17);
          const auto &bk = grid.get_brick();
          fm << "# n0 " << grid.n0() << " n1 " << grid.n1() << " lo " << bk.lo[0] << " " << bk.lo[1]
             << " hi " << bk.hi[0] << " " << bk.hi[1] << std::endl;
          fm << "# i j r z rho T cv" << std::endl;
          fr << "# i j r z q energy_density flux_r flux_z force_r force_z" << std::endl;
          for (int j = 0; j < grid.n1(); ++j)
            for (int i = 0; i < grid.n0(); ++i)
              {
                const auto   c  = grid.index(i, j);
                const auto   lo = grid.lo_corner(i, j), hi = grid.hi_corner(i, j);
                const double r = 0.5 * (lo[0] + hi[0]), z = 0.5 * (lo[1] + hi[1]);
                fm << i << " " << j << " " << r << " " << z << " " << mat[c].rho << " " << mat[c].T
                   << " " << mat[c].cv << std::endl;
                fr << i << " " << j << " " << r << " " << z << " " << rad[c].q << " "
                   << rad[c].energy_density << " " << rad[c].flux[0] << " " << rad[c].flux[1] << " "
                   << rad[c].force[0] << " " << rad[c].force[1] << std::endl;
              }
          // the angular histogram [bid][iphi][imu]: phi in [0, pi] (the
          // axisymmetric half space of directions), mu in [-1, 1]
          const auto &h  = tr.escape_histogram();
          const int   np = tr.hist_nphi(), nm = tr.hist_nmu();
          const int   nb = int(tr.escape().size());
          fh << "# nphi " << np << " nmu " << nm << " nb " << nb << std::endl;
          fh << "# bid iphi imu phi_lo phi_hi mu_lo mu_hi power" << std::endl;
          for (int bid = 0; bid < nb; ++bid)
            for (int ip = 0; ip < np; ++ip)
              for (int im = 0; im < nm; ++im)
                {
                  const double p0 = pi * double(ip) / np, p1 = pi * double(ip + 1) / np;
                  const double m0 = -1.0 + 2.0 * double(im) / nm, m1 = -1.0 + 2.0 * double(im + 1) / nm;
                  fh << bid << " " << ip << " " << im << " " << p0 << " " << p1 << " " << m0 << " "
                     << m1 << " " << 2.0 * pi * h[(std::size_t(bid) * np + ip) * nm + im]
                     << std::endl;
                }
          // the escaping power of every group and the edges of the groups
          const int   G  = tr.n_groups();
          const auto &mm = tr.material().material_model();
          fg << "# G " << G << std::endl;
          fg << "# g e_lo e_hi escape" << std::endl;
          for (int g = 0; g < G; ++g)
            {
              double s = 0.0;
              for (int bid = 0; bid < nb; ++bid)
                s += tr.escape_group()[std::size_t(g) * std::size_t(nb) + std::size_t(bid)];
              fg << g << " " << mm.group_edge(g) << " " << mm.group_edge(g + 1) << " " << 2.0 * pi * s
                 << std::endl;
            }
          std::cout << "  dump: " << dump << "_{material,radiation,hist,groups}.txt" << std::endl;

          // ---- the main pulse dumps ----
          // the in-band and the per group angular histograms
          {
            std::ofstream fhI(dump + "_inband_hist.txt"), fhG(dump + "_group_hist.txt");
            fhI << std::setprecision(17);
            fhG << std::setprecision(17);
            fhI << "# in-band angular histogram [bid][iphi][imu], window ["
                << tr.material().inband_lo() << ", " << tr.material().inband_hi()
                << "] eV; power in physical units (2 pi included)" << std::endl;
            fhI << "# nphi " << np << " nmu " << nm << " nb " << nb << std::endl;
            fhI << "# bid iphi imu phi_lo phi_hi mu_lo mu_hi power" << std::endl;
            const auto &hI = tr.inband_histogram();
            for (int bid = 0; bid < nb; ++bid)
              for (int ip = 0; ip < np; ++ip)
                for (int im = 0; im < nm; ++im)
                  {
                    const double p0 = pi * double(ip) / np, p1 = pi * double(ip + 1) / np;
                    const double m0 = -1.0 + 2.0 * double(im) / nm,
                                 m1 = -1.0 + 2.0 * double(im + 1) / nm;
                    fhI << bid << " " << ip << " " << im << " " << p0 << " " << p1 << " " << m0
                        << " " << m1 << " "
                        << 2.0 * pi * hI[(std::size_t(bid) * np + ip) * nm + im] << std::endl;
                  }
            fhG << "# per group angular histogram [g][bid][iphi][imu]" << std::endl;
            fhG << "# G " << G << " nphi " << np << " nmu " << nm << " nb " << nb << std::endl;
            fhG << "# g bid iphi imu phi_lo phi_hi mu_lo mu_hi power" << std::endl;
            const auto &     hG     = tr.escape_histogram_group();
            const std::size_t stride = std::size_t(nb) * np * nm;
            for (int g = 0; g < G; ++g)
              for (int bid = 0; bid < nb; ++bid)
                for (int ip = 0; ip < np; ++ip)
                  for (int im = 0; im < nm; ++im)
                    {
                      const double p0 = pi * double(ip) / np, p1 = pi * double(ip + 1) / np;
                      const double m0 = -1.0 + 2.0 * double(im) / nm,
                                   m1 = -1.0 + 2.0 * double(im + 1) / nm;
                      fhG << g << " " << bid << " " << ip << " " << im << " " << p0 << " " << p1
                          << " " << m0 << " " << m1 << " "
                          << 2.0 * pi * hG[std::size_t(g) * stride +
                                          (std::size_t(bid) * np + ip) * nm + im]
                          << std::endl;
                    }
            std::cout << "  dump: " << dump << "_{inband_hist,group_hist}.txt" << std::endl;
          }

          // the in-band optical thickness map
          {
            std::vector<double> w;
            tr.material().band_weights(w);
            double wsum = 0.0;
            for (const double v : w)
              wsum += v;
            std::ofstream ft(dump + "_tau.txt");
            ft << std::setprecision(17);
            ft << "# in-band optical thickness map of the coupling grid" << std::endl;
            ft << "# GROUP AVERAGE, NOT LINE CENTRE: the opacity of every cell is the"
               << " in-band fraction weighted mean of the group opacities" << std::endl;
            ft << "# (w_g = inband_fraction_group(g), normalized); the transport solver only"
               << " knows group integrated coefficients." << std::endl;
            ft << "# window [" << tr.material().inband_lo() << ", " << tr.material().inband_hi()
               << "] eV, band weight sum = " << wsum << std::endl;
            ft << "# tau_z: from the cell centre along +z to the boundary z = " << bk.hi[1]
               << std::endl;
            ft << "# tau_r: from the cell centre along +r to the boundary r = " << bk.hi[0]
               << std::endl;
            ft << "# tau is dimensionless (invariant under the unit preset); kappa is in"
               << " 1/length of the code units." << std::endl;
            ft << "# i j r z kappa_band_ext kappa_band_abs tau_z_ext tau_r_ext tau_z_abs tau_r_abs"
               << std::endl;
            const int n0 = grid.n0(), n1 = grid.n1();
            std::vector<double> ke(std::size_t(n0) * n1, 0.0), ka(std::size_t(n0) * n1, 0.0);
            for (int j = 0; j < n1; ++j)
              for (int i = 0; i < n0; ++i)
                {
                  const std::size_t c = grid.index(i, j);
                  ke[c]              = tr.material().band_extinction(c, w);
                  ka[c]              = tr.material().band_absorption(c, w);
                }
            for (int j = 0; j < n1; ++j)
              for (int i = 0; i < n0; ++i)
                {
                  const std::size_t c  = grid.index(i, j);
                  const auto        lo = grid.lo_corner(i, j), hi = grid.hi_corner(i, j);
                  const double      r = 0.5 * (lo[0] + hi[0]), z = 0.5 * (lo[1] + hi[1]);
                  double            tze = 0.5 * ke[c] * grid.h(1), tza = 0.5 * ka[c] * grid.h(1);
                  double            tre = 0.5 * ke[c] * grid.h(0), tra = 0.5 * ka[c] * grid.h(0);
                  for (int jj = j + 1; jj < n1; ++jj)
                    {
                      const std::size_t cc = grid.index(i, jj);
                      tze += ke[cc] * grid.h(1);
                      tza += ka[cc] * grid.h(1);
                    }
                  for (int ii = i + 1; ii < n0; ++ii)
                    {
                      const std::size_t cc = grid.index(ii, j);
                      tre += ke[cc] * grid.h(0);
                      tra += ka[cc] * grid.h(0);
                    }
                  ft << i << " " << j << " " << r << " " << z << " " << ke[c] << " " << ka[c] << " "
                     << tze << " " << tre << " " << tza << " " << tra << std::endl;
                }
            std::cout << "  dump: " << dump << "_tau.txt" << std::endl;
          }
        }
    }
  catch (std::exception &exc)
    {
      std::cerr << std::endl
                << "----------------------------------------------------" << std::endl
                << "Exception: " << exc.what() << std::endl
                << "----------------------------------------------------" << std::endl;
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  return 0;
}
