// ---------------------------------------------------------------------
//
// rte_coupling_driver.cc: the transport solver of the coupling layer,
// driven in-process the way the fluid solver drives it: the problem is
// constructed once, then every fluid step is
//
//   set_material_grid(grid, cells) -> solve() -> radiation() / escape()
//
// The transport solver itself is rte_phase_space.cc; it is included here
// with its main() renamed, so that the driver and the solver live in one
// translation unit (the solver is a template class in a .cc).
//
// The verification cases (test=...):
//
//   equilibrium  uniform isothermal medium, blackbody inflow: the solution
//                must be I = B(T) up to the tolerance of the solver, and
//                the escaping power must be the analytic one
//   slab         uniform absorbing medium with the analytic plane-parallel
//                solution on the boundary: the nodal error against
//                I = B (1 - exp(-kappa z / mu)) must converge
//   hotball      a hot blob in a cold optically thin medium, vacuum
//                boundary: the escaping power against the emission
//                estimate, and the energy balance int q dV = - sum escape
//   twosolve     two different material grids solved in one process
//
// All numbers are printed with 12 digits, so that runs with different
// numbers of MPI ranks can be compared.
//
// ---------------------------------------------------------------------
#define main rte_phase_space_main
#include "rte_phase_space.cc"
#undef main

#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace
{
  using namespace dealii;

  coupling::Brick unit_brick()
  {
    coupling::Brick b;
    b.trees        = {{1, 1}};
    b.lo           = {{0.0, 0.0}};
    b.hi           = {{1.0, 1.0}};
    b.axisymmetric = true;
    return b;
  }

  std::vector<coupling::MaterialCell> uniform_material(const coupling::Grid &g,
                                                      const double          rho,
                                                      const double          T)
  {
    std::vector<coupling::MaterialCell> cells(g.size());
    for (auto &c : cells)
      {
        c.rho = rho;
        c.T   = T;
        c.cv  = 1.0;
        c.Z   = 0.0;
      }
    return cells;
  }

  // a hot blob: the cells whose centre lies in the sphere of radius R
  // around (0, z0) of the (r, z) plane are hot, the others cold
  std::vector<coupling::MaterialCell> blob_material(const coupling::Grid &g,
                                                   const double          rho,
                                                   const double          T_hot,
                                                   const double          T_cold,
                                                   const double          R,
                                                   const double          z0)
  {
    auto cells = uniform_material(g, rho, T_cold);
    for (int j = 0; j < g.n1(); ++j)
      for (int i = 0; i < g.n0(); ++i)
        {
          const auto c = g.center(i, j);
          if (c[0] * c[0] + (c[1] - z0) * (c[1] - z0) <= R * R)
            cells[g.index(i, j)].T = T_hot;
        }
    return cells;
  }

  // the r-weighted volume of the hot cells (the measure the solver sees)
  double hot_volume(const coupling::Grid &                     g,
                    const std::vector<coupling::MaterialCell> &cells,
                    const double                               T_hot)
  {
    double v = 0;
    for (int j = 0; j < g.n1(); ++j)
      for (int i = 0; i < g.n0(); ++i)
        if (cells[g.index(i, j)].T == T_hot)
          v += g.volume(i, j);
    return v;
  }

  double total_q(const coupling::Grid &g, const std::vector<coupling::RadiationCell> &rad)
  {
    double s = 0;
    for (int j = 0; j < g.n1(); ++j)
      for (int i = 0; i < g.n0(); ++i)
        s += rad[g.index(i, j)].q * g.volume(i, j);
    return s;
  }

  double checksum(const coupling::Grid &g, const std::vector<coupling::RadiationCell> &rad)
  {
    double s = 0;
    for (int j = 0; j < g.n1(); ++j)
      for (int i = 0; i < g.n0(); ++i)
        {
          const auto &c = rad[g.index(i, j)];
          s += (std::abs(c.q) + std::abs(c.energy_density) + std::abs(c.flux[0]) +
                std::abs(c.flux[1])) *
               g.volume(i, j);
        }
    return s;
  }

  double max_abs_q(const std::vector<coupling::RadiationCell> &rad)
  {
    double m = 0;
    for (const auto &c : rad)
      m = std::max(m, std::abs(c.q));
    return m;
  }

  double max_abs_u(const std::vector<coupling::RadiationCell> &rad, const double ref)
  {
    double m = 0;
    for (const auto &c : rad)
      m = std::max(m, std::abs(c.energy_density - ref));
    return m;
  }

  // the total escaping power (no 2 pi)
  double total_escape(const std::vector<double> &esc)
  {
    double s = 0;
    for (const double v : esc)
      s += v;
    return s;
  }

  // The difference of two solves on the same coupling grid: the largest
  // relative difference of q, u, F and force over the cells, of the
  // escaping power per boundary id, and whether the two are bitwise equal.
  struct SolveDiff
  {
    double max_rel = 0.0;
    double esc_rel = 0.0;
    bool   exact   = true;
  };

  SolveDiff compare_solves(const std::vector<coupling::RadiationCell> &a,
                           const std::vector<double> &               ea,
                           const std::vector<coupling::RadiationCell> &b,
                           const std::vector<double> &               eb)
  {
    SolveDiff d;
    const auto upd = [&d](const double va, const double vb, double &m) {
      if (va != vb)
        d.exact = false;
      const double den = std::max(std::abs(va), std::abs(vb));
      if (den > 0.0)
        m = std::max(m, std::abs(va - vb) / den);
    };
    for (std::size_t c = 0; c < a.size() && c < b.size(); ++c)
      {
        upd(a[c].q, b[c].q, d.max_rel);
        upd(a[c].energy_density, b[c].energy_density, d.max_rel);
        upd(a[c].flux[0], b[c].flux[0], d.max_rel);
        upd(a[c].flux[1], b[c].flux[1], d.max_rel);
        upd(a[c].force[0], b[c].force[0], d.max_rel);
        upd(a[c].force[1], b[c].force[1], d.max_rel);
      }
    for (std::size_t i = 0; i < ea.size() && i < eb.size(); ++i)
      upd(ea[i], eb[i], d.esc_rel);
    return d;
  }
  // the directory of the radiation file (the coupling files are written
  // into it by every rank)
  void make_output_dir(const std::string &path)
  {
    const auto pos = path.find_last_of('/');
    if (pos != std::string::npos)
      mkdir(path.substr(0, pos).c_str(), 0755);
  }

  void print_escape(const std::vector<double> &esc)
  {
    std::cout << "escape power per boundary id (no 2 pi):" << std::endl;
    for (std::size_t b = 0; b < esc.size(); ++b)
      std::cout << "  id " << b << "  " << std::setprecision(12) << esc[b] << std::endl;
    double s = 0;
    for (const double v : esc)
      s += v;
    std::cout << "  total " << std::setprecision(12) << s << std::endl;
  }
} // namespace


int main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  try
    {
      std::map<std::string, std::string> arg = {
        {"test", "equilibrium"}, {"level", "2"},   {"coupling_level", ""},
        {"px", "1"},             {"ps", "1"},      {"tol", "1e-12"},
        {"max_its", "500"},      {"kappa0", "1"},  {"kappa_a", "1"},
        {"kappa_b", "0"},        {"sigma0", "0"},  {"stefan", "1"},
        {"bc", "vacuum"},        {"hist_phi", "8"}, {"hist_mu", "8"},
        {"rho", "1"},            {"T", "1"},       {"T_cold", "0.1"},
        {"R", "0.3"},            {"z0", "0.5"},    {"radiation", ""},
        {"output", "runs"},      {"mesh", "square"},
        // the Fleck-Cummings factor, the synthetic groups, the radiation force
        {"dt", "0"},             {"steps", "6"},   {"c_light", "1"},
        {"groups", "0"},         {"group_emin", "1"}, {"group_emax", "1e4"},
        {"shape_exp", "3"},      {"sigma_shape_exp", "0"},
        {"group_kb", "8.617333262e-5"}, {"inband", "90.9:92.8"},
        // fixed group edges (see rte_material_grid.h)
        {"group_edges", ""}, {"inband_group", "0"},
        // the table driven material model (test=table)
        {"material_table", ""}, {"table_scale", "1.2"}};
      std::set<std::string> given;
      for (int i = 1; i < argc; ++i)
        {
          const std::string a   = argv[i];
          const auto        pos = a.find('=');
          AssertThrow(pos != std::string::npos && arg.count(a.substr(0, pos)),
                      ExcMessage("unknown argument " + a +
                                 "; usage: rte_coupling_driver [test=equilibrium|slab|hotball|twosolve|fc|stiff|groups|force|table]"
                                 " [dt=0] (Fleck-Cummings, 0 = off) [steps=6] [c_light=1]"
                                 " [groups=0] [group_emin=1] [group_emax=1e4] [shape_exp=3]"
                                 " [sigma_shape_exp=0] [group_kb=8.617333262e-5] [inband=90.9:92.8]"
                                 " [group_edges=<e0>:<e1>:...:<eG>] (fixed group edges, eV)"
                                 " [inband_group=0] (1: the in-band window is exactly one group)"
                                 " [level=2] [coupling_level=<level>] [px=1] [ps=1] [tol=1e-12]"
                                 " [max_its=500] [kappa0=1] [kappa_a=1] [kappa_b=0] [sigma0=0]"
                                 " [stefan=1] [bc=vacuum|blackbody] [hist_phi=8] [hist_mu=8]"
                                 " [rho=1] [T=1] [T_cold=0.1] [R=0.3] [z0=0.5]"
                                 " [radiation=<file>] (write the radiation file of the last solve)"
                                 " [material_table=<file>] (a table driven material model)"
                                 " [table_scale=1.2] (test=table: the emission of the scaled table)"));
          arg[a.substr(0, pos)] = a.substr(pos + 1);
          given.insert(a.substr(0, pos));
        }
      const std::string test = arg["test"];
      if (arg["coupling_level"].empty())
        arg["coupling_level"] = arg["level"];
      // the isothermal test needs the blackbody boundary unless the user
      // asked for something else
      if (test == "equilibrium" && !given.count("bc"))
        arg["bc"] = "blackbody";
      const coupling::Grid grid(unit_brick(), std::stoi(arg["coupling_level"]));
      std::cout << "coupling driver: test=" << test << ", transport level=" << arg["level"]
                << ", coupling level=" << arg["coupling_level"] << " (" << grid.n0() << " x "
                << grid.n1() << " cells), " << Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD)
                << " ranks" << std::endl;

      // the transport problem: constructed once, solved once per material grid
      PhaseSpaceRTE::CouplingTransport tr(arg);
      const auto &                     model = tr.material().get_model();
      const double                     rho   = std::stod(arg["rho"]);
      const double                     T     = std::stod(arg["T"]);
      const double                     B     = model.planck(T);

      if (test == "equilibrium" || test == "twosolve")
        {
          // uniform isothermal medium, blackbody inflow: I = B(T) exactly
          const auto cells = uniform_material(grid, rho, T);
          tr.material().set_boundary(rte_coupling::MaterialField::Boundary::blackbody);
          tr.set_material_grid(grid, cells);
          tr.solve();
          const double err = tr.max_nodal_error([B](const Point<2> &, double, double) { return B; });
          std::cout << "[isothermal] B(T) = " << std::setprecision(12) << B
                    << ", kappa_a = " << model.kappa_a(rho, T) << ", sigma_s = "
                    << model.sigma_s(rho) << ", GMRES its = " << tr.iterations() << std::endl;
          std::cout << "[isothermal] max nodal |I - B| = " << std::setprecision(12) << err
                    << "  (relative " << err / B << ")" << std::endl;
          std::cout << "[isothermal] max |u - 4 pi B| = " << std::setprecision(12)
                    << max_abs_u(tr.radiation(), 4.0 * numbers::PI * B) << ", max |q| = "
                    << max_abs_q(tr.radiation()) << std::endl;
          print_escape(tr.escape());
          std::cout << "[isothermal] analytic escape: id 1 = " << numbers::PI * B
                    << ", id 2 = id 3 = " << 0.5 * numbers::PI * B << ", total = "
                    << 2.0 * numbers::PI * B << std::endl;
          std::cout << "[isothermal] checksum = " << std::setprecision(12)
                    << checksum(grid, tr.radiation()) << std::endl;
          if (!arg["radiation"].empty())
            {
              make_output_dir(arg["radiation"]);
              coupling::write_radiation(arg["radiation"], grid, tr.radiation());
              coupling::Grid                       g2;
              std::vector<coupling::RadiationCell> back;
              coupling::read_radiation(arg["radiation"], g2, back);
              std::cout << "[isothermal] radiation file " << arg["radiation"]
                        << " written and read back: " << back.size() << " records, checksum "
                        << checksum(g2, back) << std::endl;
            }
        }

      if (test == "slab")
        {
          // uniform absorbing medium, the analytic plane-parallel solution
          // on every boundary (it vanishes on the two vacuum faces z = 0, 1)
          const double kap = model.kappa_a(rho, T);
          AssertThrow(model.sigma_s(rho) == 0.0,
                      ExcMessage("test=slab needs a pure absorber (sigma0=0)"));
          const auto ref = [B, kap](const Point<2> &x, const double, const double mu) {
            const double z = x[1];
            if (mu > 1e-300)
              return B * (1.0 - std::exp(-kap * z / mu));
            if (mu < -1e-300)
              return B * (1.0 - std::exp(-kap * (1.0 - z) / (-mu)));
            return B;
          };
          tr.material().set_inflow([ref](const std::array<double, 2> &x, const double phi,
                                        const double mu, const int) {
            return ref(Point<2>(x[0], x[1]), phi, mu);
          });
          const auto cells = uniform_material(grid, rho, T);
          tr.set_material_grid(grid, cells);
          tr.solve();
          const double err = tr.max_nodal_error(ref);
          // the analytic solution jumps from 0 to B at the corners (z = 0, mu = 0)
          // and (z = 1, mu = 0), which no finite element can represent: the
          // nodes of that layer are excluded in the second number
          const auto away = [](const Point<2> &x, const double, const double mu) {
            return std::abs(mu) >= 0.5 && x[1] > 0.05 && x[1] < 0.95;
          };
          const double err_away = tr.max_nodal_error(ref, away);
          std::cout << "[slab] kappa = " << std::setprecision(12) << kap << ", B = " << B
                    << ", GMRES its = " << tr.iterations() << std::endl;
          std::cout << "[slab] max nodal error = " << std::setprecision(12) << err
                    << "  (relative " << err / B << ")" << std::endl;
          std::cout << "[slab] max nodal error away from the corners = " << std::setprecision(12)
                    << err_away << "  (relative " << err_away / B << ")" << std::endl;
          // the analytic escaping power through z = 1:
          //   (1/2) * 2 pi * int_0^1 B (1 - exp(-kappa/mu)) mu dmu
          double     acc = 0;
          const int  n   = 200000;
          for (int k = 0; k < n; ++k)
            {
              const double mu = (k + 0.5) / n;
              acc += B * (1.0 - std::exp(-kap / mu)) * mu / n;
            }
          const double analytic = numbers::PI * acc;
          std::cout << "[slab] escape through z = 1: " << std::setprecision(12) << tr.escape()[3]
                    << "  analytic " << analytic << std::endl;
          print_escape(tr.escape());
          std::cout << "[slab] checksum = " << std::setprecision(12)
                    << checksum(grid, tr.radiation()) << std::endl;
        }

      if (test == "hotball" || test == "twosolve")
        {
          // a hot blob in a cold optically thin medium, vacuum boundary
          const double T_cold = std::stod(arg["T_cold"]);
          const double R      = std::stod(arg["R"]);
          const double z0     = std::stod(arg["z0"]);
          const auto   cells  = blob_material(grid, rho, T, T_cold, R, z0);
          tr.material().set_inflow(nullptr);
          tr.material().set_boundary(rte_coupling::MaterialField::Boundary::vacuum);
          tr.set_material_grid(grid, cells);
          tr.solve();
          const double B_cold = model.planck(T_cold);
          const double kap    = model.kappa_a(rho, T);
          const double vhot   = hot_volume(grid, cells, T);
          double       vtot   = 0;
          for (int j = 0; j < grid.n1(); ++j)
            for (int i = 0; i < grid.n0(); ++i)
              vtot += grid.volume(i, j);
          // optically thin: everything emitted escapes
          const double estimate =
            4.0 * numbers::PI * kap * (B * vhot + B_cold * (vtot - vhot));
          double esc_total = 0;
          for (const double v : tr.escape())
            esc_total += v;
          const double q_int = total_q(grid, tr.radiation());
          std::cout << "[hotball] kappa_a = " << std::setprecision(12) << kap
                    << ", B_hot = " << B << ", B_cold = " << B_cold << ", hot volume = "
                    << vhot << " (analytic 2 R^3 / 3 = " << 2.0 * R * R * R / 3.0 << ")"
                    << std::endl;
          print_escape(tr.escape());
          // the histogram of a boundary must sum up to its escaping power
          for (int b = 0; b < 2 * 2; ++b)
            {
              double hs = 0;
              for (int ip = 0; ip < tr.hist_nphi(); ++ip)
                for (int im = 0; im < tr.hist_nmu(); ++im)
                  hs += tr.escape_histogram()[(std::size_t(b) * tr.hist_nphi() + ip) * tr.hist_nmu() +
                                              im];
              std::cout << "[hotball] histogram id " << b << " sums to " << std::setprecision(12)
                        << hs << "  (escape " << tr.escape()[b] << ")" << std::endl;
            }
          std::cout << "[hotball] escaping power " << std::setprecision(12) << esc_total
                    << "  estimate (all emission escapes) " << estimate << "  ratio "
                    << esc_total / estimate << std::endl;
          std::cout << "[hotball] energy balance: int q dV = " << std::setprecision(12) << q_int
                    << ", -sum escape = " << -esc_total << ", relative defect "
                    << (q_int + esc_total) / esc_total << std::endl;
          std::cout << "[hotball] checksum = " << std::setprecision(12)
                    << checksum(grid, tr.radiation()) << std::endl;
          if (!arg["radiation"].empty())
            {
              make_output_dir(arg["radiation"]);
              coupling::write_radiation(arg["radiation"], grid, tr.radiation());
              std::cout << "[hotball] radiation file " << arg["radiation"] << " written"
                        << std::endl;
            }
        }

      if (test == "twosolve")
        std::cout << "[twosolve] two material grids solved in one process: ok" << std::endl;

      if (test == "fc")
        {
          // uniform isothermal medium, blackbody inflow: I = B for f = 1 and
          // for f < 1, and the energy balance of both
          const auto   cells = uniform_material(grid, rho, T);
          const double dt_fc = std::stod(arg["dt"]);
          const double kap   = model.kappa_a(rho, T);
          tr.material().set_boundary(rte_coupling::MaterialField::Boundary::blackbody);
          for (const double dt : {0.0, dt_fc})
            {
              tr.set_time_step(dt);
              tr.set_material_grid(grid, cells);
              tr.solve();
              const double err = tr.max_nodal_error([B](const Point<2> &, double, double) { return B; });
              double       esc_total = 0;
              for (const double v : tr.escape())
                esc_total += v;
              const double q_int = total_q(grid, tr.radiation());
              std::cout << "[fc] dt = " << std::setprecision(12) << dt << ", f = "
                        << tr.material().fc_factor(0) << ", analytic f = "
                        << 1.0 / (1.0 + 4.0 * numbers::PI * kap * dt * 4.0 * B / T / rho)
                        << ", kappa_a = " << kap << ", sigma_eff = " << tr.material().sigma_eff(0)
                        << std::endl;
              std::cout << "[fc] max nodal |I - B| = " << err << "  (relative " << err / B
                        << "), max |q| = " << max_abs_q(tr.radiation()) << ", max |u - 4 pi B| = "
                        << max_abs_u(tr.radiation(), 4.0 * numbers::PI * B)
                        << ", GMRES its = " << tr.iterations() << std::endl;
              // in the isothermal medium with the blackbody inflow the net
              // exchange vanishes identically (the inflow supplies the
              // escaping power), so int q dV + sum escape is not the balance
              // to check here: test=hotball with dt=... is
              std::cout << "[fc] int q dV = " << q_int
                        << " (0 in equilibrium: the blackbody inflow supplies the escaping power "
                        << esc_total << ")" << std::endl;
              std::cout << "[fc] checksum = " << checksum(grid, tr.radiation()) << std::endl;
            }
        }

      if (test == "stiff")
        {
          // a hot blob in a cold medium (vacuum boundary): the material is
          // stepped with the net power density of the transport solve,
          //   T <- T + q dt / (rho c_v),
          // with a time step that is large against the coupling time. The
          // explicit coupling (f = 1) overshoots, the Fleck-Cummings factor
          // does not.
          const double T_cold = std::stod(arg["T_cold"]);
          const double R      = std::stod(arg["R"]);
          const double z0     = std::stod(arg["z0"]);
          const double dt     = std::stod(arg["dt"]);
          const int    steps  = std::stoi(arg["steps"]);
          const double kap    = model.kappa_a(rho, T);
          std::cout << "[stiff] kappa_a = " << std::setprecision(12) << kap << ", dt = " << dt
                    << ", kappa_a dt = " << kap * dt << ", 4 pi kappa_a dt (dB/dT) / (rho c_v) = "
                    << 4.0 * numbers::PI * kap * dt * 4.0 * B / T / rho << std::endl;
          tr.material().set_inflow(nullptr);
          tr.material().set_boundary(rte_coupling::MaterialField::Boundary::vacuum);
          for (int mode = 0; mode < 2; ++mode)
            {
              auto cells = blob_material(grid, rho, T, T_cold, R, z0);
              tr.set_time_step(mode == 0 ? 0.0 : dt);
              std::cout << "[stiff] " << (mode == 0 ? "explicit (f = 1)" : "Fleck-Cummings")
                        << std::endl;
              for (int s = 0; s < steps; ++s)
                {
                  tr.set_material_grid(grid, cells);
                  tr.solve();
                  if (s == 0)
                    for (std::size_t c = 0; c < cells.size(); ++c)
                      std::cout << "    cell " << c << ": T " << cells[c].T << ", kappa_a "
                                << tr.material().kappa_a(c) << ", B " << tr.material().planck(c)
                                << ", f " << tr.material().fc_factor(c) << ", sigma_eff "
                                << tr.material().sigma_eff(c) << ", q " << tr.radiation()[c].q
                                << ", u " << tr.radiation()[c].energy_density << std::endl;
                  double Tmin = 1e300, Tmax = -1e300, qmax = 0, fmin = 1e300, fmax = -1e300;
                  for (std::size_t c = 0; c < cells.size(); ++c)
                    {
                      const double q = tr.radiation()[c].q;
                      qmax           = std::max(qmax, std::abs(q));
                      fmin           = std::min(fmin, tr.material().fc_factor(c));
                      fmax           = std::max(fmax, tr.material().fc_factor(c));
                      cells[c].T += q * dt / (cells[c].rho * cells[c].cv);
                      Tmin = std::min(Tmin, cells[c].T);
                      Tmax = std::max(Tmax, cells[c].T);
                    }
                  std::cout << "  step " << s << ": f in [" << fmin << ", " << fmax
                            << "], T min " << Tmin << ", T max " << Tmax << ", max |q| " << qmax
                            << ", its " << tr.iterations() << std::endl;
                }
            }
        }

      if (test == "groups")
        {
          const int G = tr.n_groups();
          // the edges of the model (fixed edges, or the log-uniform grid)
          std::cout << "[groups] G = " << G << ", emin = " << model.group_edge(0) << " eV, emax = "
                    << model.group_edge(G) << " eV, k_B = " << model.group_kb << " eV/T, in-band ["
                    << tr.material().inband_lo() << ", " << tr.material().inband_hi() << "] eV"
                    << (model.group_edges.empty() ? "" : " (fixed edges)")
                    << std::endl;
          for (const double Tq : {T, std::stod(arg["T_cold"])})
            {
              std::vector<double> w, dw;
              model.planck_group_weights(Tq, w, dw);
              double sB = 0.0;
              for (int g = 0; g < G; ++g)
                {
                  const double Bg = model.planck_group(g, Tq);
                  sB += Bg;
                  std::cout << "  T = " << Tq << " group " << g << ": E = [" << model.group_edge(g)
                            << ", " << model.group_edge(g + 1) << "] eV, shape " << model.group_shape(g)
                            << ", kappa_a " << model.kappa_a_group(g, rho, Tq) << ", w " << w[g]
                            << ", dw/dT " << dw[g] << ", B_g " << Bg << ", dB_g/dT "
                            << model.dplanck_group(g, Tq) << std::endl;
                }
              const double Bt = model.planck(Tq);
              std::cout << "[groups] T = " << Tq << ": sum_g B_g = " << sB << ", stefan T^4/pi = " << Bt
                        << ", relative defect " << (sB - Bt) / Bt << std::endl;
            }
          // the plane-parallel slab of every group: the analytic inflow of the
          // group and the analytic escaping power through z = 1
          AssertThrow(model.sigma_s(rho) == 0.0,
                      ExcMessage("test=groups needs a pure absorber (sigma0=0)"));
          std::vector<double> Bg, kg;
          Bg.assign(std::size_t(G), 0.0);
          kg.assign(std::size_t(G), 0.0);
          for (int g = 0; g < G; ++g)
            {
              Bg[std::size_t(g)] = model.planck_group(g, T);
              kg[std::size_t(g)] = model.kappa_a_group(g, rho, T);
            }
          tr.material().set_inflow([&tr, &Bg, &kg](const std::array<double, 2> &x, const double,
                                                  const double mu, const int) {
            const std::size_t g  = std::size_t(tr.material().group());
            const double      z  = x[1];
            if (mu > 1e-300)
              return Bg[g] * (1.0 - std::exp(-kg[g] * z / mu));
            if (mu < -1e-300)
              return Bg[g] * (1.0 - std::exp(-kg[g] * (1.0 - z) / (-mu)));
            return Bg[g];
          });
          const auto cells = uniform_material(grid, rho, T);
          tr.set_material_grid(grid, cells);
          tr.solve();
          double sum_g = 0.0;
          for (int g = 0; g < G; ++g)
            {
              double      acc = 0;
              const int   n   = 200000;
              for (int k = 0; k < n; ++k)
                {
                  const double mu = (k + 0.5) / n;
                  acc += Bg[std::size_t(g)] * (1.0 - std::exp(-kg[std::size_t(g)] / mu)) * mu / n;
                }
              const double analytic = numbers::PI * acc;
              const double got     = tr.escape_group()[std::size_t(g) * 4 + 3];
              sum_g += got;
              std::cout << "  group " << g << ": kappa " << kg[std::size_t(g)] << ", B "
                        << Bg[std::size_t(g)] << ", escape through z = 1 " << got << ", analytic "
                        << analytic << ", relative " << (got - analytic) / analytic
                        << ", in-band fraction " << tr.material().inband_fraction_group(g)
                        << std::endl;
            }
          double total = 0;
          for (const double v : tr.escape())
            total += v;
          // the sum over the groups of every boundary id against the total
          double sum_all = 0.0;
          for (int g = 0; g < G; ++g)
            for (int b = 0; b < 4; ++b)
              sum_all += tr.escape_group()[std::size_t(g) * 4 + std::size_t(b)];
          std::cout << "[groups] sum_g escape_g (all boundary ids) = " << sum_all
                    << ", total escape = " << total << ", relative defect "
                    << (sum_all - total) / total << std::endl;
          (void)sum_g;
          std::cout << "[groups] in-band escape = " << tr.inband_escape() << ", fraction "
                    << tr.inband_fraction() << std::endl;
          // the in-band window as a group (fixed edges): exactly one group
          // has a nonzero in-band fraction, and the in-band escaping power is
          // then the escaping power of that group
          {
            int    ng = 0, gi = -1;
            double defect = 0.0;
            for (int g = 0; g < G; ++g)
              if (tr.material().inband_fraction_group(g) > 0.0)
                {
                  ++ng;
                  gi = g;
                  double e = 0.0;
                  for (int b = 0; b < 4; ++b)
                    e += tr.escape_group()[std::size_t(g) * 4 + std::size_t(b)];
                  defect = tr.inband_escape() - e;
                }
            std::cout << "[groups] groups with a nonzero in-band fraction: " << ng;
            if (gi >= 0)
              std::cout << " (group " << gi << ": [" << model.group_edge(gi) << ", "
                        << model.group_edge(gi + 1) << "] eV)";
            std::cout << ", in-band escape minus the escape of that group = " << defect
                      << std::endl;
          }
          std::cout << "[groups] checksum = " << checksum(grid, tr.radiation()) << std::endl;
        }

      if (test == "force")
        {
          // the radiation force density kappa_ext F / c_light of a hot blob
          const double T_cold = std::stod(arg["T_cold"]);
          const double R      = std::stod(arg["R"]);
          const double z0     = std::stod(arg["z0"]);
          const auto   cells  = blob_material(grid, rho, T, T_cold, R, z0);
          tr.material().set_inflow(nullptr);
          tr.material().set_boundary(rte_coupling::MaterialField::Boundary::vacuum);
          double fmax1 = 0.0, fmax2 = 0.0, defect = 0.0, pr = 0.0;
          for (const double c : {1.0, 2.0})
            {
              tr.material().set_light_speed(c);
              tr.set_material_grid(grid, cells);
              tr.solve();
              double fmax = 0.0;
              for (int j = 0; j < grid.n1(); ++j)
                for (int i = 0; i < grid.n0(); ++i)
                  {
                    const auto &  cell = tr.radiation()[grid.index(i, j)];
                    const double k    = tr.material().extinction(grid.index(i, j));
                    fmax = std::max(fmax, std::max(std::abs(cell.force[0]), std::abs(cell.force[1])));
                    defect = std::max(defect, std::max(std::abs(cell.force[0] - k * cell.flux[0] / c),
                                                      std::abs(cell.force[1] - k * cell.flux[1] / c)));
                    pr += cell.force[0] * grid.volume(i, j);
                  }
              std::cout << "[force] c_light = " << c << ": max |force| = " << std::setprecision(12)
                        << fmax << ", int force_r dV = " << pr << ", its " << tr.iterations()
                        << std::endl;
              (c == 1.0 ? fmax1 : fmax2) = fmax;
            }
          std::cout << "[force] max |force - kappa_ext F / c| = " << defect
                    << ", ratio of the maxima (c = 2 against c = 1) = " << fmax2 / fmax1
                    << std::endl;
        }

      if (test == "table")
        {
          // The table driven material model (rte_material_table.h). The first
          // version carries placeholder data only: the coefficients of the gray
          // model are exported into a table, read back, and the transport solve
          // is repeated through the table.
          //   cell + kirchhoff=1   the table says j = kappa_a B: the field uses
          //                        the expressions of the gray path, so the
          //                        result must be bitwise the gray one
          //   cell + kirchhoff=0   the NLTE form of the source (q = f j,
          //                        q_net = f (kappa_a u - 4 pi j)): the same
          //                        physics, round-off differences only
          //   (rho, T) nodes       the same, interpolated from a (rho, T) grid
          //   no dj/dT, dt > 0     the table cannot be linearized: f = 1
          //   j scaled             j != kappa_a B: the NLTE path, the energy
          //                        balance int q dV + escape = 0 still holds
          const double T_cold = std::stod(arg["T_cold"]);
          const double R      = std::stod(arg["R"]);
          const double z0     = std::stod(arg["z0"]);
          const double dt     = std::stod(arg["dt"]);
          const double jscale = std::stod(arg["table_scale"]);
          const auto   cells  = blob_material(grid, rho, T, T_cold, R, z0);
          std::vector<double> crho(cells.size()), cT(cells.size());
          for (std::size_t c = 0; c < cells.size(); ++c)
            {
              crho[c] = cells[c].rho;
              cT[c]   = cells[c].T;
            }
          const std::string dir  = arg["output"];
          const int         rank = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
          const auto        path = [&](const char *name) { return dir + "/" + name; };

          // ---- the gray path: the reference
          tr.material().set_inflow(nullptr);
          tr.material().set_boundary(rte_coupling::MaterialField::Boundary::vacuum);
          tr.set_time_step(0.0);
          tr.set_material_grid(grid, cells);
          tr.solve();
          const auto rad0 = tr.radiation();
          const auto esc0 = tr.escape();
          std::cout << "[table] gray: escape " << std::setprecision(12) << total_escape(esc0)
                    << ", checksum " << checksum(grid, rad0) << ", its " << tr.iterations()
                    << std::endl;

          // ---- the tables, written by rank 0 and read by every rank
          if (rank == 0)
            {
              make_output_dir(path("x"));
              const auto &gm = tr.material().material_model();
              rte_coupling::write_cell_table(path("table_cell_kirchhoff.txt"), gm, crho, cT, true,
                                            true);
              rte_coupling::write_cell_table(path("table_cell_nlte.txt"), gm, crho, cT, true, false);
              rte_coupling::write_cell_table(path("table_cell_nodj.txt"), gm, crho, cT, false,
                                            false);
              rte_coupling::write_cell_table(path("table_cell_scaled.txt"), gm, crho, cT, true,
                                            false, jscale);
              // the nodes of a table must be ascending
              std::vector<double> rhon = {rho}, Tn = {T, T_cold};
              std::sort(rhon.begin(), rhon.end());
              std::sort(Tn.begin(), Tn.end());
              rte_coupling::write_rhoT_table(path("table_rhoT_kirchhoff.txt"), gm, rhon, Tn,
                                            true, true);
            }
          MPI_Barrier(MPI_COMM_WORLD);

          // ---- the solves through the tables
          const auto run_table = [&](const std::string &label, const char *file,
                                     const double dt_v, const bool compare) {
            auto arg2             = arg;
            arg2["material_table"] = path(file);
            arg2["dt"]             = "0";
            PhaseSpaceRTE::CouplingTransport tr2(arg2);
            tr2.set_time_step(dt_v);
            tr2.material().set_inflow(nullptr);
            tr2.material().set_boundary(rte_coupling::MaterialField::Boundary::vacuum);
            tr2.set_material_grid(grid, cells);
            tr2.solve();
            const double q_int = total_q(grid, tr2.radiation());
            const double esc_t = total_escape(tr2.escape());
            std::cout << "[table] " << label << ": model "
                      << tr2.material().material_model().name() << ", kirchhoff "
                      << (tr2.material().material_model().kirchhoff() ? 1 : 0) << ", groups "
                      << tr2.n_groups() << ", dt " << dt_v << ", f(cell 0) "
                      << tr2.material().fc_factor(0) << ", escape " << esc_t
                      << ", checksum " << checksum(grid, tr2.radiation()) << ", its "
                      << tr2.iterations() << std::endl;
            std::cout << "[table]     energy balance: int q dV = " << q_int
                      << ", -sum escape = " << -esc_t << ", relative defect "
                      << (q_int + esc_t) / esc_t << std::endl;
            if (compare)
              {
                const auto d = compare_solves(rad0, esc0, tr2.radiation(), tr2.escape());
                std::cout << "[table]     against the gray solve: max rel diff (q,u,F,force) "
                          << d.max_rel << ", escape " << d.esc_rel
                          << ", bitwise identical " << (d.exact ? "yes" : "no") << std::endl;
              }
          };
          run_table("cell + kirchhoff=1", "table_cell_kirchhoff.txt", 0.0, true);
          run_table("cell + kirchhoff=0", "table_cell_nlte.txt", 0.0, true);
          run_table("(rho,T) nodes + kirchhoff=1", "table_rhoT_kirchhoff.txt", 0.0, true);
          run_table("cell + no dj/dT (dt > 0: f = 1)", "table_cell_nodj.txt",
                    dt > 0.0 ? dt : 1.0, false);
          run_table("cell + j scaled (j != kappa_a B)", "table_cell_scaled.txt", 0.0, false);
          run_table("cell + kirchhoff=1, dt > 0", "table_cell_kirchhoff.txt",
                    dt > 0.0 ? dt : 1.0, false);
        }

      AssertThrow(test == "equilibrium" || test == "slab" || test == "hotball" ||
                    test == "twosolve" || test == "fc" || test == "stiff" || test == "groups" ||
                    test == "force" || test == "table",
                  ExcMessage("unknown test " + test));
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
