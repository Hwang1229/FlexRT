/* ---------------------------------------------------------------------
 *
 * radhydro_fld: the coupled radiation-hydrodynamics driver with the
 * multi-group flux-limited diffusion (FLD) radiation model.
 *
 * The twin of radhydro_transport.cc (Sn / FlexRT): the same operator
 * splitting, the same fluid solver, the same coupling grid, the same
 * material field and the same diagnostics, so that the two drivers can be
 * run with the same command line and their output compared number by
 * number. Only the radiation solve differs:
 *
 *   1. the fluid solver exports (rho, T, c_v, Z) onto the coupling grid
 *      (radhydro::export_material, conservative in the r-weighted measure)
 *   2. the FLD solver solves the steady (quasi-static) moment equations
 *      of every photon energy group on that material grid
 *      (radhydro::FLDSolver, radhydro/fld.h)
 *   3. the net radiative power density q = absorbed - emitted goes back
 *      into the total energy equation of the fluid, in every RK stage
 *   4. the fluid advances by dt
 *
 * The exchange (grid, records, units) is the contract coupling/exchange.h:
 * every exchanged quantity is a density per unit r-weighted volume
 * (r_c dr dz, no factor 2 pi); the factor 2 pi appears only in the
 * diagnostics of this driver (physical totals).
 *
 * Verification printed at the end:
 *   L3  energy budget of the coupling (identical to the Sn driver)
 *   L4  escape factor = escaping power / total emission (the optically
 *       thin limit would be 1)
 *   FLD the convergence of the limiter iteration, the flux bound of the
 *       limiter and the steady balance of the moment equations
 *
 * Command line: key=value pairs. The keys of the fluid, of the coupling
 * grid, of the physics and of the material model are the ones of
 * radhydro_transport (the transport only keys px, ps, tol, max_its,
 * mesh, output, rte_level, hist_phi, hist_mu are accepted and ignored).
 * The keys of the FLD solver are fld_tol, fld_max_its, fld_picard,
 * fld_picard_tol, fld_relax, fld_marshak.
 *
 * ---------------------------------------------------------------------
 */
#include <coupling/exchange.h>

#include <radhydro/boundary.h>
#include <radhydro/coupling.h>
#include <radhydro/coupling_grid.h>
#include <radhydro/eos.h>
#include <radhydro/fld.h>
#include <radhydro/fluid_solver.h>
#include <radhydro/geometry.h>
#include <radhydro/state.h>

#include <rte/rte_material_grid.h>

#include <hyperforest/connectivity.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
  constexpr double pi = 3.14159265358979323846;

  // the unit square in (r, z): the brick the coupling grid is built on
  std::array<int, 2> brick_trees()
  {
    return {{1, 1}};
  }
  std::array<double, 2> brick_lo()
  {
    return {{0.0, 0.0}};
  }
  std::array<double, 2> brick_hi()
  {
    return {{1.0, 1.0}};
  }

  // total emission of the material grid (optically thin limit of the
  // escaping power), physical units. The same expression as the Sn
  // driver (it does not carry the Fleck-Cummings factor, exactly like
  // the Sn diagnostics, so that the two escape factors are comparable).
  double total_emission(const coupling::Grid &g, const std::vector<coupling::MaterialCell> &cells,
                        const rte_coupling::GrayModel &model)
  {
    double s = 0;
    for (int j = 0; j < g.n1(); ++j)
      for (int i = 0; i < g.n0(); ++i)
        {
          const auto &c = cells[g.index(i, j)];
          double     e = 0.0;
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
} // namespace


int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int rank = 0, n_ranks = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &n_ranks);
  try
    {
      // The keys of the driver itself. The material model keys are the
      // ones radhydro_transport forwards to its transport solver, with
      // the same defaults, so that the same command line configures both
      // drivers. The keys of the transport solver alone (px, ps, tol,
      // max_its, mesh, output, rte_level, hist_phi, hist_mu) are
      // accepted and ignored.
      std::map<std::string, std::string> arg = {
        // fluid
        {"fluid_level", "4"}, {"gamma", "1.4"}, {"gas_constant", "1"},
        {"cfl", "0.4"}, {"order", "2"}, {"rad_sink_fraction", "0.9"},
        {"t_end", "0.05"}, {"max_steps", "0"},
        // coupling grid (rte_level is a transport only key)
        {"coupling_level", "3"}, {"rte_level", "3"},
        // physics of the coupling
        {"fc", "0"}, {"c_light", "1"}, {"radiation_pressure", "1"},
        // the kappa0 of the verified baseline: the transport solver itself
        // defaults to 1, which is a different (much more opaque) problem
        {"kappa0", "0.05"},
        // the gray model
        {"kappa_a", "1"}, {"kappa_b", "0"}, {"sigma0", "0"}, {"stefan", "1"},
        {"groups", "0"}, {"group_emin", "1"}, {"group_emax", "1e4"},
        {"shape_exp", "3"}, {"sigma_shape_exp", "0"}, {"group_kb", "8.617333262e-5"},
        {"inband", "90.9:92.8"}, {"inband_group", "0"}, {"group_edges", ""},
        {"bc", "vacuum"},
        // initial condition: a hot blob in a cold medium
        {"rho", "1"}, {"T_hot", "1"}, {"T_cold", "0.1"}, {"R", "0.3"}, {"z0", "0.5"},
        // rho_cold < 0: the density of the blob is used outside as well
        {"rho_cold", "-1"},
        // skip_fluid=1: one radiation solve on the initial state, no fluid step
        // (the L4 quantities are taken before the fluid step anyway)
        {"skip_fluid", "0"},
        // the FLD solver
        {"fld_tol", "1e-12"}, {"fld_max_its", "20000"}, {"fld_picard", "2000"},
        {"fld_picard_tol", "1e-10"}, {"fld_relax", "1"}, {"fld_marshak", "0.5"},
        // output
        {"verbose", "1"}};

      for (int i = 1; i < argc; ++i)
        {
          const std::string a   = argv[i];
          const auto        pos = a.find('=');
          if (pos == std::string::npos)
            throw std::runtime_error("arguments are key=value pairs: " + a);
          arg[a.substr(0, pos)] = a.substr(pos + 1);
        }
      if (!arg["material_table"].empty())
        throw std::runtime_error("radhydro_fld: material_table is not supported by the FLD driver");
      const bool fc_on = arg["fc"] != "0";

      const int    fluid_level    = std::stoi(arg["fluid_level"]);
      const int    coupling_level = std::stoi(arg["coupling_level"]);
      const double gamma          = std::stod(arg["gamma"]);
      const double gas_constant   = std::stod(arg["gas_constant"]);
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

      // ------------------------------------------------------------ fluid
      auto conn = std::make_shared<hyperforest::Connectivity<2>>(
        hyperforest::Connectivity<2>::brick(brick_trees(), {{false, false}}));
      conn->check();
      const radhydro::BoxGeometry<2> geo =
        radhydro::BoxGeometry<2>::brick(brick_trees(), brick_lo(), brick_hi());

      radhydro::FluidSolver<2>::Options opt;
      opt.cfl                = std::stod(arg["cfl"]);
      opt.second_order       = std::stoi(arg["order"]) != 1;
      opt.axisymmetric       = true;
      opt.initial_level      = fluid_level;
      opt.rad_sink_fraction  = std::stod(arg["rad_sink_fraction"]);
      opt.radiation_pressure = arg["radiation_pressure"] != "0";

      auto eos = std::make_shared<radhydro::IdealGas>(gamma, gas_constant);
      radhydro::FluidSolver<2> solver(MPI_COMM_WORLD, conn, geo, opt, eos);
      for (int f = 0; f < 4; ++f)
        solver.set_boundary(f, radhydro::BoundaryCondition<2>{radhydro::BCType::wall});

      // a hot blob: T = T_hot inside the sphere of radius R around (0, z0)
      solver.initialize([&](const std::array<double, 2> &x, double *W) {
        const double r2 = x[0] * x[0] + (x[1] - z0) * (x[1] - z0);
        const double T  = (r2 <= R * R) ? T_hot : T_cold;
        W[0]            = (r2 <= R * R) ? rho0 : rho_cold;
        W[1]            = 0.0;
        W[2]            = 0.0;
        W[3]            = W[0] * gas_constant * T;
      });

      // --------------------------------------------------------- coupling
      const coupling::Brick brick = radhydro::make_coupling_brick(geo, true);
      const coupling::Grid  grid(brick, coupling_level);

      // The material model: the very same synthetic gray model the Sn
      // driver builds (rte_coupling::GrayModel), with the same defaults
      // and the same group edges.
      rte_coupling::GrayModel model;
      model.kappa0 = std::stod(arg["kappa0"]);
      model.a      = std::stod(arg["kappa_a"]);
      model.b      = std::stod(arg["kappa_b"]);
      model.sigma0 = std::stod(arg["sigma0"]);
      model.stefan = std::stod(arg["stefan"]);
      model.groups          = std::stoi(arg["groups"]);
      model.group_emin      = std::stod(arg["group_emin"]);
      model.group_emax      = std::stod(arg["group_emax"]);
      model.shape_exp       = std::stod(arg["shape_exp"]);
      model.sigma_shape_exp = std::stod(arg["sigma_shape_exp"]);
      model.group_kb        = std::stod(arg["group_kb"]);
      // the in-band window (eV): parsed before the groups, because
      // inband_group=1 builds the group edges from it
      double ib_lo = 90.9, ib_hi = 92.8;
      {
        const std::string ib = arg["inband"];
        const auto        c  = ib.find(':');
        if (c == std::string::npos)
          throw std::runtime_error("inband=<lo>:<hi> (eV)");
        ib_lo = std::stod(ib.substr(0, c));
        ib_hi = std::stod(ib.substr(c + 1));
      }
      const std::string group_edges_arg = arg["group_edges"];
      const bool        inband_group    = arg["inband_group"] != "0";
      if (!group_edges_arg.empty() || inband_group)
        {
          if (!group_edges_arg.empty())
            {
              std::vector<double> edges;
              std::size_t         pos = 0;
              for (;;)
                {
                  const auto        c   = group_edges_arg.find(':', pos);
                  const std::string tok = group_edges_arg.substr(
                    pos, c == std::string::npos ? std::string::npos : c - pos);
                  if (tok.empty())
                    throw std::runtime_error("group_edges=<e_0>:<e_1>:...:<e_G> (eV)");
                  edges.push_back(std::stod(tok));
                  if (c == std::string::npos)
                    break;
                  pos = c + 1;
                }
              model.set_group_edges(edges);
            }
          else
            {
              if (!(model.groups > 1))
                throw std::runtime_error(
                  "inband_group=1 needs groups > 1: the log-uniform grid it refines");
              model.set_group_edges(rte_coupling::group_edges_with_inband(
                model.groups, model.group_emin, model.group_emax, ib_lo, ib_hi));
            }
        }
      rte_coupling::MaterialField field(model);
      field.set_inband(ib_lo, ib_hi);
      field.set_light_speed(std::stod(arg["c_light"]));
      if (arg["bc"] == "blackbody")
        field.set_boundary(rte_coupling::MaterialField::Boundary::blackbody);

      radhydro::FLDOptions fopt;
      fopt.tol            = std::stod(arg["fld_tol"]);
      fopt.max_linear_its = std::stoi(arg["fld_max_its"]);
      fopt.max_picard     = std::stoi(arg["fld_picard"]);
      fopt.picard_tol     = std::stod(arg["fld_picard_tol"]);
      fopt.relax          = std::stod(arg["fld_relax"]);
      fopt.marshak        = std::stod(arg["fld_marshak"]);
      fopt.verbose        = arg["fld_verbose"] == "1";
      fopt.warn           = (rank == 0);
      radhydro::FLDSolver fld(fopt);

      if (rank == 0)
        {
          std::cout << "radhydro_fld: fluid level " << fluid_level << " (" << (1 << fluid_level)
                    << " x " << (1 << fluid_level) << " cells), coupling grid " << grid.n0() << " x "
                    << grid.n1() << ", " << n_ranks << " ranks" << std::endl;
          std::cout << "  gray model: kappa_a = " << model.kappa0 << " rho^" << model.a << " T^-"
                    << model.b << ", sigma_s = " << model.sigma0 << " rho, stefan = " << model.stefan
                    << ", bc = " << arg["bc"] << std::endl;
          std::cout << "  groups = " << model.n_groups() << ", Fleck-Cummings = " << (fc_on ? 1 : 0)
                    << ", c_light = " << arg["c_light"]
                    << ", radiation pressure = " << (opt.radiation_pressure ? 1 : 0) << std::endl;
          std::cout << "  FLD: Levermore-Pomraning limiter, Marshak coefficient "
                    << fopt.marshak << ", relax " << fopt.relax << ", picard tol " << fopt.picard_tol
                    << ", cg tol " << fopt.tol << std::endl;
        }

      std::vector<coupling::MaterialCell>  mat;
      std::vector<coupling::RadiationCell> rad;

      // ------------------------------------------------------------- loop
      double t         = 0.0;
      int    step      = 0;
      double E_escaped = 0.0; // physical units (2 pi included)
      double esc_last  = 0.0, emi_last = 0.0, balance_last = 0.0, intq_last = 0.0, esc_r_last = 0.0;
      auto   d         = solver.diagnostics(t, 0.0);
      const double E0  = d.energy, mass0 = d.mass;

      if (rank == 0)
        {
          std::cout << std::endl
                    << "initial: mass = " << std::setprecision(12) << d.mass << ", energy = " << d.energy
                    << std::endl;
          if (verbose)
            std::cout << "step        t          dt      E_fluid   dE_fluid   injected   escaped_cum"
                         "   picard  balance_defect   max|force|" << std::endl;
        }

      while (t < t_end - 1e-14 && (max_steps <= 0 || step < max_steps))
        {
          double dt = solver.compute_dt();
          if (t + dt > t_end)
            dt = t_end - t;

          // 1. fluid -> radiation. The FC factor of this step is set first:
          // the material field recomputes its coefficients in set_material_grid
          field.set_time_step(fc_on ? dt : 0.0);
          radhydro::export_material(solver, grid, mat);

          // 2. steady FLD on the material grid, one group at a time
          fld.set_material_grid(grid, mat, field);
          fld.solve();
          rad = fld.radiation();

          // 3. radiation -> fluid: the net radiative power density
          if (!solver.has_radiation_source())
            solver.set_radiation_source(grid, rad);
          else
            solver.update_radiation_source(rad);

          // the escaping power of this step (physical units)
          double esc = 0.0;
          for (const double v : fld.escape())
            esc += v;
          esc_last = 2.0 * pi * esc;
          emi_last = total_emission(grid, mat, model);
          E_escaped += esc_last * dt;

          // the steady balance of this step (r-weighted measure):
          //   integral of q + escaping power = 0
          const double balance = (integral_q(grid, rad) + esc) / std::max(esc, 1e-300);
          balance_last         = balance;
          intq_last            = integral_q(grid, rad);
          esc_r_last           = esc;

          if (skip_fluid)
            {
              ++step;
              break;
            }

          // 4. fluid step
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
                      << fld.picard_iterations() << " " << std::setw(14) << std::setprecision(3)
                      << balance << " " << std::setw(12) << std::setprecision(6) << max_force
                      << std::endl;
        }

      // ------------------------------------------------------ verification
      const auto   budget = solver.radiation_budget();
      const double dE     = d.energy - E0;
      if (rank == 0)
        {
          std::cout << std::endl << "steps = " << step << ", t = " << std::setprecision(12) << t
                    << std::endl;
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

          std::cout << std::endl << "L4  escape factor of the last step" << std::endl;
          std::cout << "  escaping power " << esc_last << ", total emission " << emi_last
                    << ", ratio " << (emi_last > 0 ? esc_last / emi_last : 0.0)
                    << "   (optically thin limit: 1)" << std::endl;
          std::cout << "  per boundary id (physical units):";
          for (std::size_t b = 0; b < fld.escape().size(); ++b)
            std::cout << "  id " << b << " = " << 2.0 * pi * fld.escape()[b];
          std::cout << std::endl;

          std::cout << std::endl << "FLD diagnostics of the last solve" << std::endl;
          std::cout << "  limiter iterations (Picard, all groups) = " << fld.picard_iterations()
                    << ", linear iterations (CG, all groups) = " << fld.linear_iterations()
                    << ", converged = " << (fld.converged() ? 1 : 0) << ", last relative change = "
                    << fld.last_change() << std::endl;
          std::cout << "  max |F| / u over the cells = " << fld.max_flux_ratio()
                    << "   (the limiter bounds the face fluxes by the face value)" << std::endl;
          std::cout << "  steady balance (r-weighted measure, no 2 pi): integral of q = "
                    << intq_last << ", escaping power = " << esc_r_last << ", sum = "
                    << (intq_last + esc_r_last) << ", defect / escaping power = " << balance_last
                    << std::endl;

          if (fld.n_groups() > 1)
            {
              const int nb    = radhydro::FLDSolver::n_boundary_ids;
              double    total = 0.0;
              std::cout << std::endl
                        << "multigroup (" << fld.n_groups() << " groups), escaping power in physical units"
                        << std::endl;
              for (int g = 0; g < fld.n_groups(); ++g)
                {
                  double s = 0.0;
                  for (int b = 0; b < nb; ++b)
                    s += fld.escape_group()[std::size_t(g) * std::size_t(nb) + std::size_t(b)];
                  total += s;
                  std::cout << "  group " << g << ": " << 2.0 * pi * s << std::endl;
                }
              const double inband = fld.inband_escape();
              std::cout << "  in band: " << 2.0 * pi * inband << "  (fraction of the total "
                        << (total > 0 ? inband / total : 0.0) << ")" << std::endl;
            }
        }

      // ------------------------------------------------- field dump
      // dump=<prefix> (off by default): the state of the last radiation
      // solve -- the material it was solved on and the radiation it
      // produced -- and the escaping power of every group, as text files
      // for post processing. Every power is in physical units (the factor
      // 2 pi included). The format is the one of radhydro_transport
      // (minus the angular histogram: diffusion has no angular
      // information).
      const std::string dump = arg.count("dump") ? arg["dump"] : "";
      if (!dump.empty() && rank == 0 && !mat.empty())
        {
          std::ofstream fm(dump + "_material.txt"), fr(dump + "_radiation.txt"),
            fg(dump + "_groups.txt");
          fm << std::setprecision(17);
          fr << std::setprecision(17);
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
          // the escaping power of every group and the edges of the groups
          const int   G  = fld.n_groups();
          const auto &mm = field.material_model();
          const int   nb = radhydro::FLDSolver::n_boundary_ids;
          fg << "# G " << G << std::endl;
          fg << "# g e_lo e_hi escape" << std::endl;
          for (int g = 0; g < G; ++g)
            {
              double s = 0.0;
              for (int b = 0; b < nb; ++b)
                s += fld.escape_group()[std::size_t(g) * std::size_t(nb) + std::size_t(b)];
              fg << g << " " << mm.group_edge(g) << " " << mm.group_edge(g + 1) << " " << 2.0 * pi * s
                 << std::endl;
            }
          std::cout << "  dump: " << dump << "_{material,radiation,groups}.txt" << std::endl;
        }
    }
  catch (std::exception &exc)
    {
      if (rank == 0)
        std::cerr << std::endl
                  << "----------------------------------------------------" << std::endl
                  << "Exception: " << exc.what() << std::endl
                  << "----------------------------------------------------" << std::endl;
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  MPI_Finalize();
  return 0;
}
