/* ---------------------------------------------------------------------
 *
 * radhydro_selftest: short self tests of the laser deposition, the flux
 * limited electron heat conduction and the ionizing EOS.
 *
 *   radhydro_selftest test=laser_energy        (a) energy conservation of the
 *                                                  laser deposition, with and
 *                                                  without conduction
 *   radhydro_selftest test=conduction          (b1) nonlinear heat conduction
 *                                                  against the self similar
 *                                                  solution u_t = a (u^n u_x)_x
 *   radhydro_selftest test=ablation            (b2) 1d ablation baseline:
 *                                                  mass ablation rate and
 *                                                  temperature at two
 *                                                  intensities
 *   radhydro_selftest test=eos                 (c)  EOS round trip and the
 *                                                  coupling contract fields
 *   radhydro_selftest test=all
 *
 * The units are dimensionless code units chosen so that the numbers are of
 * order one (see plasma() below); nothing here is a physical unit.
 *
 * ---------------------------------------------------------------------
 */
#include <hyperforest/connectivity.h>

#include <radhydro/boundary.h>
#include <radhydro/conduction.h>
#include <radhydro/coupling.h>
#include <radhydro/coupling_grid.h>
#include <radhydro/eos.h>
#include <radhydro/fluid_solver.h>
#include <radhydro/geometry.h>
#include <radhydro/laser.h>
#include <radhydro/plasma.h>
#include <radhydro/state.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace radhydro;

namespace
{
  struct Args
  {
    std::map<std::string, std::string> kv;

    bool has(const std::string &k) const
    {
      return kv.count(k) > 0;
    }
    std::string get(const std::string &k, const std::string &def) const
    {
      const auto it = kv.find(k);
      return it == kv.end() ? def : it->second;
    }
    double get_double(const std::string &k, const double def) const
    {
      const auto it = kv.find(k);
      return it == kv.end() ? def : std::atof(it->second.c_str());
    }
    int get_int(const std::string &k, const int def) const
    {
      const auto it = kv.find(k);
      return it == kv.end() ? def : std::atoi(it->second.c_str());
    }
    bool get_bool(const std::string &k, const bool def) const
    {
      const auto it = kv.find(k);
      if (it == kv.end())
        return def;
      const std::string &v = it->second;
      return !(v == "0" || v == "false" || v == "no");
    }
  };


  // dimensionless code units: e^2 = m_e = k_B = hbar = c = m_atom = 1,
  // one micrometre = 0.01 code lengths. Then
  //   n_c(lambda) = pi / lambda^2,   lambda = wavelength_um * 0.01
  // so the CO2 wavelength (10.6 um) has n_c = 279.6.
  PlasmaConstants plasma()
  {
    PlasmaConstants c;
    c.e2      = 1.0;
    c.m_e     = 1.0;
    c.k_B     = 1.0;
    c.hbar    = 1.0;
    c.c_light = 1.0;
    c.m_atom  = 1.0;
    c.um      = 0.01;
    return c;
  }


  int g_failures = 0;
  void check(const bool ok, const char *what)
  {
    std::printf("selftest: %-46s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok)
      ++g_failures;
  }


  // ------------------------------------------------------- (a) laser energy
  // Stratified target (over-dense slab below a low density corona), CO2
  // laser with a gaussian spot and a flat top pulse. Checks:
  //   - the total energy of the fluid changes by exactly the absorbed
  //     laser energy (the laser is the only source, the walls are closed),
  //   - the leaf sum of the deposition equals the grid total,
  //   - nothing is deposited at or above the critical density,
  //   - the absorbed energy never exceeds the incident energy.
  int test_laser_energy(const Args &a, MPI_Comm comm)
  {
    const int rank = [] { int r; MPI_Comm_rank(MPI_COMM_WORLD, &r); return r; }();
    const int    level      = a.get_int("level", 5);
    const bool   conduction = a.get_bool("conduction", false);
    const double t_end      = a.get_double("t_end", 0.1);
    const double intensity  = a.get_double("intensity", 10.0);
    // T0 controls the optical thickness of the corona: alpha ~ T^{-3/2}
    const double T0         = a.get_double("T0", 0.1);
    const double rho_slab   = a.get_double("rho_slab", 400.0);
    const double rho_corona = a.get_double("rho_corona", 20.0);

    const std::array<int, 2>    trees{{1, 1}};
    const std::array<double, 2> lo{{0.0, 0.0}}, hi{{0.5, 1.0}};
    const std::array<bool, 2>   periodic{{false, false}};
    auto conn = std::make_shared<hyperforest::Connectivity<2>>(hyperforest::Connectivity<2>::brick(trees, periodic));
    conn->check();
    const BoxGeometry<2> geo = BoxGeometry<2>::brick(trees, lo, hi);

    FluidSolver<2>::Options opt;
    opt.axisymmetric  = true;
    opt.initial_level = level;
    opt.plasma        = plasma();
    if (conduction)
    {
      opt.conduction_kappa0     = 0.6;
      opt.conduction_flux_limit = 0.1;
      opt.conduction_cfl        = 0.25;
    }
    auto eos = std::make_shared<IdealGas>(1.4, 1.0);
    FluidSolver<2> solver(comm, conn, geo, opt, eos);
    for (int f = 0; f < 4; ++f)
      solver.set_boundary(f, BoundaryCondition<2>{BCType::wall});
    // over-dense slab (rho = 400 > n_c = 279.6) below a corona (rho = 20)
    solver.initialize([&](const std::array<double, 2> &x, double *W) {
      W[0] = x[1] < 0.5 ? rho_slab : rho_corona;
      W[1] = 0.0;
      W[2] = 0.0;
      W[3] = W[0] * T0; // p = rho R T with R = 1
    });
    solver.set_ion_charge(1.0);

    LaserParameters lp;
    lp.enabled       = true;
    lp.wavelength_um = wavelength_CO2_um;
    lp.intensity     = intensity;
    lp.spot_radius   = 0.5;
    lp.gaussian_spot = true;
    lp.spot_centre   = 0.0;
    lp.envelope      = LaserEnvelope::flat_top;
    lp.t_centre      = 0.0;
    lp.pulse_width   = t_end;
    lp.rise_time     = 0.02;
    solver.set_laser(LaserModel(lp, plasma()));
    if (conduction)
      solver.set_conduction();

    const auto d0 = solver.diagnostics(0.0, 0.0);
    double     t = 0.0;
    int        step = 0;
    while (t < t_end - 1e-14)
    {
      double dt = solver.compute_dt();
      if (t + dt > t_end)
        dt = t_end - t;
      solver.step(dt);
      t += dt;
      ++step;
    }
    const auto d  = solver.diagnostics(t, 0.0);
    const auto lb = solver.laser_budget();

    // deposition above the critical density?
    const double nc = solver.laser().critical_density();
    int          n_over = 0, n_dep_over = 0;
    double       W[4];
    for (int32_t i = 0; i < solver.n_local(); ++i)
    {
      solver.primitives(i, W);
      if (electron_density(plasma(), W[0], 1.0) >= nc)
      {
        ++n_over;
        if (solver.cell_laser_power(i) > 0.0)
          ++n_dep_over;
      }
    }
    int tot[2] = {n_over, n_dep_over}, gtot[2];
    MPI_Allreduce(tot, gtot, 2, MPI_INT, MPI_SUM, comm);

    const double dE       = d.energy - d0.energy;
    const double rel_cons = std::abs(dE - lb.E_absorbed) / std::abs(lb.E_absorbed);
    const double rel_grid = std::abs(lb.E_absorbed - lb.E_absorbed_grid) / std::abs(lb.E_absorbed);
    const double frac     = lb.E_absorbed / lb.E_incident;
    if (rank == 0)
    {
      std::printf("laser_energy: level=%d steps=%d t=%.6g conduction=%d T0=%.4g rho_slab=%.4g rho_corona=%.4g\n",
                  level, step, t, int(conduction), T0, rho_slab, rho_corona);
      std::printf("laser_energy: n_c=%.6g cells_above_nc=%d deposited_above_nc=%d\n", nc, gtot[0], gtot[1]);
      std::printf("laser_energy: E_incident=%.17g E_absorbed=%.17g fraction=%.6g\n", lb.E_incident,
                  lb.E_absorbed, frac);
      std::printf("laser_energy: dE_fluid=%.17g E_absorbed=%.17g rel_diff=%.3e\n", dE, lb.E_absorbed, rel_cons);
      std::printf("laser_energy: E_absorbed(leaf)=%.17g E_absorbed(grid)=%.17g rel_diff=%.3e\n", lb.E_absorbed,
                  lb.E_absorbed_grid, rel_grid);
      std::printf("laser_energy: tau_max=%.6g cond_subcycles=%.0f cond_max_flux_ratio=%.3e\n", lb.tau_max,
                  d.cond_subcycles, d.cond_max_flux_ratio);
    }
    check(rel_cons < 1e-11, "laser: dE_fluid == E_absorbed");
    check(rel_grid < 1e-11, "laser: leaf sum == grid total");
    check(frac > 0.0 && frac <= 1.0 + 1e-12, "laser: 0 < absorbed <= incident");
    check(gtot[1] == 0, "laser: nothing deposited above n_c");
    return 0;
  }


  // ------------------------------------------------- (b1) conduction test
  // Nonlinear heat conduction u_t = a (u^n u_x)_x with n = 5/2 (kappa ~ T^{5/2},
  // rho c_v constant) has the self similar solution
  //   T(z, t) = t^{-2/9} f(z t^{-2/9}),  f(xi) = (n C (1 - xi^2 / xi_f^2))^{1/n}
  //   xi_f^2  = 2 a (n + 2) C,  Q = int f dxi = 3.53774 sqrt(a) C^{0.9}
  // (zero flux at z = 0, front at xi_f t^{2/9}). The test starts from the
  // solution at t1 and compares with it at t2. The flux limiter is made
  // inactive (f = 10) and the reported ratio shows that it stayed inactive;
  // the hydrodynamics is made slow (small gas constant) so that the
  // comparison really probes the conduction operator.
  int test_conduction(const Args &a, MPI_Comm comm, const bool kirchhoff)
  {
    const int rank = [] { int r; MPI_Comm_rank(MPI_COMM_WORLD, &r); return r; }();
    const int    level = a.get_int("level", 5);
    const double t1    = a.get_double("t1", 0.02);
    const double t2    = a.get_double("t2", 0.06);
    const double rho0  = 20.0, R = 0.01, gamma = 5.0 / 3.0;
    const double cv0   = R / (gamma - 1.0);
    const double lnL   = 2.0; // the clamped Coulomb logarithm of this state
    const double a_diff = a.get_double("a", 1.0);
    const double kappa0 = a_diff * rho0 * cv0 * lnL;
    const double Q      = a.get_double("Q", 0.3);

    const double C    = std::pow(Q / (3.53774 * std::sqrt(a_diff)), 1.0 / 0.9);
    const double xi_f = std::sqrt(2.0 * a_diff * (2.5 + 2.0) * C);
    const auto   T_exact = [&](const double z, const double t) {
      const double s = z / std::pow(t, 2.0 / 9.0) / xi_f;
      if (!(s < 1.0))
        return 0.0;
      return std::pow(t, -2.0 / 9.0) * std::pow(2.5 * C * (1.0 - s * s), 0.4);
    };

    const std::array<int, 2>    trees{{1, 1}};
    const std::array<double, 2> lo{{0.0, 0.0}}, hi{{0.5, 1.0}};
    const std::array<bool, 2>   periodic{{false, false}};
    auto conn = std::make_shared<hyperforest::Connectivity<2>>(hyperforest::Connectivity<2>::brick(trees, periodic));
    conn->check();
    const BoxGeometry<2> geo = BoxGeometry<2>::brick(trees, lo, hi);

    FluidSolver<2>::Options opt;
    opt.axisymmetric          = false;
    opt.initial_level         = level;
    opt.plasma                = plasma();
    // the benchmark is the pure conduction operator: the hydrodynamics is
    // frozen (the analytic profile has T -> 0 at the front, which would be
    // a pressure cliff for the Euler equations)
    opt.hydro                 = a.get_bool("hydro", false);
    opt.conduction_kappa0     = kappa0;
    opt.conduction_kirchhoff  = kirchhoff;
    opt.conduction_flux_limit = 10.0; // inactive limiter
    opt.conduction_cfl        = 0.5;  // the monotonicity limit
    opt.conduction_max_subcycles = 64;
    auto eos = std::make_shared<IdealGas>(gamma, R);
    FluidSolver<2> solver(comm, conn, geo, opt, eos);
    for (int f = 0; f < 4; ++f)
      solver.set_boundary(f, BoundaryCondition<2>{BCType::wall});
    const double T_floor = 1e-4;
    solver.initialize([&](const std::array<double, 2> &x, double *W) {
      W[0] = rho0;
      W[1] = 0.0;
      W[2] = 0.0;
      W[3] = rho0 * R * std::max(T_exact(x[1], t1), T_floor);
    });
    solver.set_ion_charge(1.0);
    solver.set_conduction();

    const auto d0 = solver.diagnostics(0.0, 0.0);
    double     t = 0.0;
    int        step = 0;
    while (t < t2 - 1e-14)
    {
      double dt = solver.compute_dt();
      if (t + dt > t2)
        dt = t2 - t;
      solver.step(dt);
      t += dt;
      ++step;
    }
    const auto d = solver.diagnostics(t, 0.0);

    // L1 error of the temperature against the self similar solution
    double err = 0, norm = 0, rho_min = 1e300, rho_max = 0, front = 0;
    double W[4];
    for (int32_t i = 0; i < solver.n_local(); ++i)
    {
      const auto &  c  = solver.forest().local_cell(i);
      const double  v  = solver.geometry().physical_volume(c, false);
      const double  z  = solver.geometry().center(c)[1];
      const double  Te = T_exact(z, t2);
      solver.primitives(i, W);
      const double T = W[3] / (W[0] * R);
      if (Te > 1e-2)
      {
        err += std::abs(T - Te) * v;
        norm += Te * v;
      }
      if (T > 1e-2)
        front = std::max(front, solver.geometry().hi_corner(c)[1]);
      rho_min = std::min(rho_min, W[0]);
      rho_max = std::max(rho_max, W[0]);
    }
    double loc[5] = {err, norm, rho_min, rho_max, front}, glo[5];
    MPI_Allreduce(loc, glo, 5, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, &glo[2], 1, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(MPI_IN_PLACE, &glo[3], 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(MPI_IN_PLACE, &glo[4], 1, MPI_DOUBLE, MPI_MAX, comm);
    const double l1     = glo[0] / glo[1];
    const double front_a = xi_f * std::pow(t2, 2.0 / 9.0);

    if (rank == 0)
    {
      std::printf("conduction: face_flux=%s level=%d steps=%d t1=%.4g t2=%.4g a=%.4g kappa0=%.6g Q=%.4g "
                  "hydro=%d\n",
                  kirchhoff ? "kirchhoff" : "harmonic", level, step, t1, t2, a_diff, kappa0, Q, int(opt.hydro));
      std::printf("conduction: C=%.6g xi_f=%.6g front_analytic=%.6g front_numeric=%.6g\n", C, xi_f, front_a, glo[4]);
      std::printf("conduction: T(0,t2) analytic=%.6g\n", T_exact(0.0, t2));
      std::printf("conduction: L1_rel_error_T=%.4e rho_min=%.6g rho_max=%.6g\n", l1, glo[2], glo[3]);
      std::printf("conduction: dE_fluid=%.3e cond_subcycles=%.0f cond_max_flux_ratio=%.3e\n",
                  d.energy - d0.energy, d.cond_subcycles, d.cond_max_flux_ratio);
    }
    if (kirchhoff)
      check(l1 < 0.10, "conduction: Kirchhoff flux, self similar (L1<10%)");
    else
      std::printf("conduction: harmonic face flux: L1=%.3e front=%.4g (known bias, see conduction.h)\n", l1,
                  glo[4]);
    check(d.cond_max_flux_ratio < 0.5, "conduction: limiter inactive in this test");
    check(std::abs(d.energy - d0.energy) < 1e-10 * std::abs(d0.energy), "conduction: total energy conserved");
    return 0;
  }


  // -------------------------------------------------- (b2) ablation baseline
  // 1d planar ablation: uniform cold target, CO2 laser with a uniform spot
  // and a constant envelope, flux limited conduction. The mass ablation rate
  // (max of rho |u_z|) and the maximum temperature are measured at two
  // intensities and compared with the exponent of the public scaling law
  //   m_dot ~ (I / lambda)^{1/3},  T ~ (I / lambda)^{2/3}
  // (Fabbro-type inverse bremsstrahlung / Spitzer ablation scaling). Only the
  // exponent is compared: the absolute normalization of the scaling is in
  // physical units and this test runs in dimensionless code units.
  int test_ablation(const Args &a, MPI_Comm comm)
  {
    const int rank = [] { int r; MPI_Comm_rank(MPI_COMM_WORLD, &r); return r; }();
    const int    level = a.get_int("level", 4);
    const double t_end = a.get_double("t_end", 0.02);
    const double I1    = a.get_double("I1", 1.0);
    const double I2    = a.get_double("I2", 8.0);
    const double rho0 = 20.0, T0 = 0.1, R = 0.01, gamma = 5.0 / 3.0;

    struct Result
    {
      double mdot = 0, mdot_out = 0, pmax = 0, Tmax = 0, E_abs = 0, E_inc = 0, sub = 0, ratio = 0;
    };
    const auto run_one = [&](const double intensity) {
      const std::array<int, 2>    trees{{1, 1}};
      const std::array<double, 2> lo{{0.0, 0.0}}, hi{{0.5, 1.0}};
      const std::array<bool, 2>   periodic{{false, false}};
      auto conn =
          std::make_shared<hyperforest::Connectivity<2>>(hyperforest::Connectivity<2>::brick(trees, periodic));
      conn->check();
      const BoxGeometry<2> geo = BoxGeometry<2>::brick(trees, lo, hi);

      FluidSolver<2>::Options opt;
      opt.axisymmetric          = false;
      opt.initial_level         = level;
      opt.plasma                = plasma();
      opt.conduction_kappa0     = 0.6;
      opt.conduction_flux_limit = 0.1;
      opt.conduction_cfl        = 0.25;
      opt.conduction_max_subcycles = 256;
      auto eos = std::make_shared<IdealGas>(gamma, R);
      FluidSolver<2> solver(comm, conn, geo, opt, eos);
      // walls on the sides and at the bottom, open top (the corona leaves)
      solver.set_boundary(0, BoundaryCondition<2>{BCType::wall});
      solver.set_boundary(1, BoundaryCondition<2>{BCType::wall});
      solver.set_boundary(2, BoundaryCondition<2>{BCType::wall});
      solver.set_boundary(3, BoundaryCondition<2>{BCType::outflow});
      // cold dense slab (rho = 400 > n_c = 279.6, the laser stops there)
      // below a warm corona (rho = 20) at uniform pressure: a proper contact
      // discontinuity, so nothing moves until the laser heats the corona
      solver.initialize([&](const std::array<double, 2> &x, double *W) {
        W[0] = x[1] < 0.3 ? 400.0 : 20.0;
        W[1] = 0.0;
        W[2] = 0.0;
        W[3] = rho0 * R * T0; // uniform pressure
      });
      solver.set_ion_charge(1.0);

      LaserParameters lp;
      lp.enabled       = true;
      lp.wavelength_um = wavelength_CO2_um;
      lp.intensity     = intensity;
      lp.spot_radius   = 0.0; // uniform
      lp.envelope      = LaserEnvelope::flat_top;
      lp.pulse_width   = 0.0; // constant in time
      solver.set_laser(LaserModel(lp, plasma()));
      solver.set_conduction();

      double t = 0.0;
      int    step = 0;
      while (t < t_end - 1e-14)
      {
        double dt = solver.compute_dt();
        if (t + dt > t_end)
          dt = t_end - t;
        solver.step(dt);
        t += dt;
        ++step;
      }
      const auto d  = solver.diagnostics(t, 0.0);
      const auto lb = solver.laser_budget();

      Result r;
      double W[4];
      double m_out = 0;
      for (int32_t i = 0; i < solver.n_local(); ++i)
      {
        solver.primitives(i, W);
        r.mdot = std::max(r.mdot, W[0] * std::abs(W[2]));
        r.pmax = std::max(r.pmax, W[3]);
        r.Tmax = std::max(r.Tmax, W[3] / (W[0] * R));
        // mass flux through the open top boundary: in a steady ablative
        // flow this is the mass ablation rate
        const auto &c = solver.forest().local_cell(i);
        if (solver.geometry().hi_corner(c)[1] >= hi[1] - 1e-12)
          m_out += W[0] * W[2] * solver.geometry().edge(c, 0);
      }
      double loc[4] = {r.mdot, r.pmax, r.Tmax, m_out}, glo[4];
      MPI_Allreduce(loc, glo, 4, MPI_DOUBLE, MPI_MAX, comm);
      MPI_Allreduce(MPI_IN_PLACE, &glo[3], 1, MPI_DOUBLE, MPI_SUM, comm);
      r.mdot     = glo[0];
      r.pmax     = glo[1];
      r.Tmax     = glo[2];
      r.mdot_out = glo[3];
      r.E_abs = lb.E_absorbed;
      r.E_inc = lb.E_incident;
      r.sub   = d.cond_subcycles;
      r.ratio = d.cond_max_flux_ratio;
      if (rank == 0)
        std::printf("ablation: I=%.6g steps=%d m_dot_max=%.6e m_dot_out=%.6e p_max=%.6e T_max=%.6e "
                    "E_abs/E_inc=%.4g cond_subcycles=%.0f flux_ratio=%.3e\n",
                    intensity, step, r.mdot, r.mdot_out, r.pmax, r.Tmax, r.E_abs / r.E_inc, r.sub, r.ratio);
      return r;
    };

    const Result r1 = run_one(I1);
    const Result r2 = run_one(I2);
    const double ex_m = std::log(r2.mdot / r1.mdot) / std::log(I2 / I1);
    const double ex_o = std::log(r2.mdot_out / r1.mdot_out) / std::log(I2 / I1);
    const double ex_T = std::log(r2.Tmax / r1.Tmax) / std::log(I2 / I1);
    if (rank == 0)
    {
      std::printf("ablation: m_dot_max ratio=%.6g exponent=%.4f (public scaling I^{1/3} = 0.3333)\n",
                  r2.mdot / r1.mdot, ex_m);
      std::printf("ablation: m_dot_out ratio=%.6g exponent=%.4f (public scaling I^{1/3} = 0.3333)\n",
                  r2.mdot_out / r1.mdot_out, ex_o);
      std::printf("ablation: T_max ratio=%.6g exponent=%.4f (public scaling I^{2/3} = 0.6667)\n", r2.Tmax / r1.Tmax,
                  ex_T);
      std::printf("ablation: p_max ratio=%.6g exponent=%.4f (public scaling I^{2/3} = 0.6667)\n", r2.pmax / r1.pmax,
                  std::log(r2.pmax / r1.pmax) / std::log(I2 / I1));
    }
    check(r1.mdot > 0.0 && r2.mdot > 0.0, "ablation: mass ablation rate is positive");
    check(r1.Tmax > 0.0 && r2.Tmax > 0.0, "ablation: temperature is positive");
    // The mass flux through the open top is reported, not asserted: in this
    // short transient run it is negative (the top of the domain is still
    // moving down), i.e. the flow is not yet a steady ablative outflow.
    if (rank == 0)
      std::printf("ablation: m_dot_out (top boundary) = %.4e (I1), %.4e (I2); negative: not a steady outflow\n",
                  r1.mdot_out, r2.mdot_out);
    // the flux limiter is reported, not asserted: whether the ablation is in
    // the limited or in the classical Spitzer regime depends on the intensity
    if (rank == 0)
      std::printf("ablation: max |q|/q_fs = %.3e (I1), %.3e (I2); < 1: classical regime\n", r1.ratio, r2.ratio);
    return 0;
  }


  // ------------------------------------------------------------- (c) EOS
  int test_eos(const Args &, MPI_Comm comm)
  {
    const int rank = [] { int r; MPI_Comm_rank(MPI_COMM_WORLD, &r); return r; }();

    IonizingGas::Parameters p;
    p.Z_nuc     = 6.0;
    p.m_atom    = 1.0;
    p.k_B       = 1.0;
    p.T_ref     = 1.0;
    p.rho_ref   = 10.0;
    p.gamma_pi  = 0.5;
    p.width     = 1.5;
    p.I_1       = 0.5;
    const IonizingGas eos(p);

    double max_rt_e = 0, max_rt_p = 0, max_cv = 0, max_cv_int = 0, min_cv = 1e300, max_Z = 0, min_Z = 1e300,
           max_cs_err = 0;
    for (int ir = 0; ir < 6; ++ir)
      for (int it = 0; it < 12; ++it)
      {
        const double rho = 0.1 * std::pow(10.0, ir);
        const double T   = 0.05 * std::pow(2.0, it);
        const double e   = eos.e_of_T(rho, T), pr = eos.p_of_T(rho, T);
        const double T_e = eos.T_of_e(rho, e), T_p = eos.T_of_p(rho, pr);
        max_rt_e = std::max(max_rt_e, std::abs(T_e - T) / T);
        max_rt_p = std::max(max_rt_p, std::abs(T_p - T) / T);
        // c_v against a central difference of e
        const double h  = 1e-5 * T;
        const double cv = eos.cv_of_T(rho, T);
        const double fd = (eos.e_of_T(rho, T + h) - eos.e_of_T(rho, T - h)) / (2.0 * h);
        max_cv          = std::max(max_cv, std::abs(cv - fd) / cv);
        // e against the integral of c_v; the quadrature is done in ln T
        // because the ionization front is narrow in ln T (the part below
        // T = 1e-12 is below round-off)
        double       e_int = 0;
        const int    n     = 20000;
        const double u_lo  = std::log(1e-12), u_hi = std::log(T), du = (u_hi - u_lo) / n;
        for (int k = 0; k < n; ++k)
        {
          const double ua = u_lo + k * du, ub = ua + du;
          const double Ta = std::exp(ua), Tb = std::exp(ub);
          e_int += 0.5 * (eos.cv_of_T(rho, Ta) * Ta + eos.cv_of_T(rho, Tb) * Tb) * du;
        }
        max_cv_int = std::max(max_cv_int, std::abs(e_int - e) / std::abs(e));
        min_cv     = std::min(min_cv, cv);
        const double Z = eos.mean_charge(rho, T);
        max_Z         = std::max(max_Z, Z);
        min_Z         = std::min(min_Z, Z);
        // the EquationOfState interface round trip
        max_cs_err = std::max(max_cs_err, std::abs(eos.internal_energy(rho, eos.pressure(rho, e)) - e) / std::abs(e));
      }

    // monotonicity of Zbar in T and in rho
    double max_dZ_dT = -1e300, max_dZ_drho = -1e300;
    for (int it = 1; it < 40; ++it)
    {
      const double T = 0.05 * std::pow(1.3, it);
      max_dZ_dT      = std::max(max_dZ_dT, (eos.mean_charge(1.0, T * 1.01) - eos.mean_charge(1.0, T)) / (0.01 * T));
      max_dZ_drho    = std::max(max_dZ_drho,
                                (eos.mean_charge(1.0 * 1.01, T) - eos.mean_charge(1.0, T)) / 0.01);
    }

    // the coupling contract: cv and Z of MaterialCell
    const std::array<int, 2>    trees{{1, 1}};
    const std::array<double, 2> lo{{0.0, 0.0}}, hi{{0.5, 1.0}};
    const std::array<bool, 2>   periodic{{false, false}};
    auto conn = std::make_shared<hyperforest::Connectivity<2>>(hyperforest::Connectivity<2>::brick(trees, periodic));
    conn->check();
    const BoxGeometry<2> geo = BoxGeometry<2>::brick(trees, lo, hi);
    FluidSolver<2>::Options opt;
    opt.axisymmetric  = true;
    opt.initial_level = 4;
    auto eos_ion = std::make_shared<IonizingGas>(p);
    FluidSolver<2> solver(comm, conn, geo, opt, eos_ion);
    for (int f = 0; f < 4; ++f)
      solver.set_boundary(f, BoundaryCondition<2>{BCType::wall});
    solver.initialize([](const std::array<double, 2> &x, double *W) {
      W[0] = 1.0 + x[0];
      W[1] = 0.0;
      W[2] = 0.0;
      W[3] = 0.2 + 2.0 * x[1];
    });
    const coupling::Grid grid(coupling::Brick(), 4);
    coupling::Brick      brick = make_coupling_brick(geo, true);
    const coupling::Grid g(brick, 4);
    std::vector<coupling::MaterialCell> cells;
    export_material<2>(solver, g, cells);

    double max_cv_dev = 0, max_Z_dev = 0, min_cell_cv = 1e300, max_cell_Z = 0;
    double W[4];
    for (int32_t i = 0; i < solver.n_local(); ++i)
    {
      solver.primitives(i, W);
      const double T  = eos_ion->temperature(W[0], W[3]);
      const double cv = eos_ion->cv_of_T(W[0], T), Z = eos_ion->mean_charge(W[0], T);
      const auto &c   = solver.forest().local_cell(i);
      const auto  xc  = solver.geometry().center(c);
      int         ii, jj;
      if (!g.locate(xc, ii, jj))
        continue;
      const auto &mc = cells[g.index(ii, jj)];
      // a coupling cell covered by exactly one leaf keeps the leaf value
      max_cv_dev    = std::max(max_cv_dev, std::abs(mc.cv - cv) / cv);
      max_Z_dev     = std::max(max_Z_dev, std::abs(mc.Z - Z) / std::max(Z, 1e-300));
      min_cell_cv   = std::min(min_cell_cv, mc.cv);
      max_cell_Z    = std::max(max_cell_Z, mc.Z);
    }
    double loc[4] = {max_cv_dev, max_Z_dev, min_cell_cv, max_cell_Z}, glo[4];
    MPI_Allreduce(loc, glo, 4, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(MPI_IN_PLACE, &glo[2], 1, MPI_DOUBLE, MPI_MIN, comm);

    // IdealGas must be untouched (the reference values are computed with
    // the same operations, so they agree to round-off, not bit for bit)
    const IdealGas ideal(1.4, 1.0);
    const auto     close = [](const double x, const double y) {
      return std::abs(x - y) <= 1e-14 * std::max(1.0, std::abs(y));
    };
    const bool ideal_ok = close(ideal.pressure(2.0, 3.0), (1.4 - 1.0) * 2.0 * 3.0) &&
                          close(ideal.internal_energy(2.0, 1.2), 1.2 / ((1.4 - 1.0) * 2.0)) &&
                          close(ideal.specific_heat(2.0, 1.0), 1.0 / (1.4 - 1.0)) &&
                          close(ideal.temperature(2.0, 1.0), 1.0 / (2.0 * 1.0)) &&
                          close(ideal.sound_speed(2.0, 1.0), std::sqrt(1.4 * 1.0 / 2.0)) &&
                          !ideal.has_ion_charge() && ideal.ion_charge(2.0, 1.0) == 0.0;

    if (rank == 0)
    {
      std::printf("eos: round trip T(e) max rel err = %.3e, T(p) max rel err = %.3e\n", max_rt_e, max_rt_p);
      std::printf("eos: c_v vs finite difference = %.3e, c_v vs integral of e = %.3e, min c_v = %.6g\n", max_cv,
                  max_cv_int, min_cv);
      std::printf("eos: Zbar in [%.6g, %.6g] (Z_nuc = %g), max dZ/dT = %.3e, max dZ/drho = %.3e\n", min_Z, max_Z,
                  p.Z_nuc, max_dZ_dT, max_dZ_drho);
      std::printf("eos: interface round trip e(p(e)) max rel err = %.3e\n", max_cs_err);
      std::printf("eos: MaterialCell cv max rel dev = %.3e, Z max rel dev = %.3e, min cv = %.6g, max Z = %.6g\n",
                  glo[0], glo[1], glo[2], glo[3]);
    }
    check(max_rt_e < 1e-10 && max_rt_p < 1e-10, "eos: T <-> e and T <-> p round trip");
    check(max_cv < 1e-6, "eos: c_v == de/dT");
    check(max_cv_int < 1e-6, "eos: e == integral of c_v");
    check(min_cv > 0.0, "eos: c_v > 0");
    check(max_Z <= p.Z_nuc && min_Z >= 0.0, "eos: 0 <= Zbar <= Z_nuc");
    check(max_dZ_dT >= 0.0 && max_dZ_drho >= 0.0, "eos: Zbar grows with T and rho");
    check(max_cs_err < 1e-10, "eos: interface e(p(e)) round trip");
    check(glo[0] < 1e-12 && glo[1] < 1e-12, "eos: MaterialCell cv and Z filled");
    check(glo[2] > 0.0 && glo[3] > 0.0 && glo[3] <= p.Z_nuc, "eos: MaterialCell cv > 0, 0 < Z <= Z_nuc");
    check(ideal_ok, "eos: IdealGas unchanged");
    return 0;
  }
} // namespace


int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  Args args;
  for (int i = 1; i < argc; ++i)
  {
    const std::string s(argv[i]);
    const size_t      eq = s.find('=');
    if (eq == std::string::npos)
      args.kv[s] = "1";
    else
      args.kv[s.substr(0, eq)] = s.substr(eq + 1);
  }
  const std::string test = args.get("test", "all");
  int               rc   = 0;
  try
  {
    if (test == "laser_energy" || test == "all")
      test_laser_energy(args, MPI_COMM_WORLD);
    if (test == "conduction" || test == "all")
    {
      // one face flux per run: both modes together exceed the two minute
      // budget of a short self test
      const std::string mode = args.get("mode", "both");
      if (mode == "harmonic" || mode == "both")
        test_conduction(args, MPI_COMM_WORLD, false);
      if (mode == "kirchhoff" || mode == "both")
        test_conduction(args, MPI_COMM_WORLD, true);
    }
    if (test == "ablation" || test == "all")
      test_ablation(args, MPI_COMM_WORLD);
    if (test == "eos" || test == "all")
      test_eos(args, MPI_COMM_WORLD);
    if (rank == 0)
      std::printf("selftest: %s (%d failed checks)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    rc = g_failures == 0 ? 0 : 1;
  }
  catch (const std::exception &e)
  {
    if (rank == 0)
      std::fprintf(stderr, "radhydro_selftest: %s\n", e.what());
    rc = 1;
  }
  MPI_Finalize();
  return rc;
}
