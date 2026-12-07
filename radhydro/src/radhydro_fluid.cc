/* ---------------------------------------------------------------------
 *
 * radhydro_fluid: driver of the compressible fluid solver.
 *
 *   radhydro_fluid problem=sod dim=2 axisymmetric=0 order=2 level=4
 *                  trees=4,1 cfl=0.4 t_end=0.2
 *
 * All arguments are key=value pairs (see radhydro/README.md).
 *
 * Coupling interface (the contract of coupling/exchange.h):
 *   coupling_level=L      level of the coupling grid (default: the level of
 *                         the fluid forest); D = 2 only
 *   material_file=path    write the material of the leaves on the coupling
 *                         grid (material_interval=N: also every N steps)
 *   radiation_file=path   read a radiation grid and use its q as the source
 *   radiation_q=q         uniform q on the coupling grid (debug / regression)
 *   radiation_force=f0,f1 uniform radiation force density on the coupling
 *                         grid (one entry: the same value in both
 *                         directions); the force is never limited
 *   radiation_pressure=0  switch the radiation force off (default 1)
 *   radiation_file_out=path  write the radiation grid and read it back
 *   check_material=1      run the material export check and exit
 *                         (check_refine=1|2 refines a box, check_refine_lo /
 *                          check_refine_hi / check_refine_level, and
 *                          check_material_file=path for the round trip)
 *
 * ---------------------------------------------------------------------
 */
#include <hyperforest/connectivity.h>

#include <radhydro/boundary.h>
#include <radhydro/coupling.h>
#include <radhydro/coupling_grid.h>
#include <radhydro/eos.h>
#include <radhydro/fluid_solver.h>
#include <radhydro/geometry.h>
#include <radhydro/output.h>
#include <radhydro/problems.h>
#include <radhydro/state.h>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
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
    std::vector<double> get_list(const std::string &k) const
    {
      std::vector<double> out;
      const auto          it = kv.find(k);
      if (it == kv.end())
        return out;
      const std::string s = it->second;
      size_t            pos = 0;
      while (pos <= s.size())
      {
        const size_t      c   = s.find(',', pos);
        const std::string tok = s.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
        if (!tok.empty())
          out.push_back(std::atof(tok.c_str()));
        if (c == std::string::npos)
          break;
        pos = c + 1;
      }
      return out;
    }
  };


  template <int D>
  void fill_array(const std::vector<double> &v, std::array<double, D> &a)
  {
    if (v.size() == 1)
      a.fill(v[0]);
    else if (int(v.size()) == D)
      for (int d = 0; d < D; ++d)
        a[d] = v[d];
    else
      throw std::runtime_error("radhydro_fluid: wrong number of entries in a list argument");
  }

  template <int D>
  void fill_array_int(const std::vector<double> &v, std::array<int, D> &a)
  {
    if (v.size() == 1)
      a.fill(int(v[0]));
    else if (int(v.size()) == D)
      for (int d = 0; d < D; ++d)
        a[d] = int(v[d]);
    else
      throw std::runtime_error("radhydro_fluid: wrong number of entries in a list argument");
  }


  // ------------------------------------------------------------ material
  // Check of the material export: the leaves carry the cell averages of
  // rho = 1 + 0.5 x0 and T = 1 + 0.25 x1 (r-weighted in the axisymmetric
  // case), the export is compared with
  //   - the leaf values themselves, bit for bit, where a coupling cell is
  //     covered by exactly one leaf,
  //   - an independent reference on rank 0 (all leaves gathered, brute
  //     force intersection of the boxes, overlap measure 1/2 (r1^2 - r0^2) dz),
  //   - the closed form of the average of the linear fields over the
  //     coupling cell, where the cell is covered by leaves finer than it,
  //   - the total of the exported field against the total of the leaves,
  // and the exchange file is written and read back. Returns 0 if every
  // check passes.
  template <int D>
  int check_material(const Args &a, FluidSolver<D> &solver, const coupling::Grid &grid, const int base_level)
  {
    if (D != 2)
      throw std::runtime_error("radhydro_fluid: check_material needs dim=2");
    int rank;
    MPI_Comm_rank(solver.mpi_comm(), &rank);
    const auto &geo    = solver.geometry();
    const bool  axis   = solver.options().axisymmetric;
    const int   L      = grid.level();
    const int   n_var  = Layout<D>::n_var;
    const bool  refine = a.get_bool("check_refine", false);

    if (refine)
    {
      std::array<double, D> lo{}, hi{};
      for (int d = 0; d < D; ++d)
      {
        lo[d] = 0.25;
        hi[d] = 0.75;
      }
      if (a.has("check_refine_lo"))
        fill_array<D>(a.get_list("check_refine_lo"), lo);
      if (a.has("check_refine_hi"))
        fill_array<D>(a.get_list("check_refine_hi"), hi);
      const int max_lvl = a.get_int("check_refine_level", base_level + 2);
      solver.refine_box(lo, hi, max_lvl, false);
      // check_refine=2: refine the box once more (three leaf levels)
      if (a.get_int("check_refine", 0) >= 2)
        solver.refine_box(lo, hi, max_lvl, false);
    }

    // average of a0 + b0 x_d over [lo, hi], with the r-weighted measure
    // in direction 0 of the axisymmetric case
    const auto avg = [&](const double lo, const double hi, const int d, const double a0, const double b0) {
      if (axis && d == 0)
        return a0 + b0 * (2.0 / 3.0) * (hi * hi * hi - lo * lo * lo) / (hi * hi - lo * lo);
      return a0 + b0 * 0.5 * (lo + hi);
    };

    std::vector<double> &U = solver.state();
    for (int32_t i = 0; i < solver.n_local(); ++i)
    {
      const auto &c  = solver.forest().local_cell(i);
      const auto  lo = geo.lo_corner(c), hi = geo.hi_corner(c);
      double      W[Layout<D>::n_prim];
      W[0] = avg(lo[0], hi[0], 0, 1.0, 0.5);
      for (int d = 0; d < D; ++d)
        W[1 + d] = 0.0;
      W[D + 1] = W[0] * avg(lo[1], hi[1], 1, 1.0, 0.25); // ideal gas with R = 1: p = rho T
      prim_to_cons<D>(W, solver.eos(), &U[size_t(i) * n_var]);
    }

    std::vector<coupling::MaterialCell> cells;
    export_material<D>(solver, grid, cells);

    // all leaves on rank 0: box (4), rho, T, cv, Z, level
    std::vector<double> local(size_t(solver.n_local()) * 9, 0.0);
    {
      double W[Layout<D>::n_prim];
      for (int32_t i = 0; i < solver.n_local(); ++i)
      {
        const auto &c  = solver.forest().local_cell(i);
        const auto  lo = geo.lo_corner(c), hi = geo.hi_corner(c);
        solver.primitives(i, W);
        double *p = &local[size_t(i) * 9];
        p[0]      = lo[0];
        p[1]      = lo[1];
        p[2]      = hi[0];
        p[3]      = hi[1];
        p[4]      = W[0];
        p[5]      = solver.eos().has_temperature() ? solver.eos().temperature(W[0], W[D + 1]) : 0.0;
        p[6]      = solver.eos().specific_heat(W[0], W[D + 1]);
        p[7]      = solver.ion_charge();
        p[8]      = double(c.level);
      }
    }
    std::vector<double> all;
    gather_doubles(solver.mpi_comm(), local, all);
    if (rank != 0)
      return 0;

    const std::size_t nc = grid.size(), nl = all.size() / 9;
    double            dev[4] = {0, 0, 0, 0}, dev_closed[2] = {0, 0};
    double            tot_cell[4] = {0, 0, 0, 0}, tot_leaf[4] = {0, 0, 0, 0};
    int               n_single = 0, n_bit = 0, n_multi = 0, n_closed = 0, n_empty = 0;
    for (int j = 0; j < grid.n1(); ++j)
      for (int i = 0; i < grid.n0(); ++i)
      {
        const auto        glo = grid.lo_corner(i, j), ghi = grid.hi_corner(i, j);
        const std::size_t c   = grid.index(i, j);
        double            w = 0, s[4] = {0, 0, 0, 0}, v1[4] = {0, 0, 0, 0};
        int               cnt = 0, min_lvl = 1000;
        for (std::size_t l = 0; l < nl; ++l)
        {
          const double *p  = &all[l * 9];
          const double  r0 = std::max(glo[0], p[0]), r1 = std::min(ghi[0], p[2]);
          const double  z0 = std::max(glo[1], p[1]), z1 = std::min(ghi[1], p[3]);
          if (!(r1 > r0) || !(z1 > z0))
            continue;
          const double vol = axis ? 0.5 * (r1 * r1 - r0 * r0) * (z1 - z0) : (r1 - r0) * (z1 - z0);
          w += vol;
          ++cnt;
          for (int k = 0; k < 4; ++k)
          {
            s[k]  += vol * p[4 + k];
            v1[k] = p[4 + k];
          }
          min_lvl = std::min(min_lvl, int(p[8]));
        }
        if (cnt == 0)
        {
          ++n_empty;
          continue;
        }
        const double got[4] = {cells[c].rho, cells[c].T, cells[c].cv, cells[c].Z};
        for (int k = 0; k < 4; ++k)
        {
          const double e = cnt == 1 ? v1[k] : s[k] / w;
          dev[k]         = std::max(dev[k], std::abs(got[k] - e) / (std::abs(e) > 0 ? std::abs(e) : 1.0));
          tot_cell[k] += grid.volume(i, j) * got[k];
        }
        if (cnt == 1)
        {
          ++n_single;
          if (got[0] == v1[0] && got[1] == v1[1] && got[2] == v1[2] && got[3] == v1[3])
            ++n_bit;
        }
        else
          ++n_multi;
        if (cnt >= 2 && min_lvl > L) // the cell is a union of finer leaves
        {
          ++n_closed;
          dev_closed[0] = std::max(dev_closed[0], std::abs(got[0] - avg(glo[0], ghi[0], 0, 1.0, 0.5)));
          dev_closed[1] = std::max(dev_closed[1], std::abs(got[1] - avg(glo[1], ghi[1], 1, 1.0, 0.25)));
        }
      }
    for (std::size_t l = 0; l < nl; ++l)
    {
      const double *p   = &all[l * 9];
      const double  vol = axis ? 0.5 * (p[2] * p[2] - p[0] * p[0]) * (p[3] - p[1]) : (p[2] - p[0]) * (p[3] - p[1]);
      for (int k = 0; k < 4; ++k)
        tot_leaf[k] += vol * p[4 + k];
    }

    // exchange file round trip
    const std::string path = a.get("check_material_file", "radhydro/runs/check_material.bin");
    bool              roundtrip = true;
    {
      coupling::Grid                     g2;
      std::vector<coupling::MaterialCell> back;
      coupling::write_material(path, grid, cells);
      coupling::read_material(path, g2, back);
      const auto &b1 = grid.get_brick(), &b2 = g2.get_brick();
      roundtrip = g2.level() == grid.level() && g2.size() == grid.size() && b1.trees == b2.trees &&
                  b1.lo == b2.lo && b1.hi == b2.hi && b1.axisymmetric == b2.axisymmetric &&
                  back.size() == cells.size();
      for (std::size_t c = 0; roundtrip && c < nc; ++c)
        roundtrip = back[c].rho == cells[c].rho && back[c].T == cells[c].T && back[c].cv == cells[c].cv &&
                    back[c].Z == cells[c].Z;
      std::remove(path.c_str());
    }

    double cons[4];
    for (int k = 0; k < 4; ++k)
      cons[k] = std::abs(tot_cell[k] - tot_leaf[k]) / (std::abs(tot_leaf[k]) > 0 ? std::abs(tot_leaf[k]) : 1.0);

    const bool ok = n_empty == 0 && n_bit == n_single && dev[0] < 1e-13 && dev[1] < 1e-13 && dev[2] < 1e-13 &&
                    dev[3] < 1e-13 && dev_closed[0] < 1e-13 && dev_closed[1] < 1e-13 && cons[0] < 1e-13 &&
                    cons[1] < 1e-13 && roundtrip;
    std::printf("material_export: cells=%zu leaves=%zu coupling_level=%d axisymmetric=%d refined=%d\n", nc, nl, L,
                int(axis), int(refine));
    std::printf("material_export: single=%d multi=%d bitwise_equal=%d/%d uncovered=%d\n", n_single, n_multi,
                n_bit, n_single, n_empty);
    std::printf("material_export: max_rel_dev_vs_reference rho=%.3e T=%.3e cv=%.3e Z=%.3e\n", dev[0], dev[1],
                dev[2], dev[3]);
    std::printf("material_export: closed_form_cells=%d max_abs_dev rho=%.3e T=%.3e\n", n_closed, dev_closed[0],
                dev_closed[1]);
    std::printf("material_export: total_rel_diff rho=%.3e T=%.3e cv=%.3e Z=%.3e\n", cons[0], cons[1], cons[2],
                cons[3]);
    std::printf("material_export: file_roundtrip=%s\n", roundtrip ? "ok" : "FAILED");
    std::printf("material_export: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }


  template <int D>
  int run(const Args &a, MPI_Comm comm)
  {
    int rank;
    MPI_Comm_rank(comm, &rank);

    const std::string name  = a.get("problem", "sod");
    const bool        axis  = a.get_bool("axisymmetric", false);
    const double      gamma = a.get_double("gamma", 1.4);

    Problem<D> P = make_problem<D>(name, axis, gamma);
    if (a.has("level"))
      P.level = a.get_int("level", P.level);
    if (a.has("trees"))
      fill_array_int<D>(a.get_list("trees"), P.trees);
    if (a.has("lo"))
      fill_array<D>(a.get_list("lo"), P.lo);
    if (a.has("hi"))
      fill_array<D>(a.get_list("hi"), P.hi);
    if (a.has("periodic"))
    {
      const auto v = a.get_list("periodic");
      if (v.size() == 1)
        P.periodic.fill(v[0] != 0);
      else if (int(v.size()) == D)
        for (int d = 0; d < D; ++d)
          P.periodic[d] = v[d] != 0;
      else
        throw std::runtime_error("radhydro_fluid: periodic needs 1 or D entries");
    }
    if (a.has("t_end"))
      P.t_end = a.get_double("t_end", P.t_end);
    if (a.has("dir"))
      P.dir = a.get_int("dir", P.dir);
    if (a.has("bc"))
      for (int f = 0; f < 2 * D; ++f)
        P.bc[f] = bc_type_from_string(a.get("bc", "wall"));
    for (int f = 0; f < 2 * D; ++f)
      if (a.has("bc" + std::to_string(f)))
        P.bc[f] = bc_type_from_string(a.get("bc" + std::to_string(f), "wall"));

    // inflow state: inflow=rho,u0,...,p
    BoundaryCondition<D> inflow;
    inflow.type = BCType::inflow;
    if (a.has("inflow"))
    {
      const auto v = a.get_list("inflow");
      if (int(v.size()) != D + 2)
        throw std::runtime_error("radhydro_fluid: inflow=rho,u0,...,p needs D + 2 entries");
      inflow.rho = v[0];
      for (int d = 0; d < D; ++d)
        inflow.u[d] = v[1 + d];
      inflow.p = v[D + 1];
    }

    auto conn = std::make_shared<hyperforest::Connectivity<D>>(
      hyperforest::Connectivity<D>::brick(P.trees, P.periodic));
    conn->check();
    const BoxGeometry<D> geo = BoxGeometry<D>::brick(P.trees, P.lo, P.hi);

    typename FluidSolver<D>::Options opt;
    opt.cfl           = a.get_double("cfl", 0.4);
    opt.second_order  = a.get_int("order", 2) != 1;
    opt.limiter_theta = a.get_double("theta", 1.5);
    opt.axisymmetric  = P.axisymmetric;
    opt.initial_level = P.level;
    opt.radiation_pressure = a.get_bool("radiation_pressure", true);

    auto eos = std::make_shared<IdealGas>(gamma);
    FluidSolver<D> solver(comm, conn, geo, opt, eos);
    for (int f = 0; f < 2 * D; ++f)
    {
      BoundaryCondition<D> bc = P.bc[f] == BCType::inflow ? inflow : BoundaryCondition<D>{P.bc[f]};
      solver.set_boundary(f, bc);
    }
    solver.initialize(P.ic);

    // ------------------------------------------------- coupling interface
    // Only built when a coupling argument is given: the coupling grid is
    // two-dimensional, D = 3 runs do not touch it.
    const bool need_coupling = a.get_bool("check_material", false) || a.has("material_file") ||
                               a.has("radiation_file") || a.has("radiation_q") ||
                               a.has("radiation_force") || a.has("radiation_file_out");
    coupling::Grid                       cpl_grid, src_grid;
    std::vector<coupling::RadiationCell> rad;
    const std::string                    rad_file      = a.get("radiation_file", "");
    const std::string                    rad_file_out  = a.get("radiation_file_out", "");
    const double                         rad_q_uniform = a.get_double("radiation_q", 0.0);
    std::array<double, 2>                rad_force{{0.0, 0.0}};
    if (a.has("radiation_force"))
      fill_array<2>(a.get_list("radiation_force"), rad_force);
    bool rad_roundtrip = false;
    if (need_coupling)
    {
      const coupling::Brick cpl_brick = make_coupling_brick(geo, P.axisymmetric);
      cpl_grid                        = coupling::Grid(cpl_brick, a.get_int("coupling_level", P.level));
      src_grid                        = cpl_grid;

      if (a.get_bool("check_material", false))
        return check_material<D>(a, solver, cpl_grid, P.level);

      // radiation source: a file, or a uniform q (debug / regression path)
      if (!rad_file.empty())
      {
        coupling::Grid g;
        coupling::read_radiation(rad_file, g, rad);
        const auto &b1 = g.get_brick(), &b2 = cpl_grid.get_brick();
        if (g.level() != cpl_grid.level() || b1.trees != b2.trees || b1.lo != b2.lo || b1.hi != b2.hi ||
            b1.axisymmetric != b2.axisymmetric)
          throw std::runtime_error("radhydro_fluid: the radiation file does not match the coupling grid");
        src_grid = g;
      }
      else if (a.has("radiation_q") || a.has("radiation_force") || !rad_file_out.empty())
      {
        rad.assign(cpl_grid.size(), coupling::RadiationCell());
        for (auto &c : rad)
        {
          c.q        = rad_q_uniform;
          c.force[0] = rad_force[0];
          c.force[1] = rad_force[1];
        }
        if (!rad_file_out.empty())
        {
          if (rank == 0)
            coupling::write_radiation(rad_file_out, cpl_grid, rad);
          MPI_Barrier(comm);
          coupling::Grid                       g;
          std::vector<coupling::RadiationCell> back;
          coupling::read_radiation(rad_file_out, g, back); // the round trip is the source
          // the file must give every field back bit for bit (6 doubles)
          bool same = back.size() == rad.size() && g.level() == cpl_grid.level() &&
                      g.get_brick().axisymmetric == cpl_grid.get_brick().axisymmetric;
          for (std::size_t c = 0; same && c < rad.size(); ++c)
            same = back[c].q == rad[c].q && back[c].energy_density == rad[c].energy_density &&
                   back[c].flux[0] == rad[c].flux[0] && back[c].flux[1] == rad[c].flux[1] &&
                   back[c].force[0] == rad[c].force[0] && back[c].force[1] == rad[c].force[1];
          rad_roundtrip = same;
          rad           = back;
          src_grid      = g;
        }
      }
      if (!rad.empty())
        solver.set_radiation_source(src_grid, rad);
    }

    // material of the leaves on the coupling grid (collective)
    const auto write_material_grid = [&](const std::string &path) {
      std::vector<coupling::MaterialCell> cells;
      export_material<D>(solver, cpl_grid, cells);
      if (rank == 0)
        coupling::write_material(path, cpl_grid, cells);
    };

    // total momentum (physical units), for the conservation report
    const auto total_momentum = [&]() {
      std::array<double, D> loc{}, glo{};
      double               W[Layout<D>::n_prim];
      for (int32_t i = 0; i < solver.n_local(); ++i)
      {
        const double v = solver.geometry().physical_volume(solver.forest().local_cell(i),
                                                           solver.options().axisymmetric);
        solver.primitives(i, W);
        for (int d = 0; d < D; ++d)
          loc[d] += W[0] * W[1 + d] * v;
      }
      MPI_Allreduce(loc.data(), glo.data(), D, MPI_DOUBLE, MPI_SUM, comm);
      return glo;
    };
    const auto mom0 = total_momentum();

    // ------------------------------------------------------------ output
    const std::string diag_file   = a.get("diag", "");
    const std::string vtk_prefix  = a.get("vtk", "");
    const std::string state_file  = a.get("state", "");
    const std::string prof_file   = a.get("profile", "");
    const int         out_every   = a.get_int("out_interval", 0);
    const std::string material_file     = a.get("material_file", "");
    const int         material_interval = a.get_int("material_interval", 0);
    const bool        amr         = a.get_bool("amr", false);
    const int         amr_every   = a.get_int("amr_interval", 5);
    const double      refine_tol  = a.get_double("refine_tol", 0.2);
    const double      coarsen_tol = a.get_double("coarsen_tol", 0.02);
    const int         max_level   = a.get_int("max_level", P.level + 3);
    const bool        repartition = a.get_bool("repartition", false);
    const int         prof_bins   = a.get_int("profile_bins", 64);
    const double      prof_rmax   = a.get_double("profile_rmax", 0.5);

    if (rank == 0)
    {
      std::printf("# radhydro_fluid problem=%s dim=%d axisymmetric=%d order=%d gamma=%g\n", name.c_str(), D,
                  int(P.axisymmetric), opt.second_order ? 2 : 1, gamma);
      std::printf("cells:");
      for (int d = 0; d < D; ++d)
        std::printf(" %d", P.trees[d] * (1 << P.level));
      std::printf("   h:");
      for (int d = 0; d < D; ++d)
        std::printf(" %g", geo.edge(solver.forest().local_cell(0), d));
      std::printf("\n");
      std::printf("leaves=%lld\n", (long long)solver.forest().n_global());
    }

    double t    = 0;
    int    step = 0;
    auto   d    = solver.diagnostics(t, 0);
    if (rank == 0)
      std::printf("initial: mass=%.17g energy=%.17g max_u=%.6g max_mach=%.6g\n", d.mass, d.energy, d.max_u,
                  d.max_mach);
    const double mass0 = d.mass, energy0 = d.energy, kinetic0 = d.kinetic;
    if (!diag_file.empty())
      write_diagnostics_csv<D>(comm, diag_file, d, false);

    while (t < P.t_end - 1e-14)
    {
      double dt = solver.compute_dt();
      if (t + dt > P.t_end)
        dt = P.t_end - t;
      solver.step(dt);
      t += dt;
      ++step;
      if (amr && step % amr_every == 0 && t < P.t_end - 1e-14)
        solver.adapt(refine_tol, coarsen_tol, max_level, repartition);
      if (!material_file.empty() && material_interval > 0 && step % material_interval == 0)
        write_material_grid(material_file);
      if (out_every > 0 && step % out_every == 0)
      {
        d = solver.diagnostics(t, dt);
        if (!diag_file.empty())
          write_diagnostics_csv<D>(comm, diag_file, d, true);
        if (!vtk_prefix.empty())
          write_vtk<D>(solver, vtk_prefix + "-" + std::to_string(step) + ".vtk");
        if (rank == 0 && a.get_bool("verbose", false))
          std::printf("step %d t=%.6g dt=%.6g cfl=%.4g leaves=%lld\n", step, t, dt, d.cfl,
                      (long long)solver.forest().n_global());
      }
    }

    d = solver.diagnostics(t, 0);
    if (!diag_file.empty())
      write_diagnostics_csv<D>(comm, diag_file, d, true);
    if (!vtk_prefix.empty())
      write_vtk<D>(solver, vtk_prefix + "-final.vtk");
    if (!state_file.empty())
      write_state_csv<D>(solver, state_file);
    if (!prof_file.empty())
    {
      std::array<double, D> centre{}; // the blast is centred at the origin
      centre.fill(0.0);
      write_radial_profile<D>(solver, prof_file, prof_bins, prof_rmax, centre);
    }
    if (!material_file.empty())
      write_material_grid(material_file);

    // ------------------------------------------- radiation / positivity
    {
      double  min_rho_e = std::numeric_limits<double>::max(), min_p = min_rho_e;
      int64_t n_bad = 0;
      double  W[Layout<D>::n_prim];
      for (int32_t i = 0; i < solver.n_local(); ++i)
      {
        solver.primitives(i, W);
        const double *Ui = &solver.state()[size_t(i) * Layout<D>::n_var];
        double        mom2 = 0;
        for (int d = 0; d < D; ++d)
          mom2 += Ui[1 + d] * Ui[1 + d];
        const double rho_e = Ui[D + 1] - 0.5 * mom2 / Ui[0];
        if (!std::isfinite(W[0]) || !std::isfinite(W[D + 1]) || !std::isfinite(rho_e))
          ++n_bad;
        min_rho_e = std::min(min_rho_e, rho_e);
        min_p     = std::min(min_p, W[D + 1]);
      }
      double lmin[2] = {min_rho_e, min_p}, gmin[2];
      MPI_Allreduce(lmin, gmin, 2, MPI_DOUBLE, MPI_MIN, comm);
      MPI_Allreduce(MPI_IN_PLACE, &n_bad, 1, MPI_INT64_T, MPI_SUM, comm);
      const auto mom1  = total_momentum();
      double     d_mom = 0;
      for (int d = 0; d < D; ++d)
        d_mom = std::max(d_mom, std::abs(mom1[d] - mom0[d]));
      if (rank == 0)
      {
        std::printf("positivity: min_rho_e=%.17g min_p=%.17g non_finite=%lld\n", gmin[0], gmin[1],
                    (long long)n_bad);
        std::printf("momentum: max_abs_change=%.3e\n", d_mom);
      }
      if (solver.has_radiation_source())
      {
        const auto b = solver.radiation_budget();
        if (rank == 0)
        {
          std::printf("radiation: requested=%.17g injected=%.17g clipped=%.17g n_limited=%lld "
                      "max_clip_fraction=%.12g\n",
                      b.requested, b.injected, b.clipped, (long long)b.n_limited, b.max_clip_fraction);
          std::printf("radiation_budget: dE=%.17g injected=%.17g rel_diff=%.3e\n", d.energy - energy0, b.injected,
                      std::abs(d.energy - energy0 - b.injected) /
                          (std::abs(b.injected) > 0 ? std::abs(b.injected) : 1.0));
          if (a.has("radiation_q"))
          {
            double vtot = 0;
            for (int j = 0; j < src_grid.n1(); ++j)
              for (int i = 0; i < src_grid.n0(); ++i)
                vtot += src_grid.physical_volume(i, j);
            const double expect = rad_q_uniform * vtot * t;
            std::printf("radiation_uniform: q=%.17g expected=q*V*t=%.17g injected=%.17g rel_diff=%.3e\n",
                        rad_q_uniform, expect, b.injected,
                        std::abs(expect - b.injected) / (std::abs(expect) > 0 ? std::abs(expect) : 1.0));
          }
          // radiation force budget: momentum (physical units, 2 pi included)
          // and the work done by the force
          std::printf("radiation_force: momentum=(%.17g,%.17g) work_requested=%.17g work_injected=%.17g "
                      "work_clipped=%.17g n_work_limited=%lld max_work_clip_fraction=%.12g\n",
                      b.momentum[0], b.momentum[1], b.work_requested, b.work_injected, b.work_clipped,
                      (long long)b.n_work_limited, b.max_work_clip_fraction);
          if (a.has("radiation_force"))
          {
            double vtot = 0;
            for (int j = 0; j < src_grid.n1(); ++j)
              for (int i = 0; i < src_grid.n0(); ++i)
                vtot += src_grid.physical_volume(i, j);
            const double exp0 = rad_force[0] * vtot * t, exp1 = rad_force[1] * vtot * t;
            const double act0 = mom1[0] - mom0[0], act1 = mom1[1] - mom0[1];
            double       rel = 0;
            for (int k = 0; k < 2; ++k)
            {
              const double e = k == 0 ? exp0 : exp1, got = k == 0 ? act0 : act1;
              if (std::abs(e) > 0)
                rel = std::max(rel, std::abs(e - got) / std::abs(e));
            }
            std::printf("radiation_force_uniform: f=(%.17g,%.17g) volume=%.17g t=%.17g\n", rad_force[0],
                        rad_force[1], vtot, t);
            std::printf("radiation_force_momentum: expected=f*V*t=(%.17g,%.17g) budget=(%.17g,%.17g) "
                        "actual_change=(%.17g,%.17g) rel_diff=%.3e\n",
                        exp0, exp1, b.momentum[0], b.momentum[1], act0, act1, rel);
            const double dE = d.energy - energy0, dKE = d.kinetic - kinetic0;
            std::printf("radiation_force_energy: dE=%.17g dKE=%.17g work=%.17g rel_diff_dE_work=%.3e "
                        "rel_diff_dE_dKE=%.3e\n",
                        dE, dKE, b.work_injected,
                        std::abs(dE - b.work_injected) /
                            (std::abs(b.work_injected) > 0 ? std::abs(b.work_injected) : 1.0),
                        std::abs(dE - dKE) / (std::abs(dKE) > 0 ? std::abs(dKE) : 1.0));
          }
          if (!rad_file_out.empty())
            std::printf("radiation_file_roundtrip=%s\n", rad_roundtrip ? "ok" : "FAILED");
        }
      }
    }

    if (rank == 0)
    {
      std::printf("steps=%d t=%.17g leaves=%lld\n", step, t, (long long)solver.forest().n_global());
      std::printf("mass: initial=%.17g final=%.17g rel_change=%.3e\n", mass0, d.mass,
                  std::abs(d.mass - mass0) / std::abs(mass0));
      std::printf("energy: initial=%.17g final=%.17g rel_change=%.3e\n", energy0, d.energy,
                  std::abs(d.energy - energy0) / std::abs(energy0));
      std::printf("kinetic=%.17g max_u=%.17g max_mach=%.17g\n", d.kinetic, d.max_u, d.max_mach);
    }

    if (P.exact_rho)
    {
      double       volume = 0;
      const double err    = l1_error_density<D>(solver, P, t, volume);
      if (rank == 0)
        std::printf("L1_error_rho=%.17g volume=%.17g L1_error_rel=%.17g\n", err, volume,
                    volume > 0 ? err / volume : 0.0);
    }
    return 0;
  }
} // namespace


int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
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
  int rc = 0;
  try
  {
    const int dim = args.get_int("dim", 2);
    if (dim == 2)
      rc = run<2>(args, MPI_COMM_WORLD);
    else if (dim == 3)
      rc = run<3>(args, MPI_COMM_WORLD);
    else
      throw std::runtime_error("radhydro_fluid: dim must be 2 or 3");
  }
  catch (const std::exception &e)
  {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
      std::fprintf(stderr, "radhydro_fluid: %s\n", e.what());
    rc = 1;
  }
  MPI_Finalize();
  return rc;
}
