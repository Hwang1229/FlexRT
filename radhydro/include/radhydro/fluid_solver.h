/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: cell-centred finite-volume solver for the compressible
 * Euler equations on hyperforest::Forest<D>.
 *
 * The class is templated on the dimension, so D = 2 (axisymmetric r-z,
 * coordinate 0 = radius) and D = 3 (Cartesian) share the code; the
 * axisymmetric form is the option c axisymmetric (D = 2 only), never
 * hard-wired.
 *
 * Scheme
 *   - conserved variables per leaf: rho, rho u (D components), rho E
 *   - primitive reconstruction (rho, u, p) with a generalized-minmod
 *     limited slope per direction; the slopes are built from the face
 *     neighbours only (2:1 balanced, so a face has one neighbour or a
 *     few finer ones)
 *   - HLLC flux on every (sub-)face, evaluated with the two states in a
 *     canonical order (smaller global leaf number = left state), so that
 *     the two cells sharing a face use the identical number: mass and
 *     energy are conserved to round-off and the result does not depend
 *     on the MPI partition
 *   - SSP-RK2 in time with a CFL-limited step
 *   - axisymmetric: r-weighted face areas, the volume r_c dr dz and the
 *     radial source term p / r; the face on the axis has zero area, so
 *     the axis needs no boundary data
 *
 * Everything is header-only and free of deal.II, so that a later
 * coupling driver can instantiate it next to the radiation solver.
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_fluid_solver_h
#define radhydro_fluid_solver_h

#include <hyperforest/forest.h>

#include <radhydro/boundary.h>
#include <radhydro/conduction.h>
#include <radhydro/coupling_grid.h>
#include <radhydro/eos.h>
#include <radhydro/geometry.h>
#include <radhydro/hllc.h>
#include <radhydro/laser.h>
#include <radhydro/plasma.h>
#include <radhydro/state.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace radhydro
{
  template <int D>
  class FluidSolver
  {
  public:
    static constexpr int n_var  = Layout<D>::n_var;
    static constexpr int n_prim = Layout<D>::n_prim;
    using CellD                 = hyperforest::Cell<D>;

    struct Options
    {
      double cfl           = 0.4;  // CFL number
      bool   second_order  = true; // false: first order (no reconstruction)
      double limiter_theta = 1.5;  // 1: plain minmod, 2: MC limiter
      bool   axisymmetric  = false; // D = 2 only, coordinate 0 = radius
      int    initial_level = 4;    // refinement level of every tree
      // Radiation source (see set_radiation_source): the largest fraction
      // of the internal energy density a radiative sink (q < 0) may remove
      // in one RK stage. Must be < 1; 0 switches the limiter off (q is then
      // applied as given).
      double rad_sink_fraction = 0.9;
      // Radiation force (RadiationCell::force, the radiation pressure) in
      // the momentum equation, together with the work it does in the total
      // energy equation. ON by default: a zero force costs nothing (the
      // update is skipped without any arithmetic when both components are
      // exactly 0), so runs without a radiation force are bit for bit the
      // same as before. D = 2 only (the coupling grid is two-dimensional).
      bool   radiation_pressure = true;
      // The Euler fluxes (and the axisymmetric source term) of the
      // hydrodynamics. ON by default; switching it off freezes the fluid
      // and leaves only the sources and the conduction, which is what the
      // operator tests of radhydro/driver need. A run with the default
      // value is bit for bit the same as before.
      bool   hydro = true;
      // ---- volumetric laser energy deposition (set_laser) ----
      // OFF by default: nothing is computed unless a laser is set, so a
      // run without a laser is bit for bit the same as before.
      bool   laser = false;
      // Largest fraction of the internal energy density of a cell the laser
      // may add in one step (explicit source limit, 0 < f <= 1). Without it
      // a cold cell under an intense beam can be heated by orders of
      // magnitude in a single step.
      double laser_energy_fraction = 0.5;
      // ---- flux limited electron heat conduction (set_conduction) ----
      // OFF by default: the operator is not applied at all.
      bool   conduction = false;
      double conduction_flux_limit = 0.1;   // f of q_fs = f n_e k_B T sqrt(k_B T / m_e); <= 0: no limiter
      double conduction_cfl = 0.25;         // fraction of the explicit stability limit (<= 0.5)
      int    conduction_max_subcycles = 64; // cap of the explicit subcycles per step
      double conduction_ln_lambda_min = 2.0;
      double conduction_ln_lambda_max = 20.0;
      double conduction_kappa0 = 0.0;       // Spitzer coefficient: kappa = kappa0 T^{5/2} / lnLambda
      // face flux: false: harmonic mean of the cell conductivities (default);
      // true: Kirchhoff form, the exact flux of a piecewise linear
      // temperature profile (see radhydro/conduction.h)
      bool   conduction_kirchhoff = false;
      // plasma constants in CODE units, used by the laser and the conduction
      // (see plasma.h; the defaults are the CGS / eV set)
      PlasmaConstants plasma;
    };

    struct Diagnostics
    {
      double  time = 0, dt = 0, cfl = 0;
      double  mass = 0, energy = 0, kinetic = 0;
      double  max_u = 0, max_mach = 0;
      int64_t n_cells = 0;
      // Radiation budget accumulated since the solver was created, in
      // physical units (the factor 2 pi of the axisymmetric case included):
      //   rad_requested = time integral of q over the mesh (no limiter)
      //   rad_injected  = what actually entered the fluid
      //   rad_clipped   = requested - injected: the part of the request the
      //                   limiter left out (negative for a sink, q < 0)
      double rad_requested = 0, rad_injected = 0, rad_clipped = 0;
      // Radiation force budget, physical units (2 pi included):
      //   rad_momentum[d]    = time integral of the force density over the
      //                       mesh (the force itself is never limited, so
      //                       this is exactly what entered the fluid)
      //   rad_work_requested = time integral of force . u (no protection)
      //   rad_work_injected  = what actually entered the total energy
      //   rad_work_clipped   = requested - injected (<= 0: the protection
      //                       of the internal energy added -clipped)
      std::array<double, 2> rad_momentum{{0.0, 0.0}};
      double rad_work_requested = 0, rad_work_injected = 0, rad_work_clipped = 0;
      // Laser budget of the last update, physical units (2 pi included):
      // power entering at the entry plane and power absorbed in the mesh.
      // Both are 0 when no laser is set.
      double laser_P_incident = 0, laser_P_absorbed = 0;
      // Conduction diagnostics of the last step (0 when the conduction is
      // off): number of explicit subcycles, the explicit stability limit
      // dt_lim and the largest |q| / q_fs of the flux limiter.
      double cond_subcycles = 0, cond_dt_limit = 0, cond_max_flux_ratio = 0;
    };

    // initial condition: the primitive state at a point
    using InitialCondition = std::function<void(const std::array<double, D> &, double *)>;

    FluidSolver(MPI_Comm comm, std::shared_ptr<const hyperforest::Connectivity<D>> conn,
                const BoxGeometry<D> &geo, const Options &opt,
                std::shared_ptr<const EquationOfState> eos)
      : comm_(comm)
      , forest_(comm, std::move(conn), opt.initial_level)
      , geo_(geo)
      , opt_(opt)
      , eos_(std::move(eos))
    {
      if (opt_.axisymmetric && D != 2)
        throw std::runtime_error("radhydro: the axisymmetric option needs D = 2");
      if (opt_.axisymmetric && geo_.origin[0][0] != 0.0)
        throw std::runtime_error("radhydro: the axisymmetric domain must start at r = 0");
      if (opt_.axisymmetric && forest_.connectivity().neighbor(0, 0).tree >= 0)
        throw std::runtime_error("radhydro: the radial direction must not be periodic");
      bcs_.assign(2 * D, BoundaryCondition<D>());
      forest_.build_ghost_layer();
      U_.assign(size_t(forest_.n_local()) * n_var, 0.0);
    }

    // ------------------------------------------------------------- setup
    void set_boundary(const int id, const BoundaryCondition<D> &bc)
    {
      if (id < 0 || id >= int(bcs_.size()))
        throw std::runtime_error("radhydro: boundary id out of range");
      bcs_[id] = bc;
    }

    void initialize(const InitialCondition &ic)
    {
      std::vector<double> W(n_prim);
      U_.assign(size_t(forest_.n_local()) * n_var, 0.0);
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        ic(geo_.center(forest_.local_cell(i)), W.data());
        prim_to_cons<D>(W.data(), *eos_, &U_[size_t(i) * n_var]);
      }
    }

    // ---------------------------------------------------------- accessors
    const hyperforest::Forest<D> &forest() const
    {
      return forest_;
    }
    hyperforest::Forest<D> &forest()
    {
      return forest_;
    }
    const BoxGeometry<D> &geometry() const
    {
      return geo_;
    }
    const Options &options() const
    {
      return opt_;
    }
    const EquationOfState &eos() const
    {
      return *eos_;
    }
    const std::vector<double> &state() const
    {
      return U_;
    }
    std::vector<double> &state()
    {
      return U_;
    }
    MPI_Comm mpi_comm() const
    {
      return comm_;
    }
    int32_t n_local() const
    {
      return forest_.n_local();
    }
    // primitives of local leaf i
    void primitives(const int32_t i, double *W) const
    {
      cons_to_prim<D>(&U_[size_t(i) * n_var], *eos_, W);
    }
    double cell_volume(const int32_t i) const
    {
      return geo_.volume(forest_.local_cell(i), opt_.axisymmetric);
    }

    // ------------------------------------------------- material properties
    // Mean ion charge reported to the transport solver (0: unknown). The
    // fluid solver does not know Z; a coupling driver sets it.
    void set_ion_charge(const double Z)
    {
      Z_ = Z;
    }
    double ion_charge() const
    {
      return Z_;
    }
    // specific heat at constant volume of leaf i (0 if the EOS has none)
    double cell_cv(const int32_t i) const
    {
      double W[n_prim];
      cons_to_prim<D>(&U_[size_t(i) * n_var], *eos_, W);
      return eos_->specific_heat(W[0], W[D + 1]);
    }
    // temperature of leaf i (0 if the EOS has none)
    double cell_temperature(const int32_t i) const
    {
      double W[n_prim];
      cons_to_prim<D>(&U_[size_t(i) * n_var], *eos_, W);
      return eos_->has_temperature() ? eos_->temperature(W[0], W[D + 1]) : 0.0;
    }

    // the residual -sum_f A_f F_f + source of the current state, not
    // divided by the cell volume (for coupling drivers and debugging)
    void residual(std::vector<double> &out)
    {
      compute_rhs(U_, out);
    }

    // the limited slopes of the current state: S[v * D + d] of local
    // leaf i is at S[(i * n_prim + v) * D + d]
    void slopes(std::vector<double> &S)
    {
      W_.assign(size_t(forest_.n_local()) * n_prim, 0.0);
      Wg_.assign(size_t(forest_.n_ghosts()) * n_prim, 0.0);
      for (int32_t i = 0; i < forest_.n_local(); ++i)
        cons_to_prim<D>(&U_[size_t(i) * n_var], *eos_, &W_[size_t(i) * n_prim]);
      forest_.exchange_ghost_data(W_.data(), Wg_.data(), n_prim);
      compute_slopes(W_, Wg_, S);
    }
    void primitives_all(std::vector<double> &W)
    {
      W.assign(size_t(forest_.n_local()) * n_prim, 0.0);
      for (int32_t i = 0; i < forest_.n_local(); ++i)
        cons_to_prim<D>(&U_[size_t(i) * n_var], *eos_, &W[size_t(i) * n_prim]);
    }

    // -------------------------------------------------------- time step
    // dt = cfl * min_i 1 / sum_d (|u_d| + c) / h_d, with 1/h_r + 1/(2 r_c)
    // in the radial direction of the axisymmetric case (the r-weighted
    // flux difference of a cell next to the axis is up to twice the
    // planar one).
    double compute_dt()
    {
      double local = std::numeric_limits<double>::max();
      // acceleration time step sqrt(h / a) of the radiation force; it is
      // only taken into account when a force is actually present, so that
      // runs without a radiation force keep their time steps bit for bit
      double  local_f = std::numeric_limits<double>::max();
      double  W[n_prim];
      const bool force = rad_on_ && rad_map_valid_ && opt_.radiation_pressure;
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        const CellD &c = forest_.local_cell(i);
        cons_to_prim<D>(&U_[size_t(i) * n_var], *eos_, W);
        const double cs = eos_->sound_speed(W[0], W[D + 1]);
        double       rate = 0;
        for (int d = 0; d < D; ++d)
        {
          double inv_h = 1.0 / geo_.edge(c, d);
          if (opt_.axisymmetric && d == 0)
            inv_h += 0.5 / geo_.center(c)[0];
          rate += (std::abs(W[1 + d]) + cs) * inv_h;
        }
        if (rate > 0)
          local = std::min(local, 1.0 / rate);
        if (force && W[0] > 0)
          for (int d = 0; d < 2; ++d)
          {
            const double f = std::abs(rad_f_[i][d]);
            if (f > 0)
              local_f = std::min(local_f, std::sqrt(geo_.edge(c, d) * W[0] / f));
          }
      }
      double loc[2] = {local, local_f}, glo[2];
      MPI_Allreduce(loc, glo, 2, MPI_DOUBLE, MPI_MIN, comm_);
      dt_max_ = std::min(glo[0], glo[1]);
      double dt = opt_.cfl * dt_max_;
      // the explicit conduction substeps are bounded by the diffusion
      // stability limit; only evaluated when the conduction is on, so a run
      // without conduction keeps its time steps bit for bit
      if (conduction_on_)
        dt = std::min(dt, opt_.conduction_cfl * conduction_dt_limit());
      // explicit laser source: no cell may gain more than
      // laser_energy_fraction of its internal energy density in one step
      if (laser_on_)
      {
        double local_l = std::numeric_limits<double>::max();
        for (int32_t i = 0; i < forest_.n_local(); ++i)
        {
          const double q = laser_q_[i];
          if (!(q > 0.0))
            continue;
          const double *Ui = &U_[size_t(i) * n_var];
          double        mom2 = 0;
          for (int d = 0; d < D; ++d)
            mom2 += Ui[1 + d] * Ui[1 + d];
          const double rho_e = Ui[D + 1] - 0.5 * mom2 / Ui[0];
          if (rho_e > 0.0)
            local_l = std::min(local_l, opt_.laser_energy_fraction * rho_e / q);
        }
        double glo_l = local_l;
        MPI_Allreduce(&local_l, &glo_l, 1, MPI_DOUBLE, MPI_MIN, comm_);
        dt = std::min(dt, glo_l);
      }
      return dt;
    }
    double cfl_of(const double dt) const
    {
      return dt_max_ > 0 ? dt / dt_max_ : 0.0;
    }

    // --------------------------------------------------------------- step
    // one SSP-RK2 step (Heun): u1 = u + dt L(u), u = 1/2 u + 1/2 (u1 + dt L(u1))
    // The radiation source is part of L and is applied in every stage.
    void step(const double dt)
    {
      if (rad_on_ && !rad_map_valid_)
      {
        build_radiation_map();
        restrict_radiation();
      }
      // the laser deposition is evaluated once per step and frozen for the
      // two stages, so that the injected energy is exactly dt * P_absorbed
      if (laser_on_)
        update_laser_source();
      laser_stage_inj_[0] = laser_stage_inj_[1] = 0.0;
      rad_stage_req_[0] = rad_stage_req_[1] = 0.0;
      rad_stage_inj_[0] = rad_stage_inj_[1] = 0.0;
      rad_stage_work_req_[0] = rad_stage_work_req_[1] = 0.0;
      rad_stage_work_inj_[0] = rad_stage_work_inj_[1] = 0.0;
      for (int s = 0; s < 2; ++s)
        rad_stage_mom_[s] = {{0.0, 0.0}};
      euler_step(U_, dt, U1_, 0);
      euler_step(U1_, dt, U2_, 1);
      for (size_t k = 0; k < U_.size(); ++k)
        U_[k] = 0.5 * U_[k] + 0.5 * U2_[k];
      // Heun: the source enters the step with the mean of the two stages
      rad_requested_ += 0.5 * dt * (rad_stage_req_[0] + rad_stage_req_[1]);
      rad_injected_ += 0.5 * dt * (rad_stage_inj_[0] + rad_stage_inj_[1]);
      for (int d = 0; d < 2; ++d)
        rad_mom_[d] += 0.5 * dt * (rad_stage_mom_[0][d] + rad_stage_mom_[1][d]);
      rad_work_req_ += 0.5 * dt * (rad_stage_work_req_[0] + rad_stage_work_req_[1]);
      rad_work_inj_ += 0.5 * dt * (rad_stage_work_inj_[0] + rad_stage_work_inj_[1]);
      if (laser_on_)
      {
        // the deposition was frozen at the beginning of the step
        laser_E_inc_ += dt * laser_P_inc_;
        laser_E_abs_ += 0.5 * dt * (laser_stage_inj_[0] + laser_stage_inj_[1]);
        laser_E_abs_grid_ += dt * laser_P_abs_;
      }
      // operator split: the flux limited conduction is applied after the
      // hydro step, in explicit subcycles (see radhydro/conduction.h)
      if (conduction_on_)
        conduction_step(dt);
      time_ += dt;
    }

    // --------------------------------------------------- radiation source
    // The net radiative power density q of every coupling-grid cell (flat
    // index order, per unit r-weighted volume, added to the fluid) enters
    // the total energy equation in EVERY stage of SSP-RK2, without taking
    // part in the flux limiting. q of a leaf is the conservative transfer
    // of the coupling grid onto the leaf: the average of the cells it
    // covers weighted by the overlap volume, or the value of the single
    // cell containing it.
    //
    // Limiter: a sink (q < 0) may remove at most Options::rad_sink_fraction
    // of the internal energy density present at the beginning of the stage
    // in that leaf. Everything else is left out of the update and reported
    // in the radiation budget. With f = rad_sink_fraction < 1 the internal
    // energy of a cell stays positive under the source alone, also after
    // the Heun combination (>= 1/2 + 1/2 (1 - f)^2 of the initial value).
    // A non-finite q is an error.
    //
    // Radiation force (RadiationCell::force): with Options::radiation_pressure
    // (the default) the two components enter the momentum equation of every
    // RK stage, and the work they do, force . u with u the velocity of the
    // state the stage starts from, enters the total energy, so that the
    // force does not create energy. The force is transferred to the leaves
    // conservatively, exactly like q.
    //
    // Protection of the internal energy: the force itself is never limited
    // (the momentum it injects is exact), but the explicit work term can
    // leave less internal energy than the cell started the stage with (the
    // momentum kick adds 0.5 dt^2 |f|^2 / rho of kinetic energy that the
    // stage does not pay for; the Heun combination pays for it). If the
    // internal energy density after the force would drop below
    // (1 - rad_sink_fraction) of its value at the beginning of the stage,
    // the missing amount is added to the total energy and reported in the
    // budget (work_clipped). With the default 0.9 the internal energy of a
    // cell stays strictly positive under the force alone.
    void set_radiation_source(const coupling::Grid &grid, const std::vector<coupling::RadiationCell> &cells)
    {
      if (D != 2)
        throw std::runtime_error("radhydro: the radiation source needs D = 2");
      if (cells.size() != grid.size())
        throw std::runtime_error("radhydro: set_radiation_source: wrong number of cells");
      rad_grid_ = grid;
      rad_cells_ = cells;
      rad_on_    = true;
      build_radiation_map();
      restrict_radiation();
    }
    // New q on the same grid and the same mesh (no new overlap map)
    void update_radiation_source(const std::vector<coupling::RadiationCell> &cells)
    {
      if (!rad_on_)
        throw std::runtime_error("radhydro: update_radiation_source: no radiation source set");
      if (cells.size() != rad_grid_.size())
        throw std::runtime_error("radhydro: update_radiation_source: wrong number of cells");
      rad_cells_ = cells;
      restrict_radiation();
    }
    void clear_radiation_source()
    {
      rad_on_        = false;
      rad_map_valid_ = false;
      rad_map_.clear();
      rad_offsets_.clear();
      rad_q_.clear();
      rad_f_.clear();
      rad_cells_.clear();
    }
    bool has_radiation_source() const
    {
      return rad_on_;
    }
    const coupling::Grid &radiation_grid() const
    {
      return rad_grid_;
    }
    const std::vector<coupling::RadiationCell> &radiation_cells() const
    {
      return rad_cells_;
    }

    // Accumulated radiation budget in physical units (2 pi included in the
    // axisymmetric case). Collective: every rank must call it.
    struct RadiationBudget
    {
      double  requested = 0;   // time integral of q over the mesh, no limiter
      double  injected  = 0;   // what actually entered the fluid
      double  clipped   = 0;   // requested - injected (negative for a sink)
      int64_t n_limited = 0;   // (leaf, stage) pairs where the limiter acted
      double  max_clip_fraction = 0; // largest |q - q_eff| / |q| of those pairs
      // radiation force, physical units (2 pi included in the axisymmetric
      // case):
      //   momentum[d]     = time integral of the force density over the mesh
      //                     (never limited: this is what entered the fluid)
      //   work_requested  = time integral of force . u, no protection
      //   work_injected   = what actually entered the total energy
      //   work_clipped    = requested - injected (<= 0: the internal energy
      //                     protection added -work_clipped)
      //   max_work_clip_fraction = largest added / (|requested work| + added)
      //                     over the (leaf, stage) pairs where it acted
      std::array<double, 2> momentum{{0.0, 0.0}};
      double  work_requested = 0, work_injected = 0, work_clipped = 0;
      int64_t n_work_limited = 0; // (leaf, stage) pairs where the protection acted
      double  max_work_clip_fraction = 0;
    };
    RadiationBudget radiation_budget() const
    {
      RadiationBudget b;
      double          loc[6] = {rad_requested_, rad_injected_, rad_mom_[0], rad_mom_[1], rad_work_req_,
                       rad_work_inj_},
          glo[6];
      MPI_Allreduce(loc, glo, 6, MPI_DOUBLE, MPI_SUM, comm_);
      b.requested       = glo[0];
      b.injected        = glo[1];
      b.clipped         = glo[0] - glo[1];
      b.momentum[0]     = glo[2];
      b.momentum[1]     = glo[3];
      b.work_requested  = glo[4];
      b.work_injected   = glo[5];
      b.work_clipped    = glo[4] - glo[5];
      int64_t n[2]      = {rad_limited_, rad_work_limited_};
      MPI_Allreduce(MPI_IN_PLACE, n, 2, MPI_INT64_T, MPI_SUM, comm_);
      b.n_limited       = n[0];
      b.n_work_limited  = n[1];
      double m[2]       = {rad_max_clip_, rad_max_work_clip_};
      MPI_Allreduce(MPI_IN_PLACE, m, 2, MPI_DOUBLE, MPI_MAX, comm_);
      b.max_clip_fraction      = m[0];
      b.max_work_clip_fraction = m[1];
      return b;
    }

    // ---------------------------------------------------------------- time
    // The solver keeps its own clock (the laser pulse envelope needs it);
    // step() advances it by dt. A driver that starts at t != 0 sets it.
    void set_time(const double t)
    {
      time_ = t;
    }
    double time() const
    {
      return time_;
    }

    // -------------------------------------------------------- laser source
    // Volumetric laser energy deposition, see radhydro/laser.h. D = 2 only.
    // The deposition is evaluated on a uniform grid of level `level`
    // (default: the level of the fluid forest) at the beginning of every
    // step and is then frozen for the two RK stages, so the energy that
    // enters the fluid in a step is exactly dt * P_absorbed. The power
    // density of a leaf is the conservative transfer of the grid values
    // onto the leaf, exactly like the radiation source.
    void set_laser(const LaserModel &model, const int level = -1)
    {
      if (D != 2)
        throw std::runtime_error("radhydro: the laser needs D = 2");
      laser_model_ = model;
      laser_level_ = level < 0 ? opt_.initial_level : level;
      laser_grid_  = coupling::Grid(make_coupling_brick(geo_, opt_.axisymmetric), laser_level_);
      build_laser_map();
      laser_on_ = true;
      opt_.laser = true;
      update_laser_source();
    }
    void clear_laser()
    {
      laser_on_ = false;
      opt_.laser = false;
      laser_map_.clear();
      laser_offsets_.clear();
      laser_q_.clear();
    }
    bool has_laser() const
    {
      return laser_on_;
    }
    const LaserModel &laser() const
    {
      return laser_model_;
    }
    const coupling::Grid &laser_grid() const
    {
      return laser_grid_;
    }
    // power density deposited in local leaf i at the last update (0 if none)
    double cell_laser_power(const int32_t i) const
    {
      return laser_on_ ? laser_q_[i] : 0.0;
    }

    // Accumulated laser budget, physical units (2 pi included in the
    // axisymmetric case). Collective.
    //
    // The powers, the incident energy, the grid total of the absorbed energy
    // and the optical depth come from the deposition on the whole laser
    // grid, which every rank holds and computes identically: they are
    // reduced with MPI_MAX. E_absorbed is different: it is the sum of the
    // deposition over the leaves of ALL ranks, i.e. a partial sum per rank,
    // and is reduced with MPI_SUM.
    struct LaserBudget
    {
      double P_incident = 0;       // last update: power through the entry plane
      double P_absorbed = 0;       // last update: power absorbed in the mesh
      double E_incident = 0;       // time integral of P_incident
      double E_absorbed = 0;       // what actually entered the fluid (leaf sum)
      double E_absorbed_grid = 0;  // the same from the grid totals (must agree)
      double tau_max = 0;          // largest column optical depth, last update
      int64_t n_critical = 0;      // grid cells at or above the critical density
    };
    LaserBudget laser_budget() const
    {
      LaserBudget b;
      double      loc[5] = {laser_P_inc_, laser_P_abs_, laser_E_inc_, laser_E_abs_grid_, laser_tau_max_},
          glo[5];
      MPI_Allreduce(loc, glo, 5, MPI_DOUBLE, MPI_MAX, comm_);
      b.P_incident      = glo[0];
      b.P_absorbed      = glo[1];
      b.E_incident      = glo[2];
      b.E_absorbed_grid = glo[3];
      b.tau_max         = glo[4];
      // the sum over the leaves of every rank: a partial sum per rank
      double e_abs = laser_E_abs_, e_abs_glo = 0.0;
      MPI_Allreduce(&e_abs, &e_abs_glo, 1, MPI_DOUBLE, MPI_SUM, comm_);
      b.E_absorbed = e_abs_glo;
      int64_t n         = laser_n_critical_;
      MPI_Allreduce(MPI_IN_PLACE, &n, 1, MPI_INT64_T, MPI_MAX, comm_);
      b.n_critical = n;
      return b;
    }

    // ---------------------------------------------------- heat conduction
    // Switch the flux limited electron heat conduction on; the parameters
    // are Options::conduction_kappa0 (Spitzer coefficient, must be > 0),
    // conduction_flux_limit, conduction_cfl (<= 0.5), conduction_max_subcycles
    // and plasma. OFF by default; see radhydro/conduction.h for the scheme
    // and its stability limit.
    void set_conduction()
    {
      if (!(opt_.conduction_kappa0 > 0.0))
        throw std::runtime_error("radhydro: set_conduction needs Options::conduction_kappa0 > 0");
      if (!(opt_.conduction_cfl > 0.0) || opt_.conduction_cfl > 0.5)
        throw std::runtime_error("radhydro: Options::conduction_cfl must be in (0, 0.5]");
      conduction_on_ = true;
      opt_.conduction = true;
    }
    void clear_conduction()
    {
      conduction_on_ = false;
      opt_.conduction = false;
    }
    bool has_conduction() const
    {
      return conduction_on_;
    }
    // Explicit stability limit of the conduction of the current state:
    //   dt_lim = min_i V_i / sum_f A_f D_f / d_f
    // An explicit substep is monotone (and stable) for h <= 0.5 dt_lim.
    // Collective; returns the largest double when the conduction is off.
    double conduction_dt_limit()
    {
      if (!conduction_on_)
        return std::numeric_limits<double>::max();
      std::vector<double> div, rates;
      conduction_fluxes(U_, div, &rates);
      double local = std::numeric_limits<double>::max();
      for (int32_t i = 0; i < forest_.n_local(); ++i)
        if (rates[size_t(i)] > 0.0)
          local = std::min(local, geo_.volume(forest_.local_cell(i), opt_.axisymmetric) / rates[size_t(i)]);
      double glo = local;
      MPI_Allreduce(&local, &glo, 1, MPI_DOUBLE, MPI_MIN, comm_);
      cond_dt_lim_ = glo;
      return glo;
    }

    // --------------------------------------------------------------- AMR
    // Refinement indicator: the largest relative jump of density and
    // pressure over the faces of a leaf (a discrete |grad q| h / q).
    // Returns the flags handed to Forest::adapt() and the global number
    // of leaves after the call.
    int64_t adapt(const double refine_tol, const double coarsen_tol, const int max_lvl,
                  const bool repartition)
    {
      std::vector<double> W(size_t(forest_.n_local()) * n_prim), Wg(size_t(forest_.n_ghosts()) * n_prim);
      for (int32_t i = 0; i < forest_.n_local(); ++i)
        cons_to_prim<D>(&U_[size_t(i) * n_var], *eos_, &W[size_t(i) * n_prim]);
      forest_.exchange_ghost_data(W.data(), Wg.data(), n_prim);

      std::vector<int8_t> flags(forest_.n_local(), 0);
      std::vector<hyperforest::FaceNeighbor<D>> nbs;
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        const double *Wi = &W[size_t(i) * n_prim];
        double        ind = 0;
        for (int f = 0; f < 2 * D; ++f)
        {
          forest_.face_neighbors(i, f, nbs);
          for (const auto &nb : nbs)
          {
            const double *Wn = nb.ghost ? &Wg[size_t(nb.index) * n_prim] : &W[size_t(nb.index) * n_prim];
            ind = std::max(ind, std::abs(Wi[0] - Wn[0]) / (0.5 * (Wi[0] + Wn[0]) + 1e-300));
            ind = std::max(ind, std::abs(Wi[D + 1] - Wn[D + 1]) / (0.5 * (Wi[D + 1] + Wn[D + 1]) + 1e-300));
          }
        }
        if (ind > refine_tol)
          flags[i] = 1;
        else if (ind < coarsen_tol)
          flags[i] = -1;
      }

      return apply_adapt(flags, max_lvl, repartition);
    }

    // Refine every leaf whose centre lies in the box [lo, hi] once (up to
    // max_lvl), then 2:1 balance; the data are transferred conservatively.
    // For coupling drivers and tests that need a mixed mesh. Returns the
    // global number of leaves.
    int64_t refine_box(const std::array<double, D> &lo, const std::array<double, D> &hi, const int max_lvl,
                       const bool repartition)
    {
      std::vector<int8_t> flags(forest_.n_local(), 0);
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        const auto x = geo_.center(forest_.local_cell(i));
        bool       in = true;
        for (int d = 0; d < D; ++d)
          in = in && x[d] >= lo[d] && x[d] <= hi[d];
        flags[i] = in ? 1 : 0;
      }
      return apply_adapt(flags, max_lvl, repartition);
    }

    // ------------------------------------------------------- diagnostics
    Diagnostics diagnostics(const double time, const double dt) const
    {
      Diagnostics d;
      d.time = time;
      d.dt   = dt;
      d.cfl  = cfl_of(dt);
      double mass = 0, energy = 0, kinetic = 0, max_u = 0, max_mach = 0;
      double W[n_prim];
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        const CellD &c = forest_.local_cell(i);
        const double  v = geo_.physical_volume(c, opt_.axisymmetric);
        cons_to_prim<D>(&U_[size_t(i) * n_var], *eos_, W);
        double u2 = 0;
        for (int k = 0; k < D; ++k)
          u2 += W[1 + k] * W[1 + k];
        mass += W[0] * v;
        energy += U_[size_t(i) * n_var + D + 1] * v;
        kinetic += 0.5 * W[0] * u2 * v;
        const double u = std::sqrt(u2);
        max_u         = std::max(max_u, u);
        max_mach      = std::max(max_mach, u / eos_->sound_speed(W[0], W[D + 1]));
      }
      double loc[3] = {mass, energy, kinetic}, glo[3];
      MPI_Allreduce(loc, glo, 3, MPI_DOUBLE, MPI_SUM, comm_);
      d.mass    = glo[0];
      d.energy  = glo[1];
      d.kinetic = glo[2];
      double lmax[2] = {max_u, max_mach}, gmax[2];
      MPI_Allreduce(lmax, gmax, 2, MPI_DOUBLE, MPI_MAX, comm_);
      d.max_u    = gmax[0];
      d.max_mach = gmax[1];
      int64_t n  = forest_.n_local();
      MPI_Allreduce(MPI_IN_PLACE, &n, 1, MPI_INT64_T, MPI_SUM, comm_);
      d.n_cells = n;
      const auto b      = radiation_budget();
      d.rad_requested   = b.requested;
      d.rad_injected    = b.injected;
      d.rad_clipped     = b.clipped;
      d.rad_momentum        = b.momentum;
      d.rad_work_requested  = b.work_requested;
      d.rad_work_injected   = b.work_injected;
      d.rad_work_clipped    = b.work_clipped;
      const auto lb         = laser_budget();
      d.laser_P_incident    = lb.P_incident;
      d.laser_P_absorbed    = lb.P_absorbed;
      d.cond_subcycles      = cond_subcycles_;
      d.cond_dt_limit       = cond_dt_lim_;
      d.cond_max_flux_ratio = cond_max_ratio_;
      return d;
    }

  private:
    // adapt (refine + coarsen), then the 2:1 balance, with the conservative
    // transfer of the cell data. The transfer is done in two steps, because
    // relation() cannot describe a leaf that was coarsened and refined again
    // inside one call.
    int64_t apply_adapt(const std::vector<int8_t> &flags, const int max_lvl, const bool repartition)
    {
      const auto before = forest_.local_cells();
      forest_.adapt(flags, max_lvl);
      {
        const auto rel = hyperforest::Forest<D>::relation(before, forest_.local_cells());
        transfer_data(before, U_, U2_, rel);
        U_.swap(U2_);
      }
      const auto mid = forest_.local_cells();
      forest_.balance();
      {
        const auto rel = hyperforest::Forest<D>::relation(mid, forest_.local_cells());
        transfer_data(mid, U_, U2_, rel);
        U_.swap(U2_);
      }
      if (repartition)
      {
        const std::vector<double> w(forest_.n_local(), 1.0);
        const auto old_gfc = forest_.partition(&w);
        U2_.assign(U_.size(), 0.0);
        hyperforest::transfer_fixed(comm_, old_gfc, forest_.global_first_cell(), U_.data(), U2_.data(), n_var);
        U_.swap(U2_);
      }
      forest_.build_ghost_layer();
      rad_map_valid_ = false; // the leaves changed: rebuild the overlap map
      if (laser_on_)
        build_laser_map(); // the grid is unchanged, the leaves are not
      return forest_.n_global();
    }

    // ------------------------------------------------------------- slopes
    // S[v * D + d]: limited slope of primitive v along axis d
    void compute_slopes(const std::vector<double> &W, const std::vector<double> &Wg,
                        std::vector<double> &S) const
    {
      S.assign(size_t(forest_.n_local()) * n_prim * D, 0.0);
      if (!opt_.second_order)
        return;
      std::vector<hyperforest::FaceNeighbor<D>> nbs;
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        const CellD & c  = forest_.local_cell(i);
        const auto    xc = geo_.center(c);
        const double *Wi = &W[size_t(i) * n_prim];
        for (int d = 0; d < D; ++d)
        {
          double WL[n_prim], WR[n_prim], dL = 0, dR = 0;
          bool   ok = true;
          for (int s = 0; s < 2 && ok; ++s)
          {
            const int f    = 2 * d + s;
            double *  side = s == 0 ? WL : WR;
            forest_.face_neighbors(i, f, nbs);
            if (nbs.empty()) // boundary (or the axis): zero slope
            {
              ok = false;
              break;
            }
            for (int v = 0; v < n_prim; ++v)
              side[v] = 0;
            double wsum = 0, dist = 0;
            for (const auto &nb : nbs)
            {
              const CellD &  g  = nb.ghost ? forest_.ghost_cells()[nb.index] : forest_.local_cell(nb.index);
              const double *Wn = nb.ghost ? &Wg[size_t(nb.index) * n_prim] : &W[size_t(nb.index) * n_prim];
              const double  a  = geo_.face_area(c, f, nb.lo, nb.hi, opt_.axisymmetric);
              for (int v = 0; v < n_prim; ++v)
                side[v] += a * Wn[v];
              wsum += a;
              dist = 0.5 * (geo_.edge(c, d) + geo_.edge(g, d));
            }
            for (int v = 0; v < n_prim; ++v)
              side[v] /= wsum;
            (s == 0 ? dL : dR) = dist;
          }
          double *Si = &S[(size_t(i) * n_prim) * D];
          if (!ok)
            continue; // slopes stay zero
          for (int v = 0; v < n_prim; ++v)
          {
            const double a = opt_.limiter_theta * (Wi[v] - WL[v]) / dL;
            const double b = opt_.limiter_theta * (WR[v] - Wi[v]) / dR;
            const double m = (WR[v] - WL[v]) / (dL + dR);
            Si[v * D + d]  = gen_minmod(a, b, m);
          }
        }
      }
    }

    // W + S . off, where off is the offset of the face point from the
    // centre of the cell in physical units. The offset is built from the
    // reference coordinates of the cell and its edge lengths, never from
    // the physical coordinates: across a periodic face the physical
    // distance wraps, the reference one does not.
    static void reconstruct(const double *W, const double *S, const std::array<double, D> &off, double *out)
    {
      for (int v = 0; v < n_prim; ++v)
      {
        double val = W[v];
        for (int d = 0; d < D; ++d)
          val += S[v * D + d] * off[d];
        out[v] = val;
      }
    }

    // ---------------------------------------------------------- the rhs
    // out = -sum_f A_f F_f + source   (the surface integral, not yet
    // divided by the cell volume)
    void compute_rhs(const std::vector<double> &Uin, std::vector<double> &out)
    {
      const int32_t n  = forest_.n_local();
      const int32_t ng = forest_.n_ghosts();
      W_.assign(size_t(n) * n_prim, 0.0);
      Wg_.assign(size_t(ng) * n_prim, 0.0);
      for (int32_t i = 0; i < n; ++i)
        cons_to_prim<D>(&Uin[size_t(i) * n_var], *eos_, &W_[size_t(i) * n_prim]);
      forest_.exchange_ghost_data(W_.data(), Wg_.data(), n_prim);

      compute_slopes(W_, Wg_, S_);
      Sg_.assign(size_t(ng) * n_prim * D, 0.0);
      if (opt_.second_order)
        forest_.exchange_ghost_data(S_.data(), Sg_.data(), n_prim * D);

      out.assign(size_t(n) * n_var, 0.0);
      std::vector<hyperforest::FaceNeighbor<D>> nbs;
      for (int32_t i = 0; i < n; ++i)
      {
        const CellD & c  = forest_.local_cell(i);
        double *      r  = &out[size_t(i) * n_var];
        const double *Wi = &W_[size_t(i) * n_prim];
        const double *Si = &S_[(size_t(i) * n_prim) * D];
        std::array<double, D> edge;
        for (int d = 0; d < D; ++d)
          edge[d] = geo_.edge(c, d);

        for (int f = 0; f < 2 * D; ++f)
        {
          const int n_axis = f / 2, side = f & 1;
          std::array<double, D> nout{};
          nout[n_axis] = side ? 1.0 : -1.0;
          forest_.face_neighbors(i, f, nbs);

          if (nbs.empty())
          {
            // boundary face: the axis (r = 0) has zero area and needs no data
            std::array<double, D> lo{}, hi{};
            lo.fill(0.0);
            hi.fill(1.0);
            const double area = geo_.face_area(c, f, lo, hi, opt_.axisymmetric);
            if (area == 0.0)
              continue;
            std::array<double, D> xi, off;
            xi.fill(0.5);
            xi[n_axis] = side ? 1.0 : 0.0;
            for (int d = 0; d < D; ++d)
              off[d] = (xi[d] - 0.5) * edge[d];
            double WL[n_prim], F[n_var];
            reconstruct(Wi, Si, off, WL);
            boundary_flux(forest_.connectivity().boundary_id(c.tree, f), WL, nout, F);
            for (int v = 0; v < n_var; ++v)
              r[v] -= area * F[v];
            continue;
          }

          for (const auto &nb : nbs)
          {
            const double area = geo_.face_area(c, f, nb.lo, nb.hi, opt_.axisymmetric);
            if (area == 0.0)
              continue;
            // the centre of the shared (sub-)face in the reference
            // coordinates of leaf i and of the neighbour
            std::array<double, D> xi;
            xi.fill(0.5);
            xi[n_axis] = side ? 1.0 : 0.0;
            for (int d = 0; d < D; ++d)
              if (d != n_axis)
                xi[d] = 0.5 * (nb.lo[d] + nb.hi[d]);
            const auto xi_n = nb.map(xi);

            const CellD &  g  = nb.ghost ? forest_.ghost_cells()[nb.index] : forest_.local_cell(nb.index);
            const double *Wn = nb.ghost ? &Wg_[size_t(nb.index) * n_prim] : &W_[size_t(nb.index) * n_prim];
            const double *Sn = nb.ghost ? &Sg_[(size_t(nb.index) * n_prim) * D]
                                        : &S_[(size_t(nb.index) * n_prim) * D];
            std::array<double, D> off_i, off_n;
            for (int d = 0; d < D; ++d)
            {
              off_i[d] = (xi[d] - 0.5) * edge[d];
              off_n[d] = (xi_n[d] - 0.5) * geo_.edge(g, d);
            }
            double WL[n_prim], WR[n_prim], F[n_var];
            reconstruct(Wi, Si, off_i, WL);
            reconstruct(Wn, Sn, off_n, WR);

            // Canonical order: the leaf with the smaller global number is
            // the left state and the normal points from it to the other
            // one, so both cells of the face compute the very same number
            // F. The outward normal of leaf i is +n if i is the left cell
            // and -n otherwise, hence the sign of the contribution.
            const int64_t gi_i = forest_.global_index(i);
            const int64_t gi_n = nb.ghost ? forest_.ghost_global_index(nb.index)
                                          : forest_.global_index(nb.index);
            const bool    i_is_left = gi_i < gi_n;
            if (i_is_left)
              hllc_flux<D>(WL, WR, nout, *eos_, F);
            else
            {
              std::array<double, D> nin = nout;
              for (int d = 0; d < D; ++d)
                nin[d] = -nout[d];
              hllc_flux<D>(WR, WL, nin, *eos_, F);
            }
            const double sign = i_is_left ? -area : area;
            for (int v = 0; v < n_var; ++v)
              r[v] += sign * F[v];
          }
        }

        if (opt_.axisymmetric && D == 2)
        {
          // radial source term: int (p / r) r dr dz = p_c dr dz. The
          // cell average pressure is used, which balances the pressure
          // flux difference of a uniform state exactly.
          r[1] += Wi[D + 1] * geo_.edge(c, 0) * geo_.edge(c, 1);
        }
      }
    }

    // flux through a boundary face of normal nout
    void boundary_flux(const int id, const double *WL, const std::array<double, D> &nout, double *F) const
    {
      const BoundaryCondition<D> &bc = bcs_[id];
      switch (bc.type)
      {
        case BCType::wall:
          {
            // mirror state: the normal velocity changes sign
            double WR[n_prim];
            for (int v = 0; v < n_prim; ++v)
              WR[v] = WL[v];
            double un = 0;
            for (int d = 0; d < D; ++d)
              un += WL[1 + d] * nout[d];
            for (int d = 0; d < D; ++d)
              WR[1 + d] = WL[1 + d] - 2.0 * un * nout[d];
            const double pw = hllc_star_pressure<D>(WL, WR, nout, *eos_);
            F[0]           = 0.0; // no mass flux through a wall
            for (int d = 0; d < D; ++d)
              F[1 + d] = pw * nout[d];
            F[D + 1] = 0.0; // no energy flux through a wall
            return;
          }
        case BCType::outflow:
          physical_flux<D>(WL, nout, *eos_, F);
          return;
        case BCType::inflow:
          {
            double WR[n_prim];
            WR[0] = bc.rho;
            for (int d = 0; d < D; ++d)
              WR[1 + d] = bc.u[d];
            WR[D + 1] = bc.p;
            hllc_flux<D>(WL, WR, nout, *eos_, F);
            return;
          }
      }
      throw std::runtime_error("radhydro: unknown boundary condition");
    }

    // Uout = Uin + dt / V * rhs (+ dt * q of the radiation source)
    void euler_step(const std::vector<double> &Uin, const double dt, std::vector<double> &Uout, const int stage)
    {
      compute_rhs(Uin, rhs_);
      Uout.resize(Uin.size());
      const bool hydro = opt_.hydro;
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        if (hydro)
        {
          const double fac = dt / geo_.volume(forest_.local_cell(i), opt_.axisymmetric);
          for (int v = 0; v < n_var; ++v)
          {
            const size_t k = size_t(i) * n_var + v;
            Uout[k]        = Uin[k] + fac * rhs_[k];
          }
        }
        else
          for (int v = 0; v < n_var; ++v)
            Uout[size_t(i) * n_var + v] = Uin[size_t(i) * n_var + v];
        if (rad_on_)
          add_radiation(i, Uin, Uout, dt, stage);
        if (laser_on_ && laser_q_[i] != 0.0)
        {
          // volumetric laser deposition: pure energy source, no limiter
          Uout[size_t(i) * n_var + D + 1] += dt * laser_q_[i];
          laser_stage_inj_[stage] +=
              laser_q_[i] * geo_.physical_volume(forest_.local_cell(i), opt_.axisymmetric);
        }
      }
    }

    // The overlap of every local leaf with the radiation grid (local
    // operation, no communication)
    void build_radiation_map()
    {
      rad_map_.clear();
      rad_offsets_.assign(size_t(forest_.n_local()) + 1, 0);
      std::vector<LeafOverlap> ov;
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        leaf_overlaps(geo_, opt_.axisymmetric, forest_.local_cell(i), rad_grid_, ov);
        rad_map_.insert(rad_map_.end(), ov.begin(), ov.end());
        rad_offsets_[i + 1] = rad_map_.size();
      }
      rad_map_valid_ = true;
    }

    // q and force of every local leaf: the conservative transfer of the
    // grid values onto the leaves. A leaf covering several coupling cells
    // takes their average weighted by the overlap volume (r-weighted in the
    // axisymmetric case); a leaf inside one coupling cell takes the value of
    // that cell bit for bit.
    void restrict_radiation()
    {
      rad_q_.assign(size_t(forest_.n_local()), 0.0);
      rad_f_.assign(size_t(forest_.n_local()), std::array<double, 2>{{0.0, 0.0}});
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        const std::size_t k0 = rad_offsets_[i], k1 = rad_offsets_[i + 1];
        if (k1 == k0)
          throw std::runtime_error("radhydro: a leaf does not overlap the radiation grid");
        if (k1 - k0 == 1)
        {
          const auto &c = rad_cells_[rad_map_[k0].cell]; // one cell: bit for bit
          rad_q_[i]     = c.q;
          rad_f_[i]     = c.force;
          continue;
        }
        double w = 0, s = 0, sf0 = 0, sf1 = 0;
        for (std::size_t k = k0; k < k1; ++k)
        {
          const auto &c = rad_cells_[rad_map_[k].cell];
          s += rad_map_[k].volume * c.q;
          sf0 += rad_map_[k].volume * c.force[0];
          sf1 += rad_map_[k].volume * c.force[1];
          w += rad_map_[k].volume;
        }
        rad_q_[i] = w > 0 ? s / w : 0.0;
        if (w > 0)
        {
          rad_f_[i][0] = sf0 / w;
          rad_f_[i][1] = sf1 / w;
        }
      }
    }

    // Adds dt * q (limited) to the total energy of leaf i; the budget is
    // accumulated in physical units (2 pi included in the axisymmetric case)
    void add_radiation(const int32_t i, const std::vector<double> &Uin, std::vector<double> &Uout,
                       const double dt, const int stage)
    {
      const double q = rad_q_[i];
      if (!std::isfinite(q))
        throw std::runtime_error("radhydro: the radiation source is not finite");
      double q_eff = q;
      if (q < 0.0 && opt_.rad_sink_fraction < 1.0)
      {
        // internal energy density at the beginning of the stage
        const double *Ui   = &Uin[size_t(i) * n_var];
        double        mom2 = 0;
        for (int d = 0; d < D; ++d)
          mom2 += Ui[1 + d] * Ui[1 + d];
        const double rho_e       = Ui[D + 1] - 0.5 * mom2 / Ui[0];
        const double max_removal = opt_.rad_sink_fraction * std::max(rho_e, 0.0);
        if (-q * dt > max_removal)
        {
          q_eff = -max_removal / dt;
          ++rad_limited_;
          rad_max_clip_ = std::max(rad_max_clip_, 1.0 - max_removal / (-q * dt));
        }
      }
      Uout[size_t(i) * n_var + D + 1] += dt * q_eff;
      const double v = geo_.physical_volume(forest_.local_cell(i), opt_.axisymmetric);
      rad_stage_req_[stage] += q * v;
      rad_stage_inj_[stage] += q_eff * v;
      if (opt_.radiation_pressure)
        add_radiation_force(i, Uin, Uout, dt, stage, v);
    }

    // Momentum += dt * force and total energy += dt * (force . u), u being
    // the velocity of the state the stage starts from (Uin), so that the
    // force does not create energy. The force itself is never limited; only
    // the work term is protected, see set_radiation_source(). The budget is
    // accumulated in physical units (2 pi included in the axisymmetric case).
    void add_radiation_force(const int32_t i, const std::vector<double> &Uin, std::vector<double> &Uout,
                             const double dt, const int stage, const double v_phys)
    {
      const std::array<double, 2> f = rad_f_[i];
      if (f[0] == 0.0 && f[1] == 0.0)
        return; // no force: nothing is computed at all
      if (!std::isfinite(f[0]) || !std::isfinite(f[1]))
        throw std::runtime_error("radhydro: the radiation force is not finite");
      const double *Ui = &Uin[size_t(i) * n_var];
      double *      Uo = &Uout[size_t(i) * n_var];
      // power density force . u of the stage input state
      double power = 0.0;
      for (int d = 0; d < 2; ++d)
      {
        Uo[1 + d] += dt * f[d];
        power += f[d] * Ui[1 + d];
      }
      power /= Ui[0];
      Uo[D + 1] += dt * power;
      double extra = 0.0;
      if (opt_.rad_sink_fraction < 1.0 && Uo[0] > 0.0)
      {
        // internal energy density at the beginning of the stage
        double mom_in = 0;
        for (int d = 0; d < 2; ++d)
          mom_in += Ui[1 + d] * Ui[1 + d];
        const double rho_e_in = Ui[D + 1] - 0.5 * mom_in / Ui[0];
        // internal energy density after the flux update and the force
        double mom_out = 0;
        for (int d = 0; d < 2; ++d)
          mom_out += Uo[1 + d] * Uo[1 + d];
        const double rho_e_out = Uo[D + 1] - 0.5 * mom_out / Uo[0];
        const double floor_e   = (1.0 - opt_.rad_sink_fraction) * std::max(rho_e_in, 0.0);
        if (rho_e_out < floor_e)
        {
          const double add = floor_e - rho_e_out;
          Uo[D + 1] += add;
          extra = add / dt;
          ++rad_work_limited_;
          rad_max_work_clip_ = std::max(rad_max_work_clip_, add / (std::abs(dt * power) + add));
        }
      }
      rad_stage_mom_[stage][0] += f[0] * v_phys;
      rad_stage_mom_[stage][1] += f[1] * v_phys;
      rad_stage_work_req_[stage] += power * v_phys;
      rad_stage_work_inj_[stage] += (power + extra) * v_phys;
    }

    // ------------------------------------------------------------- laser
    // The overlap of every local leaf with the laser grid (local operation)
    void build_laser_map()
    {
      laser_map_.clear();
      laser_offsets_.assign(size_t(forest_.n_local()) + 1, 0);
      std::vector<LeafOverlap> ov;
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        leaf_overlaps(geo_, opt_.axisymmetric, forest_.local_cell(i), laser_grid_, ov);
        laser_map_.insert(laser_map_.end(), ov.begin(), ov.end());
        laser_offsets_[i + 1] = laser_map_.size();
      }
    }

    // Material of the laser grid (collective), the deposition on it and the
    // conservative transfer onto the leaves. rho, T and Z of a grid cell are
    // the volume weighted averages of the leaves it contains (r-weighted in
    // the axisymmetric case); a cell covered by exactly one leaf keeps that
    // leaf's values bit for bit.
    void update_laser_source()
    {
      const std::size_t nc = laser_grid_.size();
      std::vector<double> sum(nc * 3, 0.0), last(nc * 3, 0.0), single(nc * 3, 0.0), wsum(nc, 0.0);
      std::vector<int>    cnt(nc, 0);
      std::vector<LeafOverlap> ov;
      double              W[n_prim];
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        leaf_overlaps(geo_, opt_.axisymmetric, forest_.local_cell(i), laser_grid_, ov);
        cons_to_prim<D>(&U_[size_t(i) * n_var], *eos_, W);
        const double rho = W[0], p = W[D + 1];
        const double val[3] = {rho,
                               eos_->has_temperature() ? eos_->temperature(rho, p) : 0.0,
                               eos_->has_ion_charge() ? eos_->ion_charge(rho, p) : Z_};
        for (const auto &o : ov)
        {
          wsum[o.cell] += o.volume;
          ++cnt[o.cell];
          for (int k = 0; k < 3; ++k)
          {
            sum[o.cell * 3 + k]  += o.volume * val[k];
            last[o.cell * 3 + k] = val[k];
          }
        }
      }
      for (std::size_t c = 0; c < nc; ++c)
        if (cnt[c] == 1)
          for (int k = 0; k < 3; ++k)
            single[c * 3 + k] = last[c * 3 + k];
      std::vector<double> gsum(nc * 3), gsingle(nc * 3), gwsum(nc);
      std::vector<int>    gcnt(nc);
      MPI_Allreduce(sum.data(), gsum.data(), int(nc * 3), MPI_DOUBLE, MPI_SUM, comm_);
      MPI_Allreduce(single.data(), gsingle.data(), int(nc * 3), MPI_DOUBLE, MPI_SUM, comm_);
      MPI_Allreduce(wsum.data(), gwsum.data(), int(nc), MPI_DOUBLE, MPI_SUM, comm_);
      MPI_Allreduce(cnt.data(), gcnt.data(), int(nc), MPI_INT, MPI_SUM, comm_);

      std::vector<double> rho(nc, 0.0), T(nc, 0.0), Z(nc, 0.0);
      for (std::size_t c = 0; c < nc; ++c)
      {
        if (gcnt[c] == 0)
          throw std::runtime_error("radhydro: a laser grid cell is not covered by the mesh");
        const double *v = gcnt[c] == 1 ? &gsingle[c * 3] : nullptr;
        double        avg[3];
        if (v == nullptr)
          for (int k = 0; k < 3; ++k)
            avg[k] = gwsum[c] > 0 ? gsum[c * 3 + k] / gwsum[c] : 0.0;
        rho[c] = v ? v[0] : avg[0];
        T[c]   = v ? v[1] : avg[1];
        Z[c]   = v ? v[2] : avg[2];
      }
      laser_model_.deposit(laser_grid_, time_, rho, T, Z, laser_dep_);

      laser_q_.assign(size_t(forest_.n_local()), 0.0);
      for (int32_t i = 0; i < forest_.n_local(); ++i)
      {
        const std::size_t k0 = laser_offsets_[i], k1 = laser_offsets_[i + 1];
        if (k1 == k0)
          throw std::runtime_error("radhydro: a leaf does not overlap the laser grid");
        if (k1 - k0 == 1)
        {
          laser_q_[i] = laser_dep_.q[laser_map_[k0].cell]; // one cell: bit for bit
          continue;
        }
        double w = 0, s = 0;
        for (std::size_t k = k0; k < k1; ++k)
        {
          s += laser_map_[k].volume * laser_dep_.q[laser_map_[k].cell];
          w += laser_map_[k].volume;
        }
        laser_q_[i] = w > 0 ? s / w : 0.0;
      }
      laser_P_inc_      = laser_dep_.P_incident;
      laser_P_abs_      = laser_dep_.P_absorbed;
      laser_tau_max_    = laser_dep_.tau_total_max;
      laser_n_critical_ = int64_t(laser_dep_.n_critical);
    }

    // -------------------------------------------------------- conduction
    // components of the cell data handed to the conduction: rho, T, cv,
    // kappa, n_e, J (the Kirchhoff potential int kappa dT)
    static constexpr int cond_n = 6;

    void conduction_cell_data(const std::vector<double> &Uin, std::vector<double> &C, std::vector<double> &Cg)
    {
      const int32_t n = forest_.n_local(), ng = forest_.n_ghosts();
      C.assign(size_t(n) * cond_n, 0.0);
      Cg.assign(size_t(ng) * cond_n, 0.0);
      double W[n_prim];
      for (int32_t i = 0; i < n; ++i)
      {
        cons_to_prim<D>(&Uin[size_t(i) * n_var], *eos_, W);
        const double rho = W[0], p = W[D + 1];
        const double T   = eos_->has_temperature() ? eos_->temperature(rho, p) : 0.0;
        const double cv  = eos_->specific_heat(rho, p);
        const double Z   = eos_->has_ion_charge() ? eos_->ion_charge(rho, p) : Z_;
        const double lnL = coulomb_log(opt_.plasma, rho, T, Z, opt_.conduction_ln_lambda_min,
                                       opt_.conduction_ln_lambda_max);
        double *c = &C[size_t(i) * cond_n];
        c[0]      = rho;
        c[1]      = T;
        c[2]      = cv;
        c[3]      = spitzer_kappa(opt_.conduction_kappa0, T, lnL);
        c[4]      = electron_density(opt_.plasma, rho, Z);
        c[5]      = kirchhoff_potential(opt_.conduction_kappa0, T, lnL);
      }
      forest_.exchange_ghost_data(C.data(), Cg.data(), cond_n);
    }

    // out[i] = sum_f A_f q_f, the conductive energy leaving leaf i through
    // its faces (surface integral, not divided by the volume). The flux of a
    // face is computed in a canonical order (smaller global leaf number =
    // left state), so both cells of a face use the very same number and the
    // total energy is conserved to round-off, independently of the
    // partition. Boundary faces (and the axis) are adiabatic. If `rates` is
    // given it receives sum_f A_f D_f / d_f of every leaf, the explicit
    // stability rate.
    void conduction_fluxes(const std::vector<double> &Uin, std::vector<double> &out, std::vector<double> *rates)
    {
      const int32_t n = forest_.n_local();
      conduction_cell_data(Uin, C_, Cg_);
      out.assign(size_t(n), 0.0);
      if (rates)
        rates->assign(size_t(n), 0.0);
      std::vector<hyperforest::FaceNeighbor<D>> nbs;
      for (int32_t i = 0; i < n; ++i)
      {
        const CellD &  c  = forest_.local_cell(i);
        const double * Ci = &C_[size_t(i) * cond_n];
        for (int f = 0; f < 2 * D; ++f)
        {
          const int n_axis = f / 2;
          forest_.face_neighbors(i, f, nbs);
          if (nbs.empty())
            continue; // adiabatic boundary (the axis has zero area anyway)
          for (const auto &nb : nbs)
          {
            const double area = geo_.face_area(c, f, nb.lo, nb.hi, opt_.axisymmetric);
            if (area == 0.0)
              continue;
            const CellD &  g  = nb.ghost ? forest_.ghost_cells()[nb.index] : forest_.local_cell(nb.index);
            const double *Cn  = nb.ghost ? &Cg_[size_t(nb.index) * cond_n] : &C_[size_t(nb.index) * cond_n];
            const int64_t gi_i = forest_.global_index(i);
            const int64_t gi_n = nb.ghost ? forest_.ghost_global_index(nb.index) : forest_.global_index(nb.index);
            const bool    i_is_left = gi_i < gi_n;
            const double *L = i_is_left ? Ci : Cn, *R = i_is_left ? Cn : Ci;
            const double  dist =
                0.5 * (geo_.edge(i_is_left ? c : g, n_axis) + geo_.edge(i_is_left ? g : c, n_axis));
            double q, D_f;
            if (opt_.conduction_kirchhoff)
            {
              // exact flux of a piecewise linear temperature profile:
              // q = -(J(T_R) - J(T_L)) / d, the integral mean of kappa
              const double dJ = R[5] - L[5], dT = R[1] - L[1];
              q = -dJ / dist;
              const double kappa_f =
                  std::abs(dT) > 1e-12 * std::max(L[1], R[1]) ? std::abs(dJ / dT) : L[3];
              const double rc = std::min(L[0] * L[2], R[0] * R[2]); // conservative
              D_f             = rc > 0.0 ? kappa_f / rc : 0.0;
            }
            else
            {
              // face conductivity: harmonic mean of the two cell values
              const double kappa_f = harmonic_mean(L[3], R[3]);
              q   = -kappa_f * (R[1] - L[1]) / dist;
              D_f = harmonic_mean(thermal_diffusivity(L[3], L[0], L[2]),
                                  thermal_diffusivity(R[3], R[0], R[2]));
            }
            const double q_fs =
                free_streaming_flux(opt_.plasma, 0.5 * (L[4] + R[4]), 0.5 * (L[1] + R[1]),
                                    opt_.conduction_flux_limit);
            if (q_fs > 0.0)
            {
              cond_max_ratio_ = std::max(cond_max_ratio_, flux_limit_ratio(q, q_fs));
              q               = limited_flux(q, q_fs);
            }
            const double flux = area * q;
            out[size_t(i)] += i_is_left ? flux : -flux;
            if (rates)
              (*rates)[size_t(i)] += area * D_f / dist;
          }
        }
      }
    }

    // Operator split step: n_sub explicit substeps of the flux limited
    // conduction, n_sub = ceil(dt / (conduction_cfl * dt_lim)) capped by
    // conduction_max_subcycles. Only the total energy changes.
    void conduction_step(const double dt)
    {
      cond_subcycles_ = 0;
      cond_max_ratio_ = 0.0;
      if (!(dt > 0.0))
        return;
      const double lim = conduction_dt_limit();
      int          n_sub = 1;
      if (lim < std::numeric_limits<double>::max() && lim > 0.0)
        n_sub = int(std::ceil(dt / (opt_.conduction_cfl * lim)));
      if (n_sub < 1)
        n_sub = 1;
      if (n_sub > opt_.conduction_max_subcycles)
        n_sub = opt_.conduction_max_subcycles;
      cond_subcycles_ = n_sub;
      const double      h = dt / n_sub;
      std::vector<double> div;
      for (int s = 0; s < n_sub; ++s)
      {
        conduction_fluxes(U_, div, nullptr);
        for (int32_t i = 0; i < forest_.n_local(); ++i)
          U_[size_t(i) * n_var + D + 1] -=
              h / geo_.volume(forest_.local_cell(i), opt_.axisymmetric) * div[size_t(i)];
      }
    }

    // conservative transfer of the cell data along relation()
    void transfer_data(const std::vector<CellD> &before, const std::vector<double> &old,
                       std::vector<double> &now, const std::vector<hyperforest::CellRelation> &rel) const
    {
      now.assign(rel.size() * n_var, 0.0);
      for (size_t j = 0; j < rel.size(); ++j)
      {
        const auto & r   = rel[j];
        double *    dst = &now[j * n_var];
        if (r.kind != hyperforest::Relation::coarsened)
        {
          // same, or a descendant: the parent value is copied to the
          // children (conservative, the volumes of the children sum up
          // to the volume of the parent)
          for (int v = 0; v < n_var; ++v)
            dst[v] = old[size_t(r.old_first) * n_var + v];
          continue;
        }
        // the children are averaged into the parent, weighted by the
        // physical volume (r-weighted in the axisymmetric case)
        double wsum = 0;
        for (int k = 0; k < r.n_old; ++k)
        {
          const double w = geo_.physical_volume(before[r.old_first + k], opt_.axisymmetric);
          for (int v = 0; v < n_var; ++v)
            dst[v] += w * old[size_t(r.old_first + k) * n_var + v];
          wsum += w;
        }
        for (int v = 0; v < n_var; ++v)
          dst[v] /= wsum;
      }
    }

    MPI_Comm                               comm_;
    hyperforest::Forest<D>                 forest_;
    BoxGeometry<D>                         geo_;
    Options                                opt_;
    std::shared_ptr<const EquationOfState> eos_;
    std::vector<BoundaryCondition<D>>      bcs_;

    std::vector<double> U_, U1_, U2_, rhs_;
    std::vector<double> W_, Wg_, S_, Sg_;
    double              dt_max_ = 0;

    double Z_ = 0.0; // mean ion charge reported to the transport solver

    // radiation source on the coupling grid
    bool                                  rad_on_ = false, rad_map_valid_ = false;
    coupling::Grid                        rad_grid_;
    std::vector<coupling::RadiationCell>  rad_cells_;
    std::vector<LeafOverlap>              rad_map_;     // overlaps of the local leaves
    std::vector<std::size_t>              rad_offsets_; // [i, i + 1) in rad_map_
    std::vector<double>                   rad_q_;       // q of every local leaf
    std::vector<std::array<double, 2>>    rad_f_;       // force of every local leaf
    double                                rad_stage_req_[2] = {0.0, 0.0};
    double                                rad_stage_inj_[2] = {0.0, 0.0};
    double                                rad_stage_work_req_[2] = {0.0, 0.0};
    double                                rad_stage_work_inj_[2] = {0.0, 0.0};
    std::array<double, 2>                 rad_stage_mom_[2] = {{{0.0, 0.0}}, {{0.0, 0.0}}};
    std::array<double, 2>                 rad_mom_{{0.0, 0.0}};
    double                                rad_requested_ = 0, rad_injected_ = 0, rad_max_clip_ = 0;
    double                                rad_work_req_ = 0, rad_work_inj_ = 0, rad_max_work_clip_ = 0;
    int64_t                               rad_limited_ = 0, rad_work_limited_ = 0;

    // laser source on its own uniform grid (D = 2)
    bool                    laser_on_ = false;
    int                     laser_level_ = 0;
    LaserModel              laser_model_;
    coupling::Grid          laser_grid_;
    std::vector<LeafOverlap> laser_map_;
    std::vector<std::size_t> laser_offsets_;
    std::vector<double>     laser_q_; // power density of every local leaf
    LaserModel::Deposit     laser_dep_;
    double                  laser_P_inc_ = 0, laser_P_abs_ = 0, laser_tau_max_ = 0;
    double                  laser_E_inc_ = 0, laser_E_abs_ = 0, laser_E_abs_grid_ = 0;
    int64_t                 laser_n_critical_ = 0;
    double                  laser_stage_inj_[2] = {0.0, 0.0};

    // flux limited electron heat conduction
    bool              conduction_on_ = false;
    std::vector<double> C_, Cg_; // conduction cell data, local and ghosts
    double            cond_dt_lim_ = 0, cond_max_ratio_ = 0;
    int               cond_subcycles_ = 0;

    double time_ = 0.0;
  };
} // namespace radhydro

#endif
