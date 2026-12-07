/* ---------------------------------------------------------------------
 *
 * radhydro/fld: multi-group flux-limited diffusion (FLD) on the coupling
 * grid of coupling/exchange.h.
 *
 * This is the reference model the Sn transport solver (FlexRT) is
 * compared against. Everything except the closure is shared with the
 * transport path:
 *
 *   - the same coupling grid (coupling::Grid, axisymmetric r-z),
 *   - the same material field (rte_coupling::MaterialField), so the very
 *     same opacities, Planck functions, Fleck-Cummings factor, in-band
 *     fractions and units; the coefficients are never recomputed here,
 *   - the same exchange records and the same units: every quantity is a
 *     density per unit r-weighted volume (r_c dr dz, no factor 2 pi);
 *     the factor 2 pi appears only in the diagnostics of the driver.
 *
 * ---------------------------------------------------------------------
 * The model
 * ---------------------------------------------------------------------
 * Unknown: the radiation energy density u_g = int I_g dOmega of every
 * photon energy group, in the units of the transport solver (c = 1, so
 * the steady transport equation is s.grad I + kappa I = q with no 1/c).
 * The moment equation of that transport equation, with the coefficients
 * the material field hands to the Sn solver (extinction kappa = kappa_a
 * + sigma_s, volume source kappa_a f B, isotropic scattering sigma_s +
 * kappa_a (1 - f)), is
 *
 *   div F_g = -q_g,    q_g = kappa_a,g f_g (u_g - 4 pi B_g),
 *
 * which is exactly MaterialField::net() (f = 1 without a time step:
 * q = kappa_a (u - 4 pi B), Kirchhoff). The closure is the flux-limited
 * diffusion approximation
 *
 *   F_g = -D_g grad u_g,    D_g = lambda_g / kappa_g,
 *
 * with kappa_g the extinction of the transport equation (kappa_a,g +
 * sigma_s,g, the same kappa the Sn solver streams with) and lambda the
 * Levermore-Pomraning flux limiter
 *
 *   lambda(R) = (1 / R) (coth R - 1 / R),   R = |grad u| / (kappa u).
 *
 * lambda -> 1/3 for R -> 0 (the P1 / diffusion limit, F = -grad u /
 * (3 kappa)) and lambda -> 1/R for R -> infinity, so that
 * |F| = lambda |grad u| / kappa = lambda R u <= u: the flux never
 * exceeds the free streaming value u c = u (c = 1).
 *
 * The steady (quasi-static) form is solved, one group at a time and
 * independently, exactly like the Sn coupling solve: the radiation field
 * is in equilibrium with the material of the step, there is no
 * 1/c du/dt term. That is what makes the two models comparable step by
 * step.
 *
 * ---------------------------------------------------------------------
 * The discretization (cell centred, conservative, r-weighted)
 * ---------------------------------------------------------------------
 * Two point fluxes on the faces of the coupling grid, so that the
 * scheme is conservative by construction: the flux through a face is
 * computed once and leaves one cell and enters the other.
 *
 *   face between a and b along direction d, distance h_d, area A_f:
 *     F_f . n = -D_f (u_b - u_a) / h_d,     G_f = A_f D_f / h_d
 *
 *   D_f = (u_f / g_f) (coth R_f - 1 / R_f),  R_f = g_f / (kappa_f u_f)
 *
 * with u_f = (u_a + u_b) / 2, kappa_f the harmonic mean of the
 * extinctions of the two cells (the two point flux approximation for a
 * discontinuous coefficient; the hot blob against the 1e-12 density of
 * the cold medium is exactly that case) and g_f = |grad u|_f the
 * magnitude of the face gradient: the normal difference (u_b - u_a)/h_d
 * and the average of the tangential derivatives of the two cells. The
 * form D_f = (u_f / g_f) psi(R_f) is the numerically safe form of
 * lambda / kappa: it stays finite when kappa -> 0 (psi -> 1, the free
 * streaming limit D = u/g) and when g -> 0 (psi -> R/3, D -> 1/(3
 * kappa)); see diffusion_coefficient().
 *
 * The discrete equation of a cell (V = r_c dr dz, the measure of the
 * coupling grid, no 2 pi):
 *
 *   sum_f G_f (u_c - u_nb) + sum_b A_b c_M (u_c - 4 pi B_b)
 *       + V kappa_a f (u_c - 4 pi B_c) = 0
 *
 * Boundary: vacuum Marshak, F . n = c_M u_c with c_M = 1/2 (c = 1);
 * the option marshak changes the coefficient (c_M = 1/4 is the exact
 * free streaming value of an isotropic intensity, 1/2 is the Marshak
 * value of the diffusion regime: the difference is part of the model
 * error of FLD and is measured against the Sn solution). With
 * MaterialField::Boundary::blackbody the same condition is used with the
 * Planck function of the adjacent cell, F . n = c_M (u_c - 4 pi B_c).
 * The face on the axis has zero area (r = 0), so the axis needs no
 * boundary data and carries no flux; the radial derivative there is
 * evaluated with the mirror value u_{-1} = u_0.
 *
 * The nonlinearity (lambda) is treated by a lagged-coefficient (Picard)
 * iteration: the limiter is evaluated from the current iterate, the
 * resulting linear system (symmetric positive definite: an M-matrix
 * with a positive right hand side, so u >= 0) is solved by
 * Jacobi-preconditioned conjugate gradients, and the iterate is
 * updated with the relaxation factor Options::relax. The iteration is
 * converged when the largest relative change of u is below
 * Options::picard_tol.
 *
 * Conservation: the sum of the equations over the cells is
 *
 *   sum_c V_c q_c + (escaping power) = sum_c r_c
 *
 * for ANY set of face conductances (the interior fluxes cancel), so the
 * balance defect of the driver (integral of q plus the escaping power)
 * is exactly the residual of the nonlinear system and is a rigorous
 * convergence check.
 *
 * ---------------------------------------------------------------------
 * What is handed back
 * ---------------------------------------------------------------------
 *   radiation()      one coupling::RadiationCell per coupling cell,
 *                    summed over the groups:
 *                      q               = MaterialField::net(c, u)
 *                      energy_density  = u
 *                      flux            = cell average of the two face
 *                                        flux DENSITIES of each direction
 *                                        (-D_f du / h, per unit area)
 *                      force           = MaterialField::force(c, flux)
 *                                        = kappa_ext F / c_light
 *   escape()         the power through the four boundary ids of the
 *                    brick (0: r = 0, 1: r = r_max, 2: z = z_min,
 *                    3: z = z_max), r-weighted, without the factor 2 pi
 *   escape_group()   the same per group, [g * 4 + bid]
 *   inband_escape()  sum_g inband_fraction_group(g) * escape_g
 *
 * The solver is serial and works on the whole coupling grid: every rank
 * of the driver holds the same material grid (export_material is
 * collective and returns the same cells everywhere), so every rank
 * computes the identical solution, bit for bit, and no communication is
 * needed. The cost is one redundant solve per rank.
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_fld_h
#define radhydro_fld_h

#include <coupling/exchange.h>

#include <rte/rte_material_grid.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace radhydro
{
  struct FLDOptions
  {
    // relative residual of the linear solve (conjugate gradients)
    double tol = 1e-12;
    int    max_linear_its = 20000;
    // lagged-coefficient (Picard) iteration of the limiter
    int    max_picard = 2000;
    double picard_tol = 1e-10; // largest relative change of u
    double relax      = 1.0;   // damping of the update, 0 < relax <= 1
    // vacuum Marshak boundary: F . n = marshak * u
    double marshak = 0.5;
    bool   verbose = false;
    // print the warning of a non converged limiter iteration (the driver
    // switches it off on the ranks that do not print)
    bool   warn = true;
  };


  class FLDSolver
  {
  public:
    explicit FLDSolver(const FLDOptions &opt = FLDOptions())
      : opt_(opt)
    {}

    // fluid -> radiation: the material of the coupling grid and the
    // field that owns the coefficients (the same field the Sn solver
    // uses; its set_group() selects the group of a solve)
    void set_material_grid(const coupling::Grid &                     grid,
                           const std::vector<coupling::MaterialCell> &cells,
                           rte_coupling::MaterialField &              field)
    {
      if (cells.size() != grid.size())
        throw std::runtime_error(
          "radhydro: FLDSolver: the material grid has the wrong number of cells");
      if (!grid.get_brick().axisymmetric)
        throw std::runtime_error(
          "radhydro: FLDSolver: the coupling grid must be axisymmetric (direction 0 is the radius)");
      if (grid.get_brick().lo[0] != 0.0)
        throw std::runtime_error("radhydro: FLDSolver: the domain must start at r = 0");
      field_ = &field;
      field_->set(grid, cells);
      grid_ = grid;
      n0_   = grid.n0();
      n1_   = grid.n1();
      nc_   = grid.size();
      hr_   = grid.h(0);
      hz_   = grid.h(1);
      r_lo_ = grid.get_brick().lo[0];
      r_hi_ = grid.get_brick().hi[0];
      const std::size_t n = nc_;
      kext_.assign(n, 0.0);
      src_.assign(n, 0.0);
      sig_.assign(n, 0.0);
      u_.assign(n, 0.0);
      unew_.assign(n, 0.0);
      diag_.assign(n, 0.0);
      rhs_.assign(n, 0.0);
      gr_.assign(n, 0.0);
      gz_.assign(n, 0.0);
      Gr_.assign(n, 0.0);
      Gz_.assign(n, 0.0);
      r_.assign(n, 0.0);
      z_.assign(n, 0.0);
      p_.assign(n, 0.0);
      q_.assign(n, 0.0);
      prepared_ = true;
    }

    // one quasi-static solve per group on the current material grid;
    // the results are accumulated over the groups, like the Sn solve
    void solve()
    {
      if (!prepared_)
        throw std::runtime_error("radhydro: FLDSolver: set_material_grid() first");
      const int G  = field_->n_groups();
      const int nb = n_boundary_ids;
      rad_.assign(nc_, coupling::RadiationCell());
      esc_.assign(std::size_t(nb), 0.0);
      esc_group_.assign(std::size_t(G) * std::size_t(nb), 0.0);
      its_                = 0;
      picard_             = 0;
      converged_          = true;
      max_flux_ratio_     = 0.0;
      last_change_        = 0.0;
      for (int g = 0; g < G; ++g)
        {
          field_->set_group(g);
          solve_group(g);
        }
    }

    // ------------------------------------------------------- results
    const std::vector<coupling::RadiationCell> &radiation() const
    {
      return rad_;
    }
    // the escaping power through every boundary id, r-weighted measure,
    // without the factor 2 pi (the driver multiplies by 2 pi)
    const std::vector<double> &escape() const
    {
      return esc_;
    }
    // the escaping power of every group: [g * n_boundary_ids + bid]
    const std::vector<double> &escape_group() const
    {
      return esc_group_;
    }
    // the escaping power inside the in-band window of the field
    double inband_escape() const
    {
      if (esc_group_.empty())
        return 0.0;
      double s = 0.0;
      for (int g = 0; g < field_->n_groups(); ++g)
        {
          double e = 0.0;
          for (int b = 0; b < n_boundary_ids; ++b)
            e += esc_group_[std::size_t(g) * std::size_t(n_boundary_ids) + std::size_t(b)];
          s += field_->inband_fraction_group(g) * e;
        }
      return s;
    }
    int n_groups() const
    {
      return field_ ? field_->n_groups() : 0;
    }
    long linear_iterations() const
    {
      return its_;
    }
    long picard_iterations() const
    {
      return picard_;
    }
    bool converged() const
    {
      return converged_;
    }
    // largest relative change of u in the last Picard step of the last
    // group (0 if the iteration converged in one step)
    double last_change() const
    {
      return last_change_;
    }
    // largest |F| / u over the cells and groups (the limiter bounds the
    // face fluxes by the face value; the cell average of two of them can
    // exceed the cell value by a little)
    double max_flux_ratio() const
    {
      return max_flux_ratio_;
    }
    const coupling::Grid &grid() const
    {
      return grid_;
    }

    static constexpr int n_boundary_ids = 4;

  private:
    std::size_t idx(const int i, const int j) const
    {
      return grid_.index(i, j);
    }

    // area of the radial face between the columns i - 1 and i
    // (r_face * dz; zero on the axis)
    double r_face_area(const int i) const
    {
      return (r_lo_ + double(i) * hr_) * hz_;
    }
    // area of an axial face of the column i: int r dr
    double z_face_area(const int i) const
    {
      const double r0 = r_lo_ + double(i) * hr_, r1 = r0 + hr_;
      return 0.5 * (r1 * r1 - r0 * r0);
    }

    static double harmonic(const double a, const double b)
    {
      const double s = a + b;
      return s > 0.0 ? 2.0 * a * b / s : 0.0;
    }

    // D = lambda(R) / kappa of a face, written in the numerically safe
    // form (see the header comment):
    //   R      = g / (kappa u)
    //   lambda = (1 / R) (coth R - 1 / R)            (Levermore-Pomraning)
    //   D      = (u / g) (coth R - 1 / R)            (finite for kappa -> 0)
    static double diffusion_coefficient(const double g, const double u, const double kappa)
    {
      if (!(g > 0.0))
        return kappa > 0.0 ? 1.0 / (3.0 * kappa) : 0.0;
      const double ku = kappa * u;
      if (!(ku > 0.0))
        return u / g; // free streaming
      const double R = g / ku;
      if (R < 1e-2)
        {
          // lambda = 1/3 - R^2/45 + 2 R^4/945 - R^6/4725
          const double r2 = R * R;
          return (1.0 / kappa) *
                 (1.0 / 3.0 - r2 / 45.0 + 2.0 * r2 * r2 / 945.0 - r2 * r2 * r2 / 4725.0);
        }
      const double psi = (R > 30.0) ? (1.0 - 1.0 / R) : (1.0 / std::tanh(R) - 1.0 / R);
      return (u / g) * psi;
    }

    // the Marshak coefficient times the value the boundary radiates
    // with: c_M (u - 4 pi B_b), B_b = 0 on a vacuum boundary
    double boundary_flux(const std::size_t c, const double u) const
    {
      const double bb = blackbody_ ? src_[c] : 0.0;
      return opt_.marshak * (u - bb);
    }

    // the lagged solution -> the conductances of the faces, the diagonal
    // and the right hand side of the linear system
    void assemble(const std::vector<double> &u)
    {
      // cell gradients: central differences, the mirror value u_{-1} = u_0
      // on the axis, one sided at the three vacuum boundaries
      for (int j = 0; j < n1_; ++j)
        for (int i = 0; i < n0_; ++i)
          {
            const std::size_t c = idx(i, j);
            double          dr, dz;
            if (i == 0)
              dr = (u[idx(1, j)] - u[c]) / (2.0 * hr_);
            else if (i == n0_ - 1)
              dr = (u[c] - u[idx(i - 1, j)]) / hr_;
            else
              dr = (u[idx(i + 1, j)] - u[idx(i - 1, j)]) / (2.0 * hr_);
            if (j == 0)
              dz = (u[idx(i, 1)] - u[c]) / hz_;
            else if (j == n1_ - 1)
              dz = (u[c] - u[idx(i, j - 1)]) / hz_;
            else
              dz = (u[idx(i, j + 1)] - u[idx(i, j - 1)]) / (2.0 * hz_);
            gr_[c] = dr;
            gz_[c] = dz;
          }
      // the conductances: radial faces, then axial faces
      for (int j = 0; j < n1_; ++j)
        for (int i = 0; i < n0_; ++i)
          {
            const std::size_t c = idx(i, j);
            // radial face between (i - 1, j) and (i, j)
            if (i == 0)
              Gr_[c] = 0.0; // the axis: zero area, zero flux
            else
              {
                const std::size_t a  = idx(i - 1, j);
                const double      uf = 0.5 * (u[a] + u[c]);
                const double      gn = (u[c] - u[a]) / hr_;
                const double      gt = 0.5 * (gz_[a] + gz_[c]);
                const double      g  = std::sqrt(gn * gn + gt * gt);
                const double      D  = diffusion_coefficient(g, uf, harmonic(kext_[a], kext_[c]));
                Gr_[c]                = r_face_area(i) * D / hr_;
              }
            // axial face between (i, j - 1) and (i, j)
            if (j == 0)
              Gz_[c] = 0.0;
            else
              {
                const std::size_t a  = idx(i, j - 1);
                const double      uf = 0.5 * (u[a] + u[c]);
                const double      gn = (u[c] - u[a]) / hz_;
                const double      gt = 0.5 * (gr_[a] + gr_[c]);
                const double      g  = std::sqrt(gn * gn + gt * gt);
                const double      D  = diffusion_coefficient(g, uf, harmonic(kext_[a], kext_[c]));
                Gz_[c]                = z_face_area(i) * D / hz_;
              }
          }
      // the diagonal and the right hand side
      for (int j = 0; j < n1_; ++j)
        for (int i = 0; i < n0_; ++i)
          {
            const std::size_t c = idx(i, j);
            const double      v = grid_.volume(i, j);
            double            d = v * sig_[c];
            double            b = v * sig_[c] * src_[c];
            if (i > 0)
              d += Gr_[c];
            if (i < n0_ - 1)
              d += Gr_[idx(i + 1, j)];
            if (j > 0)
              d += Gz_[c];
            if (j < n1_ - 1)
              d += Gz_[idx(i, j + 1)];
            // Marshak boundaries: the outer radius, z = z_min, z = z_max
            if (i == n0_ - 1)
              {
                const double A = r_face_area(n0_) * opt_.marshak;
                d += A;
                if (blackbody_)
                  b += A * src_[c];
              }
            if (j == 0)
              {
                const double A = z_face_area(i) * opt_.marshak;
                d += A;
                if (blackbody_)
                  b += A * src_[c];
              }
            if (j == n1_ - 1)
              {
                const double A = z_face_area(i) * opt_.marshak;
                d += A;
                if (blackbody_)
                  b += A * src_[c];
              }
            diag_[c] = d;
            rhs_[c]  = b;
          }
    }

    void apply(const std::vector<double> &x, std::vector<double> &y) const
    {
      for (int j = 0; j < n1_; ++j)
        for (int i = 0; i < n0_; ++i)
          {
            const std::size_t c = idx(i, j);
            double            s = diag_[c] * x[c];
            if (i > 0)
              s -= Gr_[c] * x[idx(i - 1, j)];
            if (i < n0_ - 1)
              s -= Gr_[idx(i + 1, j)] * x[idx(i + 1, j)];
            if (j > 0)
              s -= Gz_[c] * x[idx(i, j - 1)];
            if (j < n1_ - 1)
              s -= Gz_[idx(i, j + 1)] * x[idx(i, j + 1)];
            y[c] = s;
          }
    }

    // Jacobi preconditioned conjugate gradients on the symmetric
    // positive definite system assembled by assemble(); x is an initial
    // guess on entry and the solution on exit. Returns the number of
    // iterations.
    int pcg(std::vector<double> &x, const double tol, const int max_its)
    {
      const std::size_t n = nc_;
      apply(x, q_);
      double bnorm = 0.0, rnorm = 0.0;
      for (std::size_t c = 0; c < n; ++c)
        {
          r_[c] = rhs_[c] - q_[c];
          bnorm += rhs_[c] * rhs_[c];
          rnorm += r_[c] * r_[c];
        }
      bnorm = std::sqrt(bnorm);
      rnorm = std::sqrt(rnorm);
      if (!(bnorm > 0.0))
        return 0;
      if (rnorm <= tol * bnorm)
        return 0;
      double rz = 0.0;
      for (std::size_t c = 0; c < n; ++c)
        {
          z_[c] = r_[c] / diag_[c];
          p_[c] = z_[c];
          rz += r_[c] * z_[c];
        }
      int its = 0;
      for (; its < max_its; ++its)
        {
          apply(p_, q_);
          double pq = 0.0;
          for (std::size_t c = 0; c < n; ++c)
            pq += p_[c] * q_[c];
          if (!(pq > 0.0))
            break;
          const double alpha = rz / pq;
          rnorm              = 0.0;
          for (std::size_t c = 0; c < n; ++c)
            {
              x[c] += alpha * p_[c];
              r_[c] -= alpha * q_[c];
              rnorm += r_[c] * r_[c];
            }
          rnorm = std::sqrt(rnorm);
          if (rnorm <= tol * bnorm)
            {
              ++its;
              break;
            }
          double rz_new = 0.0;
          for (std::size_t c = 0; c < n; ++c)
            {
              z_[c] = r_[c] / diag_[c];
              rz_new += r_[c] * z_[c];
            }
          const double beta = rz_new / rz;
          rz                = rz_new;
          for (std::size_t c = 0; c < n; ++c)
            p_[c] = z_[c] + beta * p_[c];
        }
      return its;
    }

    // the solve of one group; accumulates into rad_, esc_, esc_group_
    void solve_group(const int g)
    {
      // the coefficients of the group, from the material field (the same
      // numbers the Sn solver is given)
      for (std::size_t c = 0; c < nc_; ++c)
        {
          const double ka = field_->kappa_a(c);
          const double f  = field_->fc_factor(c);
          kext_[c]        = field_->extinction(c); // kappa_a + sigma_s
          src_[c]         = 4.0 * rte_coupling::pi_ * field_->planck(c);
          sig_[c]         = ka * f; // the reaction term kappa_a f (u - 4 pi B)
        }
      blackbody_ = field_->get_boundary() == rte_coupling::MaterialField::Boundary::blackbody;
      // initial guess: the blackbody energy density (the solution of an
      // optically thick cell)
      for (std::size_t c = 0; c < nc_; ++c)
        u_[c] = src_[c];

      bool   converged = false;
      double change    = 0.0;
      for (int it = 0; it < opt_.max_picard; ++it)
        {
          assemble(u_);
          its_ += pcg(unew_, opt_.tol, opt_.max_linear_its);
          change    = 0.0;
          double um = 0.0;
          for (std::size_t c = 0; c < nc_; ++c)
            {
              const double v = u_[c] + opt_.relax * (unew_[c] - u_[c]);
              change         = std::max(change, std::abs(v - u_[c]));
              um             = std::max(um, v);
              u_[c]          = v;
            }
          ++picard_;
          last_change_ = um > 0.0 ? change / um : 0.0;
          if (opt_.verbose)
            std::cout << "  fld group " << g << ": picard " << (it + 1) << ", relative change "
                      << last_change_ << std::endl;
          if (last_change_ <= opt_.picard_tol)
            {
              converged = true;
              break;
            }
        }
      if (!converged)
        {
          converged_ = false;
          if (opt_.warn)
            std::cerr << "radhydro: warning: the FLD limiter iteration of group " << g
                      << " did not converge in " << opt_.max_picard
                      << " steps (relative change " << last_change_ << ")" << std::endl;
        }
      // the reported fluxes use the conductances of the final iterate
      assemble(u_);

      std::array<double, n_boundary_ids> eg{{0.0, 0.0, 0.0, 0.0}};
      for (int j = 0; j < n1_; ++j)
        for (int i = 0; i < n0_; ++i)
          {
            const std::size_t c = idx(i, j);
            // The flux DENSITY in the +r direction through the two radial
            // faces. The stored conductance is Gr_ = A_f D_f / h, so the
            // flux density is -D_f du / h = -Gr_ du / A_f: the division is
            // by the AREA of that face, not by h (dividing by h again
            // multiplies the flux by A_f / h, which is not even
            // dimensionless).
            double fr_lo = 0.0, fr_hi = 0.0;
            if (i > 0)
              fr_lo = -Gr_[c] * (u_[c] - u_[idx(i - 1, j)]) / r_face_area(i);
            if (i < n0_ - 1)
              fr_hi = -Gr_[idx(i + 1, j)] * (u_[idx(i + 1, j)] - u_[c]) / r_face_area(i + 1);
            else
              {
                fr_hi = boundary_flux(c, u_[c]); // outward = +r
                eg[1] += r_face_area(n0_) * fr_hi;
              }
            // the same for the +z direction; both axial faces of the
            // column i have the area z_face_area(i)
            double fz_lo = 0.0, fz_hi = 0.0;
            if (j > 0)
              fz_lo = -Gz_[c] * (u_[c] - u_[idx(i, j - 1)]) / z_face_area(i);
            else
              {
                // outward = -z at z = z_min
                fz_lo = -boundary_flux(c, u_[c]);
                eg[2] += z_face_area(i) * boundary_flux(c, u_[c]);
              }
            if (j < n1_ - 1)
              fz_hi = -Gz_[idx(i, j + 1)] * (u_[idx(i, j + 1)] - u_[c]) / z_face_area(i);
            else
              {
                fz_hi = boundary_flux(c, u_[c]); // outward = +z
                eg[3] += z_face_area(i) * fz_hi;
              }
            const std::array<double, 2> F{{0.5 * (fr_lo + fr_hi), 0.5 * (fz_lo + fz_hi)}};
            rad_[c].energy_density += u_[c];
            rad_[c].flux[0] += F[0];
            rad_[c].flux[1] += F[1];
            // the net exchange and the force come from the material
            // field: the very formulas of the Sn path
            rad_[c].q += field_->net(c, u_[c]);
            const auto f = field_->force(c, F);
            rad_[c].force[0] += f[0];
            rad_[c].force[1] += f[1];
            if (u_[c] > 0.0)
              max_flux_ratio_ = std::max(max_flux_ratio_,
                                         std::sqrt(F[0] * F[0] + F[1] * F[1]) / u_[c]);
          }
      for (int b = 0; b < n_boundary_ids; ++b)
        {
          esc_[std::size_t(b)] += eg[std::size_t(b)];
          esc_group_[std::size_t(g) * std::size_t(n_boundary_ids) + std::size_t(b)] =
            eg[std::size_t(b)];
        }
    }

    FLDOptions                opt_;
    rte_coupling::MaterialField *field_ = nullptr;
    coupling::Grid            grid_;
    int                       n0_ = 0, n1_ = 0;
    std::size_t               nc_ = 0;
    double                    hr_ = 0, hz_ = 0, r_lo_ = 0, r_hi_ = 0;
    bool                      prepared_  = false;
    bool                      blackbody_ = false;

    // coefficients of the current group
    std::vector<double> kext_, src_, sig_;
    // the iterate, the new iterate and the linear system
    std::vector<double> u_, unew_, diag_, rhs_, Gr_, Gz_;
    // work arrays of assemble() and pcg()
    std::vector<double> gr_, gz_, r_, z_, p_, q_;

    std::vector<coupling::RadiationCell> rad_;
    std::vector<double>                  esc_, esc_group_;
    long                                 its_ = 0, picard_ = 0;
    bool                                 converged_      = true;
    double                               last_change_    = 0.0;
    double                               max_flux_ratio_ = 0.0;
  };
} // namespace radhydro

#endif
