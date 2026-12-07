/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: named test problems and their exact solutions.
 *
 * Every problem is defined for any dimension D; the axisymmetric option
 * (D = 2, coordinate 0 = radius) only changes the domain and, for the
 * shock tube, the direction of the discontinuity (the radius is a
 * symmetry direction there).
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_problems_h
#define radhydro_problems_h

#include <radhydro/boundary.h>
#include <radhydro/fluid_solver.h>
#include <radhydro/state.h>

#include <array>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace radhydro
{
  // --------------------------------------------------------- exact Riemann
  // Exact solution of the Riemann problem (Toro, chapter 4): Newton
  // iteration for the star pressure, then the sampling at the similarity
  // coordinate xi = (x - x0) / t.
  class ExactRiemann
  {
  public:
    ExactRiemann(const double g, const double rL, const double uL, const double pL, const double rR,
                 const double uR, const double pR)
      : g(g)
      , rL(rL)
      , uL(uL)
      , pL(pL)
      , rR(rR)
      , uR(uR)
      , pR(pR)
    {
      cL = std::sqrt(g * pL / rL);
      cR = std::sqrt(g * pR / rR);
      // two-rarefaction guess
      const double z = (g - 1) / (2 * g);
      double       p = std::pow((cL + cR - 0.5 * (g - 1) * (uR - uL)) / (cL / std::pow(pL, z) + cR / std::pow(pR, z)),
                          1.0 / z);
      if (!(p > 0) || !std::isfinite(p))
        p = 0.5 * (pL + pR);
      for (int it = 0; it < 100; ++it)
      {
        const double f  = fK(p, rL, pL, cL) + fK(p, rR, pR, cR) + (uR - uL);
        const double df = dfK(p, rL, pL, cL) + dfK(p, rR, pR, cR);
        if (std::abs(df) < 1e-300)
          break;
        double pn = p - f / df;
        if (!(pn > 0))
          pn = 0.5 * p;
        if (std::abs(pn - p) / (0.5 * (pn + p)) < 1e-13)
        {
          p = pn;
          break;
        }
        p = pn;
      }
      pstar = p;
      ustar = 0.5 * (uL + uR) + 0.5 * (fK(p, rR, pR, cR) - fK(p, rL, pL, cL));
      const double a  = (g - 1) / (g + 1);
      rstarL = pstar > pL ? rL * ((pstar / pL + a) / (a * pstar / pL + 1)) : rL * std::pow(pstar / pL, 1.0 / g);
      rstarR = pstar > pR ? rR * ((pstar / pR + a) / (a * pstar / pR + 1)) : rR * std::pow(pstar / pR, 1.0 / g);
      cstarL = cL * std::pow(pstar / pL, z);
      cstarR = cR * std::pow(pstar / pR, z);
    }

    void sample(const double xi, double &rho, double &u, double &p) const
    {
      if (xi <= ustar)
      {
        if (pstar > pL) // left shock
        {
          const double SL = uL - cL * std::sqrt((g + 1) / (2 * g) * pstar / pL + (g - 1) / (2 * g));
          if (xi <= SL)
            return state(rho, u, p, rL, uL, pL);
          return state(rho, u, p, rstarL, ustar, pstar);
        }
        const double SHL = uL - cL, STL = ustar - cstarL;
        if (xi <= SHL)
          return state(rho, u, p, rL, uL, pL);
        if (xi >= STL)
          return state(rho, u, p, rstarL, ustar, pstar);
        const double c = 2 / (g + 1) * (cL + 0.5 * (g - 1) * (uL - xi));
        u              = 2 / (g + 1) * (cL + 0.5 * (g - 1) * uL + xi);
        rho            = rL * std::pow(c / cL, 2 / (g - 1));
        p              = pL * std::pow(c / cL, 2 * g / (g - 1));
        return;
      }
      if (pstar > pR) // right shock
      {
        const double SR = uR + cR * std::sqrt((g + 1) / (2 * g) * pstar / pR + (g - 1) / (2 * g));
        if (xi >= SR)
          return state(rho, u, p, rR, uR, pR);
        return state(rho, u, p, rstarR, ustar, pstar);
      }
      const double SHR = uR + cR, STR = ustar + cstarR;
      if (xi >= SHR)
        return state(rho, u, p, rR, uR, pR);
      if (xi <= STR)
        return state(rho, u, p, rstarR, ustar, pstar);
      const double c = 2 / (g + 1) * (cR - 0.5 * (g - 1) * (uR - xi));
      u              = 2 / (g + 1) * (-cR + 0.5 * (g - 1) * uR + xi);
      rho            = rR * std::pow(c / cR, 2 / (g - 1));
      p              = pR * std::pow(c / cR, 2 * g / (g - 1));
    }

    double p_star() const
    {
      return pstar;
    }
    double u_star() const
    {
      return ustar;
    }

  private:
    static void state(double &rho, double &u, double &p, const double r, const double v, const double q)
    {
      rho = r;
      u   = v;
      p   = q;
    }
    double fK(const double p, const double rK, const double pK, const double cK) const
    {
      if (p <= pK)
        return 2 * cK / (g - 1) * (std::pow(p / pK, (g - 1) / (2 * g)) - 1);
      return (p - pK) * std::sqrt(2 / ((g + 1) * rK) / (p + (g - 1) / (g + 1) * pK));
    }
    double dfK(const double p, const double rK, const double pK, const double cK) const
    {
      if (p <= pK)
        return 1 / (rK * cK) * std::pow(p / pK, -(g + 1) / (2 * g));
      const double q = p + (g - 1) / (g + 1) * pK;
      return std::sqrt(2 / ((g + 1) * rK)) * (1 / std::sqrt(q) - (p - pK) / (2 * q * std::sqrt(q)));
    }

    double g, rL, uL, pL, rR, uR, pR;
    double cL = 0, cR = 0, pstar = 0, ustar = 0, rstarL = 0, rstarR = 0, cstarL = 0, cstarR = 0;
  };


  // ------------------------------------------------------------- problems
  template <int D>
  struct Problem
  {
    std::string           name;
    std::array<double, D> lo{}, hi{};
    std::array<int, D>    trees{};
    int                   level = 4;
    std::array<bool, D>   periodic{};
    std::array<BCType, 2 * D> bc{};
    double                gamma = 1.4;
    double                t_end = 0.2;
    bool                  axisymmetric = false;
    int                   dir  = 0; // direction of the 1d structure
    double                x0   = 0.5; // position of the discontinuity / centre
    double                rho0 = 1.0, p0 = 1.0;
    double                amp  = 0.0;
    // primitive state at a point
    std::function<void(const std::array<double, D> &, double *)> ic;
    // exact density at (x, t); false if not known
    std::function<bool(const std::array<double, D> &, double, double &)> exact_rho;
  };


  template <int D>
  Problem<D> make_problem(const std::string &name, const bool axisymmetric, const double gamma = 1.4)
  {
    Problem<D> P;
    P.name         = name;
    P.axisymmetric = axisymmetric && D == 2;
    P.gamma        = gamma;
    for (int d = 0; d < D; ++d)
    {
      P.lo[d]       = 0.0;
      P.hi[d]       = 1.0;
      P.trees[d]    = 1;
      P.periodic[d] = false;
    }
    for (int f = 0; f < 2 * D; ++f)
      P.bc[f] = BCType::wall;

    if (name == "sod")
    {
      // Sod shock tube: rho = 1, p = 1 | rho = 0.125, p = 0.1, u = 0
      P.trees[0] = 4;
      P.level    = 4;
      P.t_end    = 0.2;
      P.dir      = P.axisymmetric ? 1 : 0; // the radius is a symmetry direction
      P.x0       = 0.5;
      const int    dir = P.dir;
      const double x0  = P.x0, gg = P.gamma;
      P.ic            = [dir, x0](const std::array<double, D> &x, double *W) {
        const bool left = x[dir] < x0;
        W[0]            = left ? 1.0 : 0.125;
        for (int d = 0; d < D; ++d)
          W[1 + d] = 0.0;
        W[D + 1] = left ? 1.0 : 0.1;
      };
      auto solver = std::make_shared<ExactRiemann>(gg, 1.0, 0.0, 1.0, 0.125, 0.0, 0.1);
      P.exact_rho = [solver, dir, x0](const std::array<double, D> &x, const double t, double &rho) {
        if (t <= 0)
          return false;
        double u, p;
        solver->sample((x[dir] - x0) / t, rho, u, p);
        return true;
      };
      return P;
    }

    if (name == "blast")
    {
      // spherical blast: p = p_in inside the radius R0, p = p_out outside
      const double R0 = 0.1, p_in = 100.0, p_out = 1.0;
      P.x0            = 0.0;
      P.t_end         = 0.05;
      if (P.axisymmetric)
      {
        P.lo[0]    = 0.0;
        P.hi[0]    = 0.5;
        P.lo[1]    = -0.5;
        P.hi[1]    = 0.5;
        P.trees[0] = 1;
        P.trees[1] = 2;
        P.level    = 5; // h = 1/64
      }
      else
      {
        for (int d = 0; d < D; ++d)
        {
          P.lo[d] = -0.5;
          P.hi[d] = 0.5;
        }
        P.level = 6; // h = 1/64
      }
      P.ic = [R0, p_in, p_out](const std::array<double, D> &x, double *W) {
        double r2 = 0;
        for (int d = 0; d < D; ++d)
          r2 += x[d] * x[d];
        W[0] = 1.0;
        for (int d = 0; d < D; ++d)
          W[1 + d] = 0.0;
        W[D + 1] = r2 < R0 * R0 ? p_in : p_out;
      };
      return P;
    }

    if (name == "entropy_wave")
    {
      // exact solution of the Euler equations: a density wave advected
      // with a uniform velocity, uniform pressure
      for (int d = 0; d < D; ++d)
        P.periodic[d] = true;
      P.level = 5;
      P.t_end = 0.2;
      P.dir   = 0;
      P.x0    = 0.0;
      P.rho0  = 1.0;
      P.p0    = 1.0;
      P.amp   = 0.2;
      P.ic    = [](const std::array<double, D> &x, double *W) {
        W[0] = 1.0 + 0.2 * std::sin(2 * pi * x[0]);
        W[1] = 1.0;
        for (int d = 1; d < D; ++d)
          W[1 + d] = 0.0;
        W[D + 1] = 1.0;
      };
      P.exact_rho = [](const std::array<double, D> &x, const double t, double &rho) {
        rho = 1.0 + 0.2 * std::sin(2 * pi * (x[0] - t));
        return true;
      };
      return P;
    }

    if (name == "uniform")
    {
      // static uniform medium: must stay static to round-off, also with
      // the axisymmetric geometric terms
      P.t_end = 0.2;
      P.ic    = [](const std::array<double, D> &, double *W) {
        W[0] = 1.0;
        for (int d = 0; d < D; ++d)
          W[1 + d] = 0.0;
        W[D + 1] = 1.0;
      };
      return P;
    }

    throw std::runtime_error("radhydro: unknown problem '" + name + "'");
  }


  // ------------------------------------------------------------ L1 error
  // L1 norm of (numerical - exact) density, with the exact solution
  // averaged over the cell (4 point Gauss-Legendre along the direction
  // of the 1d structure). The integral is taken with the physical
  // measure (2 pi r dr dz in the axisymmetric case).
  template <int D>
  double l1_error_density(const FluidSolver<D> &s, const Problem<D> &P, const double t, double &volume)
  {
    static const double xg[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563,
                                  0.8611363115940526};
    static const double wg[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461,
                                  0.3478548451374538};
    double                    err = 0, vol = 0;
    double                    W[Layout<D>::n_prim];
    if (!P.exact_rho)
      return 0.0;
    for (int32_t i = 0; i < s.n_local(); ++i)
    {
      const auto &  c  = s.forest().local_cell(i);
      const auto    xc = s.geometry().center(c);
      const double  v  = s.geometry().physical_volume(c, s.options().axisymmetric);
      s.primitives(i, W);
      double exact = 0;
      if (!P.exact_rho(xc, t, exact))
        continue;
      // cell average of the exact solution along P.dir
      const double a = s.geometry().lo_corner(c)[P.dir], b = s.geometry().hi_corner(c)[P.dir];
      double       avg = 0;
      for (int q = 0; q < 4; ++q)
      {
        auto x = xc;
        x[P.dir] = 0.5 * (a + b) + 0.5 * (b - a) * xg[q];
        double r = 0;
        P.exact_rho(x, t, r);
        avg += 0.5 * wg[q] * r;
      }
      err += std::abs(W[0] - avg) * v;
      vol += v;
    }
    double loc[2] = {err, vol}, glo[2];
    MPI_Allreduce(loc, glo, 2, MPI_DOUBLE, MPI_SUM, s.mpi_comm());
    volume = glo[1];
    return glo[0];
  }
} // namespace radhydro

#endif
