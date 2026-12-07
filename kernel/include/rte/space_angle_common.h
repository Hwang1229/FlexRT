/* ---------------------------------------------------------------------
 *
 * Shared by the space-angle adaptive solvers
 *   hyper_RTE_space_angle_adaptive.cc    (route A: one spatial mesh per
 *                                         angular cell)
 *   hyper_RTE_space_angle_adaptive_B.cc  (route B: one angular tree per
 *                                         spatial cell)
 * - legendre_values, SphericalHarmonics (real orthonormal R_lm),
 * - PlaneParallelReference (1D S_N reference of the `slab` case),
 * - ProblemData (coefficients, test cases, inflow data, exact solutions).
 *
 * ---------------------------------------------------------------------
 */
#ifndef rte_space_angle_common_h
#define rte_space_angle_common_h

#include <deal.II/base/numbers.h>
#include <deal.II/base/point.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/types.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <ostream>
#include <memory>
#include <string>
#include <vector>

namespace SpaceAngle
{
  using namespace dealii;

  // P_0(x), ..., P_{n-1}(x) by the three-term recurrence
  inline void legendre_values(const double x, double *P, const unsigned int n)
  {
    P[0] = 1.0;
    if (n > 1)
      P[1] = x;
    for (unsigned int l = 2; l < n; ++l)
      P[l] = ((2.0 * l - 1.0) * x * P[l - 1] - (l - 1.0) * P[l - 2]) / l;
  }


  // Real orthonormal spherical harmonics R_lm(phi, mu), polar axis z
  // (mu = cos theta), l <= L:
  //   R_l0 = Pb_l^0 / sqrt(4pi),  R_lm = sqrt(2) Pb_l^|m| / sqrt(4pi) * (cos(m phi) | sin(|m| phi))
  // with Pb_l^m = sqrt((2l+1)(l-m)!/(l+m)!) P_l^m. Only harmonics even in mu
  // (l + |m| even) are kept, since the moments of the others vanish for
  // the mu-symmetric solutions of 2D problems (even_only = true); in 3D all
  // (L+1)^2 harmonics are used. Index 0 is (l, m) = (0, 0).
  // phi_even = true keeps only m >= 0 (cos(m phi)): the solutions of the
  // axisymmetric geometry, which are symmetric under phi -> -phi and are
  // computed on phi in [0, pi] (the moments of the sin terms vanish).
  class SphericalHarmonics
  {
  public:
    explicit SphericalHarmonics(const unsigned int L, const bool even_only = true, const bool phi_even = false)
      : L(L)
    {
      AssertThrow(L <= max_L, ExcMessage("phase function expansion limited to L <= 32"));
      for (unsigned int l = 0; l <= L; ++l)
        for (int m = -int(l); m <= int(l); ++m)
          if ((!even_only || (l + std::abs(m)) % 2 == 0) && (!phi_even || m >= 0))
          {
            degree.push_back(l);
            order.push_back(m);
          }
    }

    unsigned int size() const
    {
      return degree.size();
    }

    void evaluate(const double phi, const double mu, double *R) const
    {
      double       Pb[max_L + 1][max_L + 1];
      const double s = std::sqrt(std::max(0.0, 1.0 - mu * mu));
      Pb[0][0]       = 1.0;
      for (unsigned int m = 1; m <= L; ++m)
        Pb[m][m] = std::sqrt((2.0 * m + 1.0) / (2.0 * m)) * s * Pb[m - 1][m - 1];
      for (unsigned int m = 0; m < L; ++m)
        Pb[m + 1][m] = std::sqrt(2.0 * m + 3.0) * mu * Pb[m][m];
      for (unsigned int m = 0; m <= L; ++m)
        for (unsigned int l = m + 2; l <= L; ++l)
        {
          const double ll = double(l) * l, mm = double(m) * m;
          const double a  = std::sqrt((4.0 * ll - 1.0) / (ll - mm));
          const double b  = std::sqrt((2.0 * l + 1.0) * ((l - 1.0) * (l - 1.0) - mm) /
                                     ((2.0 * l - 3.0) * (ll - mm)));
          Pb[l][m] = a * mu * Pb[l - 1][m] - b * Pb[l - 2][m];
        }
      const double norm = 1.0 / std::sqrt(4.0 * numbers::PI);
      for (unsigned int k = 0; k < degree.size(); ++k)
      {
        const int    m    = order[k];
        const double base = Pb[degree[k]][std::abs(m)] * norm;
        R[k] = m == 0 ? base :
                        numbers::SQRT2 * base * (m > 0 ? std::cos(m * phi) : std::sin(-m * phi));
      }
    }

    static constexpr unsigned int max_L = 32;
    const unsigned int            L;
    std::vector<unsigned int>     degree;
    std::vector<int>              order;
  };


  // Reference solution of the plane-parallel problem
  //   mu dI/dx + beta I = sigma_s / 2 \int p(mu, mu') I(x, mu') dmu',
  //   p(mu, mu') = sum_l A_l P_l(mu) P_l(mu'),  I(0, mu > 0) = 1,  I(1, mu < 0) = 0,
  // by discrete ordinates (composite Gauss rule in mu, 4 x 24 points) with
  // linear-source characteristic sweeps in x and source iteration, as
  // tools/sn_reference.py. A 2D problem whose data depend only on x and on
  // the direction cosine s_x reduces to it with mu = s_x (the azimuthal
  // average of P_l(s . s') around the x-axis is P_l(mu) P_l(mu')).
  // intensity(x, mu) interpolates bilinearly in a table on a fine (x, mu)
  // grid, scalar_flux(x) = 2 pi \int I dmu.
  class PlaneParallelReference
  {
  public:
    PlaneParallelReference(const double               beta,
                           const double               sigma_s,
                           const std::vector<double> &A,
                           const unsigned int         nx         = 2000,
                           const unsigned int         n_mu_table = 2000)
      : beta(beta)
      , nx(nx)
      , n_mt(n_mu_table)
      , h(1.0 / nx)
    {
      const QGauss<1>     g(24);
      const double        breaks[] = {-1.0, -0.5, 0.0, 0.5, 1.0};
      std::vector<double> mu, w;
      for (unsigned int p = 0; p < 4; ++p)
        for (unsigned int q = 0; q < g.size(); ++q)
        {
          mu.push_back(breaks[p] + (breaks[p + 1] - breaks[p]) * g.point(q)[0]);
          w.push_back((breaks[p + 1] - breaks[p]) * g.weight(q));
        }
      const unsigned int  L = A.size(), n_o = mu.size();
      std::vector<double> P(L * n_o);
      for (unsigned int o = 0; o < n_o; ++o)
      {
        std::vector<double> Pl(L);
        legendre_values(mu[o], Pl.data(), L);
        for (unsigned int l = 0; l < L; ++l)
          P[l * n_o + o] = Pl[l];
      }

      const auto source = [&](const double *Pl_mu, const std::vector<double> &Phi,
                              std::vector<double> &Q) {
        Q.assign(nx + 1, 0.0);
        for (unsigned int l = 0; l < L; ++l)
          for (unsigned int n = 0; n <= nx; ++n)
            Q[n] += 0.5 * sigma_s / beta * A[l] * Pl_mu[l] * Phi[l * (nx + 1) + n];
      };
      std::vector<std::vector<double>> I(n_o, std::vector<double>(nx + 1, 0.0));
      std::vector<double>              Phi(L * (nx + 1)), Q, Inew, Pl(L);
      for (unsigned int it = 0; it < 10000; ++it)
      {
        std::fill(Phi.begin(), Phi.end(), 0.0);
        for (unsigned int l = 0; l < L; ++l)
          for (unsigned int o = 0; o < n_o; ++o)
            for (unsigned int n = 0; n <= nx; ++n)
              Phi[l * (nx + 1) + n] += w[o] * P[l * n_o + o] * I[o][n];
        double change = 0;
        for (unsigned int o = 0; o < n_o; ++o)
        {
          for (unsigned int l = 0; l < L; ++l)
            Pl[l] = P[l * n_o + o];
          source(Pl.data(), Phi, Q);
          march(mu[o], Q, Inew);
          for (unsigned int n = 0; n <= nx; ++n)
            change = std::max(change, std::abs(Inew[n] - I[o][n]));
          I[o] = Inew;
        }
        if (change < 1e-13)
          break;
      }
      for (unsigned int l = 0; l < L; ++l)
        for (unsigned int n = 0; n <= nx; ++n)
        {
          Phi[l * (nx + 1) + n] = 0;
          for (unsigned int o = 0; o < n_o; ++o)
            Phi[l * (nx + 1) + n] += w[o] * P[l * n_o + o] * I[o][n];
        }
      G.assign(nx + 1, 0.0);
      for (unsigned int n = 0; n <= nx; ++n)
        G[n] = Phi[n]; // l = 0: \int I dmu

      table.resize(n_mt * (nx + 1));
      for (unsigned int j = 0; j < n_mt; ++j)
      {
        legendre_values(-1.0 + (j + 0.5) * 2.0 / n_mt, Pl.data(), L);
        source(Pl.data(), Phi, Q);
        march(-1.0 + (j + 0.5) * 2.0 / n_mt, Q, Inew);
        std::copy(Inew.begin(), Inew.end(), table.begin() + j * (nx + 1));
      }
    }

    double intensity(const double x, const double mu) const
    {
      const double       xi = std::min(std::max(x / h, 0.0), double(nx));
      const unsigned int n  = std::min(static_cast<unsigned int>(xi), nx - 1);
      const double       tx = xi - n;
      const double       mj = std::min(std::max((mu + 1.0) * n_mt / 2.0 - 0.5, 0.0), n_mt - 1.0);
      const unsigned int j  = std::min(static_cast<unsigned int>(mj), n_mt - 2);
      const double       tm = mj - j;
      const double *     t0 = &table[j * (nx + 1)], *t1 = &table[(j + 1) * (nx + 1)];
      return (1 - tm) * ((1 - tx) * t0[n] + tx * t0[n + 1]) +
             tm * ((1 - tx) * t1[n] + tx * t1[n + 1]);
    }

    double scalar_flux(const double x) const
    {
      const double       xi = std::min(std::max(x / h, 0.0), double(nx));
      const unsigned int n  = std::min(static_cast<unsigned int>(xi), nx - 1);
      return 2 * numbers::PI * ((n + 1 - xi) * G[n] + (xi - n) * G[n + 1]);
    }

  private:
    // |mu| dI/ds + beta I = beta Q, Q linear between nodes, exact integration
    void march(const double mu, const std::vector<double> &Q, std::vector<double> &I) const
    {
      I.assign(nx + 1, 0.0);
      const double tau = beta * h / std::abs(mu);
      const double e = std::exp(-tau), f = -std::expm1(-tau) / tau;
      if (mu > 0)
      {
        I[0] = 1.0; // isotropic incidence through x = 0
        for (unsigned int n = 0; n < nx; ++n)
          I[n + 1] = e * I[n] + (f - e) * Q[n] + (1 - f) * Q[n + 1];
      }
      else
        for (unsigned int n = nx; n > 0; --n) // vacuum at x = 1
          I[n - 1] = e * I[n] + (f - e) * Q[n] + (1 - f) * Q[n - 1];
    }

    const double        beta;
    const unsigned int  nx, n_mt;
    const double        h;
    std::vector<double> G, table;
  };


  // ------------------------------------------------------------------
  // Exact uncollided flux of an isotropic box source (Case::source)
  // ------------------------------------------------------------------
  namespace SourceExact
  {
    // E_1(x) = \int_1^inf e^{-x t} / t dt: power series for x <= 1,
    // continued fraction (modified Lentz) otherwise
    inline double expint_E1(const double x)
    {
      constexpr double euler = 0.57721566490153286061, eps = 1e-16;
      if (x <= 0.0)
        return std::numeric_limits<double>::infinity();
      if (x > 1.0)
      {
        double b = x + 1.0, c = 1e300, d = 1.0 / b, h = d;
        for (unsigned int i = 1; i < 1000; ++i)
        {
          const double an = -double(i) * i;
          b += 2.0;
          d = 1.0 / (an * d + b);
          c = b + an / c;
          const double del = c * d;
          h *= del;
          if (std::abs(del - 1.0) < eps)
            break;
        }
        return h * std::exp(-x);
      }
      double sum = -std::log(x) - euler, fact = 1.0;
      for (unsigned int i = 1; i < 1000; ++i)
      {
        fact *= -x / i;
        const double del = -fact / i;
        sum += del;
        if (std::abs(del) < std::abs(sum) * eps)
          break;
      }
      return sum;
    }


    // Bickley-Naylor functions Ki_n(x) = \int_0^{pi/2} cos^{n-1} t e^{-x/cos t} dt
    //                                 = \int_0^inf e^{-x cosh u} / cosh^n u du,
    // Ki_n' = -Ki_{n-1}, Ki_0 = K_0. Tabulated: F(x) = 1 - Ki_2(x) = \int_0^x Ki_1,
    // Ki_1 and K_0 on the geometric grid x_k = 1e-12 * 1.005^k up to x = 1,
    // then with spacing 0.005 up to 50; cubic Hermite interpolation with the
    // exact derivatives (F' = Ki_1, Ki_1' = -K_0; relative error ~1e-11
    // although K_0 ~ -ln x at 0). The nodes are computed by the trapezoidal
    // rule in u, which converges like exp(-pi^2 / h): the integrands are
    // analytic in |Im u| < pi/2.
    class Bickley
    {
    public:
      Bickley()
      {
        log_ratio = std::log(ratio);
        n_geo     = static_cast<unsigned int>(std::ceil(std::log(x_geo / x_min) / log_ratio));
        h_uni     = x_min * std::exp(n_geo * log_ratio) * (ratio - 1.0);
        for (unsigned int k = 0; k <= n_geo; ++k)
          x.push_back(x_min * std::exp(k * log_ratio));
        while (x.back() < x_max)
          x.push_back(x.back() + h_uni);
        F_.resize(x.size());
        K1_.resize(x.size());
        K0_.resize(x.size());
        for (unsigned int k = 0; k < x.size(); ++k)
          direct(x[k], F_[k], K1_[k], K0_[k]);
      }

      // F = 1 - Ki_2(x), Ki_1(x), K_0(x) by the trapezoidal rule (h = 1/8)
      static void direct(const double x, double &F, double &Ki1, double &K0)
      {
        const double h = 0.125;
        F = Ki1 = K0 = 0.0;
        if (x <= 0.0)
        {
          Ki1 = 0.5 * numbers::PI;
          K0  = std::numeric_limits<double>::infinity();
          return;
        }
        for (unsigned int m = 0;; ++m)
        {
          const double u = m * h, c = std::cosh(u), w = m == 0 ? 0.5 * h : h;
          const double e = std::exp(-x * c);
          F += w * -std::expm1(-x * c) / (c * c);
          Ki1 += w * e / c;
          K0 += w * e;
          if (c > 1e18 && x * c > 45.0)
            break;
        }
      }

      // 1 - Ki_2(x)
      double F(const double xx) const
      {
        if (xx <= x_min)
          return 0.5 * numbers::PI * xx;
        if (xx >= x.back())
          return 1.0;
        double             t, h;
        const unsigned int k = locate(xx, t, h);
        return hermite(F_[k], K1_[k], F_[k + 1], K1_[k + 1], h, t);
      }
      double Ki1(const double xx) const
      {
        if (xx <= 0.0)
          return 0.5 * numbers::PI;
        if (xx <= x_min)
          return 0.5 * numbers::PI - xx * (1.0 - 0.57721566490153286061 - std::log(0.5 * xx));
        if (xx >= x.back())
          return 0.0;
        double             t, h;
        const unsigned int k = locate(xx, t, h);
        return hermite(K1_[k], -K0_[k], K1_[k + 1], -K0_[k + 1], h, t);
      }
      double Ki2(const double xx) const
      {
        return 1.0 - F(xx);
      }

    private:
      unsigned int locate(const double xx, double &t, double &h) const
      {
        int k = xx < x[n_geo] ? static_cast<int>(std::log(xx / x_min) / log_ratio) :
                                n_geo + static_cast<int>((xx - x[n_geo]) / h_uni);
        k     = std::min(std::max(k, 0), int(x.size()) - 2);
        while (k > 0 && xx < x[k])
          --k;
        while (k + 2 < int(x.size()) && xx > x[k + 1])
          ++k;
        h = x[k + 1] - x[k];
        t = (xx - x[k]) / h;
        return k;
      }
      static double hermite(const double f0, const double d0, const double f1, const double d1,
                            const double h, const double t)
      {
        const double s = 1.0 - t;
        return (1.0 + 2.0 * t) * s * s * f0 + t * s * s * h * d0 + t * t * (3.0 - 2.0 * t) * f1 -
               t * t * s * h * d1;
      }

      static constexpr double x_min = 1e-12, x_geo = 1.0, x_max = 50.0, ratio = 1.005;
      double                  log_ratio, h_uni;
      unsigned int            n_geo;
      std::vector<double>     x, F_, K1_, K0_;
    };

    inline const Bickley &bickley()
    {
      static const Bickley table; // thread-safe initialization
      return table;
    }


    // \int_a^b f by adaptive Gauss-Kronrod (7, 15) quadrature (QUADPACK
    // qk15 nodes), bisection until |K15 - G7| <= tol (b - a) / L
    template <typename F>
    double gauss_kronrod(const F &f, const double a, const double b, const double tol_per_length,
                         const unsigned int depth = 0)
    {
      static constexpr double xgk[8] = {0.991455371120812639206854697526329,
                                        0.949107912342758524526189684047851,
                                        0.864864423359769072789712788640926,
                                        0.741531185599394439863864773280788,
                                        0.586087235467691130294144845693013,
                                        0.405845151377397166906606412076961,
                                        0.207784955007898467600689403773245,
                                        0.0};
      static constexpr double wgk[8] = {0.022935322010529224963732008058970,
                                        0.063092092629978553290700663189204,
                                        0.104790010322250183839876322541518,
                                        0.140653259715525918745189590510238,
                                        0.169004726639267902826583426598550,
                                        0.190350578064785409913256402421014,
                                        0.204432940075298892414161999234649,
                                        0.209482141084727828012999174891714};
      static constexpr double wg[4]  = {0.129484966168869693270611432679082,
                                       0.279705391489276667901467771423780,
                                       0.381830050505118944950369775488975,
                                       0.417959183673469387755102040816327};
      const double            c = 0.5 * (a + b), h = 0.5 * (b - a);
      const double            fc = f(c);
      double                  rk = wgk[7] * fc, rg = wg[3] * fc;
      for (unsigned int j = 0; j < 7; ++j)
      {
        const double s = f(c - h * xgk[j]) + f(c + h * xgk[j]);
        rk += wgk[j] * s;
        if (j % 2 == 1)
          rg += wg[j / 2] * s;
      }
      if (std::abs(rk - rg) * h <= tol_per_length * (b - a) || depth >= 40)
        return rk * h;
      return gauss_kronrod(f, a, c, tol_per_length, depth + 1) +
             gauss_kronrod(f, c, b, tol_per_length, depth + 1);
    }


    // the chord [t0, t1] (t >= 0) of the ray p + t e with the box [lo, hi]
    template <int n>
    inline bool ray_box(const double *p, const double *e, const double *lo, const double *hi,
                        double &t0, double &t1)
    {
      t0 = 0.0;
      t1 = std::numeric_limits<double>::infinity();
      for (int d = 0; d < n; ++d)
        if (e[d] == 0.0)
        {
          if (p[d] < lo[d] || p[d] > hi[d])
            return false;
        }
        else
        {
          double a = (lo[d] - p[d]) / e[d], b = (hi[d] - p[d]) / e[d];
          if (a > b)
            std::swap(a, b);
          t0 = std::max(t0, a);
          t1 = std::min(t1, b);
        }
      return t1 > t0;
    }


    // \int_0^{2 pi} f(rho_0(a), rho_1(a)) da, [rho_0, rho_1] the chord of the
    // ray p + rho (cos a, sin a) with the rectangle [lo, hi] (the integrand is
    // 0 where the ray misses it; f(r, r) = 0). The range is cut at the
    // directions of the 4 corners, between which the entry and exit edges
    // are fixed and the integrand is smooth (analytic).
    template <typename F>
    double rectangle_angular_integral(const double *p, const double *lo, const double *hi,
                                      const F &f, const double tol)
    {
      const double cx[4] = {lo[0], hi[0], hi[0], lo[0]}, cy[4] = {lo[1], lo[1], hi[1], hi[1]};
      double       a[5];
      for (unsigned int k = 0; k < 4; ++k)
      {
        a[k] = std::atan2(cy[k] - p[1], cx[k] - p[0]);
        if (a[k] < 0.0)
          a[k] += 2.0 * numbers::PI;
      }
      std::sort(a, a + 4);
      a[4]                = a[0] + 2.0 * numbers::PI;
      const auto integrand = [&](const double t) {
        const double e[2] = {std::cos(t), std::sin(t)};
        double       r0, r1;
        return ray_box<2>(p, e, lo, hi, r0, r1) ? f(r0, r1) : 0.0;
      };
      double sum = 0.0;
      for (unsigned int k = 0; k < 4; ++k)
        if (a[k + 1] > a[k])
          sum += gauss_kronrod(integrand, a[k], a[k + 1], tol / (2.0 * numbers::PI));
      return sum;
    }
  } // namespace SourceExact


  // ------------------------------------------------------------------
  // Problem data
  // ------------------------------------------------------------------
  // dim = 2: space (x, y), angles (phi, mu), mu = cos(theta) measured from
  //          the z-axis normal to the plane; only mu >= 0 is computed.
  // dim = 3: space (x, y, z), full sphere of directions.
  template <int dim>
  struct ProblemData
  {
    enum class Case
    {
      searchlight,
      slab,
      equilibrium,
      linear, // manufactured: I = (1 + a.x)(1 + b phi + c mu), sigma_s = 0
      source  // isotropic box source in an absorber, vacuum walls (ray effects)
    };
    Case   test_case = Case::searchlight;
    double beta      = 1.0; // extinction coefficient
    double sigma_s   = 0.0; // scattering coefficient
    double q_source  = 0.0; // isotropic volume source (per unit solid angle)

    // 2D problems are symmetric under z -> -z: compute mu >= 0 only
    static constexpr bool   mu_symmetric = (dim == 2);
    static constexpr double mu_min       = mu_symmetric ? 0.0 : -1.0;

    // Axisymmetric geometry (dim == 2): the space is (r, z) = (x[0], x[1]) and
    // every measure carries the weight r. The angular variables (phi, mu) are
    // the angles of the direction relative to the local radial direction,
    //   xi  = sqrt(1 - mu^2) cos(phi)  (radial)
    //   eta = sqrt(1 - mu^2) sin(phi)  (azimuthal)
    //   mu  = cos(theta)               (axial)
    // with phi in [0, pi] (the mirror symmetry phi -> -phi of an axisymmetric
    // configuration) and mu in [-1, 1]. The solver discretizes the r-weighted
    // equation
    //   r xi dI/dr + r mu dI/dz - eta dI/dphi + r kappa I = r q,
    // which has no 1/r singularity: the flux through the axis r = 0 and the
    // angular flux through phi = 0, pi (eta = 0) vanish, no boundary data are
    // needed there. Implemented in examples/phase_space/rte_phase_space.cc
    // (case=axisym-*); the other solvers ignore the flag.
    bool axisym = false;
    // the exact solution of an axisymmetric case (set by the driver)
    std::function<double(const Point<dim> &, double, double)> exact_axisym;

    // the in-plane components (xi, mu) of the direction (phi, mu)
    static Tensor<1, dim> direction_axisym(const double phi, const double mu)
    {
      Tensor<1, dim> s;
      s[0] = std::sqrt(std::max(0.0, 1.0 - mu * mu)) * std::cos(phi);
      if (dim == 2)
        s[1] = mu;
      return s;
    }
    // the azimuthal component eta of the direction (phi, mu)
    static double eta_axisym(const double phi, const double mu)
    {
      return std::sqrt(std::max(0.0, 1.0 - mu * mu)) * std::sin(phi);
    }

    // phase function p(cos Theta) = sum_l phase_A[l] P_l(cos Theta)
    std::vector<double>                           phase_A = {1.0};
    std::shared_ptr<const SphericalHarmonics>     harmonics;
    std::shared_ptr<const PlaneParallelReference> slab_reference; // case slab

    // searchlight beam entering through the face x = 0: centred at
    // y = y0 (and z = z0 in 3D) with half-width wy, around the direction
    // (phi0, mu0) with half-widths wphi, wmu
    double y0 = 0.25, wy = 0.1, z0 = 0.35;
    double phi0 = numbers::PI / 8, wphi = numbers::PI / 16;
    double mu0 = dim == 3 ? 0.25 : 0.0, wmu = dim == 3 ? 0.15 : 0.3;

    // Case::source: emission density source_Q (per unit volume, into all
    // directions: q = source_Q / 4pi per unit solid angle) on the box
    // [source_lo, source_hi]^dim, vacuum walls. In 2D the source is a
    // z-invariant square prism. The box edges are dyadic, so the cells of
    // level >= 4 of the unit square are aligned with them.
    double source_lo = 0.4375, source_hi = 0.5625, source_Q = 1.0;
    // Instead: several non-overlapping boxes [lo_b, hi_b] with emission
    // densities Q_b (source_Q = 1 then); the exact solution is their sum
    struct SourceBox
    {
      double lo[dim], hi[dim], Q;
    };
    std::vector<SourceBox> source_boxes;
    template <typename F>
    void for_each_source_box(const F &f) const
    {
      if (!source_boxes.empty())
      {
        for (const auto &b : source_boxes)
          f(b);
        return;
      }
      SourceBox b;
      for (unsigned int d = 0; d < dim; ++d)
      {
        b.lo[d] = source_lo;
        b.hi[d] = source_hi;
      }
      b.Q = source_Q;
      f(b);
    }
    // the centre of the (first) box: ray-effect circles, near field
    double source_centre(const unsigned int d) const
    {
      return source_boxes.empty() ? 0.5 * (source_lo + source_hi) :
                                    0.5 * (source_boxes[0].lo[d] + source_boxes[0].hi[d]);
    }
    // emission density at x
    double source_density(const Point<dim> &x) const
    {
      double q = 0;
      for_each_source_box([&](const SourceBox &b) {
        bool in = true;
        for (unsigned int d = 0; d < dim; ++d)
          in = in && x[d] >= b.lo[d] && x[d] <= b.hi[d];
        if (in)
          q += b.Q;
      });
      return q;
    }

    static double bump(const double d, const double w)
    {
      return std::abs(d) < w ? std::pow(std::cos(0.5 * numbers::PI * d / w), 2) : 0.0;
    }

    static Tensor<1, dim> direction(const double phi, const double mu)
    {
      const double   st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
      Tensor<1, dim> s;
      s[0] = st * std::cos(phi);
      s[1] = st * std::sin(phi);
      if (dim == 3)
        s[dim - 1] = mu;
      return s;
    }

    // the beam profile at a point x of the face x = 0
    double beam(const Point<dim> &x, const double phi, const double mu) const
    {
      const double r = dim == 2 ? x[1] - y0 :
                                  std::sqrt(std::pow(x[1] - y0, 2) + std::pow(x[dim - 1] - z0, 2));
      return bump(r, wy) * bump(phi - phi0, wphi) * bump(mu - mu0, wmu);
    }

    // inflow data g(x, Omega) on the boundary with the given id; only used
    // where s.n < 0. Boundary ids of the unit square / cube: 0 = {x = 0},
    // 1 = {x = 1}, 2, 3 = {y = 0, 1}, (4, 5 = {z = 0, 1}), other boundaries
    // 2 dim.
    double inflow(const Point<dim> &x, const double phi, const double mu,
                  const types::boundary_id id) const
    {
      if (test_case == Case::source)
        return 0.0;
      if (test_case == Case::equilibrium)
        return 1.0;
      if (test_case == Case::linear)
        return linear_solution(x, phi, mu);
      if (test_case == Case::slab)
      {
        const double sx = direction(phi, mu)[0];
        if (id == 0) // isotropic incidence
          return sx > 0 ? 1.0 : 0.0;
        if (id == 1) // vacuum
          return 0.0;
        return slab_reference->intensity(x[0], sx); // the y(-z)-invariant solution
      }
      return id == 0 ? beam(x, phi, mu) : 0.0;
    }

    // can the inflow data be nonzero on a boundary / in an angular cell?
    bool inflow_on_boundary(const types::boundary_id id) const
    {
      if (test_case == Case::source)
        return false;
      return test_case != Case::searchlight || id == 0;
    }
    bool inflow_in_angular_cell(const double phi_lo, const double phi_hi,
                                const double mu_lo, const double mu_hi) const
    {
      if (test_case == Case::source)
        return false;
      if (test_case != Case::searchlight)
        return true;
      return phi_hi > phi0 - wphi && phi_lo < phi0 + wphi && mu_lo < mu0 + wmu &&
             mu_hi > mu0 - wmu;
    }

    // Case::linear: a solution that lies in the discrete space Q1(x) x
    // Q1(phi, mu) on every mesh (linear in x, phi and mu), with the source
    // q = s.grad I + beta I. The upwind DG scheme must reproduce it up to
    // round-off on any mesh, conforming or not, provided the source and
    // the inflow are integrated with the same rules as the matrix.
    static double linear_solution(const Point<dim> &x, const double phi, const double mu)
    {
      double ax = 1.0;
      for (unsigned int d = 0; d < dim; ++d)
        ax += linear_a[d] * x[d];
      return ax * (1.0 + 0.1 * phi + 0.2 * mu);
    }

    // volume source q(x, Omega) (per unit solid angle)
    double volume_source(const Point<dim> &x, const double phi, const double mu) const
    {
      if (test_case == Case::source)
        return source_density(x) / (4.0 * numbers::PI);
      if (test_case != Case::linear)
        return q_source;
      const Tensor<1, dim> s = direction(phi, mu);
      double               s_grad = 0;
      for (unsigned int d = 0; d < dim; ++d)
        s_grad += s[d] * linear_a[d];
      return s_grad * (1.0 + 0.1 * phi + 0.2 * mu) + beta * linear_solution(x, phi, mu);
    }
    static constexpr double linear_a[3] = {0.3, 0.2, 0.1};

    bool has_exact_solution() const
    {
      if (axisym)
        return static_cast<bool>(exact_axisym);
      return (test_case == Case::searchlight && sigma_s == 0.0 && q_source == 0.0) ||
             test_case == Case::slab || (test_case == Case::source && sigma_s == 0.0);
    }

    // exact solution of the searchlight problem without scattering: the
    // inflow value transported back along the ray, attenuated by exp(-beta t)
    // (Case::source: the uncollided intensity)
    double exact_intensity(const Point<dim> &x, const double phi, const double mu) const
    {
      if (axisym)
        return exact_axisym ? exact_axisym(x, phi, mu) : 0.0;
      if (test_case == Case::source)
        return source_intensity(x, phi, mu);
      const Tensor<1, dim> s = direction(phi, mu);
      if (s[0] <= 0.0)
        return 0.0;
      const double     t  = x[0] / s[0]; // path length since the face x = 0
      const Point<dim> xb = x - t * s;
      for (unsigned int d = 1; d < dim; ++d)
        if (xb[d] < 0.0 || xb[d] > 1.0) // the ray entered through another face
          return 0.0;
      return beam(xb, phi, mu) * std::exp(-beta * t);
    }

    // phi(x) = \int_{4pi} I dOmega by composite Gauss rules over the angular
    // support of the beam.
    // 2D: = 2 \int_{mu > 0} (16 x 8 panels, 4 points; L2-relative error
    //     ~ 6e-6). y_b = y - x tan(phi) does not depend on mu, so the inner
    //     loop is a single exponential.
    // 3D: 12 x 12 panels, 3 points (L2-relative error ~ 1e-5).
    double exact_scalar_flux(const Point<dim> &x) const
    {
      if (test_case == Case::source)
        return source_scalar_flux(x);
      if (test_case == Case::slab)
        return slab_reference->scalar_flux(axisym ? x[1] : x[0]);
      if (dim == 3)
      {
        static const QGauss<1> g(3);
        const unsigned int     n_p = 12, n_m = 12, ng = 3;
        const double           hp = 2 * wphi / n_p, hm = 2 * wmu / n_m;
        double                 sum = 0;
        for (unsigned int a = 0; a < n_p; ++a)
          for (unsigned int qa = 0; qa < ng; ++qa)
          {
            const double phi = phi0 - wphi + (a + g.point(qa)[0]) * hp;
            const double wa  = g.weight(qa) * hp;
            for (unsigned int b = 0; b < n_m; ++b)
              for (unsigned int qb = 0; qb < ng; ++qb)
                sum += wa * g.weight(qb) * hm *
                       exact_intensity(x, phi, mu0 - wmu + (b + g.point(qb)[0]) * hm);
          }
        return sum;
      }
      static const QGauss<1> g(4);
      const unsigned int     n_phi = 16, n_mu = 8;
      const double           hphi = 2 * wphi / n_phi, hmu = wmu / n_mu;
      double                 mu_w[n_mu * 4], mu_st[n_mu * 4];
      for (unsigned int b = 0; b < n_mu; ++b)
        for (unsigned int qb = 0; qb < g.size(); ++qb)
        {
          const double mu         = (b + g.point(qb)[0]) * hmu;
          mu_w[b * 4 + qb]  = g.weight(qb) * hmu * bump(mu, wmu);
          mu_st[b * 4 + qb] = std::sqrt(1.0 - mu * mu);
        }
      double sum = 0;
      for (unsigned int a = 0; a < n_phi; ++a)
        for (unsigned int qa = 0; qa < g.size(); ++qa)
        {
          const double phi = phi0 - wphi + (a + g.point(qa)[0]) * hphi;
          const double cp  = std::cos(phi);
          if (cp <= 0.0)
            continue;
          const double yb = x[1] - x[0] * std::tan(phi);
          if (yb < 0.0 || yb > 1.0)
            continue;
          const double wa = g.weight(qa) * hphi * bump(phi - phi0, wphi) * bump(yb - y0, wy);
          if (wa == 0.0)
            continue;
          double inner = 0;
          for (unsigned int m = 0; m < n_mu * 4; ++m)
            inner += mu_w[m] * std::exp(-beta * x[0] / (mu_st[m] * cp));
          sum += wa * inner;
        }
      return 2.0 * sum;
    }

    // ---- Case::source ------------------------------------------------
    bool in_source(const Point<dim> &x) const
    {
      return source_density(x) != 0.0;
    }

    // \int_0^t e^{-beta s} ds
    double attenuated_length(const double t) const
    {
      return beta > 0.0 ? -std::expm1(-beta * t) / beta : t;
    }

    // uncollided intensity q \int_0^inf 1_box(x - t s) e^{-beta t} dt
    // = q (g(t1) - g(t0)) for the chord [t0, t1] of the backward ray; in 2D
    // s is the projection of the 3D direction and t the 3D path length
    double source_intensity(const Point<dim> &x, const double phi, const double mu) const
    {
      const Tensor<1, dim> s = direction(phi, mu);
      double               p[dim], e[dim], sum = 0;
      for (unsigned int d = 0; d < dim; ++d)
      {
        p[d] = x[d];
        e[d] = -s[d];
      }
      for_each_source_box([&](const SourceBox &b) {
        double t0, t1;
        if (SourceExact::ray_box<dim>(p, e, b.lo, b.hi, t0, t1))
          sum += b.Q * (attenuated_length(t1) - attenuated_length(t0));
      });
      return sum / (4.0 * numbers::PI);
    }

    // Uncollided scalar flux phi(x) = \int Q k(|x - y|) dy over the box,
    // computed in polar coordinates around x as an integral over the
    // directions of the ray chords [r0, r1] (adaptive Gauss-Kronrod between
    // the corner directions, relative accuracy ~1e-10):
    // 2D: k(r) = Ki_1(beta r) / (2 pi r) (Bickley function; 1 / (4 r) in
    //     vacuum), phi = Q / (2 pi) \int_0^{2pi} [G(r1) - G(r0)] da,
    //     G(r) = \int_0^r Ki_1(beta s) ds = (1 - Ki_2(beta r)) / beta.
    // 3D: k(r) = e^{-beta r} / (4 pi r^2), phi = Q / (4 pi) \int_{S^2}
    //     [g(r1) - g(r0)] dOmega. Every ray hitting the box enters through a
    //     face whose plane separates x from the box (sigma = -1) and leaves
    //     through one with x on its inner side (sigma = +1); the solid angle
    //     of dA at distance r from x is d dA / r^3 (d: distance of x from the
    //     face plane). So phi = Q / (4 pi) sum_faces sigma \int_F g(r) d / r^3 dA,
    //     and in polar coordinates (rho, a) around the foot of x (rho drho =
    //     r dr) \int_F g d / r^3 dA = \int da d [K(r(rho1)) - K(r(rho0))] with
    //     K' = g / r^2: K(r) = -g(r) / r - E_1(beta r) (beta > 0), ln r (beta = 0).
    double source_scalar_flux(const Point<dim> &x) const
    {
      double total = 0;
      for_each_source_box([&](const SourceBox &b) {
        double size = 0;
        for (unsigned int d = 0; d < dim; ++d)
          size = std::max(size, b.hi[d] - b.lo[d]);
        if (dim == 2)
        {
          const SourceExact::Bickley &K = SourceExact::bickley();
          const auto G = [&](const double r) { return beta > 0.0 ? K.F(beta * r) / beta : 0.5 * numbers::PI * r; };
          const double p[2] = {x[0], x[1]};
          const double tol  = 1e-11 * G(size);
          total += b.Q / (2.0 * numbers::PI) *
                   SourceExact::rectangle_angular_integral(
                     p, b.lo, b.hi, [&](const double r0, const double r1) { return G(r1) - G(r0); }, tol);
        }
        else
        {
          const auto Kf = [&](const double r) {
            return beta > 0.0 ? -attenuated_length(r) / r - SourceExact::expint_E1(beta * r) : std::log(r);
          };
          const double tol = 1e-12 * size;
          double       sum = 0.0;
          for (unsigned int k = 0; k < 3; ++k)
            for (unsigned int side = 0; side < 2; ++side)
            {
              const double plane = side ? b.hi[k] : b.lo[k], d = std::abs(x[k] - plane);
              if (d == 0.0)
                continue;
              const double sigma = (side ? x[k] < plane : x[k] > plane) ? 1.0 : -1.0;
              const double p[2]  = {x[(k + 1) % 3], x[(k + 2) % 3]};
              const double lo[2] = {b.lo[(k + 1) % 3], b.lo[(k + 2) % 3]};
              const double hi[2] = {b.hi[(k + 1) % 3], b.hi[(k + 2) % 3]};
              sum += sigma * SourceExact::rectangle_angular_integral(
                               p, lo, hi,
                               [&](const double r0, const double r1) {
                                 return d * (Kf(std::sqrt(d * d + r1 * r1)) - Kf(std::sqrt(d * d + r0 * r0)));
                               },
                               tol);
            }
          total += b.Q / (4.0 * numbers::PI) * sum;
        }
      });
      return total;
    }

    // The part of an axis-parallel cell [lo, hi] inside the source box:
    // 2 Gauss points per direction in reference coordinates of the cell
    // (exact for the Q1 basis) and weights including the measure of the
    // cell; empty if the cell does not meet the source.
    void source_quadrature(const Point<dim> &lo, const Point<dim> &hi, std::vector<Point<dim>> &xi,
                           std::vector<double> &w) const
    {
      xi.clear();
      w.clear();
      // several boxes: the weights include Q_b / source_Q
      for_each_source_box([&](const SourceBox &box) {
        double a[dim], b[dim], measure = box.Q / source_Q;
        for (unsigned int d = 0; d < dim; ++d)
        {
          a[d] = (std::max(lo[d], box.lo[d]) - lo[d]) / (hi[d] - lo[d]);
          b[d] = (std::min(hi[d], box.hi[d]) - lo[d]) / (hi[d] - lo[d]);
          if (b[d] <= a[d])
            return;
          measure *= hi[d] - lo[d];
        }
        const double g[2] = {0.5 - 0.5 / std::sqrt(3.0), 0.5 + 0.5 / std::sqrt(3.0)};
        for (unsigned int q = 0; q < (1u << dim); ++q)
        {
          Point<dim> p;
          double     wq = measure;
          for (unsigned int d = 0; d < dim; ++d)
          {
            p[d] = a[d] + (b[d] - a[d]) * g[(q >> d) & 1u];
            wq *= 0.5 * (b[d] - a[d]);
          }
          xi.push_back(p);
          w.push_back(wq);
        }
      });
    }
  };


  // Is the d-linear cell with these vertices (lexicographic order) an
  // axis-parallel box [lo, hi]?
  template <int dim>
  bool axis_parallel_box(const Point<dim> *vertices, Point<dim> &lo, Point<dim> &hi)
  {
    lo = vertices[0];
    hi = vertices[(1u << dim) - 1];
    for (unsigned int v = 0; v < (1u << dim); ++v)
      for (unsigned int d = 0; d < dim; ++d)
        if (std::abs(vertices[v][d] - ((v >> d) & 1u ? hi[d] : lo[d])) > 1e-12 * (1.0 + std::abs(hi[d])))
          return false;
    return true;
  }


  // Ray effects (Case::source): the scalar flux phi_h on circles |x - c| = r
  // around the centre c of the source (3D: in the plane z = c_z), sampled at
  // n_points equally spaced angles (only points inside the unit square /
  // cube). Per circle: relative l2 error, max |phi_h - phi| / mean(phi), and
  // the total variation sum_k |f(a_{k+1}) - f(a_k)| / mean(phi) (consecutive
  // samples) of phi_h and of the exact flux. Missing or spurious rays show
  // up as excess variation tv_h - tv_exact.
  struct RayEffectCircle
  {
    double       r = 0, l2_rel = 0, max_rel = 0, tv_h = 0, tv_exact = 0, mean_exact = 0;
    unsigned int n = 0;
  };

  template <int dim, typename F>
  std::vector<RayEffectCircle> ray_effect_metrics(const ProblemData<dim> &data, const F &phi_h,
                                                  const std::vector<double> &radii = {0.15, 0.3, 0.45},
                                                  const unsigned int         n_points = 720)
  {
    std::vector<RayEffectCircle> result;
    for (const double r : radii)
    {
      std::vector<double> fh(n_points), fe(n_points);
      std::vector<bool>   in(n_points);
      for (unsigned int k = 0; k < n_points; ++k)
      {
        const double a = 2.0 * numbers::PI * k / n_points;
        Point<dim>   x;
        for (unsigned int d = 0; d < dim; ++d)
          x[d] = data.source_centre(d);
        x[0] += r * std::cos(a);
        x[1] += r * std::sin(a);
        in[k] = x[0] > 0.0 && x[0] < 1.0 && x[1] > 0.0 && x[1] < 1.0;
        if (in[k])
        {
          fh[k] = phi_h(x);
          fe[k] = data.exact_scalar_flux(x);
        }
      }
      RayEffectCircle m;
      m.r       = r;
      double e2 = 0, n2 = 0;
      for (unsigned int k = 0; k < n_points; ++k)
        if (in[k])
        {
          ++m.n;
          m.mean_exact += fe[k];
          e2 += (fh[k] - fe[k]) * (fh[k] - fe[k]);
          n2 += fe[k] * fe[k];
        }
      if (m.n == 0)
        continue;
      m.mean_exact /= m.n;
      m.l2_rel = std::sqrt(e2 / n2);
      for (unsigned int k = 0; k < n_points; ++k)
      {
        const unsigned int k1 = (k + 1) % n_points;
        if (!in[k])
          continue;
        m.max_rel = std::max(m.max_rel, std::abs(fh[k] - fe[k]) / m.mean_exact);
        if (in[k1])
        {
          m.tv_h += std::abs(fh[k1] - fh[k]) / m.mean_exact;
          m.tv_exact += std::abs(fe[k1] - fe[k]) / m.mean_exact;
        }
      }
      result.push_back(m);
    }
    return result;
  }


  // Case::source diagnostics (2D): fields on the n x n grid of cell centres
  // of the unit square, e.g. the densities (per unit area) of the error
  // indicators, written as CSV x,y,<names...>.
  struct GridRaster
  {
    GridRaster(const unsigned int n, const std::vector<std::string> &names)
      : n(n)
      , names(names)
      , fields(names.size(), std::vector<double>(n * n, 0.0))
    {}

    // the grid points in [lo, hi) (lo, hi: 2 coordinates)
    template <typename F>
    void for_points_in_box(const double *lo, const double *hi, const F &f) const
    {
      const auto range = [&](const double a, const double b, int &i0, int &i1) {
        i0 = std::max(0, int(std::ceil(a * n - 0.5 - 1e-9)));
        i1 = std::min(int(n) - 1, int(std::ceil(b * n - 0.5 - 1e-9)) - 1);
      };
      int i0, i1, j0, j1;
      range(lo[0], hi[0], i0, i1);
      range(lo[1], hi[1], j0, j1);
      for (int j = j0; j <= j1; ++j)
        for (int i = i0; i <= i1; ++i)
          f(i, j, (i + 0.5) / n, (j + 0.5) / n);
    }
    // adds value / |box| to field f at the grid points in the box
    void add_density(const unsigned int f, const double *lo, const double *hi, const double value)
    {
      const double area = (hi[0] - lo[0]) * (hi[1] - lo[1]);
      for_points_in_box(lo, hi, [&](const int i, const int j, double, double) {
        fields[f][j * n + i] += value / area;
      });
    }
    void write(const std::string &file) const
    {
      std::ofstream out(file);
      out << "x,y";
      for (const auto &s : names)
        out << ',' << s;
      out << '\n' << std::setprecision(8);
      for (unsigned int k = 0; k < n * n; ++k)
      {
        out << (k % n + 0.5) / n << ',' << (k / n + 0.5) / n;
        for (const auto &f : fields)
          out << ',' << f[k];
        out << '\n';
      }
    }

    const unsigned int               n;
    const std::vector<std::string>   names;
    std::vector<std::vector<double>> fields;
  };


  // Case::source outputs: the ray-effect metrics of every cycle appended to
  // ray_effect_<tag>.csv (rewritten at cycle 0), and phi_h on an n x n grid of
  // cell centres of the unit square (3D: the plane z = centre of the source)
  // in flux_grid-<tag>-cycle<k>.csv. Also prints the metrics.
  template <int dim, typename F>
  void write_ray_effect_output(const ProblemData<dim> &data, const F &phi_h, const std::string &dir,
                               const std::string &tag, const unsigned int cycle,
                               const unsigned long n_dofs, std::ostream &log,
                               const unsigned int n_grid = 256)
  {
    const auto    metrics = ray_effect_metrics(data, phi_h);
    std::ofstream csv(dir + "/ray_effect_" + tag + ".csv",
                      cycle == 0 ? std::ios::out : std::ios::app);
    if (cycle == 0)
      csv << "cycle,n_dofs,r,n_points,l2_rel,max_rel,tv_h,tv_exact,mean_exact\n";
    csv << std::setprecision(10);
    log << "  ray effects (circles around the source):";
    for (const auto &m : metrics)
    {
      csv << cycle << ',' << n_dofs << ',' << m.r << ',' << m.n << ',' << m.l2_rel << ',' << m.max_rel
          << ',' << m.tv_h << ',' << m.tv_exact << ',' << m.mean_exact << '\n';
      log << "  r=" << m.r << ": l2 " << std::setprecision(3) << m.l2_rel << ", TV " << m.tv_h
          << " (exact " << m.tv_exact << ")" << std::setprecision(6);
    }
    log << std::endl;

    std::ofstream grid(dir + "/flux_grid-" + tag + "-cycle" + std::to_string(cycle) + ".csv");
    grid << "x,y,phi_h\n" << std::setprecision(8);
    for (unsigned int j = 0; j < n_grid; ++j)
      for (unsigned int i = 0; i < n_grid; ++i)
      {
        Point<dim> x;
        for (unsigned int d = 0; d < dim; ++d)
          x[d] = data.source_centre(d);
        x[0] = (i + 0.5) / n_grid;
        x[1] = (j + 0.5) / n_grid;
        grid << x[0] << ',' << x[1] << ',' << phi_h(x) << '\n';
      }
  }
} // namespace SpaceAngle

#endif
