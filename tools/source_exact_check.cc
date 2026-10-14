/* ---------------------------------------------------------------------
 *
 * Verification of the exact uncollided scalar flux of Case::source
 * (ProblemData::source_scalar_flux in ../rte_space_angle_common.h) by
 * independent quadratures:
 *
 *  (1) Bickley table: interpolated F = 1 - Ki_2, Ki_1 against direct
 *      trapezoidal evaluation at random points, and the recurrence
 *      Ki_2(x) = x K_1(x) - x Ki_1(x).
 *  (2) brute-force angular integration of the exact intensity,
 *      phi = \int_{4pi} I dOmega (2D: 2 \int_{mu > 0}), I = q (g(t1) - g(t0))
 *      along each direction, on a composite Gauss rule in (phi, mu) without
 *      any knowledge of the kinks (two resolutions: the difference shows the
 *      quadrature error) -- no Bickley functions, no face decomposition.
 *  (3) for points outside the source: the volume integral
 *      \int_box Q k(|x - y|) dy with k = Ki_1(beta r) / (2 pi r) (2D, Ki_1
 *      by the trapezoidal rule) or e^{-beta r} / (4 pi r^2) (3D), composite
 *      Gauss in y.
 *
 * Usage: source_exact_check [case]          all checks (or one, see main)
 *        source_exact_check grid <dim> <beta> <n> <file>
 *            exact phi on the n x n grid of cell centres (3D: plane z = 1/2)
 *
 * ---------------------------------------------------------------------
 */

#include <deal.II/base/quadrature_lib.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>

#include "../rte_space_angle_common.h"

using namespace dealii;
using SpaceAngle::ProblemData;
namespace SE = SpaceAngle::SourceExact;

template <int dim>
ProblemData<dim> make_data(const double beta, const double lo, const double hi)
{
  ProblemData<dim> data;
  data.test_case = ProblemData<dim>::Case::source;
  data.beta      = beta;
  data.source_lo = lo;
  data.source_hi = hi;
  return data;
}

// (2) brute force: composite Gauss in phi (n_phi panels) and in mu. 2D:
// substitution mu = sin(psi), panels in psi graded geometrically towards
// psi = pi/2 (I has a boundary layer of width ~beta r there in near void);
// 3D: n_mu uniform panels in mu.
template <int dim>
double brute_force(const ProblemData<dim> &data, const Point<dim> &x, const unsigned int n_phi,
                   const unsigned int n_mu)
{
  const QGauss<1>     g(4);
  std::vector<double> mu, wmu;
  if (dim == 2)
    for (unsigned int b = 0; b < n_mu; ++b) // [pi/2 (1 - 2^-b), pi/2 (1 - 2^-(b+1))], last to pi/2
    {
      const double a0 = 0.5 * numbers::PI * (1.0 - std::ldexp(1.0, -int(b)));
      const double a1 = b + 1 == n_mu ? 0.5 * numbers::PI : 0.5 * numbers::PI * (1.0 - std::ldexp(1.0, -int(b) - 1));
      for (unsigned int s = 0; s < 4; ++s) // 4 sub-panels
        for (unsigned int qb = 0; qb < g.size(); ++qb)
        {
          const double psi = a0 + (a1 - a0) * (s + g.point(qb)[0]) / 4;
          mu.push_back(std::sin(psi));
          wmu.push_back(2.0 * std::cos(psi) * g.weight(qb) * (a1 - a0) / 4);
        }
    }
  else
    for (unsigned int b = 0; b < n_mu; ++b)
      for (unsigned int qb = 0; qb < g.size(); ++qb)
      {
        mu.push_back(-1.0 + 2.0 * (b + g.point(qb)[0]) / n_mu);
        wmu.push_back(g.weight(qb) * 2.0 / n_mu);
      }
  double sum = 0;
  for (unsigned int a = 0; a < n_phi; ++a)
    for (unsigned int qa = 0; qa < g.size(); ++qa)
    {
      const double phi = -numbers::PI + 2 * numbers::PI * (a + g.point(qa)[0]) / n_phi;
      const double wa  = g.weight(qa) * 2 * numbers::PI / n_phi;
      for (unsigned int m = 0; m < mu.size(); ++m)
        sum += wa * wmu[m] * data.exact_intensity(x, phi, mu[m]);
    }
  return sum;
}

// (3) volume integral over the source (points outside it)
template <int dim>
double volume_integral(const ProblemData<dim> &data, const Point<dim> &x, const unsigned int n)
{
  const QGauss<1> g(6);
  const double    h = (data.source_hi - data.source_lo) / n;
  double          sum = 0;
  unsigned int    idx[3] = {0, 0, 0};
  const unsigned int m   = n * g.size();
  unsigned int       total = 1;
  for (int d = 0; d < dim; ++d)
    total *= m;
  for (unsigned int k = 0; k < total; ++k)
  {
    unsigned int r = k;
    double       w = 1, r2 = 0;
    for (int d = 0; d < dim; ++d)
    {
      idx[d]             = r % m;
      r /= m;
      const unsigned int cell = idx[d] / g.size(), q = idx[d] % g.size();
      const double       y    = data.source_lo + (cell + g.point(q)[0]) * h;
      w *= g.weight(q) * h;
      r2 += (y - x[d]) * (y - x[d]);
    }
    const double rr = std::sqrt(r2);
    if (dim == 2)
    {
      double F, Ki1, K0;
      SE::Bickley::direct(data.beta * rr, F, Ki1, K0);
      sum += w * Ki1 / (2 * numbers::PI * rr);
    }
    else
      sum += w * std::exp(-data.beta * rr) / (4 * numbers::PI * r2);
  }
  return data.source_Q * sum;
}

template <int dim>
std::vector<Point<dim>> test_points(const ProblemData<dim> &data)
{
  const double            lo = data.source_lo, hi = data.source_hi, c = 0.5 * (lo + hi);
  std::vector<Point<dim>> pts;
  const auto              add = [&](const double a, const double b, const double z) {
    Point<dim> p;
    p[0] = a;
    p[1] = b;
    if (dim == 3)
      p[dim - 1] = z;
    pts.push_back(p);
  };
  add(c, c, c);                     // centre
  add(lo + 0.3 * (hi - lo), c, c);  // inside
  add(lo, c, c);                    // on a face
  add(lo, lo, lo);                  // corner
  add(lo - 1e-3, c, c);             // just outside a face
  add(hi + 0.01, hi + 0.01, c);     // near a corner, outside
  add(c + 0.15, c + 0.05, c);       // r = 0.15
  add(0.95, 0.9, c);                // far
  add(0.02, 0.6, dim == 3 ? 0.3 : c);
  add(0.5, 0.05, dim == 3 ? 0.9 : c);
  return pts;
}

template <int dim>
void check_flux(const double beta, const double lo, const double hi, const unsigned int n_phi,
                const unsigned int n_mu)
{
  const ProblemData<dim> data = make_data<dim>(beta, lo, hi);
  std::printf("\n%dD, beta = %g, source [%g, %g]^%d, Q = 1\n", dim, beta, lo, hi, dim);
  std::printf("%-26s %15s %15s %10s %10s %15s %10s\n", "point", "phi_exact", "brute force",
              "rel.diff", "bf change", "volume int.", "rel.diff");
  double worst_bf = 0, worst_vol = 0;
  for (const auto &x : test_points(data))
  {
    const auto   t0  = std::chrono::steady_clock::now();
    const double ex  = data.exact_scalar_flux(x);
    const auto   t1  = std::chrono::steady_clock::now();
    const double bf  = brute_force(data, x, n_phi, n_mu);
    const double bf2 = brute_force(data, x, n_phi / 2, n_mu / 2);
    char         buf[64];
    if (dim == 2)
      std::snprintf(buf, sizeof buf, "(%.4f, %.4f)", x[0], x[1]);
    else
      std::snprintf(buf, sizeof buf, "(%.4f, %.4f, %.4f)", x[0], x[1], x[dim - 1]);
    bool outside = false;
    for (int d = 0; d < dim; ++d)
      outside = outside || x[d] < lo - 1e-14 || x[d] > hi + 1e-14;
    double vol = std::numeric_limits<double>::quiet_NaN();
    // the volume rule needs the point well away from the box
    double dist2 = 0;
    for (int d = 0; d < dim; ++d)
    {
      const double e = std::max({lo - x[d], 0.0, x[d] - hi});
      dist2 += e * e;
    }
    if (outside && std::sqrt(dist2) > 0.05)
      vol = volume_integral(data, x, dim == 2 ? 64 : 24);
    const double rel_bf = std::abs(bf - ex) / ex, rel_vol = std::abs(vol - ex) / ex;
    worst_bf = std::max(worst_bf, rel_bf);
    if (vol == vol)
      worst_vol = std::max(worst_vol, rel_vol);
    std::printf("%-26s %15.10e %15.10e %10.2e %10.2e %15.10e %10.2e   (%.0f us)\n", buf, ex, bf, rel_bf,
                std::abs(bf - bf2) / ex, vol, rel_vol,
                std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::printf("max rel. difference: brute force %.2e, volume integral %.2e\n", worst_bf, worst_vol);
}

void check_bickley()
{
  const SE::Bickley &K = SE::bickley();
  std::mt19937       rng(1);
  double             e_F = 0, e_K1 = 0, e_rec = 0;
  for (unsigned int k = 0; k < 20000; ++k)
  {
    const double x = std::pow(10.0, std::uniform_real_distribution<double>(-11, 1.6)(rng));
    double       F, Ki1, K0;
    SE::Bickley::direct(x, F, Ki1, K0);
    e_F  = std::max(e_F, std::abs(K.F(x) - F) / F);
    e_K1 = std::max(e_K1, std::abs(K.Ki1(x) - Ki1) / Ki1);
    // K_1 by the trapezoidal rule, Ki_2 = x K_1 - x Ki_1
    double K1 = 0;
    for (unsigned int m = 0;; ++m)
    {
      const double u = m * 0.125, c = std::cosh(u);
      K1 += (m == 0 ? 0.0625 : 0.125) * std::exp(-x * c) * c;
      if (x * c > 50)
        break;
    }
    if (x > 1e-6)
      e_rec = std::max(e_rec, std::abs((1 - F) - (x * K1 - x * Ki1)));
  }
  std::printf("Bickley table (20000 random x in [1e-11, 40]): max rel. error F = 1 - Ki2: %.2e,"
              " Ki1: %.2e; recurrence Ki2 = x K1 - x Ki1 (abs.): %.2e\n",
              e_F, e_K1, e_rec);
  std::printf("Ki1(0) = %.15f (pi/2 = %.15f), Ki2(0) = %.15f, Ki1(1) = %.12f, Ki2(1) = %.12f\n",
              K.Ki1(0.0), 0.5 * numbers::PI, K.Ki2(0.0), K.Ki1(1.0), K.Ki2(1.0));
}

template <int dim>
void write_grid(const double beta, const unsigned int n, const std::string &file)
{
  const ProblemData<dim> data = make_data<dim>(beta, 0.4375, 0.5625);
  std::vector<double>    v(n * n);
#pragma omp parallel for
  for (unsigned int k = 0; k < n * n; ++k)
  {
    Point<dim> x;
    x[0] = (k % n + 0.5) / n;
    x[1] = (k / n + 0.5) / n;
    if (dim == 3)
      x[dim - 1] = 0.5;
    v[k] = data.exact_scalar_flux(x);
  }
  std::ofstream out(file);
  out << "x,y,phi\n" << std::setprecision(10);
  for (unsigned int k = 0; k < n * n; ++k)
    out << (k % n + 0.5) / n << ',' << (k / n + 0.5) / n << ',' << v[k] << '\n';
}

int main(int argc, char **argv)
{
  if (argc > 1 && std::string(argv[1]) == "grid")
  {
    AssertThrow(argc == 6, ExcMessage("grid <dim> <beta> <n> <file>"));
    if (std::string(argv[2]) == "3")
      write_grid<3>(std::stod(argv[3]), std::stoi(argv[4]), argv[5]);
    else
      write_grid<2>(std::stod(argv[3]), std::stoi(argv[4]), argv[5]);
    return 0;
  }
  // source_exact_check [case]: 0 Bickley, 1-4 2D beta = 1, 1e-3, 5, 0,
  // 5 2D corner source, 6-7 3D beta = 1, 1e-3; all if omitted
  const int c = argc > 1 ? std::stoi(argv[1]) : -1;
  if (c < 0 || c == 0)
    check_bickley();
  const double betas[4] = {1.0, 1e-3, 5.0, 0.0};
  for (int k = 1; k <= 4; ++k)
    if (c < 0 || c == k)
      check_flux<2>(betas[k - 1], 0.4375, 0.5625, 8192, 30);
  if (c < 0 || c == 5)
    check_flux<2>(1.0, 0.0, 0.125, 8192, 30);
  for (int k = 6; k <= 7; ++k)
    if (c < 0 || c == k)
      check_flux<3>(betas[k - 6], 0.4375, 0.5625, 1024, 512);
  return 0;
}
