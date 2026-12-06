/* ---------------------------------------------------------------------
 *
 * Optics for the phase-space RTE (examples/rte_phase_space.cc):
 *
 *  - graded refractive index n(x) (per material), as in Haque, Wang, Abedi,
 *    Mudaliar, "Space-angle DG solution of the RTE in continuous
 *    graded-index media with refracting interfaces" (submitted):
 *      s.grad I + (dphi/ds) dI/dphi + (dmu/ds) dI/dmu + (beta - 2 g.s) I
 *        = n^2 kappa I_b + scattering,      g = grad ln n,
 *    with the ray equation d(n s)/ds = grad n, i.e. ds/ds = g - (g.s) s:
 *      dmu/ds  = -mu (g_x s_x + g_y s_y) + (1 - mu^2) g_z,
 *      dphi/ds = (g_y cos phi - g_x sin phi) / sqrt(1 - mu^2);
 *  - walls (Wang, Abedi, Mudaliar, JQSRT 309 (2023) 108647):
 *      I(x_w, s) = g(x_w, s) + rho_s I(x_w, s_r)
 *                + rho_d / pi \int_{s'.n > 0} I(x_w, s') s'.n ds',
 *    s_r = s - 2 (s.n) n; Fresnel walls with an exterior index instead of
 *    rho_s (angle-dependent reflectance, transmission of exterior radiation);
 *    directionally diffuse walls (Phong BRDF) in rte_brdf.h;
 *  - Fresnel reflection / refraction at internal index discontinuities
 *    (unpolarized: rho = (rho_s + rho_p) / 2, tau = 1 - rho, transmitted
 *    radiance scaled by (n_k / n_j)^2, total internal reflection);
 *  - exact solutions by backward ray tracing: a searchlight in a box with
 *    specular walls, and a searchlight along curved rays in a graded medium.
 *
 * Directions are handled as 3-vectors (s_x, s_y, s_z = mu) in 2D as well:
 * the 2D problems are invariant in z and mu = cos(theta) is measured from
 * the z-axis, so reflection at in-plane normals keeps mu, refraction scales
 * the tangential part (including mu) by the index ratio.
 *
 * ---------------------------------------------------------------------
 */
#ifndef rte_optics_h
#define rte_optics_h

#include <rte/space_angle_common.h>

#include <functional>
#include <map>

namespace PhaseSpaceRTE
{
  using namespace dealii;

  inline Tensor<1, 3> dir3(const double phi, const double mu)
  {
    const double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
    Tensor<1, 3> s;
    s[0] = st * std::cos(phi);
    s[1] = st * std::sin(phi);
    s[2] = mu;
    return s;
  }
  inline void angles3(const Tensor<1, 3> &s, double &phi, double &mu)
  {
    mu  = std::min(1.0, std::max(-1.0, s[2]));
    phi = std::atan2(s[1], s[0]);
  }
  inline Tensor<1, 3> reflect(const Tensor<1, 3> &s, const Tensor<1, 3> &n)
  {
    return s - 2.0 * (s * n) * n;
  }

  // unpolarized Fresnel reflectance for light going from index n1 to n2,
  // cos(theta_i) = c in [0, 1]; 1 for total internal reflection
  inline double fresnel_reflectance(const double c, const double n1, const double n2)
  {
    const double r   = n1 / n2;
    const double ct2 = 1.0 - r * r * std::max(0.0, 1.0 - c * c);
    if (ct2 <= 0.0)
      return 1.0;
    const double ct = std::sqrt(ct2);
    const double rs = (n1 * c - n2 * ct) / (n1 * c + n2 * ct);
    const double rp = (n2 * c - n1 * ct) / (n2 * c + n1 * ct);
    return 0.5 * (rs * rs + rp * rp);
  }

  // At an interface with unit normal nn pointing from side k into side j: the
  // direction s_i in medium j (moving towards k) that is refracted into the
  // direction s of medium k (s . nn < 0). False if no such direction exists
  // (s lies outside the cone fed from side j).
  inline bool incident_direction(const Tensor<1, 3> &s, const Tensor<1, 3> &nn, const double n_k,
                                 const double n_j, Tensor<1, 3> &s_i)
  {
    const Tensor<1, 3> t  = (n_k / n_j) * (s - (s * nn) * nn);
    const double       t2 = t * t;
    if (t2 > 1.0)
      return false;
    s_i = t - std::sqrt(1.0 - t2) * nn;
    return true;
  }


  // (dphi/ds, dmu/ds) of the direction (phi, mu) for g = grad ln n
  template <int dim>
  inline void angular_velocity(const Tensor<1, dim> &g, const double phi, const double mu,
                               double &vphi, double &vmu)
  {
    const double st = std::sqrt(std::max(0.0, 1.0 - mu * mu));
    const double cp = std::cos(phi), sp = std::sin(phi);
    const double gs = g[0] * cp + g[1] * sp; // g . (s_x, s_y) / st
    vphi            = st > 0 ? (g[1] * cp - g[0] * sp) / st : 0.0;
    vmu             = -mu * st * gs + (dim == 3 ? (1.0 - mu * mu) * g[dim - 1] : 0.0);
  }


  template <int dim>
  struct Optics
  {
    // refractive index in material m and its logarithmic gradient
    std::function<double(const Point<dim> &, unsigned int)>         n;
    std::function<Tensor<1, dim>(const Point<dim> &, unsigned int)> grad_ln_n;
    bool                                                          graded = false;
    // Fresnel conditions where n jumps between materials (false: the
    // interface is optically continuous, plain upwind flux)
    bool fresnel_interfaces = true;
    // radiative equilibrium: the absorption kappa_reemit is re-emitted
    // isotropically (n^2 kappa I_b = kappa G / 4pi): isotropic scattering
    double kappa_reemit = 0.0;

    // data replacing those of ProblemData where set
    std::function<double(const Point<dim> &, double, double, unsigned int)> source; // q(x, phi, mu)
    // extinction beta(x, phi, mu) replacing the constant ProblemData::beta
    // (non-graded media; forward solve with jump marking only)
    std::function<double(const Point<dim> &, double, double, unsigned int)> extinction;
    // case=ec-slab: write the net loss \int (q - beta I) ds integrated over
    // ec_bins equal bins in x (exactly, for axis-parallel cells) and in total
    bool         ec_diagnostics = false;
    unsigned int ec_bins        = 256;
    // coefficients with kinks in mu at these values (case=ec-slab): the
    // angular rule of each cell is split there (exact for piecewise
    // polynomial data)
    std::vector<double> mu_breaks;
    // ---- the frequency axis (route C, dn >= 1) ----
    // The kinks of the coefficients in the frequency nu (physical values):
    // the frequency interval of every leaf is split at these values, and
    // every piece is integrated with its own rule (and its own coefficient
    // value). Without breaks the coefficients are constant on the whole
    // frequency interval of the leaf.
    std::vector<double> nu_breaks;
    // The coefficients that depend on the frequency: they take precedence
    // over the ones above (which are then the fallback when they are not
    // set). The argument nu is the physical frequency.
    // beta(x, phi, mu, nu, mat) replaces the constant ProblemData::beta
    std::function<double(const Point<dim> &, double, double, double, unsigned int)> extinction_nu;
    // q(x, phi, mu, nu, mat) replaces the source of ProblemData
    std::function<double(const Point<dim> &, double, double, double, unsigned int)> source_nu;
    // g(x, phi, mu, nu, boundary id) replaces the inflow data
    std::function<double(const Point<dim> &, double, double, double, int)> inflow_nu;
    // the exact intensity at the frequency nu
    std::function<double(const Point<dim> &, double, double, double)> exact_nu;
    std::function<double(const Point<dim> &, double, double, int)> inflow; // g(x, phi, mu, boundary id)
    std::function<double(const Point<dim> &, double, double)>      exact;  // exact intensity
    double inflow_dphi = 0.0; // > 0: sub-cells of this width in phi for the inflow data
    // manufactured solution: wall and interface data are derived from
    // `exact` so that it solves the discrete problem (nodal error ~ round-off
    // if `exact` lies in the discrete space)
    bool mms = false;
    // `exact` lies in the discrete space (nodal error, random refinement,
    // solves start from zero)
    bool discrete = false;

    struct Wall
    {
      double rho_s   = 0.0; // specular reflectance
      double rho_d   = 0.0; // diffuse reflectance
      bool   fresnel = false; // Fresnel reflectance towards an exterior medium
      double n_ext   = 1.0;
      double I_ext   = 0.0; // isotropic exterior intensity (Fresnel walls)
      double a_b     = 0.0; // directionally diffuse (Phong BRDF, rte_brdf.h): roughness
      double rho_b   = 1.0; //   and reflectance
    };
    std::map<int, Wall> walls; // by boundary id; others: inflow data only
    // BRDF walls: eq. (15) as printed instead of the energy-conserving
    // normalization; level of the panels of the angular trees (rte_brdf.h)
    bool         brdf_literal = false;
    unsigned int brdf_level   = 3;

    // outputs: incident flux profile on a wall of the unit square / cube,
    // temperature T = (G / (4 sigma n^2))^(1/4) along y = 1/2
    int    flux_wall   = -1;
    bool   temperature = false;
    double stefan      = 5.670374419e-8;

    double index(const Point<dim> &x, const unsigned int m) const
    {
      return n ? n(x, m) : 1.0;
    }
    bool reflecting(const int id) const
    {
      const auto it = walls.find(id);
      return it != walls.end() && (it->second.rho_s > 0 || it->second.fresnel);
    }
    bool diffuse(const int id) const
    {
      const auto it = walls.find(id);
      return it != walls.end() && it->second.rho_d > 0;
    }
    bool brdf(const int id) const
    {
      const auto it = walls.find(id);
      return it != walls.end() && it->second.a_b > 0;
    }
  };


  // Exact intensity of a searchlight (beam profile on the face x = 0) in a
  // non-scattering box [0,1]^dim with extinction beta, specular walls of
  // reflectance rho(id, cos theta) (0: vacuum) on the other faces: backward ray
  // tracing through the reflections.
  template <int dim>
  double mirror_box_intensity(const SpaceAngle::ProblemData<dim> &       data,
                              const std::function<double(int, double)> &rho, // (wall, cos theta)
                              Point<dim>                                x,
                              Tensor<1, 3>                              s)
  {
    double weight = 1.0, path = 0.0;
    for (int bounce = 0; bounce < 200 && weight > 1e-16; ++bounce)
    {
      // first wall hit along -s
      double t_min = std::numeric_limits<double>::max();
      int    wall  = -1;
      for (int d = 0; d < dim; ++d)
        if (s[d] > 1e-300 || s[d] < -1e-300)
        {
          const double t0 = x[d] / s[d], t1 = (x[d] - 1.0) / s[d];
          const double t  = s[d] > 0 ? t0 : t1; // x - t s reaches 0 (s > 0) or 1 (s < 0)
          if (t >= 0 && t < t_min)
          {
            t_min = t;
            wall  = s[d] > 0 ? 2 * d : 2 * d + 1;
          }
        }
      if (wall < 0)
        return 0.0;
      for (int d = 0; d < dim; ++d)
        x[d] -= t_min * s[d];
      x[wall / 2] = wall & 1 ? 1.0 : 0.0;
      path += t_min;
      if (wall == 0)
      {
        double phi, mu;
        angles3(s, phi, mu);
        return weight * data.beam(x, phi, mu) * std::exp(-data.beta * path);
      }
      const double r = rho(wall, std::abs(s[wall / 2]));
      if (r == 0.0)
        return 0.0;
      weight *= r;
      s[wall / 2] = -s[wall / 2]; // the ray came from the mirror direction
    }
    return 0.0;
  }


  // Exact intensity in a non-scattering 2D medium with extinction beta
  // between specular segments of reflectance rho (a polygonal mirror) and the
  // line y = 1, through which radiation g(x_b, phi, mu) enters: backward ray
  // tracing through the reflections on the segments (3-vector directions, the
  // path length is measured in 3D).
  template <typename Inflow>
  double polygon_mirror_intensity(const std::vector<std::array<Point<2>, 2>> &mirror,
                                  const double                                rho,
                                  const double                                beta,
                                  Point<2>                                    x,
                                  Tensor<1, 3>                                s,
                                  const Inflow &                              g)
  {
    double weight = 1.0, path = 0.0;
    int    last   = -1; // segment of the last reflection
    for (int bounce = 0; bounce < 100 && weight > 1e-16; ++bounce)
    {
      if (s[0] * s[0] + s[1] * s[1] < 1e-30)
        return 0.0;
      // first boundary point x - t s along -s: the top or a segment
      double t_min = std::numeric_limits<double>::max();
      int    hit   = -1;
      if (s[1] < 0)
        t_min = (x[1] - 1.0) / s[1];
      for (size_t m = 0; m < mirror.size(); ++m)
      {
        if (int(m) == last)
          continue;
        const Point<2> &a = mirror[m][0];
        const double    ex = mirror[m][1][0] - a[0], ey = mirror[m][1][1] - a[1];
        const double    det = s[0] * ey - ex * s[1];
        if (std::abs(det) < 1e-300)
          continue;
        const double t = (-(a[0] - x[0]) * ey + ex * (a[1] - x[1])) / det;
        const double u = (-s[0] * (a[1] - x[1]) + s[1] * (a[0] - x[0])) / det;
        if (t > 1e-12 && t < t_min && u >= -1e-12 && u <= 1.0 + 1e-12)
        {
          t_min = t;
          hit   = m;
        }
      }
      if (hit < 0)
      {
        if (s[1] >= 0)
          return 0.0;
        Point<2> xb;
        xb[0] = x[0] - t_min * s[0];
        xb[1] = 1.0;
        double phi, mu;
        angles3(s, phi, mu);
        return weight * g(xb, phi, mu) * std::exp(-beta * (path + t_min));
      }
      for (int d = 0; d < 2; ++d)
        x[d] -= t_min * s[d];
      path += t_min;
      weight *= rho;
      Tensor<1, 3> nn;
      nn[0] = mirror[hit][1][1] - mirror[hit][0][1];
      nn[1] = mirror[hit][0][0] - mirror[hit][1][0];
      nn /= nn.norm();
      s    = reflect(s, nn); // the ray came from the mirror direction
      last = hit;
    }
    return 0.0;
  }


  // Exact intensity of a searchlight entering through x = 0 into a
  // non-scattering graded medium with extinction beta: I / n^2 is carried
  // along the curved rays, d(I/n^2)/ds = -beta I/n^2. Backward RK4
  // integration of x' = s, s' = g - (g.s) s (3-vectors; g_z = 0 in 2D).
  template <int dim>
  double grin_searchlight_intensity(const SpaceAngle::ProblemData<dim> &data, const Optics<dim> &optics,
                                    const Point<dim> &x0, const Tensor<1, 3> &s0, const double h = 0.01)
  {
    using State = std::array<double, 6>;
    const auto g3 = [&](const State &y) {
      Point<dim> p;
      for (int d = 0; d < dim; ++d)
        p[d] = y[d];
      const Tensor<1, dim> g = optics.grad_ln_n(p, 0);
      Tensor<1, 3>         r;
      for (int d = 0; d < dim; ++d)
        r[d] = g[d];
      return r;
    };
    const auto rhs = [&](const State &y) { // d/ds backwards: -x', -s'
      Tensor<1, 3> s;
      for (int d = 0; d < 3; ++d)
        s[d] = y[3 + d];
      const Tensor<1, 3> g  = g3(y);
      const Tensor<1, 3> ds = g - (g * s) * s;
      State              r;
      for (int d = 0; d < 3; ++d)
      {
        r[d]     = d < dim ? -s[d] : 0.0;
        r[3 + d] = -ds[d];
      }
      return r;
    };
    const auto inside = [&](const State &y) {
      for (int d = 0; d < dim; ++d)
        if (y[d] < 0.0 || y[d] > 1.0)
          return false;
      return true;
    };
    State y{};
    for (int d = 0; d < dim; ++d)
      y[d] = x0[d];
    for (int d = 0; d < 3; ++d)
      y[3 + d] = s0[d];
    double path = 0.0;
    for (int step = 0; step < 100000; ++step)
    {
      const State k1 = rhs(y);
      State       t;
      for (int k = 0; k < 6; ++k)
        t[k] = y[k] + 0.5 * h * k1[k];
      const State k2 = rhs(t);
      for (int k = 0; k < 6; ++k)
        t[k] = y[k] + 0.5 * h * k2[k];
      const State k3 = rhs(t);
      for (int k = 0; k < 6; ++k)
        t[k] = y[k] + h * k3[k];
      const State k4 = rhs(t);
      State       next;
      for (int k = 0; k < 6; ++k)
        next[k] = y[k] + h / 6.0 * (k1[k] + 2 * k2[k] + 2 * k3[k] + k4[k]);
      if (!inside(next))
      {
        // exit between y and next: linear interpolation to the first face
        double frac = 1.0;
        int    wall = -1;
        for (int d = 0; d < dim; ++d)
          for (const double b : {0.0, 1.0})
            if ((next[d] - b) * (y[d] - b) < 0 || (next[d] == b && y[d] != b))
            {
              const double f = (y[d] - b) / (y[d] - next[d]);
              if (f < frac)
              {
                frac = f;
                wall = 2 * d + (b == 1.0);
              }
            }
        if (wall != 0)
          return 0.0;
        Point<dim>   xb;
        Tensor<1, 3> sb;
        for (int d = 0; d < dim; ++d)
          xb[d] = y[d] + frac * (next[d] - y[d]);
        xb[0] = 0.0;
        for (int d = 0; d < 3; ++d)
          sb[d] = y[3 + d] + frac * (next[3 + d] - y[3 + d]);
        sb /= sb.norm();
        path += frac * h;
        double phi, mu;
        angles3(sb, phi, mu);
        const double nx = optics.index(x0, 0), nb = optics.index(xb, 0);
        return std::pow(nx / nb, 2) * data.beam(xb, phi, mu) * std::exp(-data.beta * path);
      }
      y = next;
      path += h;
    }
    return 0.0;
  }
} // namespace PhaseSpaceRTE

#endif
