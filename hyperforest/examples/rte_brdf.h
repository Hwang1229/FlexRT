/* ---------------------------------------------------------------------
 *
 * Directionally diffuse walls for the phase-space RTE (rte_phase_space.cc),
 * Wang, Abedi, Mudaliar, JQSRT 309 (2023) 108647, eq. (4) and (15):
 *
 *   I(x_w, s) = g(x_w, s) + \int_{s'.n > 0} rho''(s, s') I(x_w, s') s'.n ds',
 *   rho''(s, s') = (a_p + 2) / (2 pi) cos^{a_p} Theta,   a_p = 2 / a_b^2 - 2,
 *
 * n the outward normal, s' the direction of the incident radiation (it
 * travels into the wall), s the reflected one (s.n < 0), Theta the angle
 * between the inward normal -n and the half vector of s and -s' (the
 * paper's (s + s')/2 with s' pointing back to the source); a_b -> 0 is
 * specular, a_b = 1 uniformly diffuse (rho'' = 1 / pi).
 *
 * As printed, (a_p + 2) / (2 pi) normalizes a Phong lobe in the angle
 * between s and the mirror direction of s', not this half-vector lobe: the
 * directional albedo R(s') = \int_{s.n < 0} rho'' |s.n| ds tends to
 * 4 cos(theta') for sharp lobes (a_b = 0.1: 3.9 at normal incidence, 2.0 at
 * 45 degrees, 0.3 at 75 degrees). By default the kernel is therefore
 * normalized per incident direction, rho'' = rho_b D(s, s') / R_D(s'): a wall
 * of reflectance rho_b reflects the fraction rho_b of every incident
 * direction (white walls conserve energy). `literal` keeps rho_b x eq. (15).
 *
 * Product integration: the outgoing hemisphere is covered by the panels of
 * a fixed level of the angular trees (aligned with every angular cell, in
 * (phi, mu), in (phi, theta) at the poles); on each panel the smooth factor
 * F(s, s') = rho''(s, s') (s'.n)_+ (sin theta) is interpolated at g x g Gauss
 * nodes s'_k (Lagrange basis L_k), so that
 *
 *   I_in(x, s) = sum_k F(s, s'_k) m_k(x),   m_k = \int_P L_k I(x, .) dphi dxi,
 *
 * and the moments m_k of the discrete solution are integrated exactly on
 * the angular cells, whether a cell contains panels or lies inside one (no
 * aliasing of the discontinuous angular approximation). 2D problems are
 * invariant in z and only mu = s_z >= 0 is computed: F includes the mirror
 * image s'* = (s'_x, s'_y, -s'_z).
 *
 * ---------------------------------------------------------------------
 */
#ifndef rte_brdf_h
#define rte_brdf_h

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>

#include "rte_optics.h"

namespace PhaseSpaceRTE
{
  using namespace dealii;

  struct BrdfFrame
  {
    Tensor<1, 3> n;            // outward unit normal of the wall
    bool         fold  = false; // 2D: mu >= 0 and the mirror images
    double       ap    = 0.0;  // Phong exponent a_p
    unsigned int g     = 4;    // nodes per panel and direction
    // panels: [phi0 + a dphi, +dphi) x [mu0 + b dmu, +dmu), a < nphi, b < nmu
    double                    phi0 = -numbers::PI, mu0 = 0.0, dphi = 0.0, dmu = 0.0;
    int                       nphi = 0, nmu = 0;
    std::vector<int>          first;     // per panel a + nphi b: its first node, -1: not outgoing
    std::vector<double>       t, omega;  // Gauss nodes and weights on [0, 1]
    std::vector<Tensor<1, 3>> s;         // nodes s'_k
    std::vector<double>       phi, mu, w; // w: weight in (phi, mu), polar panels (phi, theta)
    std::vector<double>       fac;       // (s'_k.n)_+, polar panels x sin(theta_k)
    std::vector<double>       scale;     // rho_b / R_D(s'_k), or rho_b (literal)

    unsigned int size() const
    {
      return s.size();
    }
    bool polar(const int b) const
    {
      return b == nmu - 1 || (mu0 < 0.0 && b == 0);
    }
    // theta range of the panel row b (polar panels)
    void theta_range(const int b, double &th_lo, double &th_hi) const
    {
      th_lo = std::acos(std::min(1.0, mu0 + (b + 1) * dmu));
      th_hi = std::acos(std::max(-1.0, mu0 + b * dmu));
    }
    // Lagrange basis on [0, 1] through the Gauss nodes
    double lagrange(const unsigned int m, const double x) const
    {
      double v = 1.0;
      for (unsigned int i = 0; i < g; ++i)
        if (i != m)
          v *= (x - t[i]) / (t[m] - t[i]);
      return v;
    }
    // half-vector lobe (a_p + 2) / (2 pi) cos^{a_p} Theta of the reflected
    // direction s_r (s_r.n < 0) and the incident one s_i (s_i.n > 0)
    double lobe(const Tensor<1, 3> &s_r, const Tensor<1, 3> &s_i) const
    {
      const double norm = (ap + 2.0) / (2.0 * numbers::PI);
      if (ap == 0.0)
        return norm;
      const double ct = ((s_i * n) - (s_r * n)) / (s_r - s_i).norm();
      return ct > 0.0 ? norm * std::pow(ct, ap) : 0.0;
    }
    // F(s_r, s'_k): I_in(s_r) = sum_k kernel(s_r, k) m_k
    double kernel(const Tensor<1, 3> &s_r, const unsigned int k) const
    {
      double v = lobe(s_r, s[k]);
      if (fold)
      {
        Tensor<1, 3> m = s[k];
        m[2]           = -m[2];
        v += lobe(s_r, m);
      }
      return scale[k] * fac[k] * v;
    }
    // reflected fraction of a uniform incident radiance seen from s_r (the
    // moments of I = 1 are m_k = w_k): the inflow value of I = 1
    double albedo(const Tensor<1, 3> &s_r) const
    {
      double r = 0.0;
      for (unsigned int k = 0; k < s.size(); ++k)
        r += kernel(s_r, k) * w[k];
      return r;
    }
  };


  // Composite Gauss rule on the outgoing hemisphere of n in a frame of the
  // wall (polar angle from n): directions and weights x s.n; fold (2D,
  // n_z = 0): the half s_z > 0
  inline void wall_hemisphere(const Tensor<1, 3> &n, const bool fold, const unsigned int panels,
                              std::vector<Tensor<1, 3>> &dirs, std::vector<double> &c)
  {
    Tensor<1, 3> e1, e2;
    if (fold)
      e1[2] = 1.0;
    else
    {
      int a = 0;
      for (int d = 1; d < 3; ++d)
        if (std::abs(n[d]) < std::abs(n[a]))
          a = d;
      Tensor<1, 3> ax;
      ax[a] = 1.0;
      e1    = cross_product_3d(n, ax);
      e1 /= e1.norm();
    }
    e2 = cross_product_3d(n, e1);
    const QIterated<1> qt(QGauss<1>(4), panels), qp(QGauss<1>(4), fold ? 2 * panels : 4 * panels);
    const double       pi = numbers::PI, p_lo = fold ? -0.5 * pi : 0.0, p_len = fold ? pi : 2.0 * pi;
    for (unsigned int a = 0; a < qt.size(); ++a)
      for (unsigned int b = 0; b < qp.size(); ++b)
      {
        const double th = 0.5 * pi * qt.point(a)[0], ps = p_lo + p_len * qp.point(b)[0];
        dirs.push_back(std::cos(th) * n + std::sin(th) * (std::cos(ps) * e1 + std::sin(ps) * e2));
        c.push_back(0.5 * pi * qt.weight(a) * p_len * qp.weight(b) * std::sin(th) * std::cos(th));
      }
  }


  // The panel rule of the wall with outward normal n on the angular trees
  // (4 x n_mu_trees, phi in [-pi, pi], mu in [mu_min, 1]) at the given level.
  inline BrdfFrame make_brdf_frame(const Tensor<1, 3> &n, const bool fold, const unsigned int level,
                                   const double a_b, const double rho_b, const bool literal)
  {
    AssertThrow(a_b > 0.0 && a_b <= 1.0, ExcMessage("BRDF: a_b must lie in (0, 1]"));
    AssertThrow(!fold || std::abs(n[2]) < 1e-12, ExcMessage("BRDF: in-plane normal expected in 2D"));
    BrdfFrame F;
    F.n    = n;
    F.fold = fold;
    F.ap   = a_b == 1.0 ? 0.0 : 2.0 / (a_b * a_b) - 2.0;
    F.nphi = 4 << level;
    F.nmu  = (fold ? 1 : 2) << level;
    F.mu0  = fold ? 0.0 : -1.0;
    F.dphi = 2.0 * numbers::PI / F.nphi;
    F.dmu  = (1.0 - F.mu0) / F.nmu;
    const QGauss<1> q(F.g);
    for (unsigned int i = 0; i < F.g; ++i)
    {
      F.t.push_back(q.point(i)[0]);
      F.omega.push_back(q.weight(i));
    }
    F.first.assign(F.nphi * F.nmu, -1);
    for (int b = 0; b < F.nmu; ++b)
      for (int a = 0; a < F.nphi; ++a)
      {
        double th_lo = 0, th_hi = 0;
        if (F.polar(b))
          F.theta_range(b, th_lo, th_hi);
        std::vector<double>       phi, mu, w, fac;
        std::vector<Tensor<1, 3>> s;
        bool                      out = false;
        for (unsigned int r = 0; r < F.g; ++r)
          for (unsigned int p = 0; p < F.g; ++p)
          {
            phi.push_back(F.phi0 + (a + F.t[p]) * F.dphi);
            double ww = F.omega[p] * F.omega[r] * F.dphi, sn = 1.0;
            if (F.polar(b))
            {
              const double th = th_lo + F.t[r] * (th_hi - th_lo);
              mu.push_back(std::cos(th));
              ww *= th_hi - th_lo;
              sn = std::sin(th);
            }
            else
            {
              mu.push_back(F.mu0 + (b + F.t[r]) * F.dmu);
              ww *= F.dmu;
            }
            s.push_back(dir3(phi.back(), mu.back()));
            w.push_back(ww);
            fac.push_back(std::max(0.0, s.back() * n) * sn);
            out = out || s.back() * n > 0.0;
          }
        if (!out)
          continue;
        F.first[a + F.nphi * b] = F.s.size();
        F.phi.insert(F.phi.end(), phi.begin(), phi.end());
        F.mu.insert(F.mu.end(), mu.begin(), mu.end());
        F.w.insert(F.w.end(), w.begin(), w.end());
        F.fac.insert(F.fac.end(), fac.begin(), fac.end());
        F.s.insert(F.s.end(), s.begin(), s.end());
      }
    // directional albedo R_D(s'_k) of the lobe, with an accurate rule on the
    // reflected hemisphere (mirror image of the outgoing one)
    F.scale.assign(F.s.size(), rho_b);
    if (!literal)
    {
      std::vector<Tensor<1, 3>> dirs;
      std::vector<double>       c;
      wall_hemisphere(n, fold, 8, dirs, c);
      std::vector<double> R(F.s.size(), 0.0);
      for (unsigned int j = 0; j < dirs.size(); ++j)
      {
        const Tensor<1, 3> m = reflect(dirs[j], n);
        Tensor<1, 3>       mm = m;
        mm[2]                 = -mm[2];
        for (unsigned int k = 0; k < F.s.size(); ++k)
          R[k] += c[j] * (F.lobe(m, F.s[k]) + (fold ? F.lobe(mm, F.s[k]) : 0.0));
      }
      for (unsigned int k = 0; k < F.s.size(); ++k)
        F.scale[k] = R[k] > 0.0 ? rho_b / R[k] : 0.0;
    }
    return F;
  }
} // namespace PhaseSpaceRTE

#endif
