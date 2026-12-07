/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: Cartesian geometry of a forest of trees.
 *
 * The trees of a brick connectivity are axis-aligned boxes; a leaf is the
 * image of the box [x, x + length) / root_len of its tree. All the
 * geometry the finite-volume scheme needs (cell centre, edges, face
 * areas, volumes) is computed from this, including the r-weighted
 * measures of the axisymmetric option (D = 2, coordinate 0 = radius).
 *
 * Coordinates are exact dyadic rationals for the usual domains, so the
 * face areas computed by the two cells sharing a face agree bit for bit
 * (the fluxes are then exactly conservative and independent of the
 * partition).
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_geometry_h
#define radhydro_geometry_h

#include <hyperforest/cell.h>
#include <hyperforest/connectivity.h>

#include <array>
#include <cmath>
#include <memory>
#include <vector>

namespace radhydro
{
  constexpr double pi = 3.14159265358979323846;

  template <int D>
  class BoxGeometry
  {
  public:
    std::vector<std::array<double, D>> origin, size; // of every tree

    void resize(const int n_trees)
    {
      origin.assign(n_trees, std::array<double, D>());
      size.assign(n_trees, std::array<double, D>());
      for (auto &o : origin)
        o.fill(0.0);
      for (auto &s : size)
        s.fill(1.0);
    }

    // the trees of Connectivity<D>::brick(n, periodic): tree index
    // sum_d i_d prod_{e<d} n_e, dimension 0 fastest
    static BoxGeometry brick(const std::array<int, D> &    n,
                             const std::array<double, D> &lo,
                             const std::array<double, D> &hi)
    {
      BoxGeometry g;
      int         total = 1;
      std::array<int, D> stride;
      for (int d = 0; d < D; ++d)
      {
        stride[d] = total;
        total *= n[d];
      }
      g.resize(total);
      for (int t = 0; t < total; ++t)
        for (int d = 0; d < D; ++d)
        {
          const int i      = (t / stride[d]) % n[d];
          g.size[t][d]     = (hi[d] - lo[d]) / n[d];
          g.origin[t][d]   = lo[d] + i * g.size[t][d];
        }
      return g;
    }

    double edge(const hyperforest::Cell<D> &c, const int d) const
    {
      return double(c.length()) / double(hyperforest::root_len) * size[c.tree][d];
    }

    std::array<double, D> point(const hyperforest::Cell<D> &c, const std::array<double, D> &xi) const
    {
      std::array<double, D> x;
      for (int d = 0; d < D; ++d)
        x[d] = origin[c.tree][d] +
               (double(c.x[d]) + xi[d] * double(c.length())) / double(hyperforest::root_len) * size[c.tree][d];
      return x;
    }
    std::array<double, D> lo_corner(const hyperforest::Cell<D> &c) const
    {
      std::array<double, D> xi;
      xi.fill(0.0);
      return point(c, xi);
    }
    std::array<double, D> hi_corner(const hyperforest::Cell<D> &c) const
    {
      std::array<double, D> xi;
      xi.fill(1.0);
      return point(c, xi);
    }
    std::array<double, D> center(const hyperforest::Cell<D> &c) const
    {
      std::array<double, D> xi;
      xi.fill(0.5);
      return point(c, xi);
    }

    // Volume the residual is divided by in the update: h^D, or
    // r_c dr dz in the axisymmetric case (the face areas carry the
    // factor r, so the volume has to carry it as well; the factor 2 pi
    // cancels and is only put back in physical_volume()).
    double volume(const hyperforest::Cell<D> &c, const bool axisymmetric) const
    {
      double v = 1;
      for (int d = 0; d < D; ++d)
        v *= edge(c, d);
      return (axisymmetric && D == 2) ? center(c)[0] * v : v;
    }

    // Area of the part [lo, hi] (reference coordinates of c) of face
    // f = 2 n + s of c. In the axisymmetric case (D = 2, coordinate 0 is
    // the radius) the area carries the factor r:
    //   z-face: int r dr = (r_hi^2 - r_lo^2) / 2
    //   r-face: r_face * dz
    // so that the update dU/dt * (r_c dr dz) = -sum A_f F_f + source is
    // exact for a uniform state.
    double face_area(const hyperforest::Cell<D> &c, const int f, const std::array<double, D> &lo,
                     const std::array<double, D> &hi, const bool axisymmetric) const
    {
      const int n = f / 2;
      if (axisymmetric && D == 2)
      {
        if (n == 0)
        {
          std::array<double, D> xi;
          xi.fill(0.5);
          xi[0] = (f & 1) ? 1.0 : 0.0;
          const double r_face = point(c, xi)[0];
          std::array<double, D> a, b;
          a.fill(0.0);
          b.fill(0.0);
          a[1] = lo[1];
          b[1] = hi[1];
          const double z_lo = point(c, a)[1], z_hi = point(c, b)[1];
          return r_face * (z_hi - z_lo);
        }
        std::array<double, D> a, b;
        a.fill(0.0);
        b.fill(0.0);
        a[0] = lo[0];
        b[0] = hi[0];
        const double r_lo = point(c, a)[0], r_hi = point(c, b)[0];
        return 0.5 * (r_hi * r_hi - r_lo * r_lo);
      }
      double area = 1;
      for (int d = 0; d < D; ++d)
        if (d != n)
          area *= (hi[d] - lo[d]) * edge(c, d);
      return area;
    }

    // volume weighted by the physical measure (2 pi r dr dz in the
    // axisymmetric case): used for the diagnostics and for the
    // conservative transfer of cell data
    double physical_volume(const hyperforest::Cell<D> &c, const bool axisymmetric) const
    {
      const double v = volume(c, axisymmetric);
      return (axisymmetric && D == 2) ? 2 * pi * v : v;
    }
  };
} // namespace radhydro

#endif
