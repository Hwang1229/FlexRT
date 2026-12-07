/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: the mapping between the fluid leaves and the coupling
 * grid of coupling/exchange.h.
 *
 * The coupling grid is the uniform grid of level L on the brick of the
 * fluid forest. Both meshes are refinements of the same brick, so a leaf
 * and a coupling cell are always nested: a leaf is either a union of
 * coupling cells (leaf level <= L) or lies inside one coupling cell (leaf
 * level > L). The overlap of a leaf with the coupling grid is therefore
 * computed in integer tree coordinates (exact, no round-off) and its
 * measure is the measure of the smaller of the two boxes.
 *
 * All measures are the ones both solvers discretize with: dx dy, or
 * r_c dr dz in the axisymmetric case (no factor 2 pi).
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_coupling_grid_h
#define radhydro_coupling_grid_h

#include <coupling/exchange.h>

#include <hyperforest/cell.h>

#include <radhydro/geometry.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace radhydro
{
  // The brick of a fluid forest (D = 2): the box of all trees and the
  // number of trees per direction. Throws if the forest is not a brick of
  // trees of equal size.
  template <int D>
  coupling::Brick make_coupling_brick(const BoxGeometry<D> &geo, const bool axisymmetric)
  {
    if (D != 2)
      throw std::runtime_error("radhydro: the coupling grid is two-dimensional");
    coupling::Brick b;
    b.axisymmetric = axisymmetric;
    const int n_trees = int(geo.origin.size());
    if (n_trees < 1)
      throw std::runtime_error("radhydro: the fluid forest has no trees");
    for (int d = 0; d < 2; ++d)
    {
      const double s = geo.size[0][d];
      double       lo = geo.origin[0][d], hi = geo.origin[0][d] + s;
      for (int t = 0; t < n_trees; ++t)
      {
        if (!(std::abs(geo.size[t][d] - s) <= 1e-12 * s))
          throw std::runtime_error("radhydro: the coupling brick needs trees of equal size");
        lo = std::min(lo, geo.origin[t][d]);
        hi = std::max(hi, geo.origin[t][d] + geo.size[t][d]);
      }
      const double m = (hi - lo) / s;
      const int    n = int(std::lround(m));
      if (std::abs(m - n) > 1e-9 || n < 1)
        throw std::runtime_error("radhydro: the fluid forest is not a brick");
      b.trees[d] = n;
      b.lo[d]    = lo;
      b.hi[d]    = hi;
    }
    if (n_trees != b.trees[0] * b.trees[1])
      throw std::runtime_error("radhydro: the fluid forest is not a brick");
    return b;
  }


  // One coupling cell covered by a fluid leaf, with the measure of the
  // overlap (Grid::volume / BoxGeometry::volume, no factor 2 pi).
  struct LeafOverlap
  {
    std::size_t cell   = 0;   // flat index of the coupling cell
    double      volume = 0.0; // measure of the overlap
  };


  // The coupling cells covered by the leaf c, in flat index order.
  template <int D>
  void leaf_overlaps(const BoxGeometry<D> &geo, const bool axisymmetric, const hyperforest::Cell<D> &c,
                     const coupling::Grid &grid, std::vector<LeafOverlap> &out)
  {
    out.clear();
    const coupling::Brick &b = grid.get_brick();
    const int              L = grid.level();
    if (L < 0 || L > hyperforest::max_level)
      throw std::runtime_error("radhydro: coupling level out of range");
    const int sh = hyperforest::max_level - L; // a coupling cell is 2^sh long
    int64_t   i0[2], i1[2];
    for (int d = 0; d < 2; ++d)
    {
      // position of the tree of the leaf in the brick
      const double s = geo.size[c.tree][d];
      const double m = (geo.origin[c.tree][d] - b.lo[d]) / s;
      const int    t = int(std::lround(m));
      if (std::abs(m - t) > 1e-9 || t < 0 || t >= b.trees[d])
        throw std::runtime_error("radhydro: a leaf lies outside the coupling brick");
      const int64_t x0  = c.x[d], len = c.length();
      const int64_t off = int64_t(t) * (int64_t(1) << L);
      i0[d]             = (x0 >> sh) + off;
      i1[d]             = ((x0 + len - 1) >> sh) + off;
      const int64_t n = int64_t(b.trees[d]) * (int64_t(1) << L);
      if (i0[d] < 0 || i1[d] >= n)
        throw std::runtime_error("radhydro: a leaf lies outside the coupling grid");
    }
    // A leaf of level <= L is a union of whole coupling cells; a finer
    // leaf lies inside one coupling cell.
    const bool leaf_covers_cells = c.level <= L;
    for (int64_t j = i0[1]; j <= i1[1]; ++j)
      for (int64_t i = i0[0]; i <= i1[0]; ++i)
      {
        LeafOverlap o;
        o.cell   = grid.index(int(i), int(j));
        o.volume = leaf_covers_cells ? grid.volume(int(i), int(j)) : geo.volume(c, axisymmetric);
        out.push_back(o);
      }
  }
} // namespace radhydro

#endif
