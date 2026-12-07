/* ---------------------------------------------------------------------
 *
 * coupling/tree_map.h: the mapping between the fluid mesh and the spatial
 * part of the transport mesh.
 *
 * Both meshes are forests of the same hyperforest brick (same trees, same
 * box), so every leaf of either mesh is a descendant of, or equal to, a
 * leaf of any common refinement of the two. The mapping between them is
 * therefore a traversal of two trees of integer cells: no coordinates, no
 * tolerance, no interpolation. Two cells of the same tree either are
 * disjoint or one contains the other, so the intersection of a transport
 * spatial box with a fluid leaf is always one of the two boxes.
 *
 * The spatial part of a transport cell of a product connectivity
 * (spatial brick x angular brick) is the cell of the same level in the
 * spatial tree: hyperforest refines all dimensions of a cell together.
 *
 * Everything here is exact integer arithmetic on hyperforest cells plus
 * the (floating point) geometry of the brick, used only for the measures.
 *
 * ---------------------------------------------------------------------
 */
#ifndef coupling_tree_map_h
#define coupling_tree_map_h

#include <coupling/exchange.h>

#include <hyperforest/cell.h>
#include <hyperforest/connectivity.h>
#include <hyperforest/forest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace coupling
{
  // ------------------------------------------------------------ geometry
  // A box of the spatial brick, [lo, hi) in every direction.
  template <int SD>
  struct Box
  {
    std::array<double, SD> lo{};
    std::array<double, SD> hi{};
  };


  // The spatial brick shared by the two forests. Same trees, same box as
  // coupling::Brick, written for any number of spatial dimensions so that
  // the mapping also works for a three-dimensional spatial part.
  template <int SD>
  struct SpatialBrick
  {
    std::array<int, SD>    trees{};
    std::array<double, SD> lo{}, hi{};
    bool                   axisymmetric = false; // direction 0 is the radius

    int n_trees() const
    {
      int n = 1;
      for (int d = 0; d < SD; ++d)
        n *= trees[d];
      return n;
    }

    // The box of the cell c, a cell of the forest built on this brick.
    // Trees are numbered with direction 0 fastest, as in
    // hyperforest::Connectivity::brick. lo and hi are computed from the
    // integer coordinates of the cell, so neighbouring boxes share their
    // faces exactly.
    Box<SD> box(const hyperforest::Cell<SD> &c) const
    {
      Box<SD> b;
      int     t = c.tree;
      for (int d = 0; d < SD; ++d)
        {
          const int    i = t % trees[d];
          t /= trees[d];
          const double w = (hi[d] - lo[d]) / trees[d];
          const double s = double(c.x[d]) / double(hyperforest::root_len);
          const double e = s + double(c.length()) / double(hyperforest::root_len);
          b.lo[d]        = lo[d] + (i + s) * w;
          b.hi[d]        = lo[d] + (i + e) * w;
        }
      return b;
    }
  };


  // The contract's two-dimensional brick.
  inline SpatialBrick<2> spatial_brick(const Brick &b)
  {
    SpatialBrick<2> s;
    s.trees        = {{b.trees[0], b.trees[1]}};
    s.lo           = {{b.lo[0], b.lo[1]}};
    s.hi           = {{b.hi[0], b.hi[1]}};
    s.axisymmetric = b.axisymmetric;
    return s;
  }


  // The measure both solvers discretize with: dx dy, or r_c dr dz in the
  // axisymmetric case (no factor 2 pi), as coupling::Grid::volume().
  template <int SD>
  inline double volume(const SpatialBrick<SD> &br, const Box<SD> &b)
  {
    double v = 1.0;
    for (int d = 0; d < SD; ++d)
      v *= b.hi[d] - b.lo[d];
    if (br.axisymmetric)
      v *= 0.5 * (b.lo[0] + b.hi[0]);
    return v;
  }


  // Mean of the coordinate 0 over the box with that measure: the point at
  // which a function linear in r has to be sampled for its cell average to
  // be exact. In the axisymmetric case
  //   mean(r) = int r^2 dr / int r dr = (2/3) (r1^3 - r0^3) / (r1^2 - r0^2).
  template <int SD>
  inline double mean_r(const SpatialBrick<SD> &br, const Box<SD> &b)
  {
    if (!br.axisymmetric)
      return 0.5 * (b.lo[0] + b.hi[0]);
    const double r0 = b.lo[0], r1 = b.hi[0];
    return (r1 * r1 * r1 - r0 * r0 * r0) / (1.5 * (r1 * r1 - r0 * r0));
  }


  // ------------------------------------------------------- tree traversal
  // The spatial part of a transport cell: the cell of the same level in
  // the spatial tree of the product connectivity.
  template <int D, int SD>
  inline hyperforest::Cell<SD> spatial_cell(const hyperforest::Cell<D> &    c,
                                            const hyperforest::ProductIndex &index)
  {
    static_assert(D >= SD, "the transport cell must have SD spatial dimensions");
    hyperforest::Cell<SD> s;
    s.tree  = index.ta(c.tree);
    s.level = c.level;
    for (int d = 0; d < SD; ++d)
      s.x[d] = c.x[d];
    return s;
  }


  // The leaves of `leaves` (sorted along the space-filling curve, as every
  // hyperforest array is) whose point set meets the box `box`.
  //
  // Exact: the descendants of a cell form one interval of the Morton
  // curve, so the points of `box` are the interval
  // [box.first_descendant(), box.last_descendant()] and the leaves meeting
  // the box are exactly the leaves of that interval.
  template <int SD>
  inline void overlapping_leaves(const std::vector<hyperforest::Cell<SD>> &leaves,
                                 const hyperforest::Cell<SD> &            box,
                                 std::vector<std::int32_t> &              out)
  {
    out.clear();
    if (leaves.empty())
      return;
    const hyperforest::Cell<SD> first = box.first_descendant();
    const hyperforest::Cell<SD> last  = box.last_descendant();
    // the first leaf whose interval ends at or after `first` (the keys
    // last_descendant() are monotone along the sorted array)
    auto it = std::lower_bound(leaves.begin(), leaves.end(), first,
                               [](const hyperforest::Cell<SD> &a, const hyperforest::Cell<SD> &b) {
                                 return hyperforest::compare(a.last_descendant(), b) < 0;
                               });
    for (; it != leaves.end(); ++it)
      {
        if (hyperforest::compare(it->first_descendant(), last) > 0)
          break;
        out.push_back(std::int32_t(it - leaves.begin()));
      }
  }


  // The leaf of `leaves` containing the whole box (its ancestor or itself),
  // or -1 if the box is cut by the leaves of this array.
  template <int SD>
  inline std::int32_t containing_leaf(const std::vector<hyperforest::Cell<SD>> &leaves,
                                      const hyperforest::Cell<SD> &            box)
  {
    std::vector<std::int32_t> hit;
    overlapping_leaves<SD>(leaves, box, hit);
    for (const std::int32_t f : hit)
      if (leaves[f].contains(box))
        return f;
    return -1;
  }


  // -------------------------------------------------------------- overlap
  // One pair of the mapping: the transport spatial group (the set of
  // transport leaves with the same spatial box, one per direction) and
  // the fluid leaf it meets. `volume` is the measure of the intersection,
  // which is always the smaller of the two boxes.
  enum class Overlap : std::int8_t
  {
    transport_in_fluid, // the spatial box lies in the fluid leaf
    fluid_in_transport  // the fluid leaf lies in the spatial box
  };

  struct TreeOverlap
  {
    std::int64_t group  = 0; // global id of the transport spatial group
    std::int64_t leaf   = 0; // global id of the fluid leaf
    double       volume = 0; // measure of the intersection
    Overlap      kind   = Overlap::transport_in_fluid;
    std::int32_t trank  = 0; // rank owning the transport group
    std::int32_t frank  = 0; // rank owning the fluid leaf
  };
} // namespace coupling

#endif
