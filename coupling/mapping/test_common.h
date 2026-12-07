// Helpers shared by the tests of the coupling: two hyperforest forests on
// the same brick, refined independently and reproducibly (the refinement
// criterion depends on the cell only, never on the rank, so that the two
// global meshes are the same for every number of ranks).
#ifndef coupling_test_common_h
#define coupling_test_common_h

#include <coupling/exchange_mpi.h>

#include <hyperforest/forest.h>

#include <mpi.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace test
{
  static int rank     = 0;
  static int np       = 1;
  static int n_failed = 0;

  inline std::uint64_t mix(std::uint64_t h, std::uint64_t v)
  {
    h ^= v;
    h *= 1099511628211ull;
    h ^= h >> 29;
    return h;
  }

  // hash of a cell: partition independent
  template <int D>
  std::uint64_t cell_hash(const hyperforest::Cell<D> &c, const std::uint64_t salt)
  {
    std::uint64_t h = 1469598103934665603ull ^ salt;
    h               = mix(h, std::uint64_t(c.tree));
    h               = mix(h, std::uint64_t(c.level));
    for (int d = 0; d < D; ++d)
      h = mix(h, std::uint64_t(std::uint32_t(c.x[d])));
    return h;
  }

  // a reproducible random number in [0, 1) of a global index
  inline double rnd(const std::uint64_t id, const std::uint64_t salt)
  {
    return double(mix(1469598103934665603ull ^ salt, id) >> 11) / 9007199254740992.0;
  }

  // order independent checksum of the values attached to global indices
  inline std::uint64_t value_hash(const std::uint64_t id, const double *v, const int n)
  {
    std::uint64_t h = mix(1469598103934665603ull, id);
    for (int k = 0; k < n; ++k)
      {
        std::uint64_t b;
        std::memcpy(&b, v + k, sizeof(b));
        h = mix(h, b);
      }
    return h;
  }

  // The spatial centre of the cell, in the brick.
  template <int D, int SD>
  std::array<double, SD> centre(const hyperforest::Cell<D> &     c,
                                const coupling::SpatialBrick<SD> &brick,
                                const hyperforest::ProductIndex &index)
  {
    const coupling::Box<SD>    b = brick.box(coupling::spatial_cell<D, SD>(c, index));
    std::array<double, SD>     x{};
    for (int d = 0; d < SD; ++d)
      x[d] = 0.5 * (b.lo[d] + b.hi[d]);
    return x;
  }

  // Refine the forest `rounds` times.
  //   mode 0: hash of the whole cell. The leaves of different directions
  //           are refined independently, so the spatial boxes of the
  //           transport leaves overlap (a coarse box and its children in
  //           another direction).
  //   mode 1: hash of the spatial part of the cell only: the spatial boxes
  //           of the transport leaves always tile the space.
  //   mode 2: everything within a radius of a point (large level
  //           differences, hanging nodes); spatially coherent as mode 1.
  template <int D, int SD>
  void refine(hyperforest::Forest<D> &f, const coupling::SpatialBrick<SD> &brick,
              const hyperforest::ProductIndex &index, const int rounds, const int pct,
              const std::uint64_t salt, const bool balance, const int mode)
  {
    std::array<double, SD> p{}, r{};
    for (int d = 0; d < SD; ++d)
      {
        p[d] = brick.lo[d] + 0.31 * (brick.hi[d] - brick.lo[d]);
        r[d] = 0.18 * (brick.hi[d] - brick.lo[d]);
      }
    for (int k = 0; k < rounds; ++k)
      {
        const auto &             cells = f.local_cells();
        std::vector<std::int8_t> flags(cells.size(), 0);
        for (std::size_t i = 0; i < cells.size(); ++i)
          {
            bool mark = false;
            if (mode == 2)
              {
                const auto x  = centre<D, SD>(cells[i], brick, index);
                double     d2 = 0;
                for (int d = 0; d < SD; ++d)
                  d2 += (x[d] - p[d]) * (x[d] - p[d]) / (r[d] * r[d]);
                mark = d2 < 1.0;
              }
            else if (mode == 1)
              mark = cell_hash<SD>(coupling::spatial_cell<D, SD>(cells[i], index),
                                   salt + std::uint64_t(k)) %
                       100 <
                     std::uint64_t(pct);
            else
              mark = cell_hash<D>(cells[i], salt + std::uint64_t(k)) % 100 <
                     std::uint64_t(pct);
            flags[i] = mark ? 1 : 0;
          }
        f.adapt(flags);
        if (balance)
          f.balance();
      }
  }

  // the smallest local leaf index of every group
  template <int D, int SD>
  std::vector<std::int32_t> first_leaf_of_group(const coupling::Exchange<D, SD> &ex,
                                               const std::int32_t               nt)
  {
    std::vector<std::int32_t> first(ex.n_groups(), -1);
    for (std::int32_t t = nt - 1; t >= 0; --t)
      first[ex.group_of_leaf(t)] = t;
    return first;
  }

  // Two forests on the same brick: the fluid one (D = SD) and the transport
  // one (D = SD + angles), refined independently.
  template <int D, int SD>
  struct Problem
  {
    coupling::SpatialBrick<SD>                            brick;
    hyperforest::ProductIndex                            index;
    std::shared_ptr<const hyperforest::Connectivity<SD>> cf;
    std::shared_ptr<const hyperforest::Connectivity<D>>  ct;
    std::unique_ptr<hyperforest::Forest<SD>>             fluid;
    std::unique_ptr<hyperforest::Forest<D>>              transport;

    Problem(const coupling::SpatialBrick<SD> &brick_, const std::array<int, D - SD> &n_ang,
            const std::array<bool, D - SD> &periodic, const int lf, const int lt, const int rf,
            const int rt, const int pct, const bool balance, const int mode)
      : brick(brick_)
    {
      std::array<bool, SD> per{};
      per.fill(false);
      cf = std::make_shared<const hyperforest::Connectivity<SD>>(
        hyperforest::Connectivity<SD>::brick(brick.trees, per));
      hyperforest::ProductIndex fi; // the fluid forest is the brick itself
      fi.nA      = brick.n_trees();
      fi.nB      = 1;
      fi.b_major = false;

      const auto ca = hyperforest::Connectivity<D - SD>::brick(n_ang, periodic);
      ct = std::make_shared<const hyperforest::Connectivity<D>>(
        hyperforest::product<SD, D - SD>(*cf, ca, true, &index));

      fluid     = std::make_unique<hyperforest::Forest<SD>>(MPI_COMM_WORLD, cf, lf);
      transport = std::make_unique<hyperforest::Forest<D>>(MPI_COMM_WORLD, ct, lt);
      refine<SD, SD>(*fluid, brick, fi, rf, pct, 11, balance, mode);
      refine<D, SD>(*transport, brick, index, rt, pct, 29, balance, mode);
    }
  };
} // namespace test

#endif
