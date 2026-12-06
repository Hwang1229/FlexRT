// ---------------------------------------------------------------------
//
// test_phase_space3.cc: the tests of the three-factor phase space
// (examples/phase_space/phase_space3.h)
//
//  - the tree numbering of the product (X x S) x N and the round trip of
//    the factors of a tree,
//  - the face numbering: the spatial faces f < 2 dx, the angular faces
//    2 dx <= f < 2 dx + 2 ds and the frequency faces f >= 2 dx + 2 ds;
//    the neighbour of every tree face against a brute force
//    determination of the brick neighbours and of the coarse mesh
//    neighbours,
//  - the boundary ids: the library does not offset the ids of the B
//    factor of a product (hyperforest/connectivity.h:299), so the
//    angular ids lie in [0, 2 ds) and the frequency ids in [0, 2 dn) and
//    they share the value space with the deal.II ids of the spatial
//    faces. This is a known limitation of the frozen library (fixing it
//    means changing the header); the factors have to be told apart by
//    the face number. The current behaviour is pinned here.
//  - the face neighbours of the leaves of a forest against the same
//    brute force determination, the physical points of the shared faces,
//  - the boxes of the angular and of the frequency factor: they tile
//    their domains,
//  - the basis against the tensor product of FE_DGQ,
//  - the transfer (refinement: interpolation, coarsening: L2 projection)
//    and the hp transfer (mixed degrees): exact.
//
// ---------------------------------------------------------------------
#include "phase_space3.h"

#include <deal.II/base/mpi.h>
#include <deal.II/base/numbers.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/grid/grid_generator.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace hyperforest;

namespace
{
  int rank = 0, n_failed = 0;

#define CHECK(cond, msg)                                                                    \
  do                                                                                        \
  {                                                                                         \
    if (!(cond))                                                                            \
    {                                                                                       \
      if (++n_failed < 20)                                                                  \
        std::cerr << "FAILED (rank " << rank << "): " << msg << " [" #cond "]" << std::endl; \
    }                                                                                       \
  } while (0)

  // The tolerance of the transfer tests. The round-off of the L2
  // projection grows with the dimension: the entries of the inverse of
  // the reference mass matrix grow like 6^D and the projection sums 4^D
  // contributions, so the tolerance is scaled with the dimension (the
  // tolerance of D = 4 is the 1e-12 of the 2D x 2D case, see
  // hyperforest/tests/test_dealii.cc:519).
  inline double
  transfer_tol(const int D)
  {
    return 1e-12 * std::pow(12.0, D - 4);
  }

  // ------------------------------------------------------------------
  // the neighbour of the tree t of a brick with n[d] cells along the axis
  // d (the tree index is sum_d i_d prod_{e<d} n_e, the dimension 0
  // fastest) across the face f = 2 d + s (s = 0: the lower side, s = 1:
  // the upper side): the neighbour tree and the face of the neighbour.
  // false if the face is on the boundary of the domain.
  // ------------------------------------------------------------------
  template <std::size_t dim>
  bool brick_neighbor(const std::array<int, dim> &n, const std::array<bool, dim> &periodic, const int t,
                      const int f, int &t_nb, int &f_nb)
  {
    const int d = f / 2, s = f & 1;
    int       stride = 1;
    for (int e = 0; e < d; ++e)
      stride *= n[e];
    const int i = (t / stride) % n[d];
    int       j = s ? i + 1 : i - 1;
    if (j < 0 || j >= n[d])
    {
      if (!periodic[d])
        return false;
      j = (j + n[d]) % n[d];
    }
    t_nb = t + (j - i) * stride;
    f_nb = f ^ 1;
    return true;
  }

  // the active cells of the triangulation (the index in the vector is
  // the active index of the cell)
  template <int dx>
  std::vector<typename dealii::Triangulation<dx>::active_cell_iterator>
  active_cells(dealii::Triangulation<dx> &tria)
  {
    std::vector<typename dealii::Triangulation<dx>::active_cell_iterator> c;
    for (auto cell = tria.begin_active(0); cell != tria.end_active(0); ++cell)
      c.push_back(cell);
    return c;
  }

  // the number of trees of a brick
  template <std::size_t dim>
  int
  brick_trees(const std::array<int, dim> &n)
  {
    int t = 1;
    for (int d = 0; d < dim; ++d)
      t *= n[d];
    return t;
  }

  // ------------------------------------------------------------------
  // the physical coordinates (x, s, nu) of the reference point xi of the
  // leaf c
  // ------------------------------------------------------------------
  template <int dx, int ds, int dn>
  std::array<double, dx + ds + dn> physical(const hf3::PhaseSpace3<dx, ds, dn> &ps,
                                            const Cell<dx + ds + dn> &c, const double *xi)
  {
    constexpr int         D = dx + ds + dn;
    std::array<double, D> r;
    dealii::Point<dx>     zeta;
    const double          h = double(c.length()) / root_len;
    for (int d = 0; d < dx; ++d)
      zeta[d] = double(c.x[d]) / root_len + h * xi[d];
    const dealii::Point<dx> x = ps.space.map(ps.tree_x(c.tree), zeta);
    for (int d = 0; d < dx; ++d)
      r[d] = x[d];
    std::array<double, ds> alo, ahi;
    ps.angular_box(c, alo, ahi);
    for (int d = 0; d < ds; ++d)
      r[dx + d] = alo[d] + xi[dx + d] * (ahi[d] - alo[d]);
    std::array<double, dn> nlo, nhi;
    ps.nu_box(c, nlo, nhi);
    for (int d = 0; d < dn; ++d)
      r[dx + ds + d] = nlo[d] + xi[dx + ds + d] * (nhi[d] - nlo[d]);
    return r;
  }

  // ------------------------------------------------------------------
  // a polynomial of the physical coordinates: of degree px in the
  // spatial variables, ps in the angular ones and pn in the frequency
  // ones (a product of univariate polynomials, one per variable)
  // ------------------------------------------------------------------
  struct Poly
  {
    unsigned int px = 1, ps = 1, pn = 1;

    template <int dx, int ds, int dn>
    double value(const double *p) const
    {
      double v = 1.0;
      for (int d = 0; d < dx; ++d)
        v *= upoly(px, p[d], d);
      for (int d = 0; d < ds; ++d)
        v *= upoly(ps, p[dx + d], 3 + d);
      for (int d = 0; d < dn; ++d)
        v *= upoly(pn, p[dx + ds + d], 7 + d);
      return v;
    }
    // the univariate polynomial of degree p with fixed coefficients
    static double upoly(const unsigned int p, const double t, const int k)
    {
      static const double a[3] = {1.0, 0.31, -0.17};
      double              s = 0.0, tp = 1.0;
      for (unsigned int i = 0; i <= std::min<unsigned int>(p, 2); ++i)
      {
        s += a[(i + k) % 3] * tp;
        tp *= t;
      }
      return s;
    }
  };

  // the coefficients with which the polynomial is exactly represented on
  // the leaf c (the polynomial of the physical coordinates is a
  // polynomial of the same degree in the reference coordinates of the
  // leaf, since the cells are axis parallel)
  template <int dx, int ds, int dn>
  void exact_coefs(const hf3::PhaseSpace3<dx, ds, dn> &ps, const hf3::TensorDG3<dx, ds, dn> &fe,
                   const Cell<dx + ds + dn> &c, const Poly &poly, double *coef)
  {
    constexpr int D = dx + ds + dn;
    for (unsigned int ix = 0; ix < fe.nX; ++ix)
      for (unsigned int is = 0; is < fe.nS; ++is)
        for (unsigned int in = 0; in < fe.nN; ++in)
        {
          double xi[D];
          fe.X.node(ix, xi);
          fe.S.node(is, xi + dx);
          fe.N.node(in, xi + dx + ds);
          const auto p = physical(ps, c, xi);
          coef[(ix * fe.nS + is) * fe.nN + in] = poly.value<dx, ds, dn>(p.data());
        }
  }

  // ------------------------------------------------------------------
  // the topology of the trees: the numbering, the faces, the ids
  // ------------------------------------------------------------------
  template <int dx, int ds, int dn>
  void test_topology(dealii::Triangulation<dx> &tria, const hf3::PhaseSpace3<dx, ds, dn> &ps,
                     const std::array<int, ds> &n_ang, const std::array<bool, ds> &ang_periodic,
                     const std::array<int, dn> &n_nu, const std::string &name)
  {
    constexpr int D = dx + ds + dn;
    using PS        = hf3::PhaseSpace3<dx, ds, dn>;
    const int       n_x = tria.n_cells(0);
    const int       n_s = brick_trees(n_ang);
    const int       n_n = brick_trees(n_nu);
    const auto &    conn = *ps.connectivity;
    const auto      cells = active_cells(tria);

    CHECK(conn.n_trees() == n_x * n_s * n_n,
          name << ": " << conn.n_trees() << " trees, expected " << n_x * n_s * n_n);
    CHECK(ps.index_xs.nA == n_x && ps.index_xs.nB == n_s, name << ": the sizes of the X x S index");
    CHECK(ps.index_n.nA == n_x * n_s && ps.index_n.nB == n_n, name << ": the sizes of the (X x S) x N index");

    // the factors of every tree and the round trip of the tree index
    std::vector<int> seen(conn.n_trees(), 0);
    for (int t = 0; t < conn.n_trees(); ++t)
    {
      const int tx = ps.tree_x(t), ts = ps.tree_s(t), tn = ps.tree_n(t);
      CHECK(tx >= 0 && tx < n_x, name << ": the spatial tree " << tx << " is out of range");
      CHECK(ts >= 0 && ts < n_s, name << ": the angular tree " << ts << " is out of range");
      CHECK(tn >= 0 && tn < n_n, name << ": the frequency tree " << tn << " is out of range");
      CHECK(ps.index_xs.tree(tx, ts) == ps.tree_xs(t), name << ": the tree index round trip of X x S");
      CHECK(ps.index_n.tree(ps.tree_xs(t), tn) == t, name << ": the tree index round trip");
      ++seen[ps.index_n.tree(ps.index_xs.tree(tx, ts), tn)];
    }
    for (int t = 0; t < conn.n_trees(); ++t)
      CHECK(seen[t] == 1, name << ": the tree " << t << " is reached " << seen[t] << " times");

    // the face numbering and the neighbours of the faces
    int n_s_boundary = 0, n_n_boundary = 0;
    for (int t = 0; t < conn.n_trees(); ++t)
    {
      const int tx = ps.tree_x(t), ts = ps.tree_s(t), tn = ps.tree_n(t);
      for (int f = 0; f < 2 * D; ++f)
      {
        const auto &tf = conn.neighbor(t, f);
        const int   factor = PS::face_factor(f);
        const int   axis   = PS::face_axis(f);
        CHECK(axis >= 0 && axis < (factor == 0 ? dx : (factor == 1 ? ds : dn)),
              name << ": the face axis is out of range");
        if (tf.tree < 0)
        {
          // The boundary ids of the library: the B factor of a product
          // keeps the (unoffset) id of B, see
          // hyperforest/connectivity.h:299. The angular ids are the face
          // numbers of the angular brick ([0, 2 ds)), the frequency ids
          // those of the frequency brick ([0, 2 dn)); they share the
          // value space with the deal.II ids of the spatial faces, so
          // the factors cannot be told apart by the id. Known
          // limitation of the frozen library, pinned here.
          if (factor == 1)
          {
            const int id = conn.boundary_id(t, f);
            CHECK(id >= 0 && id < 2 * ds,
                  name << ": the angular boundary id " << id << " is not in [0, 2 ds)");
            ++n_s_boundary;
          }
          else if (factor == 2)
          {
            const int id = conn.boundary_id(t, f);
            CHECK(id >= 0 && id < 2 * dn,
                  name << ": the frequency boundary id " << id << " is not in [0, 2 dn)");
            ++n_n_boundary;
          }
          continue;
        }
        CHECK(PS::face_factor(tf.face) == factor,
              name << ": the neighbour across the face " << f << " is glued to a face of another factor");
        if (factor == 0)
        {
          // the spatial neighbour: the neighbour of the coarse cell
          const auto &cell = cells[tx];
          CHECK(!cell->at_boundary(f),
                name << ": the coarse cell " << tx << " has a neighbour across the face " << f);
          const auto nb = cell->neighbor(f);
          CHECK(ps.tree_x(tf.tree) == nb->index(), name << ": the spatial neighbour is the wrong coarse cell");
          CHECK(tf.face == cell->neighbor_face_no(f), name << ": the spatial face is glued to the wrong face");
          CHECK(ps.tree_s(tf.tree) == ts && ps.tree_n(tf.tree) == tn,
                name << ": the spatial neighbour changes the angular or the frequency tree");
          // the other factors are not moved
          for (int d = dx; d < D; ++d)
            CHECK(tf.perm[d] == d && tf.flip[d] == 0, name << ": the spatial face moves the axis " << d);
          // the physical centre of the face is the same on both sides
          dealii::Point<dx> z1, z2;
          for (int d = 0; d < dx; ++d)
          {
            z1[d] = 0.5;
            z2[d] = 0.5;
          }
          z1[f / 2]       = f & 1;
          z2[tf.face / 2] = tf.face & 1;
          const auto x1 = ps.space.map(tx, z1);
          const auto x2 = ps.space.map(nb->index(), z2);
          for (int d = 0; d < dx; ++d)
            CHECK(std::abs(x1[d] - x2[d]) < 1e-12, name << ": the spatial face does not match physically");
        }
        else if (factor == 1)
        {
          int       ts_nb = -1, f_nb = -1;
          const bool ok = brick_neighbor(n_ang, ang_periodic, ts, f - 2 * dx, ts_nb, f_nb);
          CHECK(ok, name << ": the angular face " << f << " of the tree " << t << " has no neighbour in the brick");
          CHECK(ps.tree_s(tf.tree) == ts_nb, name << ": the angular neighbour is not in the adjacent box");
          CHECK(tf.face == 2 * dx + f_nb, name << ": the angular face is glued to the wrong face");
          CHECK(ps.tree_x(tf.tree) == tx && ps.tree_n(tf.tree) == tn,
                name << ": the angular neighbour changes the spatial or the frequency tree");
          for (int d = 0; d < dx; ++d)
            CHECK(tf.perm[d] == d && tf.flip[d] == 0, name << ": the angular face moves the spatial axis " << d);
          for (int d = dx + ds; d < D; ++d)
            CHECK(tf.perm[d] == d && tf.flip[d] == 0, name << ": the angular face moves the frequency axis " << d);
        }
        else
        {
          std::array<bool, dn> no_periodic;
          no_periodic.fill(false);
          int       tn_nb = -1, f_nb = -1;
          const bool ok = brick_neighbor(n_nu, no_periodic, tn, f - 2 * dx - 2 * ds, tn_nb, f_nb);
          CHECK(ok,
                name << ": the frequency face " << f << " of the tree " << t << " has no neighbour in the brick");
          CHECK(ps.tree_n(tf.tree) == tn_nb, name << ": the frequency neighbour is not in the adjacent box");
          CHECK(tf.face == 2 * dx + 2 * ds + f_nb, name << ": the frequency face is glued to the wrong face");
          CHECK(ps.tree_x(tf.tree) == tx && ps.tree_s(tf.tree) == ts,
                name << ": the frequency neighbour changes the spatial or the angular tree");
          for (int d = 0; d < dx + ds; ++d)
            CHECK(tf.perm[d] == d && tf.flip[d] == 0, name << ": the frequency face moves the axis " << d);
        }
      }
    }
    if (rank == 0)
      std::cout << "  " << name << ": " << conn.n_trees() << " trees (" << n_x << " spatial x " << n_s
                << " angular x " << n_n << " frequency), " << n_s_boundary << " angular and " << n_n_boundary
                << " frequency boundary faces" << std::endl;
  }

  // ------------------------------------------------------------------
  // the face neighbours of the leaves of a forest
  // ------------------------------------------------------------------
  template <int dx, int ds, int dn>
  void test_leaves(dealii::Triangulation<dx> &tria, const hf3::PhaseSpace3<dx, ds, dn> &ps,
                   const std::array<int, ds> &n_ang, const std::array<int, dn> &n_nu, const int level,
                   const std::string &name, MPI_Comm comm)
  {
    constexpr int D = dx + ds + dn;
    using PS        = hf3::PhaseSpace3<dx, ds, dn>;
    Forest<D>       forest(comm, ps.connectivity, level);
    forest.build_ghost_layer();
    const auto      cells = active_cells(tria);

    std::array<bool, dn> no_periodic;
    no_periodic.fill(false);

    double                       max_err = 0;
    int64_t                      n_pairs = 0, n_boundary = 0, n_nu_faces = 0;
    std::vector<FaceNeighbor<D>> nbs;
    for (int32_t i = 0; i < forest.n_local(); ++i)
    {
      const Cell<D> &c = forest.local_cell(i);
      for (int f = 0; f < 2 * D; ++f)
      {
        forest.face_neighbors(i, f, nbs);
        const bool at_bnd = c.touches_root_face(f) && ps.connectivity->neighbor(c.tree, f).tree < 0;
        if (at_bnd)
        {
          CHECK(nbs.empty(), name << ": a neighbour across the boundary face " << f);
          ++n_boundary;
          continue;
        }
        CHECK(nbs.size() == 1, name << ": " << nbs.size() << " neighbours across the face " << f);
        if (nbs.size() != 1)
          continue;
        const auto &nb = nbs[0];
        const Cell<D> &g = nb.ghost ? forest.ghost_cells()[nb.index] : forest.local_cell(nb.index);
        CHECK(g.level == c.level, name << ": the neighbour has another level");
        const int     factor = PS::face_factor(f);
        const int     axis   = PS::face_axis(f);
        const int32_t h      = c.length();
        if (factor == 2)
        {
          // the neighbour lies in the adjacent frequency box and the
          // (x, s) coordinates are unchanged
          ++n_nu_faces;
          int32_t expected = 0;
          if (c.touches_root_face(f))
          {
            // across the boundary of the tree: the neighbour lies in the
            // adjacent frequency box
            int       tn_nb = -1, f_nb = -1;
            const bool ok =
              brick_neighbor(n_nu, no_periodic, ps.tree_n(c.tree), f - 2 * dx - 2 * ds, tn_nb, f_nb);
            CHECK(ok, name << ": the frequency face " << f << " has no neighbour in the brick");
            CHECK(ps.tree_n(g.tree) == tn_nb, name << ": the frequency neighbour is not in the adjacent box");
            expected = root_len - h - c.x[dx + ds + axis];
          }
          else
          {
            // inside the tree: the neighbour lies in the same box
            CHECK(ps.tree_n(g.tree) == ps.tree_n(c.tree),
                  name << ": the frequency neighbour changed the frequency tree");
            expected = c.x[dx + ds + axis] + ((f & 1) ? h : -h);
          }
          CHECK(ps.tree_x(g.tree) == ps.tree_x(c.tree),
                name << ": the frequency neighbour changes the spatial tree");
          CHECK(ps.tree_s(g.tree) == ps.tree_s(c.tree),
                name << ": the frequency neighbour changes the angular tree");
          for (int d = 0; d < dx + ds; ++d)
            CHECK(g.x[d] == c.x[d], name << ": the (x, s) coordinates of the frequency neighbour changed");
          CHECK(g.x[dx + ds + axis] == expected, name << ": the frequency coordinate of the neighbour is wrong");
        }
        else if (factor == 1)
        {
          std::array<bool, ds> no_periodic_s;
          no_periodic_s.fill(false);
          int32_t expected = 0;
          if (c.touches_root_face(f))
          {
            // across the boundary of the tree: the neighbour lies in the
            // adjacent angular box
            int       ts_nb = -1, f_nb = -1;
            const bool ok =
              brick_neighbor(n_ang, no_periodic_s, ps.tree_s(c.tree), f - 2 * dx, ts_nb, f_nb);
            CHECK(ok, name << ": the angular face " << f << " has no neighbour in the brick");
            CHECK(ps.tree_s(g.tree) == ts_nb, name << ": the angular neighbour is not in the adjacent box");
            expected = root_len - h - c.x[dx + axis];
          }
          else
          {
            // inside the tree: the neighbour lies in the same box
            CHECK(ps.tree_s(g.tree) == ps.tree_s(c.tree),
                  name << ": the angular neighbour changed the angular tree");
            expected = c.x[dx + axis] + ((f & 1) ? h : -h);
          }
          CHECK(ps.tree_x(g.tree) == ps.tree_x(c.tree),
                name << ": the angular neighbour changes the spatial tree");
          CHECK(ps.tree_n(g.tree) == ps.tree_n(c.tree),
                name << ": the angular neighbour changes the frequency tree");
          for (int d = 0; d < dx; ++d)
            CHECK(g.x[d] == c.x[d], name << ": the spatial coordinates of the angular neighbour changed");
          CHECK(g.x[dx + axis] == expected, name << ": the angular coordinate of the neighbour is wrong");
        }
        else
        {
          // the spatial neighbour: the neighbouring coarse cell
          const auto &cell = cells[ps.tree_x(c.tree)];
          if (c.touches_root_face(f))
          {
            const auto nb_cell = cell->neighbor(f);
            CHECK(ps.tree_x(g.tree) == nb_cell->index(),
                  name << ": the spatial neighbour is not the neighbouring coarse cell");
          }
          else
            CHECK(ps.tree_x(g.tree) == ps.tree_x(c.tree),
                  name << ": the spatial neighbour changed the coarse cell");
          CHECK(ps.tree_s(g.tree) == ps.tree_s(c.tree),
                name << ": the spatial neighbour changes the angular tree");
          CHECK(ps.tree_n(g.tree) == ps.tree_n(c.tree),
                name << ": the spatial neighbour changes the frequency tree");
        }
        // the physical points of the shared face
        for (int k = 0; k < 3; ++k)
        {
          std::array<double, D> xi;
          for (int d = 0; d < D; ++d)
            xi[d] = nb.lo[d] + (0.17 + 0.31 * k + 0.07 * d) * (nb.hi[d] - nb.lo[d]);
          xi[f / 2] = f & 1;
          const auto xn = nb.map(xi);
          const auto pc = physical(ps, c, xi.data()), pg = physical(ps, g, xn.data());
          for (int d = 0; d < D; ++d)
            max_err = std::max(max_err, std::abs(pc[d] - pg[d]));
        }
        ++n_pairs;
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, &max_err, 1, MPI_DOUBLE, MPI_MAX, comm);
    int64_t tot = n_pairs;
    MPI_Allreduce(MPI_IN_PLACE, &tot, 1, MPI_INT64_T, MPI_SUM, comm);
    int64_t nb_tot = n_boundary;
    MPI_Allreduce(MPI_IN_PLACE, &nb_tot, 1, MPI_INT64_T, MPI_SUM, comm);
    int64_t nf_tot = n_nu_faces;
    MPI_Allreduce(MPI_IN_PLACE, &nf_tot, 1, MPI_INT64_T, MPI_SUM, comm);
    CHECK(max_err < 1e-12, name << ": the points of the shared faces differ by " << max_err);
    if (rank == 0)
      std::cout << "  " << name << ": level " << level << ", " << forest.n_global() << " leaves, " << tot
                << " face pairs (" << nf_tot << " across the frequency faces), " << nb_tot
                << " boundary faces, max point mismatch " << max_err << std::endl;
  }

  // ------------------------------------------------------------------
  // the boxes of the angular and of the frequency factor tile their
  // domains
  // ------------------------------------------------------------------
  // The boxes tile the domain [dlo, dhi]: every box lies in the
  // domain, the volumes add up, no two boxes overlap and every face of a
  // box that is not on the boundary of the domain is shared with another
  // box (the union is connected and its boundary is the boundary of the
  // domain).
  template <std::size_t dim>
  void check_tiling(const std::vector<std::array<double, dim>> &lo,
                    const std::vector<std::array<double, dim>> &hi, const std::array<double, dim> &dlo,
                    const std::array<double, dim> &dhi, const std::string &name)
  {
    const double eps = 1e-12;
    const size_t n  = lo.size();
    for (size_t i = 0; i < n; ++i)
      for (int d = 0; d < dim; ++d)
        CHECK(lo[i][d] >= dlo[d] - eps && hi[i][d] <= dhi[d] + eps && hi[i][d] > lo[i][d],
              name << ": the box " << i << " is not inside the domain");
    // the volumes add up
    double dvol = 1.0;
    for (int d = 0; d < dim; ++d)
      dvol *= dhi[d] - dlo[d];
    double vol = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
      double v = 1.0;
      for (int d = 0; d < dim; ++d)
        v *= hi[i][d] - lo[i][d];
      vol += v;
    }
    CHECK(std::abs(vol - dvol) <= 1e-12 * std::max(1.0, dvol),
          name << ": the volumes " << vol << " and " << dvol << " do not add up");
    // no two boxes overlap
    int n_overlap = 0;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j)
      {
        bool overlap = true;
        for (int d = 0; d < dim; ++d)
          overlap = overlap && lo[i][d] < hi[j][d] - eps && lo[j][d] < hi[i][d] - eps;
        n_overlap += overlap ? 1 : 0;
      }
    CHECK(n_overlap == 0, name << ": " << n_overlap << " pairs of boxes overlap");
    // continuity: every face of a box that is not on the boundary of the
    // domain is shared with another box
    int n_open = 0;
    for (size_t i = 0; i < n; ++i)
      for (int d = 0; d < dim; ++d)
        for (int s = 0; s < 2; ++s)
        {
          const double x = s ? hi[i][d] : lo[i][d];
          if (std::abs(x - (s ? dhi[d] : dlo[d])) <= eps)
            continue; // on the boundary of the domain
          bool neighbour = false;
          for (size_t j = 0; j < n && !neighbour; ++j)
          {
            if (j == i)
              continue;
            if (std::abs((s ? lo[j][d] : hi[j][d]) - x) > eps)
              continue; // not the same face
            bool same = true;
            for (int e = 0; e < dim; ++e)
              if (e != d)
                same = same && std::abs(lo[j][e] - lo[i][e]) <= eps &&
                       std::abs(hi[j][e] - hi[i][e]) <= eps;
            neighbour = same;
          }
          n_open += neighbour ? 0 : 1;
        }
    CHECK(n_open == 0, name << ": " << n_open << " faces of the boxes are not shared with another box");
  }

  template <int dx, int ds, int dn>
  void test_boxes(const hf3::PhaseSpace3<dx, ds, dn> &ps, const std::array<int, ds> &n_ang,
                  const std::array<int, dn> &n_nu, const int level, const std::string &name)
  {
    constexpr int D = dx + ds + dn;
    const int       n_s = brick_trees(n_ang), n_n = brick_trees(n_nu);

    // the angular boxes: every angular tree, its leaves at the level
    std::vector<std::array<double, ds>> alo, ahi;
    for (int tb = 0; tb < n_s; ++tb)
      for (uint64_t m = 0; m < (1ull << (ds * level)); ++m)
      {
        const Cell<ds> a = cell_from_morton<ds>(tb, level, m);
        Cell<D>         c;
        c.tree  = ps.index_n.tree(ps.index_xs.tree(0, tb), 0);
        c.level = level;
        for (int d = 0; d < ds; ++d)
          c.x[dx + d] = a.x[d];
        std::array<double, ds> lo, hi;
        ps.angular_box(c, lo, hi);
        alo.push_back(lo);
        ahi.push_back(hi);
      }
    check_tiling(alo, ahi, ps.ang_lo, ps.ang_hi, name + " angular");

    // the frequency boxes
    std::vector<std::array<double, dn>> nlo, nhi;
    for (int tn = 0; tn < n_n; ++tn)
      for (uint64_t m = 0; m < (1ull << (dn * level)); ++m)
      {
        const Cell<dn> a = cell_from_morton<dn>(tn, level, m);
        Cell<D>         c;
        c.tree  = ps.index_n.tree(ps.index_xs.tree(0, 0), tn);
        c.level = level;
        for (int d = 0; d < dn; ++d)
          c.x[dx + ds + d] = a.x[d];
        std::array<double, dn> lo, hi;
        ps.nu_box(c, lo, hi);
        nlo.push_back(lo);
        nhi.push_back(hi);
      }
    check_tiling(nlo, nhi, ps.nu_lo, ps.nu_hi, name + " frequency");
  }

  // ------------------------------------------------------------------
  // the basis against the tensor product of FE_DGQ
  // ------------------------------------------------------------------
  template <int dx, int ds, int dn>
  void test_basis(const unsigned int px, const unsigned int ps, const unsigned int pn,
                  const std::string &name)
  {
    constexpr int D = dx + ds + dn;
    hf3::TensorDG3<dx, ds, dn> fe(px, ps, pn);
    dealii::FE_DGQ<dx>           fx(px);
    dealii::FE_DGQ<ds>           fs(ps);
    dealii::FE_DGQ<dn>           fn(pn);
    CHECK(fe.nX == fx.n_dofs_per_cell() && fe.nS == fs.n_dofs_per_cell() &&
            fe.nN == fn.n_dofs_per_cell(),
          name << ": the numbers of dofs differ from FE_DGQ");
    CHECK(fe.n == fe.nX * fe.nS * fe.nN, name << ": the number of dofs is not the product");

    // the nodes: the node of a basis function is the point where the
    // shape function of FE_DGQ takes the value one (the reference cell
    // of FE_DGQ is the unit cell [0,1]^dim)
    double node_err = 0;
    for (unsigned int ix = 0; ix < fe.nX; ++ix)
    {
      double xi[dx];
      fe.X.node(ix, xi);
      dealii::Point<dx> qx;
      for (int d = 0; d < dx; ++d)
        qx[d] = xi[d];
      for (unsigned int j = 0; j < fe.nX; ++j)
        node_err = std::max(node_err, std::abs(fx.shape_value(j, qx) - (j == ix ? 1.0 : 0.0)));
    }
    CHECK(node_err < 1e-12, name << ": the spatial nodes differ from FE_DGQ by " << node_err);

    // the values
    std::mt19937                           gen(12345);
    std::uniform_real_distribution<double> dis(0.0, 1.0);
    double                                 max_err = 0;
    for (int trial = 0; trial < 5; ++trial)
    {
      double xi[D];
      for (int d = 0; d < D; ++d)
        xi[d] = dis(gen);
      dealii::Point<dx> qx;
      dealii::Point<ds> qs;
      dealii::Point<dn> qn;
      for (int d = 0; d < dx; ++d)
        qx[d] = xi[d];
      for (int d = 0; d < ds; ++d)
        qs[d] = xi[dx + d];
      for (int d = 0; d < dn; ++d)
        qn[d] = xi[dx + ds + d];
      for (unsigned int ix = 0; ix < fe.nX; ++ix)
        for (unsigned int is = 0; is < fe.nS; ++is)
          for (unsigned int in = 0; in < fe.nN; ++in)
          {
            std::vector<double> c(fe.n, 0.0);
            c[(ix * fe.nS + is) * fe.nN + in] = 1.0;
            const double u = fe.value(c.data(), xi);
            const double v = fx.shape_value(ix, qx) * fs.shape_value(is, qs) * fn.shape_value(in, qn);
            max_err        = std::max(max_err, std::abs(u - v));
          }
    }
    CHECK(max_err < 1e-13, name << ": the basis differs from FE_DGQ by " << max_err);
    if (rank == 0)
      std::cout << "  " << name << ": the basis differs from FE_DGQ by " << max_err << std::endl;
  }

  // ------------------------------------------------------------------
  // the transfer: the refinement (interpolation) and the coarsening
  // (L2 projection) of a polynomial of the discrete space
  // ------------------------------------------------------------------
  template <int dx, int ds, int dn>
  void test_transfer(const hf3::PhaseSpace3<dx, ds, dn> &ps, const unsigned int px, const unsigned int ps_,
                     const unsigned int pn, const std::string &name, MPI_Comm comm)
  {
    constexpr int D = dx + ds + dn;
    using FE        = hf3::TensorDG3<dx, ds, dn>;
    const FE        fe(px, ps_, pn);
    const Poly      poly{px, ps_, pn};
    const double    tol = transfer_tol(D);

    // --- the refinement: every second leaf is refined
    {
      Forest<D>                   forest(comm, ps.connectivity, 1);
      const std::vector<Cell<D>> before = forest.local_cells();
      std::vector<double>         old_data(before.size() * fe.n);
      for (size_t i = 0; i < before.size(); ++i)
        exact_coefs(ps, fe, before[i], poly, &old_data[i * fe.n]);

      // every second leaf is refined (a hash of the cell, so that the
      // choice does not depend on the partition)
      std::vector<int8_t> flags(forest.n_local(), 0);
      for (int32_t i = 0; i < forest.n_local(); ++i)
      {
        const Cell<D> &c = forest.local_cell(i);
        uint64_t       h = 1469598103934665603ull;
        for (int d = 0; d < D; ++d)
          h = (h ^ uint32_t(c.x[d])) * 1099511628211ull;
        h = (h ^ uint32_t(c.tree)) * 1099511628211ull;
        flags[i] = (h >> 20) % 100 < 50 ? 1 : 0;
      }
      forest.adapt(flags);
      const std::vector<Cell<D>>      after = forest.local_cells();
      const std::vector<CellRelation> rel   = Forest<D>::relation(before, after);
      std::vector<double>              new_data(after.size() * fe.n);
      int                              n_refined = 0, n_same = 0;
      for (size_t j = 0; j < after.size(); ++j)
      {
        fe.transfer(after[j], rel[j], before, old_data.data(), &new_data[j * fe.n]);
        if (rel[j].kind == Relation::refined)
          ++n_refined;
        else
          ++n_same;
      }
      double            err = 0;
      std::vector<double> exact(fe.n);
      for (size_t j = 0; j < after.size(); ++j)
      {
        exact_coefs(ps, fe, after[j], poly, exact.data());
        for (unsigned int i = 0; i < fe.n; ++i)
          err = std::max(err, std::abs(new_data[j * fe.n + i] - exact[i]));
      }
      CHECK(err < tol, name << ": the refinement transfer error " << err << " > " << tol);
      if (rank == 0)
        std::cout << "  " << name << ": the refinement of " << n_refined << " and " << n_same
                  << " unchanged leaves: transfer error " << err << " (tolerance " << tol << ")" << std::endl;
    }

    // --- the coarsening: all the leaves are refined and a few families
    //     are coarsened back
    {
      Forest<D>           forest(comm, ps.connectivity, 1);
      std::vector<int8_t> flags(forest.n_local(), 1);
      forest.adapt(flags);
      const std::vector<Cell<D>> before = forest.local_cells();
      std::vector<double>         old_data(before.size() * fe.n);
      for (size_t i = 0; i < before.size(); ++i)
        exact_coefs(ps, fe, before[i], poly, &old_data[i * fe.n]);

      // the families of the leaves that are complete and local (a
      // random subset of them, at most four per rank)
      std::vector<int8_t> cflags(forest.n_local(), 0);
      int                 n_families = 0;
      for (int32_t i = 0; i < forest.n_local() && n_families < 4; ++i)
      {
        const Cell<D> &c = forest.local_cell(i);
        if (c.child_id() != 0)
          continue;
        bool family = (i + (1 << D) <= forest.n_local());
        for (int k = 1; k < (1 << D) && family; ++k)
          family = (forest.local_cell(i + k) == c.sibling(k));
        if (!family)
          continue;
        uint64_t h = 1469598103934665603ull;
        for (int d = 0; d < D; ++d)
          h = (h ^ uint32_t(c.x[d])) * 1099511628211ull;
        h = (h ^ uint32_t(c.tree)) * 1099511628211ull;
        if ((h >> 20) % 100 >= 50)
          continue;
        for (int k = 0; k < (1 << D); ++k)
          cflags[i + k] = -1;
        ++n_families;
      }
      forest.adapt(cflags);
      const std::vector<Cell<D>>      after = forest.local_cells();
      const std::vector<CellRelation> rel   = Forest<D>::relation(before, after);
      std::vector<double>              new_data(after.size() * fe.n);
      int                              n_coarsened = 0;
      for (size_t j = 0; j < after.size(); ++j)
      {
        fe.transfer(after[j], rel[j], before, old_data.data(), &new_data[j * fe.n]);
        if (rel[j].kind == Relation::coarsened)
          ++n_coarsened;
      }
      double            err = 0;
      std::vector<double> exact(fe.n);
      for (size_t j = 0; j < after.size(); ++j)
      {
        exact_coefs(ps, fe, after[j], poly, exact.data());
        for (unsigned int i = 0; i < fe.n; ++i)
          err = std::max(err, std::abs(new_data[j * fe.n + i] - exact[i]));
      }
      CHECK(n_coarsened == n_families,
            name << ": " << n_coarsened << " leaves were coarsened, expected " << n_families);
      CHECK(err < tol, name << ": the coarsening transfer error " << err << " > " << tol);
      if (rank == 0)
        std::cout << "  " << name << ": the coarsening of " << n_coarsened
                  << " leaves: transfer error " << err << " (tolerance " << tol << ")" << std::endl;
    }
  }

  // ------------------------------------------------------------------
  // the hp transfer between leaves of different degrees
  // ------------------------------------------------------------------
  template <int dx, int ds, int dn>
  void test_transfer_hp(const hf3::PhaseSpace3<dx, ds, dn> &ps, const std::string &name)
  {
    constexpr int D = dx + ds + dn;
    using FE        = hf3::TensorDG3<dx, ds, dn>;
    const FE        f110(1, 1, 1), f220(2, 2, 1), f111(1, 1, 1);
    const Poly      poly{1, 1, 1};
    const double    tol = transfer_tol(D);

    // a cell and its children
    Cell<D> parent;
    parent.tree  = 0;
    parent.level = 2;
    for (int d = 0; d < D; ++d)
      parent.x[d] = (d % 3) * (root_len / 4);
    const int n_ch = 1 << D;

    // the exact coefficients of the polynomial on the cell (in the
    // different bases) and on its children
    std::vector<double> e110(f110.n), e220(f220.n);
    exact_coefs(ps, f110, parent, poly, e110.data());
    exact_coefs(ps, f220, parent, poly, e220.data());

    // 1) the refinement of a Q1 x Q1 x Q1 cell into a Q2 x Q2 x Q1
    //    child: the new space contains the old one, the transfer
    //    interpolates at the nodes of the new space
    {
      const std::vector<Cell<D>>    old_cells{parent};
      const std::vector<const FE *> old_fe{&f110};
      const std::vector<int64_t>    old_start{0};
      const CellRelation             rel{Relation::refined, 0, 1};
      const Cell<D>                  child = parent.child(3);
      std::vector<double>            new_data(f220.n);
      hf3::transfer_hp3(child, f220, rel, old_cells, old_fe, old_start, e110.data(), new_data.data());
      std::vector<double> exact(f220.n);
      exact_coefs(ps, f220, child, poly, exact.data());
      double            err = 0;
      for (unsigned int i = 0; i < f220.n; ++i)
        err = std::max(err, std::abs(new_data[i] - exact[i]));
      CHECK(err < tol, name << ": the hp transfer into a higher degree error " << err << " > " << tol);
      if (rank == 0)
        std::cout << "  " << name << ": the hp transfer into a higher degree: error " << err << " (tolerance "
                  << tol << ")" << std::endl;
    }

    // 2) the same, but the new leaf has the same degrees in a different
    //    basis object (the interpolation branch is taken as well)
    {
      const std::vector<Cell<D>>    old_cells{parent};
      const std::vector<const FE *> old_fe{&f110};
      const std::vector<int64_t>    old_start{0};
      const CellRelation             rel{Relation::refined, 0, 1};
      const Cell<D>                  child = parent.child(5);
      std::vector<double>            new_data(f111.n);
      hf3::transfer_hp3(child, f111, rel, old_cells, old_fe, old_start, e110.data(), new_data.data());
      std::vector<double> exact(f111.n);
      exact_coefs(ps, f111, child, poly, exact.data());
      double            err = 0;
      for (unsigned int i = 0; i < f111.n; ++i)
        err = std::max(err, std::abs(new_data[i] - exact[i]));
      CHECK(err < tol, name << ": the hp transfer with equal degrees error " << err << " > " << tol);
    }

    // 3) the coarsening of the children (Q2 x Q2 x Q1) into the cell
    //    (Q1 x Q1 x Q1): the L2 projection
    {
      std::vector<Cell<D>>         old_cells;
      std::vector<const FE *>      old_fe(n_ch, &f220);
      std::vector<int64_t>         old_start(n_ch);
      std::vector<double>          old_data(n_ch * f220.n);
      for (int k = 0; k < n_ch; ++k)
      {
        old_cells.push_back(parent.child(k));
        old_start[k] = int64_t(k) * f220.n;
        exact_coefs(ps, f220, old_cells[k], poly, &old_data[k * f220.n]);
      }
      const CellRelation rel{Relation::coarsened, 0, n_ch};
      std::vector<double> new_data(f110.n);
      hf3::transfer_hp3(parent, f110, rel, old_cells, old_fe, old_start, old_data.data(), new_data.data());
      double            err = 0;
      for (unsigned int i = 0; i < f110.n; ++i)
        err = std::max(err, std::abs(new_data[i] - e110[i]));
      CHECK(err < tol, name << ": the hp transfer with a lower degree error " << err << " > " << tol);
      if (rank == 0)
        std::cout << "  " << name << ": the hp transfer with a lower degree: error " << err << " (tolerance "
                  << tol << ")" << std::endl;
    }

    // 4) the degree reduction on the same cell (Q2 x Q2 x Q1 into
    //    Q1 x Q1 x Q1): the L2 projection
    {
      const std::vector<Cell<D>>    old_cells{parent};
      const std::vector<const FE *> old_fe{&f220};
      const std::vector<int64_t>    old_start{0};
      const CellRelation             rel{Relation::same, 0, 1};
      std::vector<double>            new_data(f110.n);
      hf3::transfer_hp3(parent, f110, rel, old_cells, old_fe, old_start, e220.data(), new_data.data());
      double err = 0;
      for (unsigned int i = 0; i < f110.n; ++i)
        err = std::max(err, std::abs(new_data[i] - e110[i]));
      CHECK(err < tol, name << ": the hp transfer with a reduced degree error " << err << " > " << tol);
    }

    // 5) the refinement with a lower degree (Q2 x Q2 x Q1 into a
    //    Q1 x Q1 x Q1 child): the L2 projection
    {
      const std::vector<Cell<D>>    old_cells{parent};
      const std::vector<const FE *> old_fe{&f220};
      const std::vector<int64_t>    old_start{0};
      const CellRelation             rel{Relation::refined, 0, 1};
      const Cell<D>                  child = parent.child(1);
      std::vector<double>            new_data(f110.n);
      hf3::transfer_hp3(child, f110, rel, old_cells, old_fe, old_start, e220.data(), new_data.data());
      std::vector<double> exact(f110.n);
      exact_coefs(ps, f110, child, poly, exact.data());
      double            err = 0;
      for (unsigned int i = 0; i < f110.n; ++i)
        err = std::max(err, std::abs(new_data[i] - exact[i]));
      CHECK(err < tol, name << ": the hp transfer into a lower degree error " << err << " > " << tol);
    }
  }

  // ------------------------------------------------------------------
  // one phase space: (dx, ds, dn) with n_nu_value frequency boxes
  // ------------------------------------------------------------------
  template <int dx, int ds, int dn>
  void run_case(MPI_Comm comm, const int n_nu_value, const int leaf_level)
  {
    using PS = hf3::PhaseSpace3<dx, ds, dn>;
    dealii::Triangulation<dx> tria;
    // a rectangular coarse mesh: the d-linear map of a rectangle is
    // affine, so a polynomial of the physical coordinates stays a
    // polynomial of the same degree in the reference coordinates
    if constexpr (dx == 2)
      dealii::GridGenerator::subdivided_hyper_rectangle(tria, std::vector<unsigned int>{2, 2},
                                                        dealii::Point<2>(-1.0, 0.0),
                                                        dealii::Point<2>(1.0, 3.0));
    else
      dealii::GridGenerator::subdivided_hyper_rectangle(tria, std::vector<unsigned int>{2, 1, 1},
                                                        dealii::Point<3>(-1.0, 0.0, 0.0),
                                                        dealii::Point<3>(1.0, 2.0, 1.0));

    const std::array<int, ds>    n_ang{4, 1};
    const std::array<double, ds> ang_lo{-dealii::numbers::PI, 0.0};
    const std::array<double, ds> ang_hi{dealii::numbers::PI, 1.0};
    const std::array<bool, ds>   ang_periodic{false, false};
    std::array<int, dn>          n_nu;
    std::array<double, dn>       nu_lo, nu_hi;
    for (int d = 0; d < dn; ++d)
    {
      n_nu[d] = n_nu_value;
      nu_lo[d] = 1.0 + double(d);
      nu_hi[d] = 2.0 + double(d);
    }
    const PS ps(tria, n_ang, ang_lo, ang_hi, ang_periodic, n_nu, nu_lo, nu_hi, true, true);
    const std::string name = std::to_string(dx) + "D space x " + std::to_string(ds) + "D angle x " +
                             std::to_string(dn) + "D frequency, " + std::to_string(n_nu_value) +
                             " frequency boxes";
    if (rank == 0)
      std::cout << name << std::endl;
    test_topology<dx, ds, dn>(tria, ps, n_ang, ang_periodic, n_nu, name);
    test_leaves<dx, ds, dn>(tria, ps, n_ang, n_nu, leaf_level, name, comm);
    test_boxes<dx, ds, dn>(ps, n_ang, n_nu, leaf_level, name);
    test_transfer<dx, ds, dn>(ps, 1, 1, 1, name, comm);
    test_transfer_hp<dx, ds, dn>(ps, name);
  }
} // namespace

int
main(int argc, char **argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv);
  const MPI_Comm comm = MPI_COMM_WORLD;
  MPI_Comm_rank(comm, &rank);
  if (rank == 0)
    std::cout << "test_phase_space3: the three-factor phase space X x S x N" << std::endl;

  // the basis against the tensor product of FE_DGQ
  test_basis<2, 2, 1>(1, 1, 0, "the basis Q1(x) x Q1(s) x Q0(nu)");
  test_basis<2, 2, 1>(2, 2, 0, "the basis Q2(x) x Q2(s) x Q0(nu)");
  test_basis<2, 2, 1>(1, 1, 1, "the basis Q1(x) x Q1(s) x Q1(nu)");
  test_basis<3, 2, 1>(1, 1, 0, "the basis Q1(x) x Q1(s) x Q0(nu), 3D space");
  test_basis<3, 2, 1>(2, 2, 0, "the basis Q2(x) x Q2(s) x Q0(nu), 3D space");
  test_basis<3, 2, 1>(1, 1, 1, "the basis Q1(x) x Q1(s) x Q1(nu), 3D space");

  // the phase spaces: (dx, ds, dn) = (2, 2, 1) and (3, 2, 1), with two
  // and three frequency boxes
  run_case<2, 2, 1>(comm, 2, 2);
  run_case<2, 2, 1>(comm, 3, 2);
  run_case<3, 2, 1>(comm, 2, 1);
  run_case<3, 2, 1>(comm, 3, 1);

  int failed = 0;
  MPI_Allreduce(&n_failed, &failed, 1, MPI_INT, MPI_SUM, comm);
  if (rank == 0)
    std::cout << (failed == 0 ? "OK" : "FAILED") << ": " << failed << " failed checks" << std::endl;
  return failed == 0 ? 0 : 1;
}
