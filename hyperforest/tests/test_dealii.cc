// Tests of the deal.II adapter:
//  - connectivity from deal.II coarse meshes with rotated / reflected
//    neighbours (hyper_ball, hyper_shell, gmsh quads): after random
//    refinement and balancing, the physical point of every shared face is
//    the same seen from both sides,
//  - the same for phase space X x S (dx = 2, 3; S = a periodic angular box
//    of dimension ds = 2 or 3): the tree numbering of the product, the face
//    numbering (spatial faces f < 2 dx, S faces f = 2 dx + 2 d + s) and the
//    angular boxes of the leaves,
//  - ghost values through LinearAlgebra::distributed::Vector,
//  - TensorLagrange against FE_DGQ (degrees 0-3), TensorDG transfer
//    exactness, the Legendre transform, hp transfer between degrees,
//    variable dofs per leaf (partitioner, ghosts, transfer_variable).
#include <hyperforest/dealii.h>

#include <deal.II/base/mpi.h>

#include <deal.II/fe/fe_dgq.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <set>

using namespace hyperforest;
using dealii::Point;

// the angular box of a phase space: n[d] cells along the axis d of
// [lo[d], hi[d]], periodic along the axes with periodic[d]
template <int ds>
struct AngularSpec
{
  std::array<int, ds>    n;
  std::array<double, ds> lo, hi;
  std::array<bool, ds>   periodic;
};

static int rank = 0, n_failed = 0;
#define CHECK(cond, msg)                                                                    \
  do                                                                                        \
  {                                                                                         \
    if (!(cond))                                                                            \
    {                                                                                       \
      if (++n_failed < 20)                                                                  \
        std::cerr << "FAILED (rank " << rank << "): " << msg << " [" #cond "]" << std::endl; \
    }                                                                                       \
  } while (0)

template <int D>
void random_refine(Forest<D> &forest, const int rounds, const int pct)
{
  for (int r = 0; r < rounds; ++r)
  {
    std::vector<int8_t> flags(forest.n_local());
    for (int32_t i = 0; i < forest.n_local(); ++i)
    {
      const auto &c = forest.local_cell(i);
      uint64_t    h = 1469598103934665603ull + 77 * r;
      for (int d = 0; d < D; ++d)
        h = (h ^ uint32_t(c.x[d])) * 1099511628211ull;
      h = (h ^ c.tree) * 1099511628211ull;
      flags[i] = (h >> 20) % 100 < uint64_t(pct);
    }
    forest.adapt(flags);
  }
  forest.balance();
  forest.partition();
  forest.build_ghost_layer();
}

// the physical point of the reference point xi of leaf c: spatial part by
// the d-linear map of the coarse cell, angular part (if any) in the box
template <int dx, int ds>
std::array<double, dx + ds> physical(const Cell<dx + ds> &c, const std::array<double, dx + ds> &xi,
                                     const CoarseGeometry<dx> &geo, const PhaseSpace<dx, ds> *ps)
{
  std::array<double, dx + ds> r;
  Point<dx>                   zeta;
  const double                h = double(c.length()) / root_len;
  for (int d = 0; d < dx; ++d)
    zeta[d] = double(c.x[d]) / root_len + h * xi[d];
  const Point<dx> x = geo.map(ps ? ps->tree_x(c.tree) : c.tree, zeta);
  for (int d = 0; d < dx; ++d)
    r[d] = x[d];
  if (ps)
  {
    std::array<double, ds> lo, hi;
    ps->angular_box(c, lo, hi);
    for (int d = 0; d < ds; ++d)
      r[dx + d] = lo[d] + xi[dx + d] * (hi[d] - lo[d]);
  }
  return r;
}

template <int dx, int ds>
void check_faces(const Forest<dx + ds> &forest, const CoarseGeometry<dx> &geo,
                 const PhaseSpace<dx, ds> *ps, const std::string &name, const AngularSpec<ds> &spec)
{
  constexpr int                D = dx + ds;
  std::vector<FaceNeighbor<D>> nbs;
  double                       max_err = 0, area_err = 0;
  int64_t                      n_pairs = 0, n_cross = 0;
  for (int32_t i = 0; i < forest.n_local(); ++i)
  {
    const auto &c = forest.local_cell(i);
    for (int f = 0; f < 2 * D; ++f)
    {
      forest.face_neighbors(i, f, nbs);
      double area = 0;
      for (const auto &nb : nbs)
      {
        const auto &g = nb.ghost ? forest.ghost_cells()[nb.index] : forest.local_cell(nb.index);
        n_cross += g.tree != c.tree;
        double a = 1;
        for (int d = 0; d < D; ++d)
          if (d != f / 2)
            a *= nb.hi[d] - nb.lo[d];
        area += a;
        // a few points of the shared face
        for (int k = 0; k < 3; ++k)
        {
          std::array<double, D> xi;
          for (int d = 0; d < D; ++d)
            xi[d] = nb.lo[d] + (0.17 + 0.31 * k + 0.07 * d) * (nb.hi[d] - nb.lo[d]);
          xi[f / 2] = f & 1;
          const auto xn = nb.map(xi);
          const auto pc = physical<dx, ds>(c, xi, geo, ps), pg = physical<dx, ds>(g, xn, geo, ps);
          for (int d = 0; d < D; ++d)
          {
            double e = std::abs(pc[d] - pg[d]);
            if constexpr (ds > 0)
              if (ps && d >= dx && spec.periodic[d - dx]) // a periodic angular axis
                e = std::min(e, std::abs(e - (spec.hi[d - dx] - spec.lo[d - dx])));
            max_err = std::max(max_err, e);
          }
        }
        ++n_pairs;
      }
      if (!nbs.empty())
        area_err = std::max(area_err, std::abs(area - 1));
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &max_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &area_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &n_pairs, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &n_cross, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
  CHECK(max_err < 1e-12, name << ": face points differ by " << max_err);
  CHECK(area_err < 1e-12, name << ": faces not covered");
  if (rank == 0)
    std::cout << "  " << name << ": " << forest.n_global() << " leaves, " << n_pairs
              << " face pairs (" << n_cross << " across trees), max point mismatch " << max_err
              << std::endl;
}

template <int dim>
void test_space(dealii::Triangulation<dim> &tria, const std::string &name, const int rounds)
{
  auto conn = std::make_shared<Connectivity<dim>>(connectivity_from_coarse_mesh(tria));
  int  rotated = 0;
  for (int t = 0; t < conn->n_trees(); ++t)
    for (int f = 0; f < 2 * dim; ++f)
      if (conn->neighbor(t, f).tree >= 0)
      {
        bool id = conn->neighbor(t, f).face == (f ^ 1);
        for (int d = 0; d < dim; ++d)
          id = id && conn->neighbor(t, f).flip[d] == 0 && (d == f / 2 || conn->neighbor(t, f).perm[d] == d);
        rotated += !id;
      }
  if (rank == 0)
    std::cout << name << ": " << conn->n_trees() << " trees, " << rotated
              << " tree faces with a rotated / reflected neighbour" << std::endl;
  CoarseGeometry<dim> geo(tria);
  Forest<dim>         forest(MPI_COMM_WORLD, conn, 1);
  random_refine(forest, rounds, 30);
  check_faces<dim, 0>(forest, geo, nullptr, name, AngularSpec<0>{});
}

// The trees of a phase space: the product of the coarse spatial mesh and
// the angular brick. Checks the number of trees, the tree numbering of the
// product, the face numbering (the spatial faces f < 2 dx, the S faces
// f = 2 dx + 2 d + s) and the boundary ids.
template <int dx, int ds>
void check_phase_space_topology(const dealii::Triangulation<dx> &tria, const PhaseSpace<dx, ds> &ps,
                                const AngularSpec<ds> &spec, const std::string &name)
{
  constexpr int D = dx + ds;
  const auto  &conn = *ps.connectivity;
  int         n_ang_trees = 1;
  for (int d = 0; d < ds; ++d)
    n_ang_trees *= spec.n[d];
  CHECK(conn.n_trees() == int(tria.n_cells(0)) * n_ang_trees,
        name << ": " << conn.n_trees() << " trees, expected " << int(tria.n_cells(0)) * n_ang_trees);

  // the factors of every tree and the round trip of the tree index
  for (int t = 0; t < conn.n_trees(); ++t)
  {
    const int ta = ps.tree_x(t), tb = ps.tree_s(t);
    CHECK(ta == ps.index.ta(t) && tb == ps.index.tb(t), name << ": the factors of the tree");
    CHECK(ps.index.tree(ta, tb) == t, name << ": the tree index round trip");
    CHECK(ta < int(tria.n_cells(0)) && tb < n_ang_trees, name << ": the factors out of range");
  }

  // the face numbering: the spatial faces are f < 2 dx and the S faces are
  // f = 2 dx + 2 d + s (the angular axis d, the side s)
  for (int t = 0; t < conn.n_trees(); ++t)
  {
    for (int f = 0; f < 2 * dx; ++f)
    {
      const auto &tf = conn.neighbor(t, f);
      if (tf.tree >= 0)
        CHECK(tf.face >= 0 && tf.face < 2 * dx,
              name << ": the spatial face " << f << " of the tree " << t << " is glued to the face "
                   << int(tf.face));
    }
    for (int d = 0; d < ds; ++d)
      for (int s = 0; s < 2; ++s)
      {
        const int   f  = 2 * dx + 2 * d + s;
        const auto &tf = conn.neighbor(t, f);
        if (tf.tree >= 0)
        {
          CHECK(tf.face == (f ^ 1),
                name << ": the S face " << f << " of the tree " << t << " is glued to the face "
                     << int(tf.face));
          CHECK(tf.face >= 2 * dx && tf.face < 2 * D, name << ": the S face number out of range");
        }
        else
          CHECK(!spec.periodic[d], name << ": no neighbour across the periodic S face " << f);
      }
  }

  // Known limitation of the library: the boundary id of an S face is the
  // face number of the angular brick (0 ... 2 ds - 1) and is NOT offset by
  // 2 dx, so it collides with the spatial boundary ids (the deal.II ids of
  // the coarse mesh, 0 for most faces). The assertion pins the current
  // behaviour: it fails if the library ever offsets the ids.
  int n_overlap = 0;
  for (int t = 0; t < conn.n_trees(); ++t)
    for (int d = 0; d < ds; ++d)
      for (int s = 0; s < 2; ++s)
      {
        const int f = 2 * dx + 2 * d + s;
        if (conn.neighbor(t, f).tree >= 0)
          continue;
        const int id = conn.boundary_id(t, f);
        CHECK(id == f - 2 * dx,
              name << ": the S boundary id is not the (unoffset) face number of the brick");
        for (int t2 = 0; t2 < conn.n_trees() && !n_overlap; ++t2)
          for (int f2 = 0; f2 < 2 * dx; ++f2)
            if (conn.neighbor(t2, f2).tree < 0 && conn.boundary_id(t2, f2) == id)
              n_overlap = 1;
      }
  // The same phase space without the periodicity of the angular axis 0:
  // its S face 0 is then a boundary with the id 0, which is also the id of
  // the spatial boundaries of the coarse mesh (the deal.II boundary id 0 of
  // the meshes used here). The two id conventions thus share the value
  // space, and a consumer that identifies a boundary by its id alone cannot
  // tell an S boundary from a spatial one. Pinned here.
  {
    std::array<bool, ds> p2 = spec.periodic;
    p2[0]                   = false;
    PhaseSpace<dx, ds> ps2(tria, spec.n, spec.lo, spec.hi, p2, true);
    const auto &           c2   = *ps2.connectivity;
    std::set<int>          ids_s, ids_x;
    for (int t = 0; t < c2.n_trees(); ++t)
    {
      for (int f = 0; f < 2 * dx; ++f)
        if (c2.neighbor(t, f).tree < 0)
          ids_x.insert(c2.boundary_id(t, f));
      for (int d = 0; d < ds; ++d)
        for (int s = 0; s < 2; ++s)
        {
          const int f = 2 * dx + 2 * d + s;
          if (c2.neighbor(t, f).tree < 0)
            ids_s.insert(c2.boundary_id(t, f));
        }
    }
    // the S ids are the face numbers of the angular brick, in [0, 2 ds)
    for (const int id : ids_s)
      CHECK(id >= 0 && id < 2 * ds,
            name << ": the S boundary id is not the (unoffset) face number of the brick");
    // the S ids and the spatial ids live in the same value space
    bool overlap = false;
    for (const int a : ids_s)
      for (const int b : ids_x)
        overlap = overlap || a == b;
    if (rank == 0)
      std::cout << "  " << name << ": the S boundary ids " << ids_s.size() << " distinct values in "
                << "[0, " << 2 * ds << "), the spatial ones " << ids_x.size()
                << " distinct values -- they " << (overlap ? "overlap" : "do not overlap for this mesh")
                << " (the S ids are not offset by 2 dx)" << std::endl;
  }
  if (rank == 0)
    std::cout << "  " << name << ": " << conn.n_trees() << " trees, the S boundary ids "
              << (n_overlap ? "collide with" : "do not collide with") << " the spatial boundary ids"
              << std::endl;
}

// The angular factor of the leaves: the cell of the angular tree and its
// box in the angular coordinates.
template <int dx, int ds>
void check_angular_factors(const Forest<dx + ds> &forest, const PhaseSpace<dx, ds> &ps,
                           const AngularSpec<ds> &spec, const std::string &name)
{
  constexpr int D = dx + ds;
  int            n_ang_trees = 1;
  for (int d = 0; d < ds; ++d)
    n_ang_trees *= spec.n[d];
  for (int32_t i = 0; i < forest.n_local(); ++i)
  {
    const Cell<D> &c  = forest.local_cell(i);
    const Cell<dx> sx = ps.spatial_cell(c);
    CHECK(sx.tree == ps.tree_x(c.tree) && sx.level == c.level, name << ": the spatial factor");
    for (int d = 0; d < dx; ++d)
      CHECK(sx.x[d] == c.x[d], name << ": the anchor of the spatial factor");
    const Cell<ds> sc = ps.angular_cell(c);
    CHECK(sc.tree == ps.tree_s(c.tree) && sc.level == c.level, name << ": the angular factor");
    for (int d = 0; d < ds; ++d)
      CHECK(sc.x[d] == c.x[dx + d], name << ": the anchor of the angular factor");
    std::array<double, ds> lo, hi;
    ps.angular_box(c, lo, hi);
    int t = ps.tree_s(c.tree);
    for (int d = 0; d < ds; ++d)
    {
      const int    i_d = t % spec.n[d]; // the brick is numbered with the axis 0 fastest
      t /= spec.n[d];
      const double w = (spec.hi[d] - spec.lo[d]) / spec.n[d];
      const double x = double(c.x[dx + d]) / root_len;
      CHECK(std::abs(lo[d] - (spec.lo[d] + (i_d + x) * w)) < 1e-14, name << ": the angular box");
      CHECK(std::abs((hi[d] - lo[d]) - (double(c.length()) / root_len) * w) < 1e-14,
            name << ": the angular box");
      CHECK(lo[d] >= spec.lo[d] - 1e-14 && hi[d] <= spec.hi[d] + 1e-14,
            name << ": the angular box outside of the angular domain");
    }
  }
  // The root cells of the angular trees tile the angular domain: along the
  // axis d there are n[d] distinct boxes of the width w, whose lower edges
  // are the n[d] multiples of w above lo[d].
  for (int d = 0; d < ds; ++d)
  {
    const double w = (spec.hi[d] - spec.lo[d]) / spec.n[d];
    std::vector<double> lower;
    for (int tb = 0; tb < n_ang_trees; ++tb)
    {
      Cell<D>                c;
      c.tree                 = ps.index.tree(0, tb);
      c.level                = 0;
      std::array<double, ds> lo, hi;
      ps.angular_box(c, lo, hi);
      CHECK(std::abs((hi[d] - lo[d]) - w) < 1e-14, name << ": the angular bricks");
      lower.push_back(lo[d]);
    }
    std::sort(lower.begin(), lower.end());
    std::vector<double> uniq;
    for (const double v : lower)
      if (uniq.empty() || std::abs(v - uniq.back()) > 1e-13)
        uniq.push_back(v);
    CHECK(int(uniq.size()) == spec.n[d], name << ": the angular bricks");
    for (int i = 0; i < spec.n[d] && i < int(uniq.size()); ++i)
      CHECK(std::abs(uniq[i] - (spec.lo[d] + i * w)) < 1e-14, name << ": the angular bricks");
  }
}

template <int dx, int ds>
void test_phase_space(dealii::Triangulation<dx> &tria, const std::string &name,
                      const AngularSpec<ds> &spec, const int pct)
{
  constexpr int D = dx + ds;
  for (const bool angle_major : {true, false})
  {
    PhaseSpace<dx, ds> ps(tria, spec.n, spec.lo, spec.hi, spec.periodic, angle_major);
    Forest<D>         forest(MPI_COMM_WORLD, ps.connectivity, 1);
    const std::string label = name + (angle_major ? " x S (angle-major)" : " x S (space-major)");
    check_phase_space_topology(tria, ps, spec, label);
    random_refine(forest, 2, pct);
    check_angular_factors(forest, ps, spec, label);
    check_faces<dx, ds>(forest, ps.space, &ps, label, spec);

    // ghost layer extended by arbitrary phase-space points (as for
    // reflected directions), then ghost values through a distributed vector
    {
      std::vector<Cell<D>> pts;
      uint64_t             h = 1234567 + 7919 * rank;
      for (int k = 0; k < 100; ++k)
      {
        Cell<D> p;
        p.level = max_level;
        h       = h * 6364136223846793005ull + 1442695040888963407ull;
        p.tree  = (h >> 33) % ps.connectivity->n_trees();
        for (int d = 0; d < D; ++d)
        {
          h      = h * 6364136223846793005ull + 1442695040888963407ull;
          p.x[d] = (h >> 33) % root_len;
        }
        pts.push_back(p);
      }
      const auto refs = forest.locate_points(pts);
      for (size_t k = 0; k < pts.size(); ++k)
        CHECK(forest.cell(refs[k]).contains(pts[k]), "locate_points");
    }
    const unsigned int n    = 3;
    const auto         part = make_partitioner(forest, n);
    dealii::LinearAlgebra::distributed::Vector<double> v(part);
    for (int32_t i = 0; i < forest.n_local(); ++i)
      for (unsigned int k = 0; k < n; ++k)
        v.local_element(i * n + k) = forest.global_index(i) * 10.0 + k;
    v.update_ghost_values();
    for (int32_t j = 0; j < forest.n_ghosts(); ++j)
      for (unsigned int k = 0; k < n; ++k)
        CHECK(v.local_element((forest.n_local() + j) * n + k) == forest.ghost_global_index(j) * 10.0 + k,
              "ghost value");
  }
}

// The basis of a TensorDG: the tensor product of the Lagrange polynomials
// of the X factor (FE_DGQ<dx>) and of the S factor (FE_DGQ<ds>).
template <int dx, int ds>
void test_tensor_basis(const unsigned int px, const unsigned int ps, const std::string &name)
{
  const TensorDG<dx, ds> fe(px, ps);
  {
    const dealii::FE_DGQ<dx> feX(px);
    std::vector<double>     v(fe.X.n);
    double                  xi[dx];
    dealii::Point<dx>       P;
    for (int d = 0; d < dx; ++d)
      xi[d] = 0.31 + 0.17 * d;
    for (int d = 0; d < dx; ++d)
      P[d] = xi[d];
    fe.X.values(xi, v.data());
    double err = 0;
    for (unsigned int i = 0; i < fe.X.n; ++i)
      err = std::max(err, std::abs(v[i] - feX.shape_value(i, P)));
    CHECK(err < 1e-12, name << ": the X basis is not FE_DGQ<" << dx << ">, error " << err);
  }
  {
    const dealii::FE_DGQ<ds> feS(ps);
    std::vector<double>     v(fe.S.n);
    double                  xi[ds];
    dealii::Point<ds>       P;
    for (int d = 0; d < ds; ++d)
      xi[d] = 0.23 + 0.19 * d;
    for (int d = 0; d < ds; ++d)
      P[d] = xi[d];
    fe.S.values(xi, v.data());
    double err = 0;
    for (unsigned int i = 0; i < fe.S.n; ++i)
      err = std::max(err, std::abs(v[i] - feS.shape_value(i, P)));
    CHECK(err < 1e-12, name << ": the S basis is not FE_DGQ<" << ds << ">, error " << err);
  }
  if (rank == 0)
    std::cout << name << ": the X and S bases agree with FE_DGQ" << std::endl;
}

// TensorDG: a polynomial of degree 1 in every variable survives refinement
// and coarsening exactly (the transfer interpolates on refinement and
// projects in L2 on coarsening).
template <int dx, int ds>
void test_tensor_transfer(const std::string &name)
{
  constexpr int D = dx + ds;
  const TensorDG<dx, ds> fe(1, 1);
  Cell<D>                 c;
  c.level = 2;
  for (int d = 0; d < D; ++d)
    c.x[d] = (d % 3) * (root_len / 4);
  const auto u = [](const double *z) {
    double p = 1 + 2 * z[0] - z[1] + 0.5 * z[0] * z[1];
    for (int d = 2; d < D; ++d)
      p *= (1 + 0.3 * z[d]);
    return p;
  };
  std::vector<double> coef(fe.n);
  for (unsigned int ix = 0; ix < fe.nX; ++ix)
    for (unsigned int is = 0; is < fe.nS; ++is)
    {
      double xi[D];
      fe.X.node(ix, xi);
      fe.S.node(is, xi + dx);
      coef[ix * fe.nS + is] = u(xi);
    }
  const int             n_ch = 1 << D;
  std::vector<Cell<D>> old_cells{c}, kids;
  std::vector<double>  kid_data(size_t(n_ch) * fe.n);
  for (int k = 0; k < n_ch; ++k)
  {
    kids.push_back(c.child(k));
    fe.transfer(c.child(k), {Relation::refined, 0, 1}, old_cells, coef.data(),
               &kid_data[size_t(k) * fe.n]);
  }
  double err = 0;
  for (int k = 0; k < n_ch; ++k)
  {
    const NestedMap<D> m = nested_map(kids[k], c);
    double             xi[D], xo[D];
    for (int d = 0; d < D; ++d)
      xi[d] = 0.15 + 0.13 * d;
    for (int d = 0; d < D; ++d)
      xo[d] = m.scale * xi[d] + m.shift[d];
    err = std::max(err, std::abs(fe.value(&kid_data[size_t(k) * fe.n], xi) - u(xo)));
  }
  std::vector<double> back(fe.n);
  fe.transfer(c, {Relation::coarsened, 0, n_ch}, kids, kid_data.data(), back.data());
  for (unsigned int i = 0; i < fe.n; ++i)
    err = std::max(err, std::abs(back[i] - coef[i]));
  // The L2 projection of the coarsening solves with the inverse of the mass
  // matrices, whose conditioning grows with the dimension: the 1D inverse of
  // the mass matrix of a degree 1 basis has entries up to 6, so the D
  // dimensional one has entries up to 6^D, and the quadrature of the
  // projection sums 4^D contributions. The round-off of the transfer is
  // amplified accordingly and the tolerance is scaled with it (the
  // tolerance of D = 4 is the 1e-12 of the 2D x 2D case).
  const double tol = 1e-12 * std::pow(12.0, D - 4);
  CHECK(err < tol, name << ": TensorDG transfer error " << err << " > " << tol);
  if (rank == 0)
    std::cout << name << " refine + coarsen transfer error " << err << " (tolerance " << tol << ")"
              << std::endl;
}

// hp transfer: Q1(x) x Q0(s) data refined into children of mixed degrees
// (interpolation), coarsened back from them (projection), and lowered
// from Q2 x Q2 to Q1 x Q0 on the same cell (projection): all exact
template <int dx, int ds>
void test_transfer_hp(const std::string &name)
{
  constexpr int D = dx + ds;
  const TensorDG<dx, ds> f10(1, 0), f11(1, 1), f21(2, 1), f12(1, 2), f22(2, 2);
  const TensorDG<dx, ds> *mixed[4] = {&f11, &f21, &f12, &f22};
  Cell<D>                c;
  c.level = 2;
  for (int d = 0; d < D; ++d)
    c.x[d] = (d % 3) * (root_len / 4);
  const auto u = [](const double *z) {
    double p = 1 + 2 * z[0] - z[1] + 0.5 * z[0] * z[1]; // Q1 in the x variables
    for (int d = 2; d < dx; ++d)
      p *= (1 + 0.3 * z[d]);
    return p;                                          // constant in the s variables
  };
  const auto fill = [&](const TensorDG<dx, ds> &fe, const NestedMap<D> &m, double *coef) {
    for (unsigned int ix = 0; ix < fe.nX; ++ix)
      for (unsigned int is = 0; is < fe.nS; ++is)
      {
        double xi[D];
        fe.X.node(ix, xi);
        fe.S.node(is, xi + dx);
        for (int d = 0; d < D; ++d)
          xi[d] = m.scale * xi[d] + m.shift[d];
        coef[ix * fe.nS + is] = u(xi);
      }
  };
  const NestedMap<D>      id{1.0, std::array<double, D>{}};
  std::vector<double>     parent(f10.n);
  fill(f10, id, parent.data());
  const int                             n_ch = 1 << D;
  std::vector<Cell<D>>                 old_cells{c}, kids;
  std::vector<const TensorDG<dx, ds> *> old_fe{&f10}, kid_fe;
  std::vector<int64_t>                 old_start{0, int64_t(f10.n)}, kid_start{0};
  std::vector<double>                  kid_data;
  double                               err = 0;
  for (int k = 0; k < n_ch; ++k)
  {
    kids.push_back(c.child(k));
    kid_fe.push_back(mixed[k % 4]);
    kid_data.resize(kid_start.back() + kid_fe.back()->n);
    transfer_hp<dx, ds>(kids.back(), *kid_fe.back(), {Relation::refined, 0, 1}, old_cells, old_fe, old_start,
                        parent.data(), &kid_data[kid_start.back()]);
    std::vector<double> exact(kid_fe.back()->n);
    fill(*kid_fe.back(), nested_map(kids.back(), c), exact.data());
    for (unsigned int i = 0; i < exact.size(); ++i)
      err = std::max(err, std::abs(exact[i] - kid_data[kid_start.back() + i]));
    kid_start.push_back(kid_data.size());
  }
  std::vector<double> back(f10.n);
  transfer_hp<dx, ds>(c, f10, {Relation::coarsened, 0, n_ch}, kids, kid_fe, kid_start, kid_data.data(),
                      back.data());
  for (unsigned int i = 0; i < f10.n; ++i)
    err = std::max(err, std::abs(back[i] - parent[i]));
  std::vector<double> high(f22.n), low(f10.n);
  fill(f22, id, high.data());
  const std::vector<const TensorDG<dx, ds> *> hfe{&f22};
  const std::vector<int64_t>                hstart{0, int64_t(f22.n)};
  transfer_hp<dx, ds>(c, f10, {Relation::same, 0, 1}, old_cells, hfe, hstart, high.data(), low.data());
  for (unsigned int i = 0; i < f10.n; ++i)
    err = std::max(err, std::abs(low[i] - parent[i]));
  CHECK(err < 1e-12, name << ": transfer_hp error " << err);
  if (rank == 0)
    std::cout << name << " transfer_hp (mixed degrees, refine / coarsen / lower) error " << err
              << std::endl;
}

// variable dofs per leaf: ghost values through the partitioner of
// make_partitioner(forest, n_i, lay), and transfer_variable along with
// a weighted partition
template <int D>
void test_variable_dofs(const std::shared_ptr<const Connectivity<D>> &conn, const std::string &name,
                        const int level, const int pct)
{
  Forest<D> forest(MPI_COMM_WORLD, conn, level);
  random_refine(forest, 2, pct);
  const auto n_of = [](const int64_t g) { return unsigned(1 + g % 5); };
  std::vector<unsigned int> nd(forest.n_local());
  for (int32_t i = 0; i < forest.n_local(); ++i)
    nd[i] = n_of(forest.global_index(i));
  DofLayout  lay;
  const auto part = make_partitioner(forest, nd, lay);
  dealii::LinearAlgebra::distributed::Vector<double> v(part);
  for (int32_t i = 0; i < forest.n_local(); ++i)
    for (unsigned int k = 0; k < nd[i]; ++k)
      v.local_element(lay.local_start[i] + k) = 10.0 * forest.global_index(i) + k;
  v.update_ghost_values();
  int bad = 0;
  for (int32_t j = 0; j < forest.n_ghosts(); ++j)
  {
    const int64_t g = forest.ghost_global_index(j);
    bad += lay.n_ghost_dofs(j) != n_of(g);
    for (unsigned int k = 0; k < lay.n_ghost_dofs(j); ++k)
      bad += v.local_element(lay.n_owned() + lay.ghost_start[j] + k) != 10.0 * g + k;
  }
  std::vector<double> data(v.begin(), v.begin() + lay.n_owned()), w(forest.n_local()), moved;
  std::vector<int>    n_old(nd.begin(), nd.end()), n_new;
  for (int32_t i = 0; i < forest.n_local(); ++i)
    w[i] = double(nd[i]) * nd[i];
  const auto old_gfc = forest.partition(&w);
  transfer_variable(MPI_COMM_WORLD, old_gfc, forest.global_first_cell(), n_old, data.data(), n_new, moved);
  size_t pos = 0;
  for (int32_t i = 0; i < forest.n_local(); ++i)
  {
    bad += unsigned(n_new[i]) != n_of(forest.global_index(i));
    for (int k = 0; k < n_new[i]; ++k)
      bad += moved[pos++] != 10.0 * forest.global_index(i) + k;
  }
  bad += pos != moved.size();
  CHECK(bad == 0, name << ": variable dofs: " << bad << " wrong ghost / moved values");
  if (rank == 0)
    std::cout << name << ": variable dofs per leaf: " << lay.n_global << " dofs, ghosts and transfer ok"
              << std::endl;
}

int main(int argc, char **argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);

  // basis against FE_DGQ
  for (unsigned int p = 1; p <= 3; ++p)
  {
    const dealii::FE_DGQ<2> fe(p);
    const TensorLagrange<2> B(p);
    std::vector<double>              v(B.n);
    std::vector<dealii::Tensor<1, 2>> g(B.n);
    const double                     xi[2] = {0.3, 0.71};
    B.values(xi, v.data(), g.data());
    double err = 0;
    for (unsigned int i = 0; i < B.n; ++i)
      err = std::max({err, std::abs(v[i] - fe.shape_value(i, Point<2>(xi[0], xi[1]))),
                      (g[i] - fe.shape_grad(i, Point<2>(xi[0], xi[1]))).norm()});
    CHECK(err < 1e-12, "TensorLagrange != FE_DGQ, p = " << p);
  }
  {
    const dealii::FE_DGQ<3> fe(2);
    const TensorLagrange<3> B(2);
    std::vector<double>     v(B.n);
    const double            xi[3] = {0.3, 0.71, 0.45};
    B.values(xi, v.data());
    double err = 0;
    for (unsigned int i = 0; i < B.n; ++i)
      err = std::max(err, std::abs(v[i] - fe.shape_value(i, Point<3>(xi[0], xi[1], xi[2]))));
    CHECK(err < 1e-12, "TensorLagrange<3> != FE_DGQ<3>");
  }

  // transfer: a Q1 x Q1 polynomial survives refinement and coarsening
  test_tensor_basis<2, 2>(1, 1, "TensorDG<2,2>");
  test_tensor_basis<2, 3>(1, 1, "TensorDG<2,3>");
  test_tensor_basis<3, 3>(2, 1, "TensorDG<3,3>");
  test_tensor_transfer<2, 2>("TensorDG<2,2>");
  test_tensor_transfer<2, 3>("TensorDG<2,3>");
  test_tensor_transfer<3, 3>("TensorDG<3,3>");

  // degree 0 (FE_DGQ(0)) and the Legendre transform (Parseval)
  {
    const dealii::FE_DGQ<2> fe(0);
    const TensorLagrange<2> B(0);
    double                  v[1];
    const double            xi[2] = {0.3, 0.71};
    B.values(xi, v);
    CHECK(B.n == 1 && std::abs(v[0] - fe.shape_value(0, Point<2>(xi[0], xi[1]))) < 1e-14, "TensorLagrange(0)");
    CHECK(B.face_dofs(0).size() == 1 && B.face_dofs(3).size() == 1, "TensorLagrange(0) face dofs");
    double err = 0;
    for (unsigned int p = 0; p <= 4; ++p)
    {
      const TensorLagrange<1>  L(p);
      const std::vector<double> T = L.legendre_transform();
      std::vector<double>       c(p + 1), lv(p + 1);
      for (unsigned int i = 0; i <= p; ++i)
        c[i] = std::sin(1.0 + 3.0 * i);
      double a2 = 0, u2 = 0;
      for (unsigned int k = 0; k <= p; ++k)
      {
        double a = 0;
        for (unsigned int i = 0; i <= p; ++i)
          a += T[k * (p + 1) + i] * c[i];
        a2 += a * a;
      }
      const dealii::QGauss<1> q(p + 1);
      for (unsigned int k = 0; k < q.size(); ++k)
      {
        const double t = q.point(k)[0];
        L.values(&t, lv.data());
        double u = 0;
        for (unsigned int i = 0; i <= p; ++i)
          u += c[i] * lv[i];
        u2 += q.weight(k) * u * u;
      }
      err = std::max(err, std::abs(a2 - u2));
    }
    CHECK(err < 1e-12, "legendre_transform (Parseval) error " << err);
  }

  // hp transfer: Q1(x) x Q0(s) data refined into children of mixed degrees
  // (interpolation), coarsened back from them (projection), and lowered
  // from Q2 x Q2 to Q1 x Q0 on the same cell (projection): all exact
  test_transfer_hp<2, 2>("TensorDG<2,2>");
  test_transfer_hp<2, 3>("TensorDG<2,3>");
  test_transfer_hp<3, 3>("TensorDG<3,3>");

  // variable dofs per leaf: ghost values through the partitioner of
  // make_partitioner(forest, n_i, layout), and transfer_variable along with
  // a weighted partition -- in D = 2 (a coarse mesh of deal.II) and in
  // D = 5, 6 (a brick connectivity)
  {
    dealii::Triangulation<2> square;
    dealii::GridGenerator::hyper_cube(square);
    auto conn = std::make_shared<Connectivity<2>>(connectivity_from_coarse_mesh(square));
    test_variable_dofs<2>(conn, "D = 2", 3, 30);
  }
  {
    const std::array<int, 5>  n5{{2, 2, 1, 1, 1}};
    const std::array<bool, 5> p5{{false, false, false, false, false}};
    auto                      conn5 = std::make_shared<Connectivity<5>>(Connectivity<5>::brick(n5, p5));
    conn5->check();
    test_variable_dofs<5>(conn5, "D = 5", 1, 8);
  }
  {
    const std::array<int, 6>  n6{{2, 2, 1, 1, 1, 1}};
    const std::array<bool, 6> p6{{false, false, false, false, false, false}};
    auto                      conn6 = std::make_shared<Connectivity<6>>(Connectivity<6>::brick(n6, p6));
    conn6->check();
    test_variable_dofs<6>(conn6, "D = 6", 1, 6);
  }

  {
    // the angular boxes: 2 or 3 dimensions, the first one periodic
    const AngularSpec<2> ang2{{{4, 2}}, {{-dealii::numbers::PI, -1.0}}, {{dealii::numbers::PI, 1.0}}, {{true, false}}};
    const AngularSpec<3> ang3{{{4, 1, 2}},
                               {{-dealii::numbers::PI, -0.5, -1.0}},
                               {{dealii::numbers::PI, 0.5, 1.0}},
                               {{true, false, false}}};
    dealii::Triangulation<2> ball;
    dealii::GridGenerator::hyper_ball(ball);
    test_space(ball, "hyper_ball<2>", 4);
    test_phase_space<2, 2>(ball, "hyper_ball<2>", ang2, 12);
    test_phase_space<2, 3>(ball, "hyper_ball<2>", ang3, 12);
  }
  {
    dealii::Triangulation<2> mesh, flat;
    dealii::GridIn<2>        gi;
    gi.attach_triangulation(mesh);
    std::ifstream in(std::string(SOURCE_DIR) + "/../runs/quad_meshes/square_with_hole.msh");
    if (in)
    {
      gi.read_msh(in);
      test_space(mesh, "gmsh square_with_hole", 3);
      const AngularSpec<2> ang2{{{4, 2}}, {{-dealii::numbers::PI, -1.0}}, {{dealii::numbers::PI, 1.0}}, {{true, false}}};
      test_phase_space<2, 2>(mesh, "gmsh square_with_hole", ang2, 12);
    }
  }
  {
    dealii::Triangulation<3> ball;
    dealii::GridGenerator::hyper_ball(ball);
    test_space(ball, "hyper_ball<3>", 3);
    dealii::Triangulation<3> shell;
    dealii::GridGenerator::hyper_shell(shell, Point<3>(), 0.5, 1.0, 12);
    test_space(shell, "hyper_shell<3> (12 cells)", 3);
    const AngularSpec<2> ang2{{{4, 2}}, {{-dealii::numbers::PI, -1.0}}, {{dealii::numbers::PI, 1.0}}, {{true, false}}};
    const AngularSpec<3> ang3{{{4, 1, 2}},
                               {{-dealii::numbers::PI, -0.5, -1.0}},
                               {{dealii::numbers::PI, 0.5, 1.0}},
                               {{true, false, false}}};
    test_phase_space<3, 2>(ball, "hyper_ball<3>", ang2, 12);
    test_phase_space<3, 3>(ball, "hyper_ball<3>", ang3, 6);
  }

  int failed = n_failed;
  MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0)
    std::cout << (failed ? "FAILED: " + std::to_string(failed) + " checks" : std::string("all checks passed"))
              << std::endl;
  return failed ? 1 : 0;
}
