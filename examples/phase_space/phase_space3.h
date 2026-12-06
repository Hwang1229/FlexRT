/* ---------------------------------------------------------------------
 *
 * phase_space3.h: the three-factor phase space X x S x N (route C)
 *
 * The phase space of route C is a product of three factors:
 *
 *   X   the spatial factor: the coarse cells of a deal.II mesh
 *   S   the angular factor: a brick of boxes in the angular coordinates
 *   N   the frequency factor: a brick of boxes in the frequency (nu)
 *
 * The hyperforest carries the D = dx + ds + dn dimensional mesh (the
 * product of the three factors), deal.II supplies everything that lives
 * on the factors (as in hyperforest/dealii.h for the two-factor case).
 *
 * Face numbering
 * --------------
 * The global face number is f = 2 d + s, d the normal axis and s the
 * side (0 the lower, 1 the upper side of the axis), as everywhere in
 * hyperforest. The three factors occupy three consecutive blocks of the
 * face numbers:
 *
 *     f < 2 dx                    the faces of the spatial factor X
 *     2 dx <= f < 2 dx + 2 ds     the faces of the angular factor S
 *     f >= 2 dx + 2 ds            the faces of the frequency factor N
 *
 * and the axes of the cell follow the same order:
 *
 *     x[0 .. dx)             the spatial coordinates
 *     x[dx .. dx + ds)       the angular coordinates
 *     x[dx + ds .. D)        the frequency coordinates
 *
 * The boundary ids of the library are NOT offset by the factor (the B
 * faces of a product keep the boundary id of B, see
 * hyperforest/connectivity.h:299), so the boundary ids of the spatial,
 * the angular and the frequency faces live in the same value space and
 * collide. Never use the boundary id to tell the factors apart: use
 * face_factor(f) and face_axis(f).
 *
 * Tree numbering
 * --------------
 * The connectivity is the product (X x S) x N. With angle_major the
 * trees of X x S are numbered angle-major,
 *
 *     t_xs = t_s * n_x + t_x,
 *
 * and with nu_major the trees of the full product are numbered
 * nu-major,
 *
 *     t = t_n * (n_x * n_s) + t_xs.
 *
 * So a partition of the forest along the space-filling curve splits the
 * frequency boxes first, then the angular boxes, then the spatial cells:
 * every rank owns a contiguous frequency band. With nu_major = false
 * the spatial cells come first.
 *
 * ---------------------------------------------------------------------
 */
#ifndef rte_phase_space3_h
#define rte_phase_space3_h

#include <hyperforest/dealii.h>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/full_matrix.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace hf3
{
  using hyperforest::Cell;
  using hyperforest::CellRelation;
  using hyperforest::Connectivity;
  using hyperforest::CoarseGeometry;
  using hyperforest::Forest;
  using hyperforest::NestedMap;
  using hyperforest::ProductIndex;
  using hyperforest::Relation;
  using hyperforest::TensorLagrange;
  using hyperforest::root_len;

  // ------------------------------------------------------------------
  // the three-factor phase space
  // ------------------------------------------------------------------
  template <int dx, int ds, int dn>
  class PhaseSpace3
  {
  public:
    static constexpr int D = dx + ds + dn;

    // The angular domain [ang_lo, ang_hi] is cut into n_ang[0] x ... boxes
    // (periodic along the axes with ang_periodic[d]), the frequency
    // domain [nu_lo, nu_hi] into n_nu[0] x ... boxes (never periodic).
    // The spatial factor is the coarse mesh.
    PhaseSpace3(const dealii::Triangulation<dx> &coarse_space,
                 const std::array<int, ds> &      n_ang,
                 const std::array<double, ds> &   ang_lo,
                 const std::array<double, ds> &   ang_hi,
                 const std::array<bool, ds> &     ang_periodic,
                 const std::array<int, dn> &      n_nu,
                 const std::array<double, dn> &   nu_lo,
                 const std::array<double, dn> &   nu_hi,
                 const bool                       angle_major = true,
                 const bool                       nu_major = true)
      : space(coarse_space)
      , n_ang(n_ang)
      , ang_lo(ang_lo)
      , ang_hi(ang_hi)
      , n_nu(n_nu)
      , nu_lo(nu_lo)
      , nu_hi(nu_hi)
    {
      const Connectivity<dx> cx = hyperforest::connectivity_from_coarse_mesh(coarse_space);
      const Connectivity<ds> cs = Connectivity<ds>::brick(n_ang, ang_periodic);
      std::array<bool, dn>     no_periodic;
      no_periodic.fill(false);
      const Connectivity<dn> cn = Connectivity<dn>::brick(n_nu, no_periodic);

      const Connectivity<dx + ds> cxs = hyperforest::product(cx, cs, angle_major, &index_xs);
      connectivity =
        std::make_shared<Connectivity<D>>(hyperforest::product(cxs, cn, nu_major, &index_n));
      connectivity->check();
    }

    // the factors of a tree of the full product
    int tree_x(const int t) const
    {
      return index_xs.ta(index_n.ta(t));
    }
    int tree_s(const int t) const
    {
      return index_xs.tb(index_n.ta(t));
    }
    int tree_n(const int t) const
    {
      return index_n.tb(t);
    }
    // the tree of the product X x S of a tree of the full product
    int tree_xs(const int t) const
    {
      return index_n.ta(t);
    }

    // the spatial factor of c: tree, lower corner and edge in the
    // reference coordinates [0,1]^dx of the coarse cell
    void spatial_box(const Cell<D> &c, int &tree, dealii::Point<dx> &lo, double &h) const
    {
      tree = tree_x(c.tree);
      h    = double(c.length()) / root_len;
      for (int d = 0; d < dx; ++d)
        lo[d] = double(c.x[d]) / root_len;
    }
    // the angular factor of c as a box [lo, hi] in the angular coordinates
    void angular_box(const Cell<D> &c, std::array<double, ds> &lo, std::array<double, ds> &hi) const
    {
      int         t = tree_s(c.tree);
      const double h = double(c.length()) / root_len;
      for (int d = 0; d < ds; ++d)
      {
        const int    i = t % n_ang[d];
        t /= n_ang[d];
        const double w = (ang_hi[d] - ang_lo[d]) / n_ang[d];
        lo[d]          = ang_lo[d] + (i + double(c.x[dx + d]) / root_len) * w;
        hi[d]          = lo[d] + h * w;
      }
    }
    // the frequency factor of c as a box [lo, hi] in the frequency
    // coordinates
    void nu_box(const Cell<D> &c, std::array<double, dn> &lo, std::array<double, dn> &hi) const
    {
      int         t = tree_n(c.tree);
      const double h = double(c.length()) / root_len;
      for (int d = 0; d < dn; ++d)
      {
        const int    i = t % n_nu[d];
        t /= n_nu[d];
        const double w = (nu_hi[d] - nu_lo[d]) / n_nu[d];
        lo[d]          = nu_lo[d] + (i + double(c.x[dx + ds + d]) / root_len) * w;
        hi[d]          = lo[d] + h * w;
      }
    }
    // the factors as cells of the dx- / ds- / dn-dimensional trees
    Cell<dx> spatial_cell(const Cell<D> &c) const
    {
      Cell<dx> k;
      k.tree  = tree_x(c.tree);
      k.level = c.level;
      for (int d = 0; d < dx; ++d)
        k.x[d] = c.x[d];
      return k;
    }
    Cell<ds> angular_cell(const Cell<D> &c) const
    {
      Cell<ds> s;
      s.tree  = tree_s(c.tree);
      s.level = c.level;
      for (int d = 0; d < ds; ++d)
        s.x[d] = c.x[dx + d];
      return s;
    }
    Cell<dn> nu_cell(const Cell<D> &c) const
    {
      Cell<dn> n;
      n.tree  = tree_n(c.tree);
      n.level = c.level;
      for (int d = 0; d < dn; ++d)
        n.x[d] = c.x[dx + ds + d];
      return n;
    }

    // the factor of a face: 0 (space), 1 (angle), 2 (frequency)
    static constexpr int face_factor(const int f)
    {
      return f < 2 * dx ? 0 : (f < 2 * dx + 2 * ds ? 1 : 2);
    }
    // the normal axis of the face inside its factor
    static constexpr int face_axis(const int f)
    {
      return f < 2 * dx ? f / 2 : (f < 2 * dx + 2 * ds ? (f - 2 * dx) / 2 : (f - 2 * dx - 2 * ds) / 2);
    }
    // the face of the factor (0, 1, 2) with the normal axis and the side
    static constexpr int face_number(const int factor, const int axis, const int side)
    {
      return 2 * (factor == 0 ? 0 : (factor == 1 ? dx : dx + ds)) + 2 * axis + side;
    }

    CoarseGeometry<dx>               space;
    std::array<int, ds>              n_ang;
    std::array<double, ds>           ang_lo, ang_hi;
    std::array<int, dn>              n_nu;
    std::array<double, dn>           nu_lo, nu_hi;
    ProductIndex                     index_xs; // X x S
    ProductIndex                     index_n;  // (X x S) x N
    std::shared_ptr<Connectivity<D>> connectivity;
  };


  // ------------------------------------------------------------------
  // tensor-product DG basis Q_px(X) x Q_ps(S) x Q_pn(N)
  // ------------------------------------------------------------------
  // The dof (ix, is, in) of the basis has the number
  //     (ix * nS + is) * nN + in
  // with ix the index in the spatial factor, is in the angular factor and
  // in in the frequency factor (each of them lexicographic, the first
  // axis fastest, as in FE_DGQ).
  template <int dx, int ds, int dn>
  class TensorDG3
  {
  public:
    static constexpr int D = dx + ds + dn;
    // the buffers of a single factor (the total number of dofs is in a
    // std::vector, never in a fixed size array)
    static constexpr unsigned int max_n = 729; // (max_p + 1)^3

    TensorDG3(const unsigned int px, const unsigned int ps, const unsigned int pn)
      : X(px)
      , S(ps)
      , N(pn)
      , nX(X.n)
      , nS(S.n)
      , nN(N.n)
      , n(nX * nS * nN)
    {
      // the reference mass matrices (exact Gauss rules) and their inverses
      mass(X, px, MX_inv);
      mass(S, ps, MS_inv);
      mass(N, pn, MN_inv);
    }

    // u(xi) for the coefficients c (n values) at the D-dimensional point xi
    double value(const double *c, const double *xi) const
    {
      double vx[max_n], vs[max_n], vn[max_n];
      X.values(xi, vx);
      S.values(xi + dx, vs);
      N.values(xi + dx + ds, vn);
      double u = 0;
      for (unsigned int ix = 0; ix < nX; ++ix)
        for (unsigned int is = 0; is < nS; ++is)
          for (unsigned int in = 0; in < nN; ++in)
            u += c[(ix * nS + is) * nN + in] * vx[ix] * vs[is] * vn[in];
      return u;
    }

    // Coefficients of the new leaf 'now' from those of the old leaves:
    // interpolation if it lies in an old leaf, L2 projection (in the
    // reference coordinates) if it is the union of old leaves.
    void transfer(const Cell<D> &now, const CellRelation &rel, const std::vector<Cell<D>> &old_cells,
                  const double *old_data, double *new_data) const
    {
      transfer(now, rel.kind, rel.n_old, &old_cells[rel.old_first],
               old_data + std::size_t(rel.old_first) * n, new_data);
    }
    // the same for the related old leaves old_cells[0, n_old) with their
    // coefficients at old_data (n per leaf)
    void transfer(const Cell<D> &now, const Relation kind, const int n_old, const Cell<D> *old_cells,
                  const double *old_data, double *new_data) const
    {
      if (kind == Relation::same)
      {
        std::copy(old_data, old_data + n, new_data);
        return;
      }
      if (kind == Relation::refined)
      {
        const NestedMap<D> m = hyperforest::nested_map(now, old_cells[0]);
        for (unsigned int ix = 0; ix < nX; ++ix)
          for (unsigned int is = 0; is < nS; ++is)
            for (unsigned int in = 0; in < nN; ++in)
            {
              double xi[D];
              X.node(ix, xi);
              S.node(is, xi + dx);
              N.node(in, xi + dx + ds);
              for (int d = 0; d < D; ++d)
                xi[d] = m.scale * xi[d] + m.shift[d];
              new_data[(ix * nS + is) * nN + in] = value(old_data, xi);
            }
        return;
      }
      // b_k = int_now phi_k u dxi over the old leaves,
      // c = (MX^-1 x MS^-1 x MN^-1) b
      std::vector<double>     b(n, 0.0);
      const dealii::QGauss<1> g(std::max({X.p, S.p, N.p}) + 1);
      const unsigned int      nq = g.size();
      unsigned int            total = 1;
      for (int d = 0; d < D; ++d)
        total *= nq;
      double vx[max_n], vs[max_n], vn[max_n];
      for (int k = 0; k < n_old; ++k)
      {
        const Cell<D> &   o = old_cells[k];
        const NestedMap<D> m = hyperforest::nested_map(o, now);
        const double       vol = std::pow(m.scale, D);
        for (unsigned int q = 0; q < total; ++q)
        {
          double       xi_o[D], xi_n[D], w = vol;
          unsigned int r = q;
          for (int d = 0; d < D; ++d)
          {
            xi_o[d] = g.point(r % nq)[0];
            w *= g.weight(r % nq);
            r /= nq;
            xi_n[d] = m.scale * xi_o[d] + m.shift[d];
          }
          const double u = value(old_data + std::size_t(k) * n, xi_o) * w;
          X.values(xi_n, vx);
          S.values(xi_n + dx, vs);
          N.values(xi_n + dx + ds, vn);
          for (unsigned int ix = 0; ix < nX; ++ix)
            for (unsigned int is = 0; is < nS; ++is)
              for (unsigned int in = 0; in < nN; ++in)
                b[(ix * nS + is) * nN + in] += u * vx[ix] * vs[is] * vn[in];
        }
      }
      for (unsigned int ix = 0; ix < nX; ++ix)
        for (unsigned int is = 0; is < nS; ++is)
          for (unsigned int in = 0; in < nN; ++in)
          {
            double c = 0;
            for (unsigned int jx = 0; jx < nX; ++jx)
              for (unsigned int js = 0; js < nS; ++js)
                for (unsigned int jn = 0; jn < nN; ++jn)
                  c += MX_inv(ix, jx) * MS_inv(is, js) * MN_inv(in, jn) *
                       b[(jx * nS + js) * nN + jn];
            new_data[(ix * nS + is) * nN + in] = c;
          }
    }

    // the reference mass matrix of a factor and its inverse
    template <int dim>
    static void mass(const TensorLagrange<dim> &B, const unsigned int deg,
                     dealii::FullMatrix<double> &M)
    {
      const dealii::QGauss<dim> q(deg + 1);
      std::vector<double>       v(B.n);
      M.reinit(B.n, B.n);
      for (unsigned int k = 0; k < q.size(); ++k)
      {
        double xi[dim];
        for (int d = 0; d < dim; ++d)
          xi[d] = q.point(k)[d];
        B.values(xi, v.data());
        for (unsigned int i = 0; i < B.n; ++i)
          for (unsigned int j = 0; j < B.n; ++j)
            M(i, j) += q.weight(k) * v[i] * v[j];
      }
      M.gauss_jordan();
    }

    const TensorLagrange<dx>      X;
    const TensorLagrange<ds>      S;
    const TensorLagrange<dn>      N;
    const unsigned int       nX, nS, nN, n;
    dealii::FullMatrix<double> MX_inv, MS_inv, MN_inv;
  };


  // ------------------------------------------------------------------
  // hp transfer between leaves of different degrees
  // ------------------------------------------------------------------
  // The coefficients to the new leaf 'now' (basis fe_new) from the old
  // leaves, each with its own basis (old leaf k: *old_fe[k],
  // coefficients old_data + old_start[k]). Interpolation at the new nodes
  // if 'now' lies in an old leaf whose space it contains (h refinement
  // and / or a higher degree: exact), otherwise the L2 projection in the
  // reference coordinates (union of old leaves, lower degree). With the
  // same basis everywhere this is TensorDG3::transfer.
  template <int dx, int ds, int dn>
  void transfer_hp3(const Cell<dx + ds + dn> &now, const TensorDG3<dx, ds, dn> &fe_new,
                    const CellRelation &rel, const std::vector<Cell<dx + ds + dn>> &old_cells,
                    const std::vector<const TensorDG3<dx, ds, dn> *> &old_fe,
                    const std::vector<int64_t> &old_start, const double *old_data, double *new_data)
  {
    constexpr int D = dx + ds + dn;
    using FE        = TensorDG3<dx, ds, dn>;
    bool same_fe    = true;
    for (int k = 0; k < rel.n_old; ++k)
      same_fe = same_fe && old_fe[rel.old_first + k] == &fe_new;
    if (same_fe)
    {
      fe_new.transfer(now, rel.kind, rel.n_old, &old_cells[rel.old_first],
                      old_data + old_start[rel.old_first], new_data);
      return;
    }
    const FE &o0 = *old_fe[rel.old_first];
    if (rel.kind != Relation::coarsened && fe_new.X.p >= o0.X.p && fe_new.S.p >= o0.S.p &&
        fe_new.N.p >= o0.N.p)
    {
      const NestedMap<D> m = hyperforest::nested_map(now, old_cells[rel.old_first]);
      for (unsigned int ix = 0; ix < fe_new.nX; ++ix)
        for (unsigned int is = 0; is < fe_new.nS; ++is)
          for (unsigned int in = 0; in < fe_new.nN; ++in)
          {
            double xi[D];
            fe_new.X.node(ix, xi);
            fe_new.S.node(is, xi + dx);
            fe_new.N.node(in, xi + dx + ds);
            for (int d = 0; d < D; ++d)
              xi[d] = m.scale * xi[d] + m.shift[d];
            new_data[(ix * fe_new.nS + is) * fe_new.nN + in] =
              o0.value(old_data + old_start[rel.old_first], xi);
          }
      return;
    }
    // b_k = int_now phi_k u: over the old leaves (coarsened) or over 'now'
    // inside the old leaf; c = (MX^-1 x MS^-1 x MN^-1) b
    unsigned int pmax = std::max({fe_new.X.p, fe_new.S.p, fe_new.N.p});
    for (int k = 0; k < rel.n_old; ++k)
      pmax = std::max({pmax, old_fe[rel.old_first + k]->X.p, old_fe[rel.old_first + k]->S.p,
                       old_fe[rel.old_first + k]->N.p});
    const dealii::QGauss<1> g(pmax + 1);
    const unsigned int      nq    = g.size();
    unsigned int            total = 1;
    for (int d = 0; d < D; ++d)
      total *= nq;
    std::vector<double> b(fe_new.n, 0.0);
    double              vx[FE::max_n], vs[FE::max_n], vn[FE::max_n];
    for (int k = 0; k < rel.n_old; ++k)
    {
      const int32_t      o   = rel.old_first + k;
      const bool         sub = rel.kind == Relation::coarsened; // integrate over the old leaf
      const NestedMap<D> m   = sub ? hyperforest::nested_map(old_cells[o], now)
                                   : hyperforest::nested_map(now, old_cells[o]);
      const double       vol = sub ? std::pow(m.scale, D) : 1.0;
      for (unsigned int q = 0; q < total; ++q)
      {
        double       xi_q[D], xi_m[D], w = vol;
        unsigned int r = q;
        for (int d = 0; d < D; ++d)
        {
          xi_q[d] = g.point(r % nq)[0];
          w *= g.weight(r % nq);
          r /= nq;
          xi_m[d] = m.scale * xi_q[d] + m.shift[d];
        }
        // sub: xi_q in the old leaf, xi_m in now; otherwise the reverse
        const double *xi_o = sub ? xi_q : xi_m, *xi_n = sub ? xi_m : xi_q;
        const double  u    = old_fe[o]->value(old_data + old_start[o], xi_o) * w;
        fe_new.X.values(xi_n, vx);
        fe_new.S.values(xi_n + dx, vs);
        fe_new.N.values(xi_n + dx + ds, vn);
        for (unsigned int ix = 0; ix < fe_new.nX; ++ix)
          for (unsigned int is = 0; is < fe_new.nS; ++is)
            for (unsigned int in = 0; in < fe_new.nN; ++in)
              b[(ix * fe_new.nS + is) * fe_new.nN + in] += u * vx[ix] * vs[is] * vn[in];
      }
    }
    for (unsigned int ix = 0; ix < fe_new.nX; ++ix)
      for (unsigned int is = 0; is < fe_new.nS; ++is)
        for (unsigned int in = 0; in < fe_new.nN; ++in)
        {
          double c = 0;
          for (unsigned int jx = 0; jx < fe_new.nX; ++jx)
            for (unsigned int js = 0; js < fe_new.nS; ++js)
              for (unsigned int jn = 0; jn < fe_new.nN; ++jn)
                c += fe_new.MX_inv(ix, jx) * fe_new.MS_inv(is, js) * fe_new.MN_inv(in, jn) *
                     b[(jx * fe_new.nS + js) * fe_new.nN + jn];
          new_data[(ix * fe_new.nS + is) * fe_new.nN + in] = c;
        }
  }

  // ------------------------------------------------------------------
  // thin facade over the two- and the three-factor phase space
  // ------------------------------------------------------------------
  // PhaseSpaceT<dx,ds,dn> and TensorDGT<dx,ds,dn> are the phase space and
  // the basis of the solver, so that the solver handles the frequency axis
  // (dn) without a second implementation:
  //   dn == 0: hyperforest::PhaseSpace / hyperforest::TensorDG (the two-
  //            factor phase space X x S, unchanged);
  //   dn >= 1: PhaseSpace3 / TensorDG3 (the three-factor phase space
  //            X x S x N).
  // The frequency axis N of the brick is the axis of ln(nu): the brick is
  // equidistant in its own axis, so the boxes are log-uniform in nu and
  // the physical bounds of a box are the exponentials of the axis bounds.
  // Every method of the dn == 0 case forwards to the two-factor phase
  // space: the results are unchanged.
  template <int dx, int ds, int dn>
  struct PhaseSpaceTraits
  {
    using Concrete = PhaseSpace3<dx, ds, dn>;
  };
  template <int dx, int ds>
  struct PhaseSpaceTraits<dx, ds, 0>
  {
    using Concrete = hyperforest::PhaseSpace<dx, ds>;
  };

  template <int dx, int ds, int dn>
  class PhaseSpaceT
  {
  public:
    static constexpr int D = dx + ds + dn;
    // the frequency cell (a dummy if dn == 0)
    using NuCell = hyperforest::Cell<(dn > 0 ? dn : 1)>;

    PhaseSpaceT(const dealii::Triangulation<dx> &coarse_space,
                const std::array<int, ds> &      n_ang,
                const std::array<double, ds> &   ang_lo,
                const std::array<double, ds> &   ang_hi,
                const std::array<bool, ds> &     ang_periodic,
                const std::array<int, dn> &      n_nu,
                const std::array<double, dn> &   nu_lo,
                const std::array<double, dn> &   nu_hi,
                const bool                       angle_major = true,
                const bool                       nu_major    = true)
      : p(make(coarse_space, n_ang, ang_lo, ang_hi, ang_periodic, n_nu, nu_lo, nu_hi, angle_major, nu_major))
      , connectivity(p.connectivity)
      , space(p.space)
      , n_ang(p.n_ang)
      , ang_lo(p.ang_lo)
      , ang_hi(p.ang_hi)
    {}

    // the tree of the spatial factor of a tree of the full product
    int tree_x(const int t) const
    {
      if constexpr (dn == 0)
        return p.index.ta(t);
      else
        return p.tree_x(t);
    }
    // the tree of the angular factor of a tree of the full product
    int tree_s(const int t) const
    {
      if constexpr (dn == 0)
        return p.index.tb(t);
      else
        return p.tree_s(t);
    }
    // the tree of the frequency factor of a tree of the full product
    int tree_n(const int t) const
    {
      if constexpr (dn == 0)
        {
          (void)t;
          return 0;
        }
      else
        return p.tree_n(t);
    }
    // the tree of the product X x S of a tree of the full product
    int tree_xs(const int t) const
    {
      if constexpr (dn == 0)
        return t;
      else
        return p.tree_xs(t);
    }
    // the tree of the full product from the trees of the factors
    int tree(const int tx, const int ts, const int tn = 0) const
    {
      if constexpr (dn == 0)
        {
          (void)tn;
          return p.index.tree(tx, ts);
        }
      else
        return p.index_n.tree(p.index_xs.tree(tx, ts), tn);
    }
    // the number of trees of the angular factor
    int n_trees_ang() const
    {
      if constexpr (dn == 0)
        return p.index.nB;
      else
        return p.index_xs.nB;
    }

    void spatial_box(const Cell<D> &c, int &tree, dealii::Point<dx> &lo, double &h) const
    {
      p.spatial_box(c, tree, lo, h);
    }
    void angular_box(const Cell<D> &c, std::array<double, ds> &lo, std::array<double, ds> &hi) const
    {
      p.angular_box(c, lo, hi);
    }
    // the frequency box of c in the physical frequency nu (not in ln(nu))
    void nu_box(const Cell<D> &c, std::array<double, dn> &lo, std::array<double, dn> &hi) const
    {
      if constexpr (dn == 0)
        {
          lo = {};
          hi = {};
        }
      else
        {
          std::array<double, dn> a0, a1;
          p.nu_box(c, a0, a1);
          for (int d = 0; d < dn; ++d)
            {
              lo[d] = std::exp(a0[d]);
              hi[d] = std::exp(a1[d]);
            }
        }
    }
    // the physical width of the frequency box of c
    double nu_width(const Cell<D> &c) const
    {
      if constexpr (dn == 0)
        return 1.0;
      else
        {
          std::array<double, dn> lo, hi;
          nu_box(c, lo, hi);
          double w = 1.0;
          for (int d = 0; d < dn; ++d)
            w *= hi[d] - lo[d];
          return w;
        }
    }
    Cell<dx> spatial_cell(const Cell<D> &c) const
    {
      return p.spatial_cell(c);
    }
    Cell<ds> angular_cell(const Cell<D> &c) const
    {
      return p.angular_cell(c);
    }
    NuCell nu_cell(const Cell<D> &c) const
    {
      if constexpr (dn == 0)
        return NuCell();
      else
        return p.nu_cell(c);
    }

    // the factor of a face: 0 (space), 1 (angle), 2 (frequency)
    static constexpr int face_factor(const int f)
    {
      return f < 2 * dx ? 0 : (f < 2 * dx + 2 * ds ? 1 : 2);
    }
    // the normal axis of the face inside its factor
    static constexpr int face_axis(const int f)
    {
      return f < 2 * dx ? f / 2 : (f < 2 * dx + 2 * ds ? (f - 2 * dx) / 2 : (f - 2 * dx - 2 * ds) / 2);
    }
    // the face of the factor (0, 1, 2) with the normal axis and the side
    static constexpr int face_number(const int factor, const int axis, const int side)
    {
      return 2 * (factor == 0 ? 0 : (factor == 1 ? dx : dx + ds)) + 2 * axis + side;
    }

    typename PhaseSpaceTraits<dx, ds, dn>::Concrete p; // the phase space
    std::shared_ptr<Connectivity<D>> &                connectivity;
    hyperforest::CoarseGeometry<dx> &                 space;
    std::array<int, ds> &                             n_ang;
    std::array<double, ds> &                          ang_lo, ang_hi;

  private:
    static typename PhaseSpaceTraits<dx, ds, dn>::Concrete
    make(const dealii::Triangulation<dx> &coarse_space,
         const std::array<int, ds> &      n_ang,
         const std::array<double, ds> &   ang_lo,
         const std::array<double, ds> &   ang_hi,
         const std::array<bool, ds> &     ang_periodic,
         const std::array<int, dn> &      n_nu,
         const std::array<double, dn> &   nu_lo,
         const std::array<double, dn> &   nu_hi,
         const bool                       angle_major,
         const bool                       nu_major)
    {
      if constexpr (dn == 0)
        {
          (void)n_nu;
          (void)nu_lo;
          (void)nu_hi;
          (void)nu_major;
          return typename PhaseSpaceTraits<dx, ds, dn>::Concrete(
            coarse_space, n_ang, ang_lo, ang_hi, ang_periodic, angle_major);
        }
      else
        return typename PhaseSpaceTraits<dx, ds, dn>::Concrete(coarse_space, n_ang, ang_lo, ang_hi,
                                                                ang_periodic, n_nu, nu_lo, nu_hi,
                                                                angle_major, nu_major);
    }
  };


  // ------------------------------------------------------------------
  // thin facade over the two- and the three-factor basis
  // ------------------------------------------------------------------
  // The dof of the basis function (ix, is, in) has the number
  //     (ix nS + is) nN + in
  // (nN = 1 for dn == 0: the numbering is then the one of the two-factor
  // basis). The frequency factor is the last one.
  template <int dx, int ds, int dn>
  struct TensorDGTraits
  {
    using Concrete = TensorDG3<dx, ds, dn>;
  };
  template <int dx, int ds>
  struct TensorDGTraits<dx, ds, 0>
  {
    using Concrete = hyperforest::TensorDG<dx, ds>;
  };

  template <int dx, int ds, int dn>
  class TensorDGT
  {
  public:
    static constexpr int D = dx + ds + dn;
    using Concrete = typename TensorDGTraits<dx, ds, dn>::Concrete;

    TensorDGT(const unsigned int px, const unsigned int ps, const unsigned int pn)
      : p(make(px, ps, pn))
      , X(p.X)
      , S(p.S)
      , N(nu_of(p))
      , nX(p.nX)
      , nS(p.nS)
      , nN(num_n(p))
      , n(p.n)
    {}

    // the number of the dof (ix, is, in)
    unsigned int dof(const unsigned int ix, const unsigned int is, const unsigned int in) const
    {
      return (ix * nS + is) * nN + in;
    }
    // the indices (ix, is, in) of the dof j
    void split(const unsigned int j, unsigned int &ix, unsigned int &is, unsigned int &in) const
    {
      in = j % nN;
      is = (j / nN) % nS;
      ix = j / (nN * nS);
    }
    double value(const double *c, const double *xi) const
    {
      return p.value(c, xi);
    }
    void transfer(const Cell<D> &now, const CellRelation &rel, const std::vector<Cell<D>> &old_cells,
                  const double *old_data, double *new_data) const
    {
      p.transfer(now, rel, old_cells, old_data, new_data);
    }
    void transfer(const Cell<D> &now, const Relation kind, const int n_old, const Cell<D> *old_cells,
                  const double *old_data, double *new_data) const
    {
      p.transfer(now, kind, n_old, old_cells, old_data, new_data);
    }
    // hp transfer between leaves of different degrees (the same shape as
    // hyperforest::transfer_hp)
    static void transfer_hp(const Cell<D> &now, const TensorDGT &fe_new, const CellRelation &rel,
                            const std::vector<Cell<D>> &old_cells,
                            const std::vector<const TensorDGT *> &old_fe, const std::vector<int64_t> &old_start,
                            const double *old_data, double *new_data)
    {
      if constexpr (dn == 0)
        {
          std::vector<const hyperforest::TensorDG<dx, ds> *> of;
          of.reserve(old_fe.size());
          for (const auto *f : old_fe)
            of.push_back(&f->p);
          hyperforest::transfer_hp(now, fe_new.p, rel, old_cells, of, old_start, old_data, new_data);
        }
      else
        {
          std::vector<const TensorDG3<dx, ds, dn> *> of;
          of.reserve(old_fe.size());
          for (const auto *f : old_fe)
            of.push_back(&f->p);
          transfer_hp3(now, fe_new.p, rel, old_cells, of, old_start, old_data, new_data);
        }
    }

    Concrete                p; // the basis
    // the bases of the factors (the frequency one is a dummy without a
    // frequency axis)
    const hyperforest::TensorLagrange<dx> &X;
    const hyperforest::TensorLagrange<ds> &S;
    const hyperforest::TensorLagrange<(dn > 0 ? dn : 1)> N;
    const unsigned int nX, nS, nN, n;

  private:
    static Concrete make(const unsigned int px, const unsigned int ps, const unsigned int pn)
    {
      if constexpr (dn == 0)
        {
          (void)pn;
          return Concrete(px, ps);
        }
      else
        return Concrete(px, ps, pn);
    }
    // the basis of the frequency factor (a dummy without a frequency axis)
    static hyperforest::TensorLagrange<(dn > 0 ? dn : 1)> nu_of(const Concrete &p)
    {
      if constexpr (dn >= 1)
        return p.N;
      else
        {
          (void)p;
          return hyperforest::TensorLagrange<(dn > 0 ? dn : 1)>(0);
        }
    }
    static unsigned int num_n(const Concrete &p)
    {
      if constexpr (dn == 0)
        {
          (void)p;
          return 1;
        }
      else
        return p.nN;
    }
  };
} // namespace hf3

#endif
