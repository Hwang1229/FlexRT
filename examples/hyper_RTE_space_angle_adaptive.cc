/* ---------------------------------------------------------------------
 *
 * Space-angle adaptive DG solver for the radiative transfer equation in
 * 2D space (x, y) and 2D angle (phi, mu)  ("route A"):
 *
 *   s . grad I + beta I = sigma_s / (4 pi) \int p(s . s') I(s') dOmega' + q
 *   s = (sin(theta) cos(phi), sin(theta) sin(phi)),  mu = cos(theta)
 *   p(cos Theta) = sum_{l=0}^{L} A_l P_l(cos Theta),  A_0 = 1
 *
 * Structure (extends hyper_RTE_space_adaptive_square.cc):
 *
 * - The angular domain [-pi, pi] x [0, 1] is an adaptive quadtree
 *   (angular_mesh). Only mu >= 0 is computed: 2D problems are symmetric
 *   under z -> -z, i.e. I(phi, mu) = I(phi, -mu).
 * - Every active angular cell is a "slab" that owns its own adaptively
 *   refined spatial mesh. A hyper element is (spatial cell) x (angular
 *   cell) with Q1(x) x Q1(Omega) = 16 dofs.
 * - In Cartesian geometry the streaming term has no angular derivative, so
 *   angular cells are coupled only through scattering. Angular cells of
 *   different size therefore need no interface treatment.
 * - Angular refinement splits a slab into 4 slabs, which copy its spatial
 *   mesh. Angular coarsening merges 4 sibling slabs on the union of their
 *   spatial meshes.
 * - Scattering. By the addition theorem with real orthonormal spherical
 *   harmonics R_lm,
 *     sigma_s/(4 pi) \int p I dOmega' = sigma_s sum_{lm} A_l/(2l+1) R_lm(s) M_lm(x),
 *     M_lm(x) = \int_{4pi} R_lm I dOmega.
 *   Only R_lm even in mu (l + |m| even) are needed (I is even in mu);
 *   isotropic scattering is the case L = 0. The moments M_lm are
 *   represented exactly (as Q1 fields) on the union of all spatial meshes,
 *   the "moment mesh": every slab cell contributes at the moment-mesh cell
 *   with the same CellId, the contributions are pushed down the cell
 *   hierarchy with the FE prolongation matrices, and the right-hand-side
 *   integrals \int_K psi_i M_lm are pulled back up with their transposes.
 *   Cost per source iteration O((sum_S N_S + N_moment) n_moments).
 * - Spatial meshes: any mesh of straight-sided quadrilaterals (mesh=...);
 *   all slab meshes and the moment mesh are refinements of the same coarse
 *   mesh, and all geometric operations use the bilinear (Q1) map.
 * - Transport solves: the base angular mesh is cut at phi = 0, +-pi/2, +-pi,
 *   so on axis-parallel faces the upwind side is the same for all
 *   directions of a slab and the slab's transport operator is inverted
 *   exactly by a transport sweep. On general quadrilateral meshes s.n
 *   changes sign on some faces within a slab; the resulting cycles are
 *   broken by lagging couplings (in the order of the cell centres projected
 *   on the slab's mean direction) and the sweep preconditions GMRES. Slabs
 *   are solved in parallel (Jacobi source iteration, warm-started across
 *   cycles).
 * - Indicators:
 *     eta_x(K,S)   ~ h_K ||grad_x I||_{L2(K x S)}       (gradient recovery,
 *                    integrated over the angular cell),
 *     eta_Om(S)^2  ~ h_S \int_D \int_{angular faces} [I]^2   (jumps between
 *                    neighbouring angular cells).
 *   Marking by estimated error reduction per added dof, with a dof budget
 *   per cycle (refining a slab in angle costs 3 x its dofs, refining a
 *   spatial cell 3 x 16).
 *
 * Test cases (case=...):
 *   searchlight : narrow beam (in space and angle) entering through the
 *                 left wall; exact solution for sigma_s = 0.
 *   slab        : isotropic incidence I = 1 (s_x > 0) through the left wall;
 *                 the top and bottom walls carry the plane-parallel solution
 *                 I_pp(x, s_x), so the exact 2D solution is y-invariant,
 *                 I = I_pp(x, s_x). I_pp is computed independently by a 1D
 *                 discrete-ordinates solver with the azimuthally averaged
 *                 phase function sum_l A_l P_l(mu) P_l(mu') (Legendre in
 *                 s_x, not spherical harmonics around z): a check of the
 *                 anisotropic scattering.
 *   equilibrium : (mode) all walls emit I = 1, beta = 1, sigma_s = q = 0.5,
 *                 so I == 1 is exact for any phase function. Space and
 *                 angle are refined and coarsened in a fixed pattern.
 *   source      : isotropic box source (emission density 1 on
 *                 [lo, hi]^dim, src=lo:hi) in an absorber (beta=...),
 *                 vacuum walls: the ray-effect benchmark. Exact uncollided
 *                 flux for sigma_s = 0; ray-effect metrics on circles around
 *                 the source in ray_effect_<tag>.csv, phi_h on a 256^2 grid
 *                 in flux_grid-<tag>-cycle<k>.csv.
 *
 * Usage:
 *   ./hyper_RTE_space_angle_adaptive <space-angle|space-only|equilibrium>
 *       [cycles=8] [sigma=0] [phase=iso|f2|hg:<g>:<L>] [case=searchlight|slab|source]
 *       [level=2] [mesh=square|distorted:<f>|<file>.msh] [dim=2|3] [beta=1]
 *       [src=0.4375:0.5625]
 *   dim   : 2 = 2D space (x, y) x 2D angle (default); 3 = 3D space x full sphere
 *   phase : iso (default), f2 (F2 coefficients as in plane_parallel_phase.cc,
 *           L = 7), hg:<g>:<L> (Henyey-Greenstein, A_l = (2l+1) g^l, l <= L)
 *   level : fixed angular refinement level of space-only runs
 *
 * ---------------------------------------------------------------------
 */

#include <deal.II/base/function.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/parallel.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/precondition_block.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>
#include <deal.II/meshworker/mesh_loop.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/derivative_approximation.h>
#include <deal.II/numerics/vector_tools.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <rte/parallel_tools.h>
#include <rte/space_angle_common.h>

namespace SpaceAngle
{
  using namespace dealii;

  // The active cell of `tria` that contains the cell with id `id` of a
  // (finer or equal) refinement of the same coarse mesh.
  template <int dim>
  typename Triangulation<dim>::cell_iterator
  find_active_ancestor(const Triangulation<dim> &tria, const CellId &id)
  {
    auto cell = tria.create_cell_iterator(
      CellId(id.get_coarse_cell_id(), std::vector<std::uint8_t>()));
    for (const auto c : id.get_child_indices())
    {
      if (!cell->has_children())
        break;
      cell = cell->child(c);
    }
    Assert(!cell->has_children(), ExcMessage("the cell is not a refinement of `tria`"));
    return cell;
  }


  // Sparsity pattern of a slab's hyper system (dof g * nS + j for spatial
  // dof g and angular dof j). A hyper dof couples to all dofs of its own
  // cell and, through each face of the spatial cell, to the neighbour's
  // dofs that are nonzero on that face -- only those enter the upwind flux.
  // (Much smaller than the full flux pattern in 3D: 80 instead of 224
  // entries per row.)
  template <int dim>
  void make_hyper_sparsity(
    const DoFHandler<dim> &                                            dof,
    const std::vector<typename DoFHandler<dim>::active_cell_iterator> &cells,
    const unsigned int                                                 nS,
    SparsityPattern &                                                  sparsity)
  {
    const FiniteElement<dim> &             fe = dof.get_fe();
    const unsigned int                     nX = fe.n_dofs_per_cell();
    std::vector<std::vector<unsigned int>> face_dofs(GeometryInfo<dim>::faces_per_cell);
    for (unsigned int f = 0; f < face_dofs.size(); ++f)
      for (unsigned int i = 0; i < nX; ++i)
        if (fe.has_support_on_face(i, f))
          face_dofs[f].push_back(i);

    // hyper columns of the (spatial) row g = nX k + i, shared by its nS rows
    std::vector<std::vector<types::global_dof_index>> columns(cells.size() * nX);
    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(cells.size()),
      [&](const unsigned int begin, const unsigned int end) {
        std::vector<types::global_dof_index> dK(nX), dN(nX);
        std::vector<std::vector<types::global_dof_index>> spatial(nX);
        for (unsigned int k = begin; k < end; ++k)
        {
          const auto &K = cells[k];
          K->get_dof_indices(dK);
          for (unsigned int i = 0; i < nX; ++i)
            spatial[i] = dK;
          for (const unsigned int f : K->face_indices())
            if (!K->at_boundary(f))
            {
              const unsigned int fN  = K->neighbor_face_no(f);
              const auto         add = [&](const auto &N) {
                N->get_dof_indices(dN);
                for (const unsigned int i : face_dofs[f])
                  for (const unsigned int j : face_dofs[fN])
                    spatial[i].push_back(dN[j]);
              };
              if (K->neighbor(f)->has_children())
                for (unsigned int sf = 0; sf < K->face(f)->n_children(); ++sf)
                  add(K->neighbor_child_on_subface(f, sf));
              else
                add(K->neighbor(f));
            }
          for (unsigned int i = 0; i < nX; ++i)
          {
            std::sort(spatial[i].begin(), spatial[i].end());
            spatial[i].erase(std::unique(spatial[i].begin(), spatial[i].end()), spatial[i].end());
            auto &cols = columns[dK[i]];
            cols.clear();
            for (const auto h : spatial[i])
              for (unsigned int b = 0; b < nS; ++b)
                cols.push_back(h * nS + b);
          }
        }
      },
      16);

    const unsigned int                                    n = columns.size() * nS;
    std::vector<ArrayView<const types::global_dof_index>> rows(n);
    for (unsigned int g = 0; g < columns.size(); ++g)
      for (unsigned int a = 0; a < nS; ++a)
        rows[g * nS + a] = make_array_view(columns[g]);
    sparsity.copy_from(n, n, rows.begin(), rows.end());
  }


  // ------------------------------------------------------------------
  // Slab: one active angular cell with its own spatial mesh
  // ------------------------------------------------------------------
  template <int dim>
  class Slab
  {
  public:
    // Q1(x) x Q1(Omega): 4 x 4 = 16 (2D) or 8 x 4 = 32 (3D) dofs per hyper element
    static constexpr unsigned int nX      = GeometryInfo<dim>::vertices_per_cell;
    static constexpr unsigned int nS      = 4;
    static constexpr unsigned int n_hyper = nX * nS;

    Slab(const ProblemData<dim> &                         data,
         const Triangulation<dim> &                       spatial_mesh,
         const typename Triangulation<2>::cell_iterator &angular_cell);

    void setup();
    void assemble();
    void solve();

    unsigned int n_dofs() const
    {
      return dof_handler.n_dofs() * nS;
    }
    double angular_diameter() const
    {
      return std::sqrt(std::pow(phi_hi - phi_lo, 2) + std::pow(mu_hi - mu_lo, 2));
    }
    // chi_j at the angular point (phi, mu) of this cell (may be on its boundary)
    void angular_basis(const double phi, const double mu, double *chi) const
    {
      const Point<2> u((phi - phi_lo) / (phi_hi - phi_lo), (mu - mu_lo) / (mu_hi - mu_lo));
      for (unsigned int j = 0; j < nS; ++j)
        chi[j] = feS.shape_value(j, u);
    }
    // the spatial DG field x -> sum_j c_j u_j(x)
    void angular_combination(const double *c, Vector<double> &field) const
    {
      field.reinit(dof_handler.n_dofs());
      for (unsigned int g = 0; g < field.size(); ++g)
        for (unsigned int j = 0; j < nS; ++j)
          field(g) += c[j] * solution(g * nS + j);
    }

    const ProblemData<dim> &data;
    const CellId            angular_id;
    const unsigned int      angular_level;
    const double            phi_lo, phi_hi, mu_lo, mu_hi;

    Triangulation<dim>   tria;
    const FE_DGQ<dim>    feX; // spatial basis psi_i
    const FE_DGQ<2>      feS; // angular basis chi_j (on the unit square)
    const MappingQ1<dim> mapping;
    DoFHandler<dim>      dof_handler;
    std::vector<typename DoFHandler<dim>::active_cell_iterator> cells; // by active_cell_index

    // angular quadrature of this cell (3x3 Gauss): directions, weights
    // (incl. dphi dmu), chi_j(Omega_q), and \int_S chi_j dOmega
    std::vector<Tensor<1, dim>> ang_s;
    std::vector<double>         ang_w;
    FullMatrix<double>        ang_chi;
    std::array<double, nS>    ang_int;
    // r(k, j) = \int_S R_k chi_j dOmega for the spherical harmonics R_k
    FullMatrix<double> ang_mom;
    // fine composite rule for integrating the (possibly very narrow) inflow
    // data; empty if the inflow vanishes in this angular cell
    std::vector<Tensor<1, dim>> fine_s;
    std::vector<double>         fine_w, fine_phi, fine_mu;
    FullMatrix<double>        fine_chi;

    Vector<double> solution, rhs, rhs_fixed;

  private:
    SparsityPattern                        sparsity;
    SparseMatrix<double>                   matrix;
    RTETools::TransportSweepPreconditioner sweep;
    bool                                   sweep_ok = false, sweep_exact = false;

  public:
    unsigned int last_iterations = 0; // GMRES steps of the last solve (0: exact sweep)
    unsigned int max_iterations  = 0; // max over the solves since setup()
    unsigned int n_lagged        = 0; // lagged couplings in the sweep
  };


  template <int dim>
  Slab<dim>::Slab(const ProblemData<dim> &                         data,
                  const Triangulation<dim> &                       spatial_mesh,
                  const typename Triangulation<2>::cell_iterator &angular_cell)
    : data(data)
    , angular_id(angular_cell->id())
    , angular_level(angular_cell->level())
    , phi_lo(angular_cell->vertex(0)[0])
    , phi_hi(angular_cell->vertex(3)[0])
    , mu_lo(angular_cell->vertex(0)[1])
    , mu_hi(angular_cell->vertex(3)[1])
    , feX(1)
    , feS(1)
  {
    tria.copy_triangulation(spatial_mesh);
    dof_handler.reinit(tria);
  }


  template <int dim>
  void Slab<dim>::setup()
  {
    max_iterations = 0;
    dof_handler.distribute_dofs(feX);
    cells.resize(tria.n_active_cells());
    for (const auto &cell : dof_handler.active_cell_iterators())
    {
      cells[cell->active_cell_index()] = cell;
      // hyper dof of (spatial dof g, angular dof j) is g * nS + j; the
      // dofs of a cell must be contiguous (true for FE_DGQ)
      Assert(cell->dof_index(0) == nX * cell->active_cell_index(), ExcInternalError());
    }

    make_hyper_sparsity(dof_handler, cells, nS, sparsity);
    matrix.reinit(sparsity);
    solution.reinit(n_dofs());
    rhs.reinit(n_dofs());
    rhs_fixed.reinit(n_dofs());

    const double hphi = phi_hi - phi_lo, hmu = mu_hi - mu_lo;
    const auto   fill_rule = [&](const Quadrature<2> &         quad,
                               std::vector<Tensor<1, dim>> &s,
                               std::vector<double> &       w,
                               FullMatrix<double> &        chi,
                               std::vector<double> *       phis,
                               std::vector<double> *       mus) {
      s.resize(quad.size());
      w.resize(quad.size());
      chi.reinit(nS, quad.size());
      if (phis)
      {
        phis->resize(quad.size());
        mus->resize(quad.size());
      }
      for (unsigned int q = 0; q < quad.size(); ++q)
      {
        const double phi = phi_lo + hphi * quad.point(q)[0];
        const double mu  = mu_lo + hmu * quad.point(q)[1];
        s[q]             = ProblemData<dim>::direction(phi, mu);
        w[q]             = quad.weight(q) * hphi * hmu;
        for (unsigned int j = 0; j < nS; ++j)
          chi(j, q) = feS.shape_value(j, quad.point(q));
        if (phis)
        {
          (*phis)[q] = phi;
          (*mus)[q]  = mu;
        }
      }
    };
    fill_rule(QGauss<2>(3), ang_s, ang_w, ang_chi, nullptr, nullptr);
    for (unsigned int j = 0; j < nS; ++j)
    {
      ang_int[j] = 0;
      for (unsigned int q = 0; q < ang_w.size(); ++q)
        ang_int[j] += ang_chi(j, q) * ang_w[q];
    }

    // angular moments, integrated in (phi, theta) where the spherical
    // harmonics are smooth (sin(theta)^m is not smooth in mu at the pole)
    {
      const SphericalHarmonics &Y = *data.harmonics;
      ang_mom.reinit(Y.size(), nS);
      const QGauss<1>    g(std::max(4u, Y.L / 2 + 3));
      const double       th_lo = std::acos(std::min(1.0, mu_hi));
      const double       th_hi = std::acos(std::max(-1.0, mu_lo));
      const unsigned int n_p   = std::max(1, int(std::ceil(hphi / (numbers::PI / 8))));
      const unsigned int n_t   = std::max(1, int(std::ceil((th_hi - th_lo) / (numbers::PI / 16))));
      const double       hp = hphi / n_p, ht = (th_hi - th_lo) / n_t;
      std::vector<double> R(Y.size());
      double              chi[nS];
      for (unsigned int a = 0; a < n_p; ++a)
        for (unsigned int qa = 0; qa < g.size(); ++qa)
          for (unsigned int b = 0; b < n_t; ++b)
            for (unsigned int qb = 0; qb < g.size(); ++qb)
            {
              const double phi = phi_lo + (a + g.point(qa)[0]) * hp;
              const double th  = th_lo + (b + g.point(qb)[0]) * ht;
              const double mu  = std::cos(th);
              const double w   = g.weight(qa) * hp * g.weight(qb) * ht * std::sin(th);
              Y.evaluate(phi, mu, R.data());
              angular_basis(phi, mu, chi);
              for (unsigned int k = 0; k < Y.size(); ++k)
                for (unsigned int j = 0; j < nS; ++j)
                  ang_mom(k, j) += w * R[k] * chi[j];
            }
    }

    fine_s.clear();
    fine_w.clear();
    if (data.inflow_in_angular_cell(phi_lo, phi_hi, mu_lo, mu_hi))
    {
      // sub-cells of at most pi/64 x 1/32 (the beam is pi/8 x 0.3 wide)
      unsigned int n_sub = data.test_case == ProblemData<dim>::Case::slab ? 2 : 1;
      if (data.test_case == ProblemData<dim>::Case::searchlight)
        n_sub = std::min(32u,
                         static_cast<unsigned int>(std::ceil(
                           std::max(hphi / (numbers::PI / 64), hmu / (1.0 / 32)))));
      fill_rule(QIterated<2>(QGauss<1>(3), n_sub), fine_s, fine_w, fine_chi, &fine_phi, &fine_mu);
    }
  }


  template <int dim>
  struct ScratchData
  {
    ScratchData(const Mapping<dim> &mapping, const FiniteElement<dim> &fe)
      : fe_values(mapping, fe, QGauss<dim>(2), update_values | update_gradients | update_JxW_values)
      , fe_interface_values(mapping, fe, QGauss<dim - 1>(2),
                            update_values | update_JxW_values | update_normal_vectors)
      , fe_face_fine(mapping, fe, QIterated<dim - 1>(QGauss<1>(3), 4),
                     update_values | update_quadrature_points | update_JxW_values |
                       update_normal_vectors)
    {}
    ScratchData(const ScratchData &s)
      : fe_values(s.fe_values.get_mapping(), s.fe_values.get_fe(), s.fe_values.get_quadrature(),
                  s.fe_values.get_update_flags())
      , fe_interface_values(s.fe_interface_values.get_mapping(), s.fe_interface_values.get_fe(),
                            s.fe_interface_values.get_quadrature(),
                            s.fe_interface_values.get_update_flags())
      , fe_face_fine(s.fe_face_fine.get_mapping(), s.fe_face_fine.get_fe(),
                     s.fe_face_fine.get_quadrature(), s.fe_face_fine.get_update_flags())
    {}
    FEValues<dim>          fe_values;
    FEInterfaceValues<dim> fe_interface_values;
    FEFaceValues<dim>      fe_face_fine;
  };

  struct CopyDataFace
  {
    FullMatrix<double>                   cell_matrix;
    std::vector<types::global_dof_index> joint_dof_indices;
  };

  struct CopyData
  {
    FullMatrix<double>                   cell_matrix;
    Vector<double>                       cell_rhs;
    std::vector<types::global_dof_index> local_dof_indices;
    std::vector<CopyDataFace>            face_data;
  };

  // hyper dof indices g * nS + j of the spatial dofs g
  void hyper_dof_indices(const std::vector<types::global_dof_index> &dofs_X,
                         const unsigned int                          nS,
                         std::vector<types::global_dof_index> &      dofs)
  {
    dofs.resize(dofs_X.size() * nS);
    for (unsigned int i = 0; i < dofs_X.size(); ++i)
      for (unsigned int j = 0; j < nS; ++j)
        dofs[i * nS + j] = dofs_X[i] * nS + j;
  }


  // Upwind DG transport (strong form, as in hyper_RTE_space_adaptive_square.cc)
  // plus extinction; boundary inflow and the volume source on the right-hand
  // side. Scattering is added to the right-hand side by the source iteration.
  template <int dim>
  void Slab<dim>::assemble()
  {
    using Iterator      = typename DoFHandler<dim>::active_cell_iterator;
    const double   beta = data.beta;
    const double   tol  = 1e-10;
    const unsigned nq_S = ang_w.size();

    const auto cell_worker = [&](const Iterator &cell, ScratchData<dim> &scratch, CopyData &copy) {
      FEValues<dim> &fe_v = scratch.fe_values;
      fe_v.reinit(cell);
      copy.cell_matrix.reinit(n_hyper, n_hyper);
      copy.cell_rhs.reinit(n_hyper);
      std::vector<types::global_dof_index> dofs_X(nX);
      cell->get_dof_indices(dofs_X);
      hyper_dof_indices(dofs_X, nS, copy.local_dof_indices);

      // Case::source: the box source integrated exactly over the part of an
      // axis-parallel cell inside it (q = Q / 4pi is isotropic, so the
      // angular factor is \int_S chi_j); pointwise at the Gauss points on
      // other cells
      const bool box_source = data.test_case == ProblemData<dim>::Case::source;
      if (box_source)
      {
        Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell], lo, hi;
        for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_cell; ++v)
          vertices[v] = cell->vertex(v);
        if (axis_parallel_box(vertices, lo, hi))
        {
          std::vector<Point<dim>> xi;
          std::vector<double>     wq;
          data.source_quadrature(lo, hi, xi, wq);
          for (unsigned int q = 0; q < xi.size(); ++q)
            for (unsigned int iX = 0; iX < nX; ++iX)
            {
              const double v = data.source_Q / (4 * numbers::PI) * wq[q] * feX.shape_value(iX, xi[q]);
              for (unsigned int iS = 0; iS < nS; ++iS)
                copy.cell_rhs(iX * nS + iS) += v * ang_int[iS];
            }
        }
        else
          for (unsigned int qx = 0; qx < fe_v.n_quadrature_points; ++qx)
          {
            const double q =
              data.volume_source(RTETools::q1_map(cell, fe_v.get_quadrature().point(qx)), 0.0, 0.0);
            for (unsigned int iX = 0; iX < nX; ++iX)
              for (unsigned int iS = 0; iS < nS; ++iS)
                copy.cell_rhs(iX * nS + iS) += q * fe_v.shape_value(iX, qx) * fe_v.JxW(qx) * ang_int[iS];
          }
      }

      for (unsigned int qx = 0; qx < fe_v.n_quadrature_points; ++qx)
        for (unsigned int qa = 0; qa < nq_S; ++qa)
        {
          const double w = fe_v.JxW(qx) * ang_w[qa];
          for (unsigned int iX = 0; iX < nX; ++iX)
            for (unsigned int iS = 0; iS < nS; ++iS)
            {
              const double vi = fe_v.shape_value(iX, qx) * ang_chi(iS, qa) * w;
              if (!box_source)
                copy.cell_rhs(iX * nS + iS) += data.q_source * vi;
              for (unsigned int jX = 0; jX < nX; ++jX)
              {
                const double sgrad = ang_s[qa] * fe_v.shape_grad(jX, qx);
                const double val   = sgrad + beta * fe_v.shape_value(jX, qx);
                for (unsigned int jS = 0; jS < nS; ++jS)
                  copy.cell_matrix(iX * nS + iS, jX * nS + jS) += vi * val * ang_chi(jS, qa);
              }
            }
        }
    };

    const auto boundary_worker =
      [&](const Iterator &cell, const unsigned int &face_no, ScratchData<dim> &scratch, CopyData &copy) {
        scratch.fe_interface_values.reinit(cell, face_no);
        const FEFaceValuesBase<dim> &fe_face = scratch.fe_interface_values.get_fe_face_values(0);
        const auto &               normals = fe_face.get_normal_vectors();

        // outflow part of the boundary term: -(s.n) I phi_i on s.n < 0
        for (unsigned int qx = 0; qx < fe_face.n_quadrature_points; ++qx)
          for (unsigned int qa = 0; qa < nq_S; ++qa)
          {
            const double sn = ang_s[qa] * normals[qx];
            if (sn >= tol)
              continue;
            const double w = -sn * fe_face.JxW(qx) * ang_w[qa];
            for (unsigned int iX = 0; iX < nX; ++iX)
              for (unsigned int iS = 0; iS < nS; ++iS)
              {
                const double vi = fe_face.shape_value(iX, qx) * ang_chi(iS, qa) * w;
                for (unsigned int jX = 0; jX < nX; ++jX)
                  for (unsigned int jS = 0; jS < nS; ++jS)
                    copy.cell_matrix(iX * nS + iS, jX * nS + jS) +=
                      vi * fe_face.shape_value(jX, qx) * ang_chi(jS, qa);
              }
          }

        // inflow data: -(s.n) g phi_i on s.n < 0, with fine rules in x and Omega
        const types::boundary_id boundary_id = cell->face(face_no)->boundary_id();
        if (fine_w.empty() || !data.inflow_on_boundary(boundary_id))
          return;
        FEFaceValues<dim> &ff = scratch.fe_face_fine;
        ff.reinit(cell, face_no);
        for (unsigned int qx = 0; qx < ff.n_quadrature_points; ++qx)
          for (unsigned int qa = 0; qa < fine_w.size(); ++qa)
          {
            const double sn = fine_s[qa] * ff.normal_vector(qx);
            if (sn >= tol)
              continue;
            const double g =
              data.inflow(ff.quadrature_point(qx), fine_phi[qa], fine_mu[qa], boundary_id);
            if (g == 0.0)
              continue;
            const double w = -sn * g * ff.JxW(qx) * fine_w[qa];
            for (unsigned int iX = 0; iX < nX; ++iX)
              for (unsigned int iS = 0; iS < nS; ++iS)
                copy.cell_rhs(iX * nS + iS) += ff.shape_value(iX, qx) * fine_chi(iS, qa) * w;
          }
      };

    const auto face_worker = [&](const Iterator &    cell,
                                 const unsigned int &f,
                                 const unsigned int &sf,
                                 const Iterator &    ncell,
                                 const unsigned int &nf,
                                 const unsigned int &nsf,
                                 ScratchData<dim> &  scratch,
                                 CopyData &          copy) {
      FEInterfaceValues<dim> &fe_iv = scratch.fe_interface_values;
      fe_iv.reinit(cell, f, sf, ncell, nf, nsf);
      copy.face_data.emplace_back();
      CopyDataFace &     cdf     = copy.face_data.back();
      const unsigned int n_dofs  = fe_iv.n_current_interface_dofs();
      const auto &       normals = fe_iv.get_normal_vectors();
      hyper_dof_indices(fe_iv.get_interface_dof_indices(), nS, cdf.joint_dof_indices);
      cdf.cell_matrix.reinit(n_dofs * nS, n_dofs * nS);

      // upwind flux: test function on the downwind side, jump of the trial
      for (unsigned int qx = 0; qx < fe_iv.n_quadrature_points; ++qx)
        for (unsigned int qa = 0; qa < nq_S; ++qa)
        {
          const double sn = ang_s[qa] * normals[qx];
          const double w  = -sn * fe_iv.JxW(qx) * ang_w[qa];
          for (unsigned int iX = 0; iX < n_dofs; ++iX)
          {
            const double vX = fe_iv.shape_value(sn < tol, iX, qx) * w;
            if (vX == 0.0)
              continue;
            for (unsigned int jX = 0; jX < n_dofs; ++jX)
            {
              const double uX = vX * fe_iv.jump_in_shape_values(jX, qx);
              for (unsigned int iS = 0; iS < nS; ++iS)
                for (unsigned int jS = 0; jS < nS; ++jS)
                  cdf.cell_matrix(iX * nS + iS, jX * nS + jS) +=
                    uX * ang_chi(iS, qa) * ang_chi(jS, qa);
            }
          }
        }
    };

    // zero entries are skipped (elide_zero_values): the sparsity pattern only
    // contains the couplings of dofs that are nonzero on a common face
    const auto copier = [&](const CopyData &c) {
      matrix.add(c.local_dof_indices, c.cell_matrix);
      for (unsigned int i = 0; i < c.local_dof_indices.size(); ++i)
        rhs_fixed(c.local_dof_indices[i]) += c.cell_rhs(i);
      for (const auto &cdf : c.face_data)
        matrix.add(cdf.joint_dof_indices, cdf.cell_matrix);
    };

    ScratchData<dim> scratch(mapping, feX);
    CopyData    copy;
    MeshWorker::mesh_loop(dof_handler.begin_active(),
                          dof_handler.end(),
                          cell_worker,
                          copier,
                          scratch,
                          copy,
                          MeshWorker::assemble_own_cells | MeshWorker::assemble_boundary_faces |
                            MeshWorker::assemble_own_interior_faces_once,
                          boundary_worker,
                          face_worker);

    // If the upwind direction of every face is the same for all directions
    // of the slab (always the case for axis-parallel faces, since the
    // angular mesh is cut at phi = 0, +-pi/2, +-pi), the matrix is block
    // triangular in flow order, the sweep is its exact inverse and the
    // matrix is no longer needed. On general quadrilateral meshes s.n
    // changes sign on some faces within the slab; the cycles this creates
    // are broken by lagging couplings in the order of the cell centres
    // projected on the slab's mean direction, and the sweep is used as a
    // preconditioner for GMRES.
    const Tensor<1, dim> s_mean =
      ProblemData<dim>::direction(0.5 * (phi_lo + phi_hi), 0.5 * (mu_lo + mu_hi));
    std::vector<double> priority(cells.size());
    for (unsigned int k = 0; k < cells.size(); ++k)
      priority[k] = s_mean * cells[k]->center();
    sweep_ok    = sweep.initialize(matrix, n_hyper, &priority);
    sweep_exact = sweep_ok && sweep.is_exact();
    n_lagged    = sweep.n_lagged_couplings();
    if (sweep_exact)
    {
      matrix.clear();
      sparsity.reinit(0, 0, 0);
    }
  }


  template <int dim>
  void Slab<dim>::solve()
  {
    last_iterations = 0;
    if (sweep_exact)
    {
      sweep.vmult(solution, rhs);
      return;
    }
    SolverControl               control(1000, 1e-12 * rhs.l2_norm());
    SolverGMRES<Vector<double>> solver(control);
    if (sweep_ok)
      solver.solve(matrix, solution, rhs, sweep);
    else
    {
      PreconditionBlockSSOR<SparseMatrix<double>> preconditioner;
      preconditioner.initialize(matrix, n_hyper);
      solver.solve(matrix, solution, rhs, preconditioner);
    }
    last_iterations = control.last_step();
    max_iterations  = std::max(max_iterations, last_iterations);
  }


  // Gradient recovery as DerivativeApproximation::approximate_gradient
  // (least-squares fit of the differences of cell-centre values to all face
  // neighbours, |Y^{-1} sum_N y_N (u_N - u_K) / |x_N - x_K||), but without
  // constructing an FEValues object per cell: that takes a process-wide
  // lock in deal.II (Subscriptor) and serialises the parallel slabs.
  template <int dim>
  void approximate_gradient(const Slab<dim> &slab, const Vector<double> &field, Vector<float> &grad)
  {
    constexpr unsigned int nX = Slab<dim>::nX;
    const unsigned int     n  = slab.cells.size();
    double                 c_shape[nX];
    std::vector<double>    center_value(n);
    Point<dim>             center;
    for (unsigned int d = 0; d < dim; ++d)
      center[d] = 0.5;
    for (unsigned int i = 0; i < nX; ++i)
      c_shape[i] = slab.feX.shape_value(i, center);
    std::vector<types::global_dof_index> dofs(nX);
    for (unsigned int k = 0; k < n; ++k)
    {
      slab.cells[k]->get_dof_indices(dofs);
      center_value[k] = 0;
      for (unsigned int i = 0; i < nX; ++i)
        center_value[k] += field(dofs[i]) * c_shape[i];
    }
    grad.reinit(n);
    for (unsigned int k = 0; k < n; ++k)
    {
      const auto &   cell = slab.cells[k];
      Tensor<2, dim> Y;
      Tensor<1, dim> g;
      const auto     add  = [&](const auto &neighbor) {
        Tensor<1, dim> y      = neighbor->center() - cell->center();
        const double distance = y.norm();
        y /= distance;
        Y += outer_product(y, y);
        g += y * (center_value[neighbor->active_cell_index()] - center_value[k]) / distance;
      };
      for (const unsigned int f : cell->face_indices())
        if (!cell->at_boundary(f))
        {
          if (cell->neighbor(f)->has_children())
            for (unsigned int sf = 0; sf < cell->face(f)->n_children(); ++sf)
              add(cell->neighbor_child_on_subface(f, sf));
          else
            add(cell->neighbor(f));
        }
      AssertThrow(determinant(Y) != 0, ExcMessage("insufficient directions"));
      grad(k) = (invert(Y) * g).norm();
    }
  }


  // ------------------------------------------------------------------
  // The space-angle adaptive problem
  // ------------------------------------------------------------------
  enum class Mode
  {
    space_angle,
    space_only,
    equilibrium_test
  };

  template <int dim>
  class SpaceAngleProblem
  {
  public:
    SpaceAngleProblem(const ProblemData<dim> &data,
                      const Mode         mode,
                      const unsigned int fixed_angular_level,
                      const std::string &mesh_spec,
                      const std::string &tag);
    void run(const unsigned int n_cycles);

  private:
    void         make_initial_meshes();
    void         setup_and_assemble();
    void         build_moment_mesh();
    void         compute_moments(std::vector<double> &moments) const;
    void         set_scattering_rhs();
    void         update_scalar_flux();
    unsigned int source_iteration();
    void         estimate();
    void         mark(const unsigned int cycle);
    void         refine();
    double       scalar_flux_error(double &norm_exact) const;
    double       equilibrium_error() const;
    void         output(const unsigned int cycle, const bool last) const;
    void         indicator_grid(const unsigned int cycle) const; // case=source diagnostics

    ProblemData<dim>  data;
    const Mode        mode;
    const unsigned    fixed_angular_level;
    const std::string tag;

    const std::string             mesh_spec;
    unsigned int                  base_spatial_level = 0; // no coarsening below
    static constexpr unsigned int max_spatial_level   = 9;
    static constexpr unsigned int max_angular_level   = 6;
    static constexpr double       growth_per_cycle    = 1.0; // dof budget
    static constexpr double       coarsen_ratio       = 0.01;

    Triangulation<dim>                   base_spatial_mesh;
    Triangulation<2>                   angular_mesh;
    std::vector<std::unique_ptr<Slab<dim>>> slabs; // by angular active_cell_index

    // Angular moments M_k = \int R_k I dOmega as Q1 fields on the union of
    // all spatial meshes ("moment mesh"); mom[dof * n_mom + k] for the dofs
    // of the moment mesh (DG numbering: dof = nX * active_cell_index + i).
    std::unique_ptr<Triangulation<dim>>                moment_mesh;
    const FE_DGQ<dim>                                  fe_moment;
    std::unique_ptr<DoFHandler<dim>>                   moment_dof;
    std::vector<typename DoFHandler<dim>::active_cell_iterator> moment_cells;
    std::vector<double>                              mom;
    Vector<double>                                   phi; // scalar flux sqrt(4 pi) M_00

    // all cells of the moment mesh (also inactive ones), numbered level by
    // level: global number = level_offset[level] + index
    std::vector<unsigned int>              level_offset;
    std::vector<unsigned int>              active_global;  // active cell -> global
    std::vector<std::vector<unsigned int>> slab_to_moment; // [slab][cell] -> global
    std::vector<unsigned int>              contrib_start;  // CSR: slab cells at
    std::vector<std::pair<unsigned int, unsigned int>> contrib; // each moment cell
    std::array<FullMatrix<double>, GeometryInfo<dim>::max_children_per_cell>
                        prolongation; // Q1 mother -> child c
    std::vector<double> moment_mass;  // nX x nX Q1 mass matrix per active cell
    std::vector<double>                    scatter_coef;   // A_l / (2l + 1)

    std::vector<Vector<float>> eta_x; // [slab][spatial cell]
    std::vector<double>        eta_s; // [slab]

    mutable TimerOutput timer;
  };


  template <int dim>
  SpaceAngleProblem<dim>::SpaceAngleProblem(const ProblemData<dim> &data,
                                       const Mode         mode,
                                       const unsigned int fixed_angular_level,
                                       const std::string &mesh_spec,
                                       const std::string &tag)
    : data(data)
    , mode(mode)
    , fixed_angular_level(fixed_angular_level)
    , tag(tag)
    , mesh_spec(mesh_spec)
    , fe_moment(1)
    , timer(std::cout, TimerOutput::never, TimerOutput::wall_times)
  {
    for (unsigned int c = 0; c < GeometryInfo<dim>::max_children_per_cell; ++c)
      prolongation[c] =
        fe_moment.get_prolongation_matrix(c, RefinementCase<dim>::isotropic_refinement);
    const SphericalHarmonics &Y = *data.harmonics;
    for (unsigned int k = 0; k < Y.size(); ++k)
      scatter_coef.push_back(data.phase_A[Y.degree[k]] / (2.0 * Y.degree[k] + 1.0));
  }


  template <int dim>
  void SpaceAngleProblem<dim>::make_initial_meshes()
  {
    // spatial mesh: any mesh of straight-sided quadrilaterals / hexahedra
    //   square         : unit square / cube, 8^dim cells
    //   distorted:<f>  : the same with interior vertices moved randomly by
    //                    up to f x the local edge length
    //   <file>.msh     : gmsh mesh (quadrilaterals / hexahedra)
    // Non-uniform starting meshes are flattened so that all slab meshes
    // and the moment mesh are refinements of the same coarse mesh.
    if (mesh_spec == "square")
    {
      GridGenerator::hyper_cube(base_spatial_mesh, 0.0, 1.0);
      base_spatial_mesh.refine_global(3);
      base_spatial_level = 3;
    }
    else
    {
      Triangulation<dim> mesh;
      if (mesh_spec.rfind("distorted:", 0) == 0)
      {
        GridGenerator::hyper_cube(mesh, 0.0, 1.0);
        mesh.refine_global(3);
        GridTools::distort_random(std::stod(mesh_spec.substr(10)), mesh, true, 1);
      }
      else
      {
        std::ifstream in(mesh_spec);
        AssertThrow(in, ExcMessage("cannot open mesh file " + mesh_spec));
        GridIn<dim> grid_in;
        grid_in.attach_triangulation(mesh);
        grid_in.read_msh(in);
      }
      GridGenerator::flatten_triangulation(mesh, base_spatial_mesh);
      base_spatial_level = 0;
    }
    // boundary ids from the geometry of the unit square / cube (see
    // ProblemData::inflow); 2 dim for any other boundary
    for (const auto &cell : base_spatial_mesh.active_cell_iterators())
      for (const unsigned int f : cell->face_indices())
        if (cell->at_boundary(f))
        {
          const Point<dim>   c  = cell->face(f)->center();
          types::boundary_id id = 2 * dim;
          for (unsigned int d = 0; d < dim && id == 2 * dim; ++d)
            if (std::abs(c[d]) < 1e-10)
              id = 2 * d;
            else if (std::abs(c[d] - 1) < 1e-10)
              id = 2 * d + 1;
          cell->face(f)->set_boundary_id(id);
        }

    // phi in [-pi, pi] cut at -pi/2, 0, pi/2, and in 3D mu in [-1, 1] cut at
    // 0 (octants: the signs of s_x, s_y, s_z are fixed within a slab); in 2D
    // mu in [0, 1] (symmetry)
    GridGenerator::subdivided_hyper_rectangle(angular_mesh,
                                              std::vector<unsigned int>{4, dim == 3 ? 2u : 1u},
                                              Point<2>(-numbers::PI, ProblemData<dim>::mu_min),
                                              Point<2>(numbers::PI, 1.0));
    if (mode == Mode::space_only)
      angular_mesh.refine_global(fixed_angular_level);

    for (const auto &cell : angular_mesh.active_cell_iterators())
      slabs.push_back(std::make_unique<Slab<dim>>(data, base_spatial_mesh, cell));
  }


  template <int dim>
  void SpaceAngleProblem<dim>::setup_and_assemble()
  {
    TimerOutput::Scope t(timer, "setup + assemble slabs");
    // In 3D the slabs are processed one at a time (each in parallel
    // internally): a slab's assembled matrix is large until the sweep has
    // been built from it and the matrix released.
    if (dim == 3)
      for (auto &slab : slabs)
      {
        slab->setup();
        slab->assemble();
      }
    else
      parallel::apply_to_subranges(
        0u,
        static_cast<unsigned int>(slabs.size()),
        [&](const unsigned int begin, const unsigned int end) {
          for (unsigned int s = begin; s < end; ++s)
          {
            slabs[s]->setup();
            slabs[s]->assemble();
          }
        },
        1);
  }


  template <int dim>
  void SpaceAngleProblem<dim>::build_moment_mesh()
  {
    TimerOutput::Scope t(timer, "moment mesh");
    const unsigned int n_mom = data.harmonics->size();
    auto               mesh  = std::make_unique<Triangulation<dim>>();
    mesh->copy_triangulation(slabs[0]->tria);
    for (unsigned int s = 1; s < slabs.size(); ++s)
    {
      auto next = std::make_unique<Triangulation<dim>>();
      GridGenerator::create_union_triangulation(*mesh, slabs[s]->tria, *next);
      mesh = std::move(next);
    }
    auto dof = std::make_unique<DoFHandler<dim>>(*mesh);
    dof->distribute_dofs(fe_moment);

    // initial guess: the previous moments, interpolated (exactly, since the
    // meshes are nested or coarser) onto the new moment mesh
    std::vector<double> new_mom(dof->n_dofs() * n_mom, 0.0);
    if (moment_dof)
    {
      Vector<double> old_k(moment_dof->n_dofs()), new_k(dof->n_dofs());
      for (unsigned int k = 0; k < n_mom; ++k)
      {
        for (unsigned int i = 0; i < old_k.size(); ++i)
          old_k(i) = mom[i * n_mom + k];
        VectorTools::interpolate_to_different_mesh(*moment_dof, old_k, *dof, new_k);
        for (unsigned int i = 0; i < new_k.size(); ++i)
          new_mom[i * n_mom + k] = new_k(i);
      }
    }
    moment_dof.reset(); // before the triangulation it refers to
    moment_mesh = std::move(mesh);
    moment_dof  = std::move(dof);
    mom         = std::move(new_mom);

    moment_cells.resize(moment_mesh->n_active_cells());
    for (const auto &cell : moment_dof->active_cell_iterators())
    {
      moment_cells[cell->active_cell_index()] = cell;
      Assert(cell->dof_index(0) == Slab<dim>::nX * cell->active_cell_index(), ExcInternalError());
    }

    // Q1 mass matrices \int_C psi_i psi_j dx (exact with 3^dim Gauss
    // points: the Jacobian determinant of the d-linear map has degree
    // dim - 1 in each direction)
    {
      constexpr unsigned int nX = Slab<dim>::nX;
      const QGauss<dim>      q(3);
      moment_mass.assign(moment_cells.size() * nX * nX, 0.0);
      for (unsigned int c = 0; c < moment_cells.size(); ++c)
        for (unsigned int k = 0; k < q.size(); ++k)
        {
          const double JxW = RTETools::q1_JxW(moment_cells[c], q.point(k), q.weight(k));
          for (unsigned int i = 0; i < nX; ++i)
            for (unsigned int j = 0; j < nX; ++j)
              moment_mass[(c * nX + i) * nX + j] +=
                fe_moment.shape_value(i, q.point(k)) * fe_moment.shape_value(j, q.point(k)) * JxW;
        }
    }

    // cell hierarchy of the moment mesh
    const unsigned int n_levels = moment_mesh->n_levels();
    level_offset.assign(n_levels + 1, 0);
    for (unsigned int l = 0; l < n_levels; ++l)
      level_offset[l + 1] = level_offset[l] + moment_mesh->n_raw_cells(l);
    active_global.resize(moment_cells.size());
    for (unsigned int c = 0; c < moment_cells.size(); ++c)
      active_global[c] = level_offset[moment_cells[c]->level()] + moment_cells[c]->index();

    // every slab cell exists (active or not) in the moment mesh
    slab_to_moment.assign(slabs.size(), {});
    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(slabs.size()),
      [&](const unsigned int begin, const unsigned int end) {
        for (unsigned int s = begin; s < end; ++s)
        {
          auto &map = slab_to_moment[s];
          map.resize(slabs[s]->cells.size());
          for (unsigned int k = 0; k < map.size(); ++k)
          {
            const auto C = moment_mesh->create_cell_iterator(slabs[s]->cells[k]->id());
            map[k]       = level_offset[C->level()] + C->index();
          }
        }
      },
      1);
    contrib_start.assign(level_offset.back() + 1, 0);
    for (const auto &map : slab_to_moment)
      for (const unsigned int g : map)
        ++contrib_start[g + 1];
    for (unsigned int g = 0; g < level_offset.back(); ++g)
      contrib_start[g + 1] += contrib_start[g];
    contrib.resize(contrib_start.back());
    std::vector<unsigned int> fill(contrib_start.begin(), contrib_start.end() - 1);
    for (unsigned int s = 0; s < slabs.size(); ++s)
      for (unsigned int k = 0; k < slab_to_moment[s].size(); ++k)
        contrib[fill[slab_to_moment[s][k]]++] = {s, k};
  }


  // M_k = sum_S \int_S R_k I dOmega (times 2 in 2D: the mu < 0 half).
  // Each slab cell's contribution (a Q1 field) is added at the moment-mesh
  // cell with the same CellId and then prolongated down the hierarchy,
  // which is exact for Q1 fields on nested meshes.
  template <int dim>
  void SpaceAngleProblem<dim>::compute_moments(std::vector<double> &moments) const
  {
    const unsigned int  n_mom = data.harmonics->size(), nX = Slab<dim>::nX, nS = Slab<dim>::nS;
    const unsigned int  n_all = level_offset.back();
    const double        factor = ProblemData<dim>::mu_symmetric ? 2.0 : 1.0;
    std::vector<double> coef(std::size_t(n_all) * nX * n_mom, 0.0);

    parallel::apply_to_subranges(
      0u,
      n_all,
      [&](const unsigned int begin, const unsigned int end) {
        for (unsigned int g = begin; g < end; ++g)
          for (unsigned int e = contrib_start[g]; e < contrib_start[g + 1]; ++e)
          {
            const Slab<dim> &slab = *slabs[contrib[e].first];
            const unsigned int k = contrib[e].second; // spatial dofs nX k + i
            for (unsigned int i = 0; i < nX; ++i)
            {
              double *c = &coef[(std::size_t(g) * nX + i) * n_mom];
              for (unsigned int j = 0; j < nS; ++j)
              {
                const double u = factor * slab.solution((nX * k + i) * nS + j);
                for (unsigned int kk = 0; kk < n_mom; ++kk)
                  c[kk] += u * slab.ang_mom(kk, j);
              }
            }
          }
      },
      64);

    for (unsigned int l = 0; l + 1 < moment_mesh->n_levels(); ++l)
      parallel::apply_to_subranges(
        0u,
        moment_mesh->n_raw_cells(l),
        [&](const unsigned int begin, const unsigned int end) {
          for (unsigned int index = begin; index < end; ++index)
          {
            const typename Triangulation<dim>::cell_iterator cell(moment_mesh.get(), l, index);
            if (!cell->used() || !cell->has_children())
              continue;
            const double *pc = &coef[(std::size_t(level_offset[l]) + index) * nX * n_mom];
            for (unsigned int ch = 0; ch < GeometryInfo<dim>::max_children_per_cell; ++ch)
            {
              const unsigned int gch = level_offset[l + 1] + cell->child(ch)->index();
              for (unsigned int i = 0; i < nX; ++i)
              {
                double *c = &coef[(std::size_t(gch) * nX + i) * n_mom];
                for (unsigned int j = 0; j < nX; ++j)
                {
                  const double p = prolongation[ch](i, j);
                  if (p != 0.0)
                    for (unsigned int kk = 0; kk < n_mom; ++kk)
                      c[kk] += p * pc[j * n_mom + kk];
                }
              }
            }
          }
        },
        64);

    moments.resize(moment_cells.size() * nX * n_mom);
    for (unsigned int c = 0; c < moment_cells.size(); ++c)
      std::copy(&coef[std::size_t(active_global[c]) * nX * n_mom],
                &coef[(std::size_t(active_global[c]) + 1) * nX * n_mom],
                &moments[std::size_t(c) * nX * n_mom]);
  }


  // rhs = rhs_fixed + sigma_s sum_k A_l/(2l+1) \int_S chi_j R_k dOmega \int_K psi_i M_k dx.
  // The spatial integrals are computed on the active moment-mesh cells and
  // restricted up the hierarchy (transposed prolongation) to the cells that
  // coincide with the slab cells: exact, O(N_moment + sum_S N_S) per moment.
  template <int dim>
  void SpaceAngleProblem<dim>::set_scattering_rhs()
  {
    const unsigned int  n_mom = data.harmonics->size(), nX = Slab<dim>::nX, nS = Slab<dim>::nS;
    const unsigned int  n_all = level_offset.back();
    std::vector<double> integ(std::size_t(n_all) * nX * n_mom, 0.0);

    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(moment_cells.size()),
      [&](const unsigned int begin, const unsigned int end) {
        for (unsigned int c = begin; c < end; ++c)
        {
          const double *M = &moment_mass[std::size_t(c) * nX * nX];
          const double *m = &mom[std::size_t(c) * nX * n_mom];
          double       *I = &integ[std::size_t(active_global[c]) * nX * n_mom];
          for (unsigned int i = 0; i < nX; ++i)
            for (unsigned int j = 0; j < nX; ++j)
              for (unsigned int kk = 0; kk < n_mom; ++kk)
                I[i * n_mom + kk] += M[i * nX + j] * m[j * n_mom + kk];
        }
      },
      64);

    for (int l = int(moment_mesh->n_levels()) - 2; l >= 0; --l)
      parallel::apply_to_subranges(
        0u,
        moment_mesh->n_raw_cells(l),
        [&](const unsigned int begin, const unsigned int end) {
          for (unsigned int index = begin; index < end; ++index)
          {
            const typename Triangulation<dim>::cell_iterator cell(moment_mesh.get(), l, index);
            if (!cell->used() || !cell->has_children())
              continue;
            double *I = &integ[(std::size_t(level_offset[l]) + index) * nX * n_mom];
            for (unsigned int ch = 0; ch < GeometryInfo<dim>::max_children_per_cell; ++ch)
            {
              const double *Ic =
                &integ[(std::size_t(level_offset[l + 1]) + cell->child(ch)->index()) * nX * n_mom];
              for (unsigned int j = 0; j < nX; ++j)
                for (unsigned int i = 0; i < nX; ++i)
                {
                  const double p = prolongation[ch](j, i);
                  if (p != 0.0)
                    for (unsigned int kk = 0; kk < n_mom; ++kk)
                      I[i * n_mom + kk] += p * Ic[j * n_mom + kk];
                }
            }
          }
        },
        64);

    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(slabs.size()),
      [&](const unsigned int begin, const unsigned int end) {
        std::vector<double> rk(n_mom);
        for (unsigned int s = begin; s < end; ++s)
        {
          Slab<dim> &slab = *slabs[s];
          slab.rhs   = slab.rhs_fixed;
          for (unsigned int k = 0; k < slab.cells.size(); ++k)
          {
            const double *I = &integ[std::size_t(slab_to_moment[s][k]) * nX * n_mom];
            for (unsigned int i = 0; i < nX; ++i)
              for (unsigned int j = 0; j < nS; ++j)
              {
                double v = 0;
                for (unsigned int kk = 0; kk < n_mom; ++kk)
                  v += scatter_coef[kk] * slab.ang_mom(kk, j) * I[i * n_mom + kk];
                slab.rhs((nX * k + i) * nS + j) += data.sigma_s * v;
              }
          }
        }
      },
      1);
  }


  template <int dim>
  void SpaceAngleProblem<dim>::update_scalar_flux()
  {
    const unsigned int n_mom = data.harmonics->size();
    phi.reinit(moment_dof->n_dofs());
    for (unsigned int i = 0; i < phi.size(); ++i)
      phi(i) = std::sqrt(4 * numbers::PI) * mom[i * n_mom]; // R_00 = 1/sqrt(4 pi)
  }


  // Source iteration, Jacobi in the slabs: all slabs are solved in parallel
  // with the scattering source of the previous moments.
  template <int dim>
  unsigned int SpaceAngleProblem<dim>::source_iteration()
  {
    TimerOutput::Scope t(timer, "source iteration");
    const bool         scattering = data.sigma_s > 0.0;
    unsigned int       it         = 0;
    for (; it < 500; ++it)
    {
      if (scattering)
        set_scattering_rhs();
      parallel::apply_to_subranges(
        0u,
        static_cast<unsigned int>(slabs.size()),
        [&](const unsigned int begin, const unsigned int end) {
          for (unsigned int s = begin; s < end; ++s)
          {
            if (!scattering)
              slabs[s]->rhs = slabs[s]->rhs_fixed;
            slabs[s]->solve();
          }
        },
        1);
      std::vector<double> new_mom;
      compute_moments(new_mom);
      double diff = 0, norm = 0;
      for (unsigned int i = 0; i < new_mom.size(); ++i)
      {
        diff += (new_mom[i] - mom[i]) * (new_mom[i] - mom[i]);
        norm += new_mom[i] * new_mom[i];
      }
      mom.swap(new_mom);
      if (!scattering || std::sqrt(diff) < 1e-10 * std::sqrt(norm))
        break;
    }
    AssertThrow(it < 500, ExcMessage("source iteration did not converge"));
    update_scalar_flux();
    return it + 1;
  }


  template <int dim>
  void SpaceAngleProblem<dim>::estimate()
  {
    TimerOutput::Scope t(timer, "error indicators");
    const unsigned int n_slabs = slabs.size();

    // spatial: eta_x(K,S)^2 = h_K^{2+dim} \int_S |grad_x I|^2 dOmega, the
    // gradient recovered by DerivativeApproximation at 2x2 angular points
    eta_x.assign(n_slabs, Vector<float>());
    parallel::apply_to_subranges(
      0u,
      n_slabs,
      [&](const unsigned int begin, const unsigned int end) {
        const QGauss<2> qa(2);
        for (unsigned int s = begin; s < end; ++s)
        {
          const Slab<dim> &        slab = *slabs[s];
          std::vector<double> acc(slab.tria.n_active_cells(), 0.0);
          for (unsigned int q = 0; q < qa.size(); ++q)
          {
            const double phi = slab.phi_lo + qa.point(q)[0] * (slab.phi_hi - slab.phi_lo);
            const double mu  = slab.mu_lo + qa.point(q)[1] * (slab.mu_hi - slab.mu_lo);
            const double w   = qa.weight(q) * (slab.phi_hi - slab.phi_lo) * (slab.mu_hi - slab.mu_lo);
            double       chi[Slab<dim>::nS];
            slab.angular_basis(phi, mu, chi);
            Vector<double> field;
            slab.angular_combination(chi, field);
            Vector<float> grad;
            approximate_gradient(slab, field, grad);
            for (unsigned int k = 0; k < acc.size(); ++k)
              acc[k] += w * grad(k) * grad(k);
          }
          eta_x[s].reinit(acc.size());
          for (unsigned int k = 0; k < acc.size(); ++k)
            eta_x[s](k) = std::sqrt(acc[k]) * std::pow(slab.cells[k]->diameter(), 1.0 + 0.5 * dim);
        }
      },
      1);

    // angular: jumps across the faces between neighbouring angular cells,
    // eta_s(S)^2 = sum_faces h_S/2 \int_face \int_D [I]^2 dx dOmega
    eta_s.assign(n_slabs, 0.0);
    if (mode == Mode::space_only)
      return;
    struct Pair
    {
      unsigned int a, b;
      Point<2>     a0, a1, b0, b1; // the shared face segment in a's and b's coordinates
    };
    std::vector<Pair> pairs;
    for (const auto &A : angular_mesh.active_cell_iterators())
      for (const unsigned int f : A->face_indices())
      {
        if (A->at_boundary(f))
        {
          // phi is periodic: pair the faces at phi = -pi and phi = +pi
          if (f != 0)
            continue;
          for (const auto &B : angular_mesh.active_cell_iterators())
            if (B->at_boundary(1))
            {
              const double lo = std::max(A->vertex(0)[1], B->vertex(0)[1]);
              const double hi = std::min(A->vertex(3)[1], B->vertex(3)[1]);
              if (hi - lo > 1e-12)
                pairs.push_back({A->active_cell_index(), B->active_cell_index(),
                                 Point<2>(-numbers::PI, lo), Point<2>(-numbers::PI, hi),
                                 Point<2>(numbers::PI, lo), Point<2>(numbers::PI, hi)});
            }
          continue;
        }
        const auto N = A->neighbor(f);
        if (N->has_children())
          continue; // handled from the finer side
        if (N->level() == A->level() && N->active_cell_index() < A->active_cell_index())
          continue; // same level: once
        const Point<2> p0 = A->face(f)->vertex(0), p1 = A->face(f)->vertex(1);
        pairs.push_back({A->active_cell_index(), N->active_cell_index(), p0, p1, p0, p1});
      }

    std::vector<double> J(pairs.size());
    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(pairs.size()),
      [&](const unsigned int begin, const unsigned int end) {
        const QGauss<1> qf(2);
        for (unsigned int k = begin; k < end; ++k)
        {
          const Pair & pr = pairs[k];
          const Slab<dim> & A = *slabs[pr.a], &B = *slabs[pr.b];
          const double len = pr.a0.distance(pr.a1);
          J[k]             = 0;
          for (unsigned int q = 0; q < qf.size(); ++q)
          {
            const double   t  = qf.point(q)[0];
            const Point<2> wa = pr.a0 + t * (pr.a1 - pr.a0), wb = pr.b0 + t * (pr.b1 - pr.b0);
            double         chiA[Slab<dim>::nS], chiB[Slab<dim>::nS];
            A.angular_basis(wa[0], wa[1], chiA);
            B.angular_basis(wb[0], wb[1], chiB);
            Vector<double> TA, TB;
            A.angular_combination(chiA, TA);
            B.angular_combination(chiB, TB);
            const double d = RTETools::l2_difference_nested(A.dof_handler, TA, B.dof_handler, TB, 3);
            J[k] += qf.weight(q) * len * d * d;
          }
        }
      },
      1);
    for (unsigned int k = 0; k < pairs.size(); ++k)
    {
      eta_s[pairs[k].a] += 0.5 * slabs[pairs[k].a]->angular_diameter() * J[k];
      eta_s[pairs[k].b] += 0.5 * slabs[pairs[k].b]->angular_diameter() * J[k];
    }
    for (auto &e : eta_s)
      e = std::sqrt(e);
  }


  // Marking by estimated error reduction per added dof: candidates are all
  // (slab, spatial cell) pairs (cost 3 x 16 dofs) and, in space-angle mode,
  // all slabs (cost 3 x the slab's dofs). They are accepted in the order of
  // eta^2 / cost until the added dofs reach growth_per_cycle x the current
  // number of dofs. Candidates far below the last accepted ratio are
  // coarsened.
  template <int dim>
  void SpaceAngleProblem<dim>::mark(const unsigned int cycle)
  {
    for (const auto &cell : angular_mesh.active_cell_iterators())
    {
      cell->clear_refine_flag();
      cell->clear_coarsen_flag();
    }

    if (mode == Mode::equilibrium_test)
    {
      // fixed pattern: refine (cycles 1, 2) and coarsen (cycle 3) in space
      // and angle, so that slabs are split, merged and see different meshes
      for (unsigned int s = 0; s < slabs.size(); ++s)
        for (unsigned int k = 0; k < slabs[s]->cells.size(); ++k)
        {
          const auto &cell = slabs[s]->cells[k];
          if (cycle % 3 != 0 && (k + s) % 3 == 0 && cell->level() < int(max_spatial_level))
            cell->set_refine_flag();
          if (cycle % 3 == 0 && cell->level() > int(base_spatial_level))
            cell->set_coarsen_flag();
        }
      for (const auto &cell : angular_mesh.active_cell_iterators())
      {
        if (cycle % 3 == 1 && cell->active_cell_index() % 2 == 0)
          cell->set_refine_flag();
        if (cycle % 3 == 2 && cell->active_cell_index() % 3 == 0)
          cell->set_refine_flag();
        if (cycle % 3 == 0 && cell->level() > 0)
          cell->set_coarsen_flag();
      }
      return;
    }

    struct Candidate
    {
      double       ratio, cost;
      bool         angular;
      unsigned int slab, cell;
    };
    std::vector<Candidate> cand;
    double                 total_dofs = 0;
    for (unsigned int s = 0; s < slabs.size(); ++s)
    {
      total_dofs += slabs[s]->n_dofs();
      const double cost_x = (GeometryInfo<dim>::max_children_per_cell - 1.0) * Slab<dim>::n_hyper;
      for (unsigned int k = 0; k < slabs[s]->cells.size(); ++k)
        cand.push_back({double(eta_x[s](k)) * eta_x[s](k) / cost_x, cost_x, false, s, k});
      if (mode == Mode::space_angle)
      {
        const double cost_s = 3.0 * slabs[s]->n_dofs();
        cand.push_back({eta_s[s] * eta_s[s] / cost_s, cost_s, true, s, 0});
      }
    }
    std::sort(cand.begin(), cand.end(),
              [](const Candidate &a, const Candidate &b) { return a.ratio > b.ratio; });

    const double budget = growth_per_cycle * total_dofs;
    double       added = 0, last_ratio = 0;
    for (const auto &c : cand)
    {
      if (added >= budget)
        break;
      Slab<dim> &slab = *slabs[c.slab];
      if (c.angular)
      {
        if (slab.angular_level >= max_angular_level)
          continue;
        angular_mesh.create_cell_iterator(slab.angular_id)->set_refine_flag();
      }
      else
      {
        const auto &cell = slab.cells[c.cell];
        if (cell->level() >= int(max_spatial_level))
          continue;
        cell->set_refine_flag();
      }
      added += c.cost;
      last_ratio = c.ratio;
    }

    // coarsening of spatial cells (only above the base level) and of sets
    // of 4 sibling slabs whose combined indicator is negligible
    for (const auto &c : cand)
      if (!c.angular && c.ratio < coarsen_ratio * last_ratio)
      {
        const auto &cell = slabs[c.slab]->cells[c.cell];
        if (!cell->refine_flag_set() && cell->level() > int(base_spatial_level))
          cell->set_coarsen_flag();
      }
    if (mode == Mode::space_angle)
      for (const auto &P : angular_mesh.cell_iterators())
        if (P->has_children())
        {
          double eta2 = 0, dofs = 0;
          bool   ok   = true;
          for (unsigned int c = 0; c < P->n_children(); ++c)
          {
            const auto child = P->child(c);
            if (child->has_children() || child->refine_flag_set())
            {
              ok = false;
              break;
            }
            eta2 += eta_s[child->active_cell_index()] * eta_s[child->active_cell_index()];
            dofs += slabs[child->active_cell_index()]->n_dofs();
          }
          if (ok && eta2 / (0.75 * dofs) < coarsen_ratio * last_ratio)
            for (unsigned int c = 0; c < P->n_children(); ++c)
              P->child(c)->set_coarsen_flag();
        }
  }


  // Applies the marks: first in space (every slab), then in angle (split
  // slabs copy their spatial mesh, merged slabs get the union of the 4).
  template <int dim>
  void SpaceAngleProblem<dim>::refine()
  {
    TimerOutput::Scope t(timer, "refine");
    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(slabs.size()),
      [&](const unsigned int begin, const unsigned int end) {
        for (unsigned int s = begin; s < end; ++s)
        {
          slabs[s]->dof_handler.clear();
          slabs[s]->tria.prepare_coarsening_and_refinement();
          slabs[s]->tria.execute_coarsening_and_refinement();
        }
      },
      1);

    angular_mesh.prepare_coarsening_and_refinement();
    std::map<CellId, std::unique_ptr<Slab<dim>>> old;
    for (auto &slab : slabs)
    {
      const CellId id = slab->angular_id;
      old[id]         = std::move(slab);
    }
    angular_mesh.execute_coarsening_and_refinement();

    slabs.clear();
    slabs.resize(angular_mesh.n_active_cells());
    for (const auto &cell : angular_mesh.active_cell_iterators())
    {
      std::unique_ptr<Slab<dim>> &slab = slabs[cell->active_cell_index()];
      const auto             it   = old.find(cell->id());
      if (it != old.end())
        slab = std::move(it->second); // unchanged angular cell
      else if (cell->level() > 0 && old.count(cell->parent()->id()))
        // child of a split slab: copy the parent's spatial mesh
        slab = std::make_unique<Slab<dim>>(data, old[cell->parent()->id()]->tria, cell);
      else
      {
        // parent of 4 merged slabs: union of their spatial meshes
        const auto                parent_indices = cell->id().get_child_indices();
        std::vector<std::uint8_t> idx(parent_indices.begin(), parent_indices.end());
        std::unique_ptr<Triangulation<dim>> mesh;
        for (unsigned int c = 0; c < GeometryInfo<2>::max_children_per_cell; ++c)
        {
          idx.push_back(c);
          const CellId child_id(cell->id().get_coarse_cell_id(), idx);
          idx.pop_back();
          AssertThrow(old.count(child_id), ExcInternalError());
          const Triangulation<dim> &child_mesh = old[child_id]->tria;
          if (!mesh)
          {
            mesh = std::make_unique<Triangulation<dim>>();
            mesh->copy_triangulation(child_mesh);
          }
          else
          {
            auto next = std::make_unique<Triangulation<dim>>();
            GridGenerator::create_union_triangulation(*mesh, child_mesh, *next);
            mesh = std::move(next);
          }
        }
        slab = std::make_unique<Slab<dim>>(data, *mesh, cell);
      }
    }
  }


  // ||phi_h - phi||_{L2(D)} for the searchlight problem without scattering;
  // composite Gauss rules with sub-cells of size <= 1/64
  template <int dim>
  double SpaceAngleProblem<dim>::scalar_flux_error(double &norm_exact) const
  {
    std::vector<std::pair<double, double>> partial(moment_cells.size());
    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(moment_cells.size()),
      [&](const unsigned int begin, const unsigned int end) {
        std::vector<types::global_dof_index> dofs(fe_moment.n_dofs_per_cell());
        for (unsigned int c = begin; c < end; ++c)
        {
          const auto &       C     = moment_cells[c];
          // 2D: sub-cells <= 1/64, 3 points; 3D: sub-cells <= 1/16, 2 points
          const unsigned int n_sub = std::max(
            1, int(std::ceil(C->diameter() / std::sqrt(double(dim)) * (dim == 2 ? 64 : 16) - 1e-8)));
          const QIterated<dim> quad(QGauss<1>(dim == 2 ? 3 : 2), n_sub);
          C->get_dof_indices(dofs);
          double e2 = 0, n2 = 0;
          for (unsigned int q = 0; q < quad.size(); ++q)
          {
            double phi_h = 0;
            for (unsigned int v = 0; v < dofs.size(); ++v)
              phi_h += phi(dofs[v]) * fe_moment.shape_value(v, quad.point(q));
            const double phi_ex = data.exact_scalar_flux(RTETools::q1_map(C, quad.point(q)));
            const double JxW    = RTETools::q1_JxW(C, quad.point(q), quad.weight(q));
            e2 += (phi_h - phi_ex) * (phi_h - phi_ex) * JxW;
            n2 += phi_ex * phi_ex * JxW;
          }
          partial[c] = {e2, n2};
        }
      },
      16);
    double e2 = 0, n2 = 0;
    for (const auto &p : partial)
    {
      e2 += p.first;
      n2 += p.second;
    }
    norm_exact = std::sqrt(n2);
    return std::sqrt(e2);
  }


  // max |I_h - 1| over all slabs (exact solution of the equilibrium test)
  template <int dim>
  double SpaceAngleProblem<dim>::equilibrium_error() const
  {
    double err = 0;
    for (const auto &slab : slabs)
      for (unsigned int i = 0; i < slab->solution.size(); ++i)
        err = std::max(err, std::abs(slab->solution(i) - 1.0));
    for (unsigned int i = 0; i < phi.size(); ++i)
      err = std::max(err, std::abs(phi(i) / (4 * numbers::PI) - 1.0));
    return err;
  }


  template <int dim>
  void SpaceAngleProblem<dim>::output(const unsigned int cycle, const bool last) const
  {
    TimerOutput::Scope t(timer, "output");
    const std::string  name = "-" + tag + "-cycle" + std::to_string(cycle);
    {
      // the angular mesh, with the size of each slab's spatial mesh and the
      // angular indicator as cell data
      Vector<float> n_cells(slabs.size()), eta(slabs.size());
      for (unsigned int s = 0; s < slabs.size(); ++s)
      {
        n_cells(s) = slabs[s]->tria.n_active_cells();
        eta(s)     = eta_s.size() == slabs.size() ? eta_s[s] : 0.0;
      }
      DataOut<2> data_out;
      data_out.attach_triangulation(angular_mesh);
      data_out.add_data_vector(n_cells, "n_spatial_cells");
      data_out.add_data_vector(eta, "eta_angle");
      data_out.build_patches();
      std::ofstream out("angular_mesh" + name + ".vtk");
      data_out.write_vtk(out);
    }

    // the slab containing the beam direction (phi0, mu_b), and the intensity
    // in that direction on its spatial mesh
    const double mu_b      = dim == 2 ? 0.05 : data.mu0;
    const Slab<dim> *beam_slab = nullptr;
    Vector<double>   beam_field;
    if (data.test_case == ProblemData<dim>::Case::searchlight)
      for (const auto &slab : slabs)
        if (slab->phi_lo <= data.phi0 && data.phi0 < slab->phi_hi && slab->mu_lo <= mu_b &&
            mu_b < slab->mu_hi)
        {
          beam_slab = slab.get();
          double chi[Slab<dim>::nS];
          slab->angular_basis(data.phi0, mu_b, chi);
          slab->angular_combination(chi, beam_field);
        }

    if (dim == 2 || last)
    {
      // full fields (in 3D only at the end: the moment mesh is large)
      DataOut<dim> data_out;
      data_out.attach_dof_handler(*moment_dof);
      data_out.add_data_vector(phi, "scalar_flux");
      data_out.build_patches();
      std::ofstream out("scalar_flux" + name + (dim == 2 ? ".vtk" : ".vtu"));
      if (dim == 2)
        data_out.write_vtk(out);
      else
        data_out.write_vtu(out);
      if (beam_slab)
      {
        DataOut<dim> beam_out;
        beam_out.attach_dof_handler(beam_slab->dof_handler);
        beam_out.add_data_vector(beam_field, "intensity_beam_direction");
        beam_out.build_patches();
        std::ofstream bout("intensity_beam" + name + (dim == 2 ? ".vtk" : ".vtu"));
        if (dim == 2)
          beam_out.write_vtk(bout);
        else
          beam_out.write_vtu(bout);
      }
    }

    if (dim == 3)
    {
      // 2D slices (CSV) for plotting: the plane z = 0.5 and, for the
      // searchlight, the vertical plane through the beam axis
      // y = y0 + x tan(phi0)
      const MappingQ1<dim>        mapping;
      const GridTools::Cache<dim> cache(*moment_mesh, mapping);
      std::unique_ptr<GridTools::Cache<dim>> beam_cache;
      if (beam_slab)
        beam_cache = std::make_unique<GridTools::Cache<dim>>(
          beam_slab->tria, beam_slab->mapping);
      std::ofstream csv("slices" + name + ".csv");
      csv << "plane,u,v,x,y,z,scalar_flux,intensity_beam_direction\n";
      const unsigned int n = 160;
      std::vector<types::global_dof_index> dofs(Slab<dim>::nX);
      const auto evaluate = [&](const GridTools::Cache<dim> &c, const DoFHandler<dim> &dof,
                                const Vector<double> &field, const Point<dim> &p,
                                typename Triangulation<dim>::active_cell_iterator &hint) {
        const auto cp = GridTools::find_active_cell_around_point(c, p, hint);
        if (cp.first.state() != IteratorState::valid)
          return std::numeric_limits<double>::quiet_NaN();
        hint = cp.first;
        const typename DoFHandler<dim>::active_cell_iterator cell(&dof.get_triangulation(),
                                                                 cp.first->level(),
                                                                 cp.first->index(), &dof);
        cell->get_dof_indices(dofs);
        double v = 0;
        for (unsigned int i = 0; i < dofs.size(); ++i)
          v += field(dofs[i]) * dof.get_fe().shape_value(i, cp.second);
        return v;
      };
      typename Triangulation<dim>::active_cell_iterator h1, h2;
      for (unsigned int plane = 0; plane < (beam_slab ? 2u : 1u); ++plane)
        for (unsigned int i = 0; i < n; ++i)
          for (unsigned int j = 0; j < n; ++j)
          {
            const double u = (i + 0.5) / n, v = (j + 0.5) / n;
            Point<dim>   p;
            p[0] = u;
            if (plane == 0)
            {
              p[1]       = v;
              p[dim - 1] = 0.5;
            }
            else
            {
              p[1]       = data.y0 + u * std::tan(data.phi0);
              p[dim - 1] = v;
              if (p[1] > 1.0)
                continue;
            }
            csv << plane << ',' << u << ',' << v << ',' << p[0] << ',' << p[1] << ',' << p[dim - 1]
                << ',' << evaluate(cache, *moment_dof, phi, p, h1) << ','
                << (beam_slab ? evaluate(*beam_cache, beam_slab->dof_handler, beam_field, p, h2) :
                                0.0)
                << '\n';
          }
    }
  }


  // case=source diagnostics (2D, axis-parallel cells): densities (per unit
  // area) of the indicators on a 256^2 grid, indicator_grid-<tag>-cycle<k>.csv:
  //   eta_x        sum over slabs of eta_x(K, S)^2 / |K|,
  //   eta_ang_jump the integrand in x of sum_S eta_Om(S)^2 (estimate()):
  //                sum over angular faces h/2 \int_face [I(x)]^2 dOmega,
  //   h_min        the finest slab cell at x.
  template <int dim>
  void SpaceAngleProblem<dim>::indicator_grid(const unsigned int cycle) const
  {
    SpaceAngle::GridRaster grid(256, {"eta_x", "eta_ang_jump", "h_min"});
    const unsigned int     n = grid.n;
    std::fill(grid.fields[2].begin(), grid.fields[2].end(), 1.0);
    const auto box = [](const auto &cell, double *lo, double *hi) {
      for (unsigned int d = 0; d < 2; ++d)
      {
        lo[d] = cell->vertex(0)[d];
        hi[d] = cell->vertex(GeometryInfo<dim>::vertices_per_cell - 1)[d];
      }
    };
    for (unsigned int s = 0; s < slabs.size(); ++s)
      for (unsigned int k = 0; k < slabs[s]->cells.size(); ++k)
      {
        double lo[2], hi[2];
        box(slabs[s]->cells[k], lo, hi);
        grid.add_density(0, lo, hi, double(eta_x[s](k)) * eta_x[s](k));
        grid.for_points_in_box(lo, hi, [&](const int i, const int j, double, double) {
          grid.fields[2][j * n + i] = std::min(grid.fields[2][j * n + i], hi[0] - lo[0]);
        });
      }

    // a slab's DG field on the grid
    std::vector<types::global_dof_index> dofs(Slab<dim>::nX);
    const auto raster = [&](const Slab<dim> &slab, const Vector<double> &field, std::vector<double> &out) {
      out.assign(n * n, 0.0);
      for (const auto &cell : slab.cells)
      {
        double lo[2], hi[2];
        box(cell, lo, hi);
        cell->get_dof_indices(dofs);
        grid.for_points_in_box(lo, hi, [&](const int i, const int j, const double x, const double y) {
          Point<dim> xi;
          xi[0] = (x - lo[0]) / (hi[0] - lo[0]);
          xi[1] = (y - lo[1]) / (hi[1] - lo[1]);
          double v = 0;
          for (unsigned int a = 0; a < dofs.size(); ++a)
            v += field(dofs[a]) * slab.feX.shape_value(a, xi);
          out[j * n + i] = v;
        });
      }
    };
    // the pairs of neighbouring angular cells, as in estimate()
    for (const auto &A : angular_mesh.active_cell_iterators())
      for (const unsigned int f : A->face_indices())
      {
        std::vector<std::array<Point<2>, 4>> segs; // a0, a1, b0, b1
        std::vector<unsigned int>            other;
        if (A->at_boundary(f))
        {
          if (f != 0)
            continue;
          for (const auto &B : angular_mesh.active_cell_iterators())
            if (B->at_boundary(1))
            {
              const double lo = std::max(A->vertex(0)[1], B->vertex(0)[1]);
              const double hi = std::min(A->vertex(3)[1], B->vertex(3)[1]);
              if (hi - lo > 1e-12)
              {
                segs.push_back({Point<2>(-numbers::PI, lo), Point<2>(-numbers::PI, hi),
                                Point<2>(numbers::PI, lo), Point<2>(numbers::PI, hi)});
                other.push_back(B->active_cell_index());
              }
            }
        }
        else
        {
          const auto N = A->neighbor(f);
          if (N->has_children() ||
              (N->level() == A->level() && N->active_cell_index() < A->active_cell_index()))
            continue;
          const Point<2> p0 = A->face(f)->vertex(0), p1 = A->face(f)->vertex(1);
          segs.push_back({p0, p1, p0, p1});
          other.push_back(N->active_cell_index());
        }
        for (unsigned int p = 0; p < segs.size(); ++p)
        {
          const Slab<dim> &SA = *slabs[A->active_cell_index()], &SB = *slabs[other[p]];
          const double     len = segs[p][0].distance(segs[p][1]);
          const double     hw  = 0.5 * (SA.angular_diameter() + SB.angular_diameter());
          const QGauss<1>  qf(2);
          for (unsigned int q = 0; q < qf.size(); ++q)
          {
            const double   t  = qf.point(q)[0];
            const Point<2> wa = segs[p][0] + t * (segs[p][1] - segs[p][0]);
            const Point<2> wb = segs[p][2] + t * (segs[p][3] - segs[p][2]);
            double         chiA[Slab<dim>::nS], chiB[Slab<dim>::nS];
            SA.angular_basis(wa[0], wa[1], chiA);
            SB.angular_basis(wb[0], wb[1], chiB);
            Vector<double> TA, TB;
            SA.angular_combination(chiA, TA);
            SB.angular_combination(chiB, TB);
            std::vector<double> ga, gb;
            raster(SA, TA, ga);
            raster(SB, TB, gb);
            for (unsigned int k = 0; k < n * n; ++k)
              grid.fields[1][k] += hw * qf.weight(q) * len * (ga[k] - gb[k]) * (ga[k] - gb[k]);
          }
        }
      }
    grid.write("indicator_grid-" + tag + "-cycle" + std::to_string(cycle) + ".csv");
  }


  template <int dim>
  void SpaceAngleProblem<dim>::run(const unsigned int n_cycles)
  {
    const std::string csv_name = "convergence_" + tag + ".csv";
    std::ofstream     csv(csv_name);
    csv << "cycle,n_slabs,n_spatial_cells,n_dofs,max_angular_level,source_iterations,"
           "error,relative_error,wall_time,lagged_couplings,max_gmres_steps\n";
    std::cout << std::setw(5) << "cycle" << std::setw(8) << "slabs" << std::setw(11)
              << "x-cells" << std::setw(11) << "dofs" << std::setw(7) << "Lang" << std::setw(6)
              << "SI" << std::setw(14)
              << (data.has_exact_solution() ? "||phi-phi_h||" :
                  mode == Mode::equilibrium_test ? "max|I-1|" : "")
              << std::setw(12) << (data.has_exact_solution() ? "relative" : "") << std::setw(10)
              << "time[s]" << std::setw(9) << "lagged" << std::setw(7) << "GMRES" << std::endl;

    for (unsigned int cycle = 0; cycle < n_cycles; ++cycle)
    {
      Timer cycle_timer;
      if (cycle == 0)
        make_initial_meshes();
      else
      {
        mark(cycle);
        refine();
      }
      setup_and_assemble();
      build_moment_mesh();
      const unsigned int n_si = source_iteration();
      if (mode != Mode::equilibrium_test && cycle + 1 < n_cycles)
        estimate();
      else
        eta_s.assign(slabs.size(), 0.0);
      cycle_timer.stop();

      unsigned long n_cells = 0, n_dofs = 0, n_lagged = 0;
      unsigned int  max_level = 0, max_gmres = 0;
      for (const auto &slab : slabs)
      {
        n_cells += slab->tria.n_active_cells();
        n_dofs += slab->n_dofs();
        max_level = std::max(max_level, slab->angular_level);
        n_lagged += slab->n_lagged;
        max_gmres = std::max(max_gmres, slab->max_iterations);
      }
      double error = std::numeric_limits<double>::quiet_NaN(), rel = error;
      if (data.has_exact_solution())
      {
        double norm;
        error = scalar_flux_error(norm);
        rel   = error / norm;
      }
      else if (mode == Mode::equilibrium_test)
        error = equilibrium_error();

      std::cout << std::setw(5) << cycle << std::setw(8) << slabs.size() << std::setw(11)
                << n_cells << std::setw(11) << n_dofs << std::setw(7) << max_level
                << std::setw(6) << n_si << std::scientific << std::setprecision(4)
                << std::setw(14) << error << std::setw(12) << rel << std::defaultfloat
                << std::setprecision(4) << std::setw(10) << cycle_timer.wall_time()
                << std::setprecision(6) << std::setw(9) << n_lagged << std::setw(7) << max_gmres
                << std::endl;
      csv << cycle << ',' << slabs.size() << ',' << n_cells << ',' << n_dofs << ','
          << max_level << ',' << n_si << ',' << std::setprecision(10) << error << ',' << rel
          << ',' << cycle_timer.wall_time() << ',' << n_lagged << ',' << max_gmres << '\n';
      csv.flush();
      if (data.test_case == ProblemData<dim>::Case::source)
      {
        // phi_h at points of the moment mesh: circle metrics and a grid
        const MappingQ1<dim>                              mapping;
        const GridTools::Cache<dim>                       cache(*moment_mesh, mapping);
        typename Triangulation<dim>::active_cell_iterator hint;
        std::vector<types::global_dof_index>              dofs(Slab<dim>::nX);
        const auto phi_h = [&](const Point<dim> &p) {
          const auto cp = GridTools::find_active_cell_around_point(cache, p, hint);
          if (cp.first.state() != IteratorState::valid)
            return std::numeric_limits<double>::quiet_NaN();
          hint = cp.first;
          const typename DoFHandler<dim>::active_cell_iterator cell(moment_mesh.get(), cp.first->level(),
                                                                   cp.first->index(), moment_dof.get());
          cell->get_dof_indices(dofs);
          double v = 0;
          for (unsigned int i = 0; i < dofs.size(); ++i)
            v += phi(dofs[i]) * fe_moment.shape_value(i, cp.second);
          return v;
        };
        write_ray_effect_output(data, phi_h, ".", tag, cycle, n_dofs, std::cout);
        if (dim == 2 && cycle + 1 < n_cycles)
          indicator_grid(cycle);
      }
      output(cycle, cycle + 1 == n_cycles);
    }
    std::cout << "(convergence history written to " << csv_name << ")" << std::endl;
    timer.print_summary();
  }
} // namespace SpaceAngle


namespace SpaceAngle
{
  template <int dim>
  int run_problem(const std::string &mode_name, std::map<std::string, std::string> &arg,
                  const char *program)
  {
    const unsigned int n_cycles      = std::stoi(arg["cycles"]);
    const unsigned int angular_level = std::stoi(arg["level"]);

    ProblemData<dim> data;
    data.sigma_s = std::stod(arg["sigma"]);
    data.beta    = std::stod(arg["beta"]);

    // phase function
    const std::string phase = arg["phase"];
    if (phase == "iso")
      data.phase_A = {1.0};
    else if (phase == "f2") // as in plane_parallel_phase.cc
      data.phase_A = {1.0, 1.98398, 1.50823, 0.70075, 0.23489, 0.05133, 0.00760, 0.00048};
    else if (phase.rfind("hg:", 0) == 0) // hg:<g>:<L>
    {
      const auto         p2 = phase.find(':', 3);
      const double       g  = std::stod(phase.substr(3, p2 - 3));
      const unsigned int L  = std::stoi(phase.substr(p2 + 1));
      data.phase_A.clear();
      for (unsigned int l = 0; l <= L; ++l)
        data.phase_A.push_back((2.0 * l + 1.0) * std::pow(g, l));
    }
    else
      AssertThrow(false, ExcMessage("unknown phase function " + phase));
    data.harmonics = std::make_shared<SphericalHarmonics>(data.phase_A.size() - 1,
                                                          ProblemData<dim>::mu_symmetric);

    Mode        mode;
    std::string tag = mode_name;
    if (mode_name == "space-angle")
      mode = Mode::space_angle;
    else if (mode_name == "space-only")
      mode = Mode::space_only;
    else if (mode_name == "equilibrium")
    {
      mode           = Mode::equilibrium_test;
      data.test_case = ProblemData<dim>::Case::equilibrium;
      data.beta      = 1.0;
      data.sigma_s   = 0.5;
      data.q_source  = 0.5;
    }
    else
    {
      std::cerr << "usage: " << program
                << " <space-angle|space-only|equilibrium> [cycles=8] [sigma=0]"
                   " [phase=iso|f2|hg:<g>:<L>] [case=searchlight|slab|source] [level=2]"
                   " [mesh=square|distorted:<f>|<file>.msh] [dim=2|3] [beta=1]"
                   " [src=0.4375:0.5625]"
                << std::endl;
      return 1;
    }
    if (mode != Mode::equilibrium_test)
    {
      if (arg["case"] == "slab")
      {
        data.test_case      = ProblemData<dim>::Case::slab;
        data.slab_reference = std::make_shared<PlaneParallelReference>(data.beta, data.sigma_s,
                                                                       data.phase_A);
        tag += "-slab";
      }
      else if (arg["case"] == "source")
      {
        // isotropic box source [lo, hi]^dim (src=lo:hi), vacuum walls
        data.test_case = ProblemData<dim>::Case::source;
        const auto c   = arg["src"].find(':');
        AssertThrow(c != std::string::npos, ExcMessage("src=<lo>:<hi>"));
        data.source_lo = std::stod(arg["src"].substr(0, c));
        data.source_hi = std::stod(arg["src"].substr(c + 1));
        tag += "-source-beta" + arg["beta"];
        if (arg["src"] != "0.4375:0.5625")
        {
          std::string s = arg["src"];
          std::replace(s.begin(), s.end(), ':', '_');
          tag += "-src" + s;
        }
      }
      else
        AssertThrow(arg["case"] == "searchlight", ExcMessage("unknown case " + arg["case"]));
      if (mode == Mode::space_only)
        tag += "-L" + std::to_string(angular_level);
      if (data.sigma_s > 0)
        tag += "-sigma" + arg["sigma"];
    }
    if (phase != "iso")
    {
      std::string p = phase;
      std::replace(p.begin(), p.end(), ':', '_');
      tag += "-" + p;
    }
    if (arg["mesh"] != "square")
    {
      std::string m = arg["mesh"];
      m             = m.substr(m.find_last_of('/') + 1);
      std::replace(m.begin(), m.end(), ':', '_');
      if (m.size() > 4 && m.substr(m.size() - 4) == ".msh")
        m = m.substr(0, m.size() - 4);
      tag += "-" + m;
    }

    if (dim == 3)
      tag += "-3d";
    std::cout << dim << "D space x 2D angle, mode " << mode_name << ", case " << arg["case"] << ", sigma_s = " << data.sigma_s
              << ", phase " << phase << " (L = " << data.phase_A.size() - 1 << ", "
              << data.harmonics->size() << " angular moments), mesh " << arg["mesh"] << ", "
              << dealii::MultithreadInfo::n_threads() << " threads" << std::endl;
    SpaceAngleProblem<dim> problem(data, mode, angular_level, arg["mesh"], tag);
    problem.run(n_cycles);
    return 0;
  }
} // namespace SpaceAngle


int main(int argc, char **argv)
{
  try
  {
    using namespace SpaceAngle;
    const std::string                  mode_name = argc > 1 ? argv[1] : "space-angle";
    std::map<std::string, std::string> arg = {
      {"cycles", "8"}, {"sigma", "0"}, {"phase", "iso"}, {"case", "searchlight"}, {"level", "2"},
      {"mesh", "square"}, {"dim", "2"}, {"beta", "1"}, {"src", "0.4375:0.5625"}};
    for (int i = 2; i < argc; ++i)
    {
      const std::string a   = argv[i];
      const auto        pos = a.find('=');
      AssertThrow(pos != std::string::npos && arg.count(a.substr(0, pos)),
                  ExcMessage("unknown argument " + a));
      arg[a.substr(0, pos)] = a.substr(pos + 1);
    }
    if (arg["dim"] == "3")
      return run_problem<3>(mode_name, arg, argv[0]);
    AssertThrow(arg["dim"] == "2", ExcMessage("dim must be 2 or 3"));
    return run_problem<2>(mode_name, arg, argv[0]);
  }
  catch (std::exception &exc)
  {
    std::cerr << std::endl
              << "----------------------------------------------------" << std::endl
              << "Exception on processing: " << std::endl
              << exc.what() << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------" << std::endl;
    return 1;
  }
  return 0;
}
