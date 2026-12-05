/* ---------------------------------------------------------------------
 *
 * Space-angle adaptive DG solver for the radiative transfer equation,
 * "route B": ONE spatial mesh, and every spatial cell carries its OWN
 * adaptive angular quadtree.
 *
 *   s . grad I + beta I = sigma_s / (4 pi) \int p(s . s') I(s') dOmega' + q
 *
 * (2D space x 2D angle (phi, mu), mu >= 0 by symmetry, or 3D space x the
 * full sphere; same equations, test cases and options as route A,
 * hyper_RTE_space_angle_adaptive.cc.)
 *
 * Phase-space mesh
 * - The spatial mesh is a single deal.II triangulation (hanging nodes).
 * - The angular domain is cut into base cells (phi at 0, +-pi/2, +-pi and,
 *   in 3D, mu at 0). Each active spatial cell K owns a quadtree partition
 *   T(K) of all base cells. Hyper elements are K x S, S in T(K), with
 *   Q1(x) x Q1(phi, mu) = 16 (2D) / 32 (3D) dofs.
 * - Angular cells are encoded by the Morton code of their first descendant
 *   on a very fine level ("key"), base cell major. The leaves of a quadtree
 *   sorted by key are disjoint key intervals; two angular cells overlap iff
 *   one contains the other iff their intervals intersect. Overlaps between
 *   two trees are found by a linear merge of their sorted leaf lists.
 *
 * Discretisation
 * - Upwind DG in space (strong form, as route A). The face term of hyper
 *   element K x S couples to the hyper elements K' x S' of the neighbour
 *   K' whose angular cells overlap S: for each overlapping pair the face
 *   integral is taken over (spatial face or subface) x (S n S'), and S n S'
 *   is the smaller of the two cells. Its 3x3 Gauss points are used, the
 *   basis of the larger cell is evaluated at them. Angular non-conformity
 *   is handled like a hanging face, with no extra projection.
 * - In the strong form the face terms only see the jump of I, so I = 1
 *   (equilibrium) and every function of the discrete space that is
 *   continuous in x (Case::linear) is reproduced to round-off on any
 *   conforming or non-conforming mesh ("equilibrium" and "consistency"
 *   modes).
 * - Scattering. All hyper elements on K share K's spatial basis, so the
 *   moments M_lm(x) = \int R_lm I dOmega are exact Q1 fields on the spatial
 *   mesh (no moment mesh, no transfer between meshes):
 *     M_lm|_K = sum_{S in T(K)} sum_j c_{K,S,j} \int_S R_lm chi_j dOmega.
 *   Source iteration as route A.
 * - Transport solves: the hyper elements of different base angular cells
 *   never couple, so every base cell is an independent "group" with its own
 *   matrix and transport sweep (exact on axis-parallel meshes; with lagged
 *   couplings as a GMRES preconditioner on general quadrilaterals).
 *   Every cell assembles its own rows (all face terms whose test function
 *   lives on it), so assembly needs no locks and no serial copier.
 *
 * Adaptivity
 *   eta_x(K)^2   = sum_{S in T(K)} h_K^{2+dim} \int_S |grad_x I|^2 dOmega
 *                  (gradient recovery from the neighbours' cell-centre
 *                  values, at 2x2 angular points; the neighbour is evaluated
 *                  in its own tree)
 *   eta_Om(K,S)^2 = sum_{angular faces e of S} h_S/2 \int_e \int_K [I]^2
 *                  (jumps between neighbouring leaves of T(K))
 *                 + h_K \int_{dK} \int_S max(0, -s.n) (I_up - P_S I_up)^2
 *                  (the part of the inflow -- boundary data or a finer
 *                  upwind tree -- that Q1(S) cannot represent)
 *   Candidates: refine K in space (all its angular cells; cost
 *   (2^dim - 1) x |T(K)| x 16), or refine S in T(K) in angle (only at K;
 *   cost 3 x 16). Greedy in eta^2 / cost with a dof budget, coarsening of
 *   negligible candidates, as route A. Angular refinements are then
 *   continued downstream along the flow while the predicted indicator,
 *   attenuated by exp(-2 beta t) along the ray, would still be accepted
 *   (without this, angular detail would advance by one cell layer per
 *   cycle). Spatial children inherit T(K);
 *   coarsening in space merges the children's trees into their common
 *   refinement. The solution is transferred (exactly where possible) as
 *   the initial guess.
 *
 * Usage:
 *   ./hyper_RTE_space_angle_adaptive_B <space-angle|space-only|equilibrium|consistency>
 *       [cycles=8] [sigma=0] [phase=iso|f2|hg:<g>:<L>] [case=searchlight|slab|source]
 *       [level=2] [mesh=square|distorted:<f>|<file>.msh] [dim=2|3] [beta=1]
 *       [src=0.4375:0.5625]
 *   case=source : ray-effect benchmark (isotropic box source, vacuum walls),
 *                 as in route A
 *   space-only  : fixed uniform angular level `level`, spatial adaptivity
 *   equilibrium : I = 1 exact; space and angle refined / coarsened in a
 *                 fixed irregular pattern
 *   consistency : I = (1 + a.x)(1 + 0.1 phi + 0.2 mu) exact (sigma_s = 0),
 *                 same pattern
 *
 * ---------------------------------------------------------------------
 */

#include <deal.II/base/multithread_info.h>
#include <deal.II/base/parallel.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/precondition_block.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_out.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <queue>
#include <tuple>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <rte/parallel_tools.h>
#include <rte/space_angle_common.h>

namespace SpaceAngleB
{
  using namespace dealii;
  using SpaceAngle::PlaneParallelReference;
  using SpaceAngle::ProblemData;
  using SpaceAngle::SphericalHarmonics;

  // ------------------------------------------------------------------
  // Angular cells
  // ------------------------------------------------------------------
  // Base grid: 4 cells in phi (width pi/2, cut at -pi/2, 0, pi/2) times
  // n_mu_base cells in mu (height 1). A cell of level l has global indices
  // (i, j) on its level: phi in -pi + [i, i+1] (pi/2) / 2^l, mu in
  // mu_min + [j, j+1] / 2^l.
  constexpr unsigned int key_level = 16; // resolution of the keys (>> max level)
  constexpr std::uint32_t no_data  = std::numeric_limits<std::uint32_t>::max();

  struct AngCell
  {
    std::uint64_t key;  // base-major Morton code of the first level-key_level descendant
    std::uint32_t i, j; // indices on its level
    std::uint32_t data; // index in the table of angular cell data
    std::uint8_t  level;

    std::uint64_t end() const
    {
      return key + (std::uint64_t(1) << (2 * (key_level - level)));
    }
    unsigned int base() const
    {
      return static_cast<unsigned int>(key >> (2 * key_level));
    }
    std::uint64_t code() const // unique among all angular cells
    {
      return key * 32 + level;
    }
  };

  inline std::uint64_t interleave(const std::uint32_t x, const std::uint32_t y)
  {
    std::uint64_t r = 0;
    for (unsigned int b = 0; b < key_level; ++b)
      r |= (std::uint64_t((x >> b) & 1u) << (2 * b)) | (std::uint64_t((y >> b) & 1u) << (2 * b + 1));
    return r;
  }

  inline AngCell make_ang_cell(const unsigned int level, const std::uint32_t i, const std::uint32_t j)
  {
    AngCell c;
    c.level                  = level;
    c.i                      = i;
    c.j                      = j;
    c.data                   = no_data;
    const std::uint32_t mask = (1u << level) - 1u;
    const unsigned int  base = (i >> level) + 4 * (j >> level);
    c.key                    = (std::uint64_t(base) << (2 * key_level)) |
            interleave((i & mask) << (key_level - level), (j & mask) << (key_level - level));
    return c;
  }

  // child c = cx + 2 cy; in key order the children are 0, 1, 2, 3
  inline AngCell child_cell(const AngCell &S, const unsigned int c)
  {
    return make_ang_cell(S.level + 1, 2 * S.i + (c & 1u), 2 * S.j + (c >> 1));
  }

  // Q1 basis on the unit square, lexicographic (= FE_DGQ<2>(1))
  inline void q1_basis(const double x, const double y, double *chi)
  {
    chi[0] = (1 - x) * (1 - y);
    chi[1] = x * (1 - y);
    chi[2] = (1 - x) * y;
    chi[3] = x * y;
  }

  // reference coordinates in the cell `big` of the point with reference
  // coordinates (x, y) in the cell `small` contained in it
  inline Point<2> to_containing(const AngCell &small, const AngCell &big, const double x, const double y)
  {
    const unsigned int d = small.level - big.level;
    const double       n = double(1u << d);
    return Point<2>(((small.i - (big.i << d)) + x) / n, ((small.j - (big.j << d)) + y) / n);
  }

  // Calls f(ia, ib) for every pair of overlapping cells of two partitions,
  // given as key-sorted ranges [a0, a1) and [b0, b1) of the same region.
  template <class F>
  void for_each_overlap(const AngCell *A, unsigned int a0, const unsigned int a1,
                        const AngCell *B, unsigned int b0, const unsigned int b1, const F &f)
  {
    while (a0 < a1 && b0 < b1)
    {
      f(a0, b0);
      const std::uint64_t ea = A[a0].end(), eb = B[b0].end();
      if (ea <= eb)
        ++a0;
      if (eb <= ea)
        ++b0;
    }
  }

  // the coarsest common refinement of two partitions of the angular domain
  inline std::vector<AngCell> common_refinement(const std::vector<AngCell> &A,
                                                const std::vector<AngCell> &B)
  {
    std::vector<AngCell> result;
    result.reserve(std::max(A.size(), B.size()));
    for_each_overlap(A.data(), 0, A.size(), B.data(), 0, B.size(), [&](unsigned int a, unsigned int b) {
      result.push_back(A[a].level >= B[b].level ? A[a] : B[b]);
    });
    return result;
  }

  // the leaf of the key-sorted partition [begin, end) that contains the key
  inline unsigned int find_leaf(const std::vector<AngCell> &leaves, const unsigned int begin,
                                const unsigned int end, const std::uint64_t key)
  {
    const auto it = std::upper_bound(leaves.begin() + begin, leaves.begin() + end, key,
                                     [](const std::uint64_t k, const AngCell &c) { return k < c.key; });
    Assert(it != leaves.begin() + begin, ExcInternalError());
    return (it - leaves.begin()) - 1;
  }


  // Geometry and quadrature data of one angular cell, shared by all
  // spatial cells whose tree contains it.
  template <int dim>
  struct AngularData
  {
    static constexpr unsigned int nq = 9; // 3x3 Gauss
    double                        phi_lo, phi_hi, mu_lo, mu_hi;
    std::array<Tensor<1, dim>, nq> s;     // directions at the Gauss points
    std::array<double, nq>         w;     // weights (incl. dphi dmu)
    std::array<double, nq>         phi, mu;
    std::vector<double>            mom;   // mom[k * 4 + j] = \int_S R_k chi_j dOmega
    // composite rule for the (possibly narrow) inflow data; empty if the
    // inflow vanishes in this angular cell
    std::vector<Tensor<1, dim>>        fine_s;
    std::vector<double>                fine_w, fine_phi, fine_mu;
    std::vector<std::array<double, 4>> fine_chi;

    double diameter() const
    {
      return std::sqrt(std::pow(phi_hi - phi_lo, 2) + std::pow(mu_hi - mu_lo, 2));
    }
  };


  // ------------------------------------------------------------------
  // The problem
  // ------------------------------------------------------------------
  enum class Mode
  {
    space_angle,
    space_only,
    equilibrium_test,
    consistency_test
  };

  template <int dim>
  class LocalAngleProblem
  {
  public:
    static constexpr unsigned int nX        = GeometryInfo<dim>::vertices_per_cell;
    static constexpr unsigned int nS        = 4;
    static constexpr unsigned int n_hyper   = nX * nS;
    static constexpr unsigned int n_mu_base = dim == 3 ? 2 : 1;
    static constexpr unsigned int n_groups  = 4 * n_mu_base;

    LocalAngleProblem(const ProblemData<dim> &data, const Mode mode,
                      const unsigned int fixed_angular_level, const std::string &mesh_spec,
                      const std::string &tag);
    void run(const unsigned int n_cycles);

  private:
    using CellIterator = typename DoFHandler<dim>::active_cell_iterator;

    // per-cell state used to carry trees and solutions through refinement
    struct CellState
    {
      std::vector<AngCell> leaves;
      std::vector<double>  coef; // [leaf][iX * nS + j]
    };

    // the hyper elements of one base angular cell: an independent transport problem
    struct Group
    {
      unsigned int                           n_blocks = 0;
      std::vector<unsigned int>              block_cell; // block -> spatial cell
      Vector<double>                         solution, rhs, rhs_fixed;
      SparsityPattern                        sparsity;
      SparseMatrix<double>                   matrix;
      RTETools::TransportSweepPreconditioner sweep;
      bool                                   sweep_ok = false, sweep_exact = false;
      unsigned int                           last_iterations = 0, max_iterations = 0, n_lagged = 0;
    };

    void make_initial_mesh();
    void setup(std::vector<CellState> *transferred);
    void update_angular_data();
    void assemble_group(const unsigned int g);
    void solve_group(const unsigned int g);
    void compute_moments(std::vector<double> &moments) const;
    void set_scattering_rhs();
    unsigned int source_iteration();
    void         estimate();
    void         mark(const unsigned int cycle);
    void         refine();
    double       scalar_flux_error(double &norm_exact);
    double       test_error() const;
    void         output(const unsigned int cycle, const bool last) const;

    // helpers
    unsigned int n_leaves_in_group(const unsigned int c, const unsigned int g) const
    {
      return group_start[c][g + 1] - group_start[c][g];
    }
    unsigned int block_of(const unsigned int c, const unsigned int k) const
    {
      const unsigned int g = leaves[c][k].base();
      return first_block[c][g] + (k - group_start[c][g]);
    }
    const double *coef(const unsigned int c, const unsigned int k) const
    {
      const unsigned int g = leaves[c][k].base();
      return groups[g].solution.begin() + std::size_t(block_of(c, k)) * n_hyper;
    }
    CellState gather_state(const unsigned int c) const;
    template <class F>
    void for_each_neighbor(const CellIterator &cell, const unsigned int f, const F &fn) const;

    ProblemData<dim>  data;
    const Mode        mode;
    const unsigned    fixed_angular_level;
    const std::string mesh_spec, tag;

    unsigned int                  base_spatial_level = 0;
    static constexpr unsigned int max_spatial_level  = 9;
    static constexpr unsigned int max_angular_level  = 6;
    static constexpr double       growth_per_cycle   = 1.0;
    static constexpr double       coarsen_ratio      = 0.01;
    static constexpr double       tol                = 1e-10; // upwind test on s.n

    Triangulation<dim>        tria;
    const FE_DGQ<dim>         feX;
    const MappingQ1<dim>      mapping;
    DoFHandler<dim>           dof_handler;
    std::vector<CellIterator> cells; // by active_cell_index
    std::vector<std::vector<unsigned int>> face_dofs; // spatial dofs on face f

    std::vector<std::vector<AngCell>>                   leaves;      // [cell], key-sorted
    std::vector<std::array<unsigned int, n_groups + 1>> group_start; // [cell][g]: leaf range
    std::vector<std::array<unsigned int, n_groups>>     first_block; // [cell][g]
    std::array<Group, n_groups>                         groups;

    std::vector<AngularData<dim>>                    ang_data; // table, grows only
    std::unordered_map<std::uint64_t, std::uint32_t> ang_index;
    std::array<std::array<double, 4>, 9>             chi_ref; // chi_j at the 3x3 Gauss points
    std::array<Point<2>, 9>                          q_ref;

    std::vector<double> mass;         // [cell][i][j], Q1 mass matrix
    std::vector<double> mom;          // [cell][i][k], moments M_k as Q1 fields
    Vector<double>      phi;          // scalar flux (dofs of dof_handler)
    std::vector<double> scatter_coef; // A_l / (2l + 1)

    std::vector<double>              cell_error; // [cell] ||phi_h - phi||_{L2(K)}
    std::vector<double>              eta_x; // [cell]
    std::vector<std::vector<double>> eta_s; // [cell][leaf]
    std::vector<std::vector<char>>   ang_flag; // [cell][leaf]: +1 refine, -1 coarsen
    std::vector<double> eta_s_inflow; // [cell]: inflow part of sum_S eta_Om(K,S)^2 (diagnostics)

    void indicator_grid(const unsigned int cycle) const; // case=source diagnostics

    mutable TimerOutput timer;
  };


  template <int dim>
  LocalAngleProblem<dim>::LocalAngleProblem(const ProblemData<dim> &data, const Mode mode,
                                            const unsigned int fixed_angular_level,
                                            const std::string &mesh_spec, const std::string &tag)
    : data(data)
    , mode(mode)
    , fixed_angular_level(fixed_angular_level)
    , mesh_spec(mesh_spec)
    , tag(tag)
    , feX(1)
    , timer(std::cout, TimerOutput::never, TimerOutput::wall_times)
  {
    face_dofs.resize(GeometryInfo<dim>::faces_per_cell);
    for (unsigned int f = 0; f < face_dofs.size(); ++f)
      for (unsigned int i = 0; i < nX; ++i)
        if (feX.has_support_on_face(i, f))
          face_dofs[f].push_back(i);
    const QGauss<2> q(3);
    for (unsigned int k = 0; k < 9; ++k)
    {
      q_ref[k] = q.point(k);
      q1_basis(q.point(k)[0], q.point(k)[1], chi_ref[k].data());
    }
    const SphericalHarmonics &Y = *data.harmonics;
    for (unsigned int k = 0; k < Y.size(); ++k)
      scatter_coef.push_back(data.phase_A[Y.degree[k]] / (2.0 * Y.degree[k] + 1.0));
  }


  template <int dim>
  template <class F>
  void LocalAngleProblem<dim>::for_each_neighbor(const CellIterator &cell, const unsigned int f,
                                                 const F &fn) const
  {
    // fn(neighbor, neighbor face, subface on cell, subface on neighbor)
    const unsigned int inv = numbers::invalid_unsigned_int;
    if (cell->at_boundary(f))
      return;
    if (cell->neighbor(f)->has_children())
    {
      const unsigned int nf = cell->neighbor_face_no(f);
      for (unsigned int sf = 0; sf < cell->face(f)->n_children(); ++sf)
        fn(cell->neighbor_child_on_subface(f, sf), nf, sf, inv);
    }
    else if (cell->neighbor_is_coarser(f))
    {
      const auto p = cell->neighbor_of_coarser_neighbor(f);
      fn(cell->neighbor(f), p.first, inv, p.second);
    }
    else
      fn(cell->neighbor(f), cell->neighbor_of_neighbor(f), inv, inv);
  }


  template <int dim>
  void LocalAngleProblem<dim>::make_initial_mesh()
  {
    // as route A: unit square / cube with 8^dim cells, a randomly distorted
    // version of it, or a gmsh mesh (flattened)
    if (mesh_spec == "square")
    {
      GridGenerator::hyper_cube(tria, 0.0, 1.0);
      tria.refine_global(3);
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
      GridGenerator::flatten_triangulation(mesh, tria);
      base_spatial_level = 0;
    }
    for (const auto &cell : tria.active_cell_iterators())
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

    // every cell starts with the base angular cells, uniformly refined to
    // the fixed level in space-only mode
    const unsigned int   L = mode == Mode::space_only ? fixed_angular_level : 0;
    std::vector<AngCell> tree;
    for (std::uint32_t j = 0; j < (n_mu_base << L); ++j)
      for (std::uint32_t i = 0; i < (4u << L); ++i)
        tree.push_back(make_ang_cell(L, i, j));
    std::sort(tree.begin(), tree.end(), [](const AngCell &a, const AngCell &b) { return a.key < b.key; });
    leaves.assign(tria.n_active_cells(), tree);
  }


  // Angular data for all leaves (computed once per distinct angular cell)
  template <int dim>
  void LocalAngleProblem<dim>::update_angular_data()
  {
    std::vector<AngCell> missing;
    for (const auto &tree : leaves)
      for (const AngCell &S : tree)
        if (ang_index.find(S.code()) == ang_index.end())
        {
          ang_index[S.code()] = ang_data.size() + missing.size();
          missing.push_back(S);
        }
    const unsigned int first = ang_data.size();
    ang_data.resize(first + missing.size());

    const SphericalHarmonics &Y = *data.harmonics;
    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(missing.size()),
      [&](const unsigned int begin, const unsigned int end) {
        std::vector<double> R(Y.size());
        for (unsigned int m = begin; m < end; ++m)
        {
          const AngCell &   S = missing[m];
          AngularData<dim> &A = ang_data[first + m];
          const double      hphi = 0.5 * numbers::PI / (1u << S.level), hmu = 1.0 / (1u << S.level);
          A.phi_lo = -numbers::PI + S.i * hphi;
          A.phi_hi = A.phi_lo + hphi;
          A.mu_lo  = ProblemData<dim>::mu_min + S.j * hmu;
          A.mu_hi  = A.mu_lo + hmu;
          const QGauss<2> q(3);
          for (unsigned int k = 0; k < 9; ++k)
          {
            A.phi[k] = A.phi_lo + hphi * q.point(k)[0];
            A.mu[k]  = A.mu_lo + hmu * q.point(k)[1];
            A.s[k]   = ProblemData<dim>::direction(A.phi[k], A.mu[k]);
            A.w[k]   = q.weight(k) * hphi * hmu;
          }

          // moments, integrated in (phi, theta) (smooth there), as route A
          A.mom.assign(Y.size() * nS, 0.0);
          const QGauss<1>    g(std::max(4u, Y.L / 2 + 3));
          const double       th_lo = std::acos(std::min(1.0, A.mu_hi));
          const double       th_hi = std::acos(std::max(-1.0, A.mu_lo));
          const unsigned int n_p   = std::max(1, int(std::ceil(hphi / (numbers::PI / 8))));
          const unsigned int n_t = std::max(1, int(std::ceil((th_hi - th_lo) / (numbers::PI / 16))));
          const double       hp = hphi / n_p, ht = (th_hi - th_lo) / n_t;
          double             chi[nS];
          for (unsigned int a = 0; a < n_p; ++a)
            for (unsigned int qa = 0; qa < g.size(); ++qa)
              for (unsigned int b = 0; b < n_t; ++b)
                for (unsigned int qb = 0; qb < g.size(); ++qb)
                {
                  const double ph = A.phi_lo + (a + g.point(qa)[0]) * hp;
                  const double th = th_lo + (b + g.point(qb)[0]) * ht;
                  const double mu = std::cos(th);
                  const double w  = g.weight(qa) * hp * g.weight(qb) * ht * std::sin(th);
                  Y.evaluate(ph, mu, R.data());
                  q1_basis((ph - A.phi_lo) / hphi, (mu - A.mu_lo) / hmu, chi);
                  for (unsigned int k = 0; k < Y.size(); ++k)
                    for (unsigned int j = 0; j < nS; ++j)
                      A.mom[k * nS + j] += w * R[k] * chi[j];
                }

          // inflow rule: as route A (sub-cells of at most pi/64 x 1/32 for
          // the searchlight); for the consistency test the 3x3 rule of the
          // matrix, so that inflow and boundary terms cancel exactly
          if (data.inflow_in_angular_cell(A.phi_lo, A.phi_hi, A.mu_lo, A.mu_hi))
          {
            unsigned int n_sub = data.test_case == ProblemData<dim>::Case::slab ? 2 : 1;
            if (data.test_case == ProblemData<dim>::Case::searchlight)
              n_sub = std::min(32u, static_cast<unsigned int>(std::ceil(
                                      std::max(hphi / (numbers::PI / 64), hmu / (1.0 / 32)))));
            const QIterated<2> fq(QGauss<1>(3), n_sub);
            for (unsigned int k = 0; k < fq.size(); ++k)
            {
              const double ph = A.phi_lo + hphi * fq.point(k)[0];
              const double mu = A.mu_lo + hmu * fq.point(k)[1];
              A.fine_phi.push_back(ph);
              A.fine_mu.push_back(mu);
              A.fine_s.push_back(ProblemData<dim>::direction(ph, mu));
              A.fine_w.push_back(fq.weight(k) * hphi * hmu);
              std::array<double, 4> c;
              q1_basis(fq.point(k)[0], fq.point(k)[1], c.data());
              A.fine_chi.push_back(c);
            }
          }
        }
      },
      8);

    for (auto &tree : leaves)
      for (AngCell &S : tree)
        S.data = ang_index[S.code()];
  }


  template <int dim>
  typename LocalAngleProblem<dim>::CellState LocalAngleProblem<dim>::gather_state(const unsigned int c) const
  {
    CellState st;
    st.leaves = leaves[c];
    st.coef.resize(leaves[c].size() * n_hyper);
    for (unsigned int k = 0; k < leaves[c].size(); ++k)
      std::copy(coef(c, k), coef(c, k) + n_hyper, &st.coef[k * n_hyper]);
    return st;
  }


  // Numbering, per-cell geometry and the solution vectors (from the
  // transferred states, if any).
  template <int dim>
  void LocalAngleProblem<dim>::setup(std::vector<CellState> *transferred)
  {
    TimerOutput::Scope t(timer, "setup");
    dof_handler.reinit(tria);
    dof_handler.distribute_dofs(feX);
    const unsigned int n_cells = tria.n_active_cells();
    cells.resize(n_cells);
    for (const auto &cell : dof_handler.active_cell_iterators())
    {
      cells[cell->active_cell_index()] = cell;
      Assert(cell->dof_index(0) == nX * cell->active_cell_index(), ExcInternalError());
    }
    if (transferred)
    {
      leaves.resize(n_cells);
      for (unsigned int c = 0; c < n_cells; ++c)
        leaves[c] = (*transferred)[c].leaves;
    }
    AssertDimension(leaves.size(), n_cells);
    update_angular_data();

    group_start.resize(n_cells);
    first_block.resize(n_cells);
    for (unsigned int g = 0; g < n_groups; ++g)
    {
      groups[g].n_blocks = 0;
      groups[g].block_cell.clear();
    }
    for (unsigned int c = 0; c < n_cells; ++c)
    {
      unsigned int k = 0;
      for (unsigned int g = 0; g < n_groups; ++g)
      {
        group_start[c][g] = k;
        while (k < leaves[c].size() && leaves[c][k].base() == g)
          ++k;
        first_block[c][g] = groups[g].n_blocks;
        groups[g].n_blocks += k - group_start[c][g];
        for (unsigned int b = group_start[c][g]; b < k; ++b)
          groups[g].block_cell.push_back(c);
      }
      group_start[c][n_groups] = k;
      AssertDimension(k, leaves[c].size());
    }
    for (auto &G : groups)
    {
      G.solution.reinit(std::size_t(G.n_blocks) * n_hyper);
      G.rhs.reinit(G.solution.size());
      G.rhs_fixed.reinit(G.solution.size());
      G.max_iterations = 0;
    }
    if (transferred)
      for (unsigned int c = 0; c < n_cells; ++c)
        for (unsigned int k = 0; k < leaves[c].size(); ++k)
        {
          const unsigned int g = leaves[c][k].base();
          std::copy(&(*transferred)[c].coef[k * n_hyper], &(*transferred)[c].coef[(k + 1) * n_hyper],
                    &groups[g].solution(std::size_t(block_of(c, k)) * n_hyper));
        }

    // Q1 mass matrices (exact: 3^dim Gauss points)
    mass.assign(std::size_t(n_cells) * nX * nX, 0.0);
    parallel::apply_to_subranges(
      0u,
      n_cells,
      [&](const unsigned int begin, const unsigned int end) {
        const QGauss<dim> q(3);
        for (unsigned int c = begin; c < end; ++c)
          for (unsigned int k = 0; k < q.size(); ++k)
          {
            const double JxW = RTETools::q1_JxW(cells[c], q.point(k), q.weight(k));
            for (unsigned int i = 0; i < nX; ++i)
              for (unsigned int j = 0; j < nX; ++j)
                mass[(std::size_t(c) * nX + i) * nX + j] +=
                  feX.shape_value(i, q.point(k)) * feX.shape_value(j, q.point(k)) * JxW;
          }
      },
      256);
  }


  // Sparsity, matrix, fixed right-hand side and sweep of group g. Every
  // spatial cell assembles the rows of its own hyper elements: volume terms,
  // inflow boundary terms and the face terms in which it is downwind
  // (test function on it), for all neighbours and overlapping angular cells.
  template <int dim>
  void LocalAngleProblem<dim>::assemble_group(const unsigned int g)
  {
    Group &            G       = groups[g];
    const unsigned int n_cells = cells.size();
    G.matrix.clear();

    // --- sparsity: spatial row iX of block b couples to its own block and,
    // through each face f containing iX, to the face dofs of the neighbour
    // hyper elements overlapping in angle
    {
      std::vector<std::vector<types::global_dof_index>> columns(std::size_t(G.n_blocks) * nX);
      parallel::apply_to_subranges(
        0u,
        n_cells,
        [&](const unsigned int begin, const unsigned int end) {
          std::vector<std::vector<types::global_dof_index>> spatial(nX);
          for (unsigned int c = begin; c < end; ++c)
            for (unsigned int k = group_start[c][g]; k < group_start[c][g + 1]; ++k)
            {
              const unsigned int b = block_of(c, k);
              const AngCell &    S = leaves[c][k];
              for (unsigned int i = 0; i < nX; ++i)
              {
                spatial[i].clear();
                for (unsigned int l = 0; l < n_hyper; ++l)
                  spatial[i].push_back(std::size_t(b) * n_hyper + l);
              }
              for (const unsigned int f : cells[c]->face_indices())
                for_each_neighbor(cells[c], f, [&](const auto &N, const unsigned int nf, unsigned int, unsigned int) {
                  const unsigned int cN = N->active_cell_index();
                  const unsigned int e  = group_start[cN][g + 1];
                  for (unsigned int kN = find_leaf(leaves[cN], group_start[cN][g], e, S.key);
                       kN < e && leaves[cN][kN].key < S.end();
                       ++kN)
                  {
                    const std::size_t bN = block_of(cN, kN);
                    for (const unsigned int i : face_dofs[f])
                      for (const unsigned int j : face_dofs[nf])
                        for (unsigned int jS = 0; jS < nS; ++jS)
                          spatial[i].push_back(bN * n_hyper + j * nS + jS);
                  }
                });
              for (unsigned int i = 0; i < nX; ++i)
              {
                std::sort(spatial[i].begin(), spatial[i].end());
                spatial[i].erase(std::unique(spatial[i].begin(), spatial[i].end()), spatial[i].end());
                columns[std::size_t(b) * nX + i] = spatial[i];
              }
            }
        },
        64);
      const std::size_t                                     n = std::size_t(G.n_blocks) * n_hyper;
      std::vector<ArrayView<const types::global_dof_index>> rows(n);
      for (std::size_t b = 0; b < G.n_blocks; ++b)
        for (unsigned int i = 0; i < nX; ++i)
          for (unsigned int j = 0; j < nS; ++j)
            rows[b * n_hyper + i * nS + j] = make_array_view(columns[b * nX + i]);
      G.sparsity.copy_from(n, n, rows.begin(), rows.end());
    }
    G.matrix.reinit(G.sparsity);
    G.rhs_fixed = 0;

    // --- matrix and fixed right-hand side, in parallel over the row owners
    const double beta = data.beta;
    const bool   same_inflow_rule = data.test_case == ProblemData<dim>::Case::linear;
    parallel::apply_to_subranges(
      0u,
      n_cells,
      [&](const unsigned int begin, const unsigned int end) {
        FEValues<dim>          fe_v(mapping, feX, QGauss<dim>(2),
                           update_values | update_gradients | update_JxW_values | update_quadrature_points);
        FEFaceValues<dim>      fe_f(mapping, feX, QGauss<dim - 1>(2),
                               update_values | update_JxW_values | update_normal_vectors |
                                 update_quadrature_points);
        FEFaceValues<dim>      fe_fine(mapping, feX, QIterated<dim - 1>(QGauss<1>(3), 4),
                                  update_values | update_JxW_values | update_normal_vectors |
                                    update_quadrature_points);
        FEInterfaceValues<dim> fe_iv(mapping, feX, QGauss<dim - 1>(2),
                                     update_values | update_JxW_values | update_normal_vectors);
        std::vector<FullMatrix<double>> own;
        std::vector<Vector<double>>     cell_rhs;
        FullMatrix<double>              T(nX, nX), Fs(nX, nX), Fn(nX, nX), coupling(n_hyper, n_hyper);
        std::vector<types::global_dof_index> cols(n_hyper);
        std::vector<double>                  vals(n_hyper);

        for (unsigned int c = begin; c < end; ++c)
        {
          const auto &       cell = cells[c];
          const unsigned int k0 = group_start[c][g], k1 = group_start[c][g + 1];
          const unsigned int n_k = k1 - k0;
          if (n_k == 0)
            continue;
          own.resize(n_k);
          cell_rhs.resize(n_k);
          for (unsigned int k = 0; k < n_k; ++k)
          {
            own[k].reinit(n_hyper, n_hyper);
            cell_rhs[k].reinit(n_hyper);
          }

          // volume: v (s.grad u + beta u), source q v
          fe_v.reinit(cell);
          // Case::source: the box source integrated exactly over the part of
          // an axis-parallel cell inside it (q is isotropic: the angular
          // factor is \int_S chi_a); pointwise at the Gauss points otherwise
          std::vector<double> box_source;
          if (data.test_case == ProblemData<dim>::Case::source)
          {
            Point<dim> vertices[GeometryInfo<dim>::vertices_per_cell], lo, hi;
            for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_cell; ++v)
              vertices[v] = cell->vertex(v);
            if (SpaceAngle::axis_parallel_box(vertices, lo, hi))
            {
              std::vector<Point<dim>> xi;
              std::vector<double>     wq;
              data.source_quadrature(lo, hi, xi, wq);
              box_source.assign(nX, 0.0);
              for (unsigned int q = 0; q < xi.size(); ++q)
                for (unsigned int i = 0; i < nX; ++i)
                  box_source[i] += data.source_Q / (4 * numbers::PI) * wq[q] * feX.shape_value(i, xi[q]);
            }
          }
          for (unsigned int k = 0; k < n_k; ++k)
          {
            const AngularData<dim> &A = ang_data[leaves[c][k0 + k].data];
            for (unsigned int qa = 0; qa < 9; ++qa)
            {
              T = 0;
              if (!box_source.empty())
                for (unsigned int i = 0; i < nX; ++i)
                  for (unsigned int a = 0; a < nS; ++a)
                    cell_rhs[k](i * nS + a) += box_source[i] * chi_ref[qa][a] * A.w[qa];
              for (unsigned int qx = 0; qx < fe_v.n_quadrature_points; ++qx)
              {
                const double JxW = fe_v.JxW(qx);
                const double q   = box_source.empty() ?
                                     data.volume_source(fe_v.quadrature_point(qx), A.phi[qa], A.mu[qa]) :
                                     0.0;
                for (unsigned int i = 0; i < nX; ++i)
                {
                  const double vi = fe_v.shape_value(i, qx) * JxW;
                  for (unsigned int a = 0; a < nS; ++a)
                    cell_rhs[k](i * nS + a) += q * vi * chi_ref[qa][a] * A.w[qa];
                  for (unsigned int j = 0; j < nX; ++j)
                    T(i, j) += vi * (A.s[qa] * fe_v.shape_grad(j, qx) + beta * fe_v.shape_value(j, qx));
                }
              }
              for (unsigned int i = 0; i < nX; ++i)
                for (unsigned int j = 0; j < nX; ++j)
                  for (unsigned int a = 0; a < nS; ++a)
                    for (unsigned int b = 0; b < nS; ++b)
                      own[k](i * nS + a, j * nS + b) += A.w[qa] * chi_ref[qa][a] * chi_ref[qa][b] * T(i, j);
            }
          }

          for (const unsigned int f : cell->face_indices())
          {
            if (cell->at_boundary(f))
            {
              // inflow boundary: -(s.n) (u - g) v on s.n < 0
              fe_f.reinit(cell, f);
              const types::boundary_id id      = cell->face(f)->boundary_id();
              const bool               inflow  = data.inflow_on_boundary(id);
              FEFaceValues<dim> &      ff      = same_inflow_rule ? fe_f : fe_fine;
              if (inflow && !same_inflow_rule)
                fe_fine.reinit(cell, f);
              for (unsigned int k = 0; k < n_k; ++k)
              {
                const AngularData<dim> &A = ang_data[leaves[c][k0 + k].data];
                for (unsigned int qa = 0; qa < 9; ++qa)
                {
                  T = 0;
                  bool any = false;
                  for (unsigned int qx = 0; qx < fe_f.n_quadrature_points; ++qx)
                  {
                    const double sn = A.s[qa] * fe_f.normal_vector(qx);
                    if (sn >= tol)
                      continue;
                    any = true;
                    for (unsigned int i = 0; i < nX; ++i)
                      for (unsigned int j = 0; j < nX; ++j)
                        T(i, j) += -sn * fe_f.JxW(qx) * fe_f.shape_value(i, qx) * fe_f.shape_value(j, qx);
                  }
                  if (any)
                    for (unsigned int i = 0; i < nX; ++i)
                      for (unsigned int j = 0; j < nX; ++j)
                        for (unsigned int a = 0; a < nS; ++a)
                          for (unsigned int b = 0; b < nS; ++b)
                            own[k](i * nS + a, j * nS + b) +=
                              A.w[qa] * chi_ref[qa][a] * chi_ref[qa][b] * T(i, j);
                }
                if (!inflow || A.fine_w.empty())
                  continue;
                const unsigned int n_ang = same_inflow_rule ? 9 : A.fine_w.size();
                for (unsigned int qx = 0; qx < ff.n_quadrature_points; ++qx)
                  for (unsigned int qa = 0; qa < n_ang; ++qa)
                  {
                    const Tensor<1, dim> &s  = same_inflow_rule ? A.s[qa] : A.fine_s[qa];
                    const double          sn = s * ff.normal_vector(qx);
                    if (sn >= tol)
                      continue;
                    const double gval =
                      same_inflow_rule ? data.inflow(ff.quadrature_point(qx), A.phi[qa], A.mu[qa], id) :
                                         data.inflow(ff.quadrature_point(qx), A.fine_phi[qa], A.fine_mu[qa], id);
                    if (gval == 0.0)
                      continue;
                    const double  w   = -sn * gval * ff.JxW(qx) * (same_inflow_rule ? A.w[qa] : A.fine_w[qa]);
                    const double *chi = same_inflow_rule ? chi_ref[qa].data() : A.fine_chi[qa].data();
                    for (unsigned int i = 0; i < nX; ++i)
                      for (unsigned int a = 0; a < nS; ++a)
                        cell_rhs[k](i * nS + a) += ff.shape_value(i, qx) * chi[a] * w;
                  }
              }
              continue;
            }

            // interior faces: |s.n| (u_K - u_N) v_K where K is downwind
            for_each_neighbor(cell, f, [&](const auto &N, const unsigned int nf, const unsigned int sf,
                                           const unsigned int nsf) {
              fe_iv.reinit(cell, f, sf, N, nf, nsf);
              const FEFaceValuesBase<dim> &fK = fe_iv.get_fe_face_values(0);
              const FEFaceValuesBase<dim> &fN = fe_iv.get_fe_face_values(1);
              const unsigned int           cN = N->active_cell_index();
              for_each_overlap(
                leaves[c].data(), k0, k1, leaves[cN].data(), group_start[cN][g], group_start[cN][g + 1],
                [&](const unsigned int kK, const unsigned int kN) {
                  const AngCell &         SK = leaves[c][kK], &SN = leaves[cN][kN];
                  const bool              K_small = SK.level >= SN.level;
                  const AngularData<dim> &P       = ang_data[(K_small ? SK : SN).data];
                  coupling                        = 0;
                  bool any_coupling               = false;
                  for (unsigned int qa = 0; qa < 9; ++qa)
                  {
                    // the basis of both cells at the Gauss point of the smaller one
                    double chiK[nS], chiN[nS];
                    if (K_small)
                    {
                      std::copy(chi_ref[qa].begin(), chi_ref[qa].end(), chiK);
                      const Point<2> p = to_containing(SK, SN, q_ref[qa][0], q_ref[qa][1]);
                      q1_basis(p[0], p[1], chiN);
                    }
                    else
                    {
                      std::copy(chi_ref[qa].begin(), chi_ref[qa].end(), chiN);
                      const Point<2> p = to_containing(SN, SK, q_ref[qa][0], q_ref[qa][1]);
                      q1_basis(p[0], p[1], chiK);
                    }
                    Fs       = 0;
                    Fn       = 0;
                    bool any = false;
                    for (unsigned int qx = 0; qx < fK.n_quadrature_points; ++qx)
                    {
                      const double sn = P.s[qa] * fK.normal_vector(qx);
                      if (sn >= tol)
                        continue; // K upwind: the term lives on N
                      any            = true;
                      const double w = -sn * fK.JxW(qx);
                      for (unsigned int i = 0; i < nX; ++i)
                      {
                        const double vi = fK.shape_value(i, qx) * w;
                        if (vi == 0.0)
                          continue;
                        for (unsigned int j = 0; j < nX; ++j)
                        {
                          Fs(i, j) += vi * fK.shape_value(j, qx);
                          Fn(i, j) += vi * fN.shape_value(j, qx);
                        }
                      }
                    }
                    if (!any)
                      continue;
                    any_coupling = true;
                    for (unsigned int i = 0; i < nX; ++i)
                      for (unsigned int a = 0; a < nS; ++a)
                      {
                        const double va = P.w[qa] * chiK[a];
                        for (unsigned int j = 0; j < nX; ++j)
                          for (unsigned int b = 0; b < nS; ++b)
                          {
                            own[kK - k0](i * nS + a, j * nS + b) += va * chiK[b] * Fs(i, j);
                            coupling(i * nS + a, j * nS + b) -= va * chiN[b] * Fn(i, j);
                          }
                      }
                  }
                  if (!any_coupling)
                    return;
                  const std::size_t row0 = std::size_t(block_of(c, kK)) * n_hyper;
                  const std::size_t col0 = std::size_t(block_of(cN, kN)) * n_hyper;
                  for (unsigned int l = 0; l < n_hyper; ++l)
                    cols[l] = col0 + l;
                  for (unsigned int r = 0; r < n_hyper; ++r)
                  {
                    for (unsigned int l = 0; l < n_hyper; ++l)
                      vals[l] = coupling(r, l);
                    G.matrix.add(row0 + r, n_hyper, cols.data(), vals.data(), true, true);
                  }
                });
            });
          }

          for (unsigned int k = 0; k < n_k; ++k)
          {
            const std::size_t row0 = std::size_t(block_of(c, k0 + k)) * n_hyper;
            for (unsigned int l = 0; l < n_hyper; ++l)
              cols[l] = row0 + l;
            for (unsigned int r = 0; r < n_hyper; ++r)
            {
              for (unsigned int l = 0; l < n_hyper; ++l)
                vals[l] = own[k](r, l);
              G.matrix.add(row0 + r, n_hyper, cols.data(), vals.data(), true, true);
              G.rhs_fixed(row0 + r) = cell_rhs[k](r);
            }
          }
        }
      },
      32);

    // transport sweep, cycles broken in the order of the cell centres
    // projected on the mean direction of the angular cell
    std::vector<double> priority(G.n_blocks);
    for (unsigned int c = 0; c < n_cells; ++c)
      for (unsigned int k = group_start[c][g]; k < group_start[c][g + 1]; ++k)
      {
        const AngularData<dim> &A = ang_data[leaves[c][k].data];
        priority[block_of(c, k)] =
          ProblemData<dim>::direction(0.5 * (A.phi_lo + A.phi_hi), 0.5 * (A.mu_lo + A.mu_hi)) *
          cells[c]->center();
      }
    G.sweep_ok    = G.sweep.initialize(G.matrix, n_hyper, &priority);
    G.sweep_exact = G.sweep_ok && G.sweep.is_exact();
    G.n_lagged    = G.sweep.n_lagged_couplings();
    if (G.sweep_exact)
    {
      G.matrix.clear();
      G.sparsity.reinit(0, 0, 0);
    }
  }


  template <int dim>
  void LocalAngleProblem<dim>::solve_group(const unsigned int g)
  {
    Group &G          = groups[g];
    G.last_iterations = 0;
    if (G.n_blocks == 0)
      return;
    if (G.sweep_exact)
    {
      G.sweep.vmult(G.solution, G.rhs);
      return;
    }
    SolverControl               control(1000, 1e-12 * G.rhs.l2_norm());
    SolverGMRES<Vector<double>> solver(control);
    if (G.sweep_ok)
      solver.solve(G.matrix, G.solution, G.rhs, G.sweep);
    else
    {
      PreconditionBlockSSOR<SparseMatrix<double>> preconditioner;
      preconditioner.initialize(G.matrix, n_hyper);
      solver.solve(G.matrix, G.solution, G.rhs, preconditioner);
    }
    G.last_iterations = control.last_step();
    G.max_iterations  = std::max(G.max_iterations, G.last_iterations);
  }


  // M_k|_K = sum_{S in T(K)} sum_j c_{K,S,i,j} \int_S R_k chi_j (x 2 in 2D)
  template <int dim>
  void LocalAngleProblem<dim>::compute_moments(std::vector<double> &moments) const
  {
    const unsigned int n_mom  = data.harmonics->size();
    const double       factor = ProblemData<dim>::mu_symmetric ? 2.0 : 1.0;
    moments.assign(cells.size() * nX * n_mom, 0.0);
    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(cells.size()),
      [&](const unsigned int begin, const unsigned int end) {
        for (unsigned int c = begin; c < end; ++c)
          for (unsigned int k = 0; k < leaves[c].size(); ++k)
          {
            const double *              u = coef(c, k);
            const std::vector<double> &r = ang_data[leaves[c][k].data].mom;
            for (unsigned int i = 0; i < nX; ++i)
            {
              double *m = &moments[(std::size_t(c) * nX + i) * n_mom];
              for (unsigned int j = 0; j < nS; ++j)
              {
                const double v = factor * u[i * nS + j];
                for (unsigned int kk = 0; kk < n_mom; ++kk)
                  m[kk] += v * r[kk * nS + j];
              }
            }
          }
      },
      64);
  }


  // rhs = rhs_fixed + sigma_s sum_k A_l/(2l+1) \int_S chi_j R_k \int_K psi_i M_k
  template <int dim>
  void LocalAngleProblem<dim>::set_scattering_rhs()
  {
    const unsigned int n_mom = data.harmonics->size();
    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(cells.size()),
      [&](const unsigned int begin, const unsigned int end) {
        std::vector<double> I(nX * n_mom);
        for (unsigned int c = begin; c < end; ++c)
        {
          std::fill(I.begin(), I.end(), 0.0);
          const double *M = &mass[std::size_t(c) * nX * nX];
          const double *m = &mom[std::size_t(c) * nX * n_mom];
          for (unsigned int i = 0; i < nX; ++i)
            for (unsigned int j = 0; j < nX; ++j)
              for (unsigned int kk = 0; kk < n_mom; ++kk)
                I[i * n_mom + kk] += scatter_coef[kk] * M[i * nX + j] * m[j * n_mom + kk];
          for (unsigned int k = 0; k < leaves[c].size(); ++k)
          {
            Group &                    G   = groups[leaves[c][k].base()];
            const std::size_t          row = std::size_t(block_of(c, k)) * n_hyper;
            const std::vector<double> &r   = ang_data[leaves[c][k].data].mom;
            for (unsigned int i = 0; i < nX; ++i)
              for (unsigned int j = 0; j < nS; ++j)
              {
                double v = 0;
                for (unsigned int kk = 0; kk < n_mom; ++kk)
                  v += r[kk * nS + j] * I[i * n_mom + kk];
                G.rhs(row + i * nS + j) = G.rhs_fixed(row + i * nS + j) + data.sigma_s * v;
              }
          }
        }
      },
      64);
  }


  // Source iteration (Jacobi over the groups), warm-started from the
  // transferred solution.
  template <int dim>
  unsigned int LocalAngleProblem<dim>::source_iteration()
  {
    TimerOutput::Scope t(timer, "source iteration");
    const bool         scattering = data.sigma_s > 0.0;
    compute_moments(mom);
    unsigned int it = 0;
    for (; it < 500; ++it)
    {
      if (scattering)
        set_scattering_rhs();
      else
        for (auto &G : groups)
          G.rhs = G.rhs_fixed;
      parallel::apply_to_subranges(
        0u, n_groups, [&](const unsigned int b, const unsigned int e) {
          for (unsigned int g = b; g < e; ++g)
            solve_group(g);
        },
        1);
      std::vector<double> new_mom;
      compute_moments(new_mom);
      double diff = 0, norm = 0;
      for (std::size_t i = 0; i < new_mom.size(); ++i)
      {
        diff += (new_mom[i] - mom[i]) * (new_mom[i] - mom[i]);
        norm += new_mom[i] * new_mom[i];
      }
      mom.swap(new_mom);
      if (!scattering || std::sqrt(diff) < 1e-10 * std::sqrt(norm))
        break;
    }
    AssertThrow(it < 500, ExcMessage("source iteration did not converge"));
    const unsigned int n_mom = data.harmonics->size();
    phi.reinit(dof_handler.n_dofs());
    for (unsigned int i = 0; i < phi.size(); ++i)
      phi(i) = std::sqrt(4 * numbers::PI) * mom[std::size_t(i) * n_mom]; // R_00 = 1/sqrt(4 pi)
    return it + 1;
  }


  template <int dim>
  void LocalAngleProblem<dim>::estimate()
  {
    TimerOutput::Scope t(timer, "error indicators");
    const unsigned int n_cells = cells.size();
    eta_x.assign(n_cells, 0.0);
    eta_s.assign(n_cells, {});
    for (unsigned int c = 0; c < n_cells; ++c)
      eta_s[c].assign(leaves[c].size(), 0.0);
    eta_s_inflow.assign(n_cells, 0.0);

    // cell-centre values of every hyper element at its 4 angular nodes
    // (psi_i(centre) = 1/nX)
    std::vector<std::vector<std::array<double, nS>>> centre(n_cells);
    parallel::apply_to_subranges(
      0u,
      n_cells,
      [&](const unsigned int begin, const unsigned int end) {
        for (unsigned int c = begin; c < end; ++c)
        {
          centre[c].resize(leaves[c].size());
          for (unsigned int k = 0; k < leaves[c].size(); ++k)
          {
            const double *u = coef(c, k);
            for (unsigned int j = 0; j < nS; ++j)
            {
              double v = 0;
              for (unsigned int i = 0; i < nX; ++i)
                v += u[i * nS + j];
              centre[c][k][j] = v / nX;
            }
          }
        }
      },
      256);

    parallel::apply_to_subranges(
      0u,
      n_cells,
      [&](const unsigned int begin, const unsigned int end) {
        const QGauss<2> qa(2);
        const QGauss<1> qe(2);
        double          chi[nS], chi2[nS], d[nX];
        for (unsigned int c = begin; c < end; ++c)
        {
          const auto &               cell = cells[c];
          const std::vector<AngCell> &L   = leaves[c];

          // --- spatial: least-squares gradient from the face neighbours,
          // each evaluated in its own angular tree
          std::vector<unsigned int> nb;
          Tensor<2, dim>            Y;
          std::vector<Tensor<1, dim>> y;
          std::vector<double>        dist;
          for (const unsigned int f : cell->face_indices())
            for_each_neighbor(cell, f, [&](const auto &N, unsigned int, unsigned int, unsigned int) {
              Tensor<1, dim> v  = N->center() - cell->center();
              const double   dd = v.norm();
              v /= dd;
              Y += outer_product(v, v);
              nb.push_back(N->active_cell_index());
              y.push_back(v);
              dist.push_back(dd);
            });
          AssertThrow(determinant(Y) != 0, ExcMessage("insufficient directions"));
          const Tensor<2, dim> Yinv = invert(Y);
          const double         h    = std::pow(cell->diameter(), 2.0 + dim);
          for (unsigned int k = 0; k < L.size(); ++k)
          {
            const AngularData<dim> &A  = ang_data[L[k].data];
            double                  e2 = 0;
            for (unsigned int q = 0; q < qa.size(); ++q)
            {
              const double ph = A.phi_lo + qa.point(q)[0] * (A.phi_hi - A.phi_lo);
              const double mu = A.mu_lo + qa.point(q)[1] * (A.mu_hi - A.mu_lo);
              q1_basis(qa.point(q)[0], qa.point(q)[1], chi);
              double uK = 0;
              for (unsigned int j = 0; j < nS; ++j)
                uK += centre[c][k][j] * chi[j];
              // fine key of the direction (an interior point of S)
              const AngCell  fine = make_ang_cell(
                key_level,
                (L[k].i << (key_level - L[k].level)) +
                  static_cast<std::uint32_t>(qa.point(q)[0] * (1u << (key_level - L[k].level))),
                (L[k].j << (key_level - L[k].level)) +
                  static_cast<std::uint32_t>(qa.point(q)[1] * (1u << (key_level - L[k].level))));
              Tensor<1, dim> gsum;
              for (unsigned int n = 0; n < nb.size(); ++n)
              {
                const unsigned int      cN = nb[n];
                const unsigned int      kN = find_leaf(leaves[cN], 0, leaves[cN].size(), fine.key);
                const AngularData<dim> &AN = ang_data[leaves[cN][kN].data];
                q1_basis((ph - AN.phi_lo) / (AN.phi_hi - AN.phi_lo), (mu - AN.mu_lo) / (AN.mu_hi - AN.mu_lo),
                         chi2);
                double uN = 0;
                for (unsigned int j = 0; j < nS; ++j)
                  uN += centre[cN][kN][j] * chi2[j];
                gsum += y[n] * (uN - uK) / dist[n];
              }
              const Tensor<1, dim> grad = Yinv * gsum;
              e2 += qa.weight(q) * (A.phi_hi - A.phi_lo) * (A.mu_hi - A.mu_lo) * grad.norm_square();
            }
            eta_x[c] += h * e2;
          }

          // --- angular: jumps between neighbouring leaves of T(K), across
          // the +phi (periodic) and +mu faces of every leaf
          const double *M = &mass[std::size_t(c) * nX * nX];
          for (unsigned int k = 0; k < L.size(); ++k)
            for (unsigned int dir = 0; dir < 2; ++dir)
            {
              const AngCell &S = L[k];
              AngCell        R;
              if (dir == 0)
                R = make_ang_cell(S.level, (S.i + 1) % (4u << S.level), S.j);
              else
              {
                if (S.j + 1 >= (n_mu_base << S.level))
                  continue; // mu = 1 (pole); in 2D, mu = 0 is a symmetry plane
                R = make_ang_cell(S.level, S.i, S.j + 1);
              }
              const AngularData<dim> &AS = ang_data[S.data];
              for (unsigned int kT = find_leaf(L, 0, L.size(), R.key); kT < L.size() && L[kT].key < R.end(); ++kT)
              {
                const AngCell &T = L[kT];
                // the shared edge piece: the face of the smaller cell, in
                // coordinates t along it; (x, y) in S and in T
                Point<2> s0, s1, t0, t1; // end points of the piece in S and T coordinates
                if (T.level <= S.level)
                {
                  const Point<2> r0 = to_containing(R, T, 0, 0); // R's corner in T
                  const double   n  = 1.0 / (1u << (S.level - T.level));
                  if (dir == 0)
                  {
                    s0 = Point<2>(1, 0), s1 = Point<2>(1, 1);
                    t0 = r0, t1 = Point<2>(r0[0], r0[1] + n);
                  }
                  else
                  {
                    s0 = Point<2>(0, 1), s1 = Point<2>(1, 1);
                    t0 = r0, t1 = Point<2>(r0[0] + n, r0[1]);
                  }
                }
                else
                {
                  const unsigned int dl   = T.level - S.level;
                  const std::uint32_t mask = (1u << dl) - 1u;
                  if ((dir == 0 && (T.i & mask) != 0) || (dir == 1 && (T.j & mask) != 0))
                    continue; // does not touch the face of S
                  const Point<2> p0 = to_containing(T, R, 0, 0); // T's corner in R
                  const double   n  = 1.0 / (1u << dl);
                  if (dir == 0)
                  {
                    s0 = Point<2>(1, p0[1]), s1 = Point<2>(1, p0[1] + n);
                    t0 = Point<2>(0, 0), t1 = Point<2>(0, 1);
                  }
                  else
                  {
                    s0 = Point<2>(p0[0], 1), s1 = Point<2>(p0[0] + n, 1);
                    t0 = Point<2>(0, 0), t1 = Point<2>(1, 0);
                  }
                }
                const double len = (dir == 0 ? (AS.mu_hi - AS.mu_lo) : (AS.phi_hi - AS.phi_lo)) *
                                   s0.distance(s1);
                const double *uS = coef(c, k), *uT = coef(c, kT);
                double        J  = 0;
                for (unsigned int q = 0; q < qe.size(); ++q)
                {
                  const double   t  = qe.point(q)[0];
                  const Point<2> ps = s0 + t * (s1 - s0), pt = t0 + t * (t1 - t0);
                  q1_basis(ps[0], ps[1], chi);
                  q1_basis(pt[0], pt[1], chi2);
                  for (unsigned int i = 0; i < nX; ++i)
                  {
                    d[i] = 0;
                    for (unsigned int j = 0; j < nS; ++j)
                      d[i] += uS[i * nS + j] * chi[j] - uT[i * nS + j] * chi2[j];
                  }
                  double dMd = 0;
                  for (unsigned int i = 0; i < nX; ++i)
                    for (unsigned int j = 0; j < nX; ++j)
                      dMd += d[i] * M[i * nX + j] * d[j];
                  J += qe.weight(q) * len * dMd;
                }
                eta_s[c][k] += 0.5 * AS.diameter() * J;
                eta_s[c][kT] += 0.5 * ang_data[T.data].diameter() * J;
              }
            }
        }
      },
      16);

    // --- angular resolution of the inflow: the part of the incoming trace
    // (boundary data, or the upwind neighbour where its tree is finer) that
    // the angular space of K on S cannot represent,
    //   eta_in(K,S)^2 = h_K \int_{dK} \int_S max(0, -s.n) (I_up - P_S I_up)^2,
    // P_S the L2(S) projection onto Q1(S), at every spatial face point. The
    // jump and gradient indicators above only see what K itself resolves: a
    // narrow beam inside a coarse angular cell is smeared out there and
    // looks smooth. This term flags the cells where angular detail arrives
    // from upstream (or from the inflow data), so angular refinement follows
    // the characteristics downstream. (h_K: L2 scaling of face jumps for
    // upwind DG.)
    if (mode == Mode::space_angle)
      parallel::apply_to_subranges(
        0u,
        n_cells,
        [&](const unsigned int begin, const unsigned int end) {
          FEFaceValues<dim>      fe_fine(mapping, feX, QIterated<dim - 1>(QGauss<1>(3), 4),
                                    update_JxW_values | update_normal_vectors | update_quadrature_points);
          FEInterfaceValues<dim> fe_iv(mapping, feX, QGauss<dim - 1>(2),
                                       update_values | update_JxW_values | update_normal_vectors);
          // inverse of the Q1 mass matrix on the unit interval
          const double inv1[2][2] = {{4, -2}, {-2, 4}};
          double       chi[nS], r[nS], pr[nS];
          std::vector<double> vals, wts, sns;
          std::vector<std::array<double, nS>> chis;
          for (unsigned int c = begin; c < end; ++c)
          {
            const auto &cell = cells[c];
            const double h   = cell->diameter();
            // projection error of the values vals (weights wts, s.n sns,
            // basis of S chis) of one spatial point, times JxW
            const auto proj_error = [&](const AngularData<dim> &A, const double JxW) {
              std::fill(r, r + nS, 0.0);
              for (unsigned int q = 0; q < vals.size(); ++q)
                for (unsigned int b = 0; b < nS; ++b)
                  r[b] += wts[q] * vals[q] * chis[q][b];
              const double area = (A.phi_hi - A.phi_lo) * (A.mu_hi - A.mu_lo);
              for (unsigned int a = 0; a < nS; ++a)
              {
                pr[a] = 0;
                for (unsigned int b = 0; b < nS; ++b)
                  pr[a] += inv1[a & 1u][b & 1u] * inv1[a >> 1][b >> 1] * r[b] / area;
              }
              double e = 0;
              for (unsigned int q = 0; q < vals.size(); ++q)
              {
                if (sns[q] >= 0)
                  continue;
                double v = vals[q];
                for (unsigned int b = 0; b < nS; ++b)
                  v -= pr[b] * chis[q][b];
                e += -sns[q] * wts[q] * v * v;
              }
              return e * JxW;
            };

            for (const unsigned int f : cell->face_indices())
            {
              if (cell->at_boundary(f))
              {
                const types::boundary_id id = cell->face(f)->boundary_id();
                if (!data.inflow_on_boundary(id))
                  continue;
                bool reinit = false;
                for (unsigned int k = 0; k < leaves[c].size(); ++k)
                {
                  const AngularData<dim> &A = ang_data[leaves[c][k].data];
                  if (A.fine_w.empty())
                    continue;
                  if (!reinit)
                  {
                    fe_fine.reinit(cell, f);
                    reinit = true;
                  }
                  double e = 0;
                  for (unsigned int qx = 0; qx < fe_fine.n_quadrature_points; ++qx)
                  {
                    vals.clear(), wts.clear(), sns.clear(), chis.clear();
                    bool any = false;
                    for (unsigned int qa = 0; qa < A.fine_w.size(); ++qa)
                    {
                      const double g =
                        data.inflow(fe_fine.quadrature_point(qx), A.fine_phi[qa], A.fine_mu[qa], id);
                      any = any || g != 0.0;
                      vals.push_back(g);
                      wts.push_back(A.fine_w[qa]);
                      sns.push_back(A.fine_s[qa] * fe_fine.normal_vector(qx));
                      chis.push_back(A.fine_chi[qa]);
                    }
                    if (any)
                      e += proj_error(A, fe_fine.JxW(qx));
                  }
                  eta_s[c][k] += h * e;
                  eta_s_inflow[c] += h * e;
                }
                continue;
              }
              for_each_neighbor(cell, f, [&](const auto &N, const unsigned int nf, const unsigned int sf,
                                             const unsigned int nsf) {
                const unsigned int cN = N->active_cell_index();
                bool               reinit = false;
                for (unsigned int k = 0; k < leaves[c].size(); ++k)
                {
                  const AngCell &    S  = leaves[c][k];
                  const unsigned int g  = S.base();
                  const unsigned int k0 = find_leaf(leaves[cN], group_start[cN][g], group_start[cN][g + 1], S.key);
                  if (leaves[cN][k0].level <= S.level)
                    continue; // the neighbour's trace is in Q1(S): nothing lost
                  if (!reinit)
                  {
                    fe_iv.reinit(cell, f, sf, N, nf, nsf);
                    reinit = true;
                  }
                  const FEFaceValuesBase<dim> &fK = fe_iv.get_fe_face_values(0);
                  const FEFaceValuesBase<dim> &fN = fe_iv.get_fe_face_values(1);
                  const AngularData<dim> &     A  = ang_data[S.data];
                  double                       e  = 0;
                  for (unsigned int qx = 0; qx < fK.n_quadrature_points; ++qx)
                  {
                    vals.clear(), wts.clear(), sns.clear(), chis.clear();
                    for (unsigned int kN = k0; kN < group_start[cN][g + 1] && leaves[cN][kN].key < S.end(); ++kN)
                    {
                      const AngCell &         T  = leaves[cN][kN];
                      const AngularData<dim> &AT = ang_data[T.data];
                      const double *          u  = coef(cN, kN);
                      double                  ux[nS] = {0, 0, 0, 0};
                      for (unsigned int j = 0; j < nX; ++j)
                        for (unsigned int b = 0; b < nS; ++b)
                          ux[b] += fN.shape_value(j, qx) * u[j * nS + b];
                      for (unsigned int qa = 0; qa < 9; ++qa)
                      {
                        double v = 0;
                        for (unsigned int b = 0; b < nS; ++b)
                          v += ux[b] * chi_ref[qa][b];
                        const Point<2> p = to_containing(T, S, q_ref[qa][0], q_ref[qa][1]);
                        q1_basis(p[0], p[1], chi);
                        vals.push_back(v);
                        wts.push_back(AT.w[qa]);
                        sns.push_back(AT.s[qa] * fK.normal_vector(qx));
                        chis.push_back({chi[0], chi[1], chi[2], chi[3]});
                      }
                    }
                    e += proj_error(A, fK.JxW(qx));
                  }
                  eta_s[c][k] += h * e;
                  eta_s_inflow[c] += h * e;
                }
              });
            }
          }
        },
        16);
  }


  // Marking by estimated error reduction per added dof (as route A):
  // candidates are the spatial cells (refining K costs (2^dim - 1) x |T(K)|
  // x 16 dofs) and, in space-angle mode, every leaf S of every T(K)
  // (3 x 16 dofs). Negligible candidates are coarsened.
  template <int dim>
  void LocalAngleProblem<dim>::mark(const unsigned int cycle)
  {
    const unsigned int n_cells = cells.size();
    for (const auto &cell : tria.active_cell_iterators())
    {
      cell->clear_refine_flag();
      cell->clear_coarsen_flag();
    }
    ang_flag.assign(n_cells, {});
    for (unsigned int c = 0; c < n_cells; ++c)
      ang_flag[c].assign(leaves[c].size(), 0);

    // complete sets of 4 sibling leaves (starting at leaf k), for coarsening
    const auto siblings_at = [&](const unsigned int c, const unsigned int k) {
      const std::vector<AngCell> &L = leaves[c];
      const AngCell &             S = L[k];
      if (S.level == 0 || (S.i & 1u) || (S.j & 1u) || k + 3 >= L.size())
        return false;
      for (unsigned int ch = 1; ch < 4; ++ch)
        if (L[k + ch].level != S.level || L[k + ch].i != S.i + (ch & 1u) || L[k + ch].j != S.j + (ch >> 1))
          return false;
      return true;
    };

    if (mode == Mode::equilibrium_test || mode == Mode::consistency_test)
    {
      // fixed irregular pattern: refine (cycles 1, 2 mod 3) and coarsen
      // (0 mod 3) in space and angle, so that neighbouring cells get
      // different trees and coarse/fine faces in both space and angle
      const auto hash = [&](unsigned int a, unsigned int b) {
        std::uint32_t h = a * 2654435761u ^ (b + 0x9e3779b9u + (cycle << 6)) * 40503u;
        h ^= h >> 13;
        h *= 0x5bd1e995u;
        return h ^ (h >> 15);
      };
      for (unsigned int c = 0; c < n_cells; ++c)
      {
        const auto &cell = cells[c];
        if (cycle % 3 != 0 && hash(c, 7) % 3 == 0 && cell->level() < int(max_spatial_level))
          cell->set_refine_flag();
        if (cycle % 3 == 0 && cell->level() > int(base_spatial_level))
          cell->set_coarsen_flag();
        for (unsigned int k = 0; k < leaves[c].size(); ++k)
        {
          if (cycle % 3 != 0 && hash(c, k) % (cycle % 3 == 1 ? 2 : 3) == 0 &&
              leaves[c][k].level < max_angular_level)
            ang_flag[c][k] = 1;
          if (cycle % 3 == 0 && siblings_at(c, k) && hash(c, k) % 2 == 0)
            for (unsigned int ch = 0; ch < 4; ++ch)
              ang_flag[c][k + ch] = -1;
        }
      }
      return;
    }

    struct Candidate
    {
      double       ratio, cost;
      unsigned int cell, leaf; // leaf = invalid: spatial refinement
    };
    const unsigned int     spatial = numbers::invalid_unsigned_int;
    std::vector<Candidate> cand;
    double                 total_dofs = 0;
    for (unsigned int c = 0; c < n_cells; ++c)
    {
      const double n_k = leaves[c].size();
      total_dofs += n_k * n_hyper;
      const double cost_x = (GeometryInfo<dim>::max_children_per_cell - 1.0) * n_k * n_hyper;
      cand.push_back({eta_x[c] / cost_x, cost_x, c, spatial});
      if (mode == Mode::space_angle)
        for (unsigned int k = 0; k < leaves[c].size(); ++k)
          cand.push_back({eta_s[c][k] / (3.0 * n_hyper), 3.0 * n_hyper, c, k});
    }
    std::sort(cand.begin(), cand.end(),
              [](const Candidate &a, const Candidate &b) { return a.ratio > b.ratio; });

    const double budget = growth_per_cycle * total_dofs;
    double       added = 0, last_ratio = 0;
    for (const auto &cd : cand)
    {
      if (added >= budget)
        break;
      if (cd.leaf == spatial)
      {
        if (cells[cd.cell]->level() >= int(max_spatial_level))
          continue;
        cells[cd.cell]->set_refine_flag();
      }
      else
      {
        if (leaves[cd.cell][cd.leaf].level >= max_angular_level)
          continue;
        ang_flag[cd.cell][cd.leaf] = 1;
      }
      added += cd.cost;
      last_ratio = cd.ratio;
    }

    // Closure along the characteristics. A direction range refined at K'
    // is also refined in the downstream neighbours whose angular cell there
    // is not finer, transitively. Angular detail is transported downstream,
    // but a cell only "sees" it (in its indicators) once its upwind
    // neighbour resolves it, so the local indicators alone would let the
    // refinement advance by one cell layer per cycle. The uncollided detail
    // decays like exp(-beta t): a refinement with ratio r at K' predicts the
    // ratio r exp(-2 beta t) at a neighbour whose centre is at the ray
    // distance t (along the least attenuated direction of S), and the closure
    // continues while that prediction would have been accepted by the
    // greedy marking above (ratio >= last_ratio). Strongest first.
    if (mode == Mode::space_angle)
    {
      using Item = std::tuple<double, unsigned int, unsigned int>; // ratio, cell, leaf
      std::priority_queue<Item> work;
      for (unsigned int c = 0; c < n_cells; ++c)
        for (unsigned int k = 0; k < leaves[c].size(); ++k)
          if (ang_flag[c][k] > 0)
            work.emplace(eta_s[c][k] / (3.0 * n_hyper), c, k);
      while (!work.empty())
      {
        const double       r = std::get<0>(work.top());
        const unsigned int c = std::get<1>(work.top()), k = std::get<2>(work.top());
        work.pop();
        const AngCell &         S = leaves[c][k];
        const AngularData<dim> &A = ang_data[S.data];
        const unsigned int      g = S.base();
        for (const unsigned int f : cells[c]->face_indices())
        {
          if (cells[c]->at_boundary(f))
            continue;
          // does some direction of S leave K' through f?
          const Tensor<1, dim> n   = cells[c]->face(f)->center() - cells[c]->center();
          bool                 out = false;
          for (unsigned int q = 0; q < 9 && !out; ++q)
            out = A.s[q] * n > 0;
          if (!out)
            continue;
          for_each_neighbor(cells[c], f, [&](const auto &N, unsigned int, unsigned int, unsigned int) {
            const unsigned int cN = N->active_cell_index();
            const unsigned int kN =
              find_leaf(leaves[cN], group_start[cN][g], group_start[cN][g + 1], S.key);
            const AngCell &T = leaves[cN][kN];
            if (T.level > S.level || ang_flag[cN][kN] != 0 || T.level >= max_angular_level)
              return;
            // ray path from centre to centre for the least attenuated
            // direction of S
            const Tensor<1, dim> e = N->center() - cells[c]->center();
            double               se = 0;
            for (unsigned int q = 0; q < 9; ++q)
              se = std::max(se, A.s[q] * e / e.norm());
            if (se <= 0)
              return;
            const double rN = r * std::exp(-2.0 * data.beta * e.norm() / se);
            if (rN < last_ratio)
              return;
            ang_flag[cN][kN] = 1;
            work.emplace(rN, cN, kN);
          });
        }
      }
    }

    // coarsening: spatial cells (above the base level) and complete sets of
    // 4 sibling leaves whose combined indicator is negligible
    for (const auto &cd : cand)
      if (cd.leaf == spatial && cd.ratio < coarsen_ratio * last_ratio)
      {
        const auto &cell = cells[cd.cell];
        if (!cell->refine_flag_set() && cell->level() > int(base_spatial_level))
          cell->set_coarsen_flag();
      }
    if (mode == Mode::space_angle)
      for (unsigned int c = 0; c < n_cells; ++c)
        for (unsigned int k = 0; k < leaves[c].size(); ++k)
          if (siblings_at(c, k))
          {
            double eta2 = 0;
            bool   ok   = true;
            for (unsigned int ch = 0; ch < 4; ++ch)
            {
              eta2 += eta_s[c][k + ch];
              ok = ok && ang_flag[c][k + ch] == 0;
            }
            if (ok && eta2 / (3.0 * n_hyper) < coarsen_ratio * last_ratio)
              for (unsigned int ch = 0; ch < 4; ++ch)
                ang_flag[c][k + ch] = -1;
          }
  }


  // Applies the marks: first in angle (within each cell's tree), then in
  // space (children inherit the tree, coarsened parents get the common
  // refinement of their children's trees). The solution is carried along:
  // exactly for refinement, by interpolation at the nodes for coarsening.
  template <int dim>
  void LocalAngleProblem<dim>::refine()
  {
    TimerOutput::Scope t(timer, "refine");
    const unsigned int n_cells = cells.size();

    // value of a Q1 x Q1 hyper element at the angular nodes of a sub-cell
    const auto restrict_to = [](const double *u, const AngCell &big, const AngCell &small, double *out) {
      double chi[nS];
      for (unsigned int b = 0; b < nS; ++b)
      {
        const Point<2> p = to_containing(small, big, b & 1u, b >> 1);
        q1_basis(p[0], p[1], chi);
        for (unsigned int i = 0; i < nX; ++i)
        {
          double v = 0;
          for (unsigned int j = 0; j < nS; ++j)
            v += u[i * nS + j] * chi[j];
          out[i * nS + b] = v;
        }
      }
    };

    // 1. angular refinement and coarsening within each tree
    std::vector<CellState> state(n_cells);
    parallel::apply_to_subranges(
      0u,
      n_cells,
      [&](const unsigned int begin, const unsigned int end) {
        for (unsigned int c = begin; c < end; ++c)
        {
          const CellState old = gather_state(c);
          CellState &     st  = state[c];
          for (unsigned int k = 0; k < old.leaves.size();)
          {
            const AngCell &S = old.leaves[k];
            if (ang_flag[c][k] < 0)
            {
              // 4 siblings -> parent; node b of the parent is node b of child b
              const AngCell P = make_ang_cell(S.level - 1, S.i / 2, S.j / 2);
              st.leaves.push_back(P);
              st.coef.resize(st.coef.size() + n_hyper);
              double *u = &st.coef[st.coef.size() - n_hyper];
              for (unsigned int i = 0; i < nX; ++i)
                for (unsigned int b = 0; b < nS; ++b)
                  u[i * nS + b] = old.coef[(k + b) * n_hyper + i * nS + b];
              k += 4;
              continue;
            }
            if (ang_flag[c][k] > 0)
              for (unsigned int ch = 0; ch < 4; ++ch)
              {
                const AngCell C = child_cell(S, ch);
                st.leaves.push_back(C);
                st.coef.resize(st.coef.size() + n_hyper);
                restrict_to(&old.coef[k * n_hyper], S, C, &st.coef[st.coef.size() - n_hyper]);
              }
            else
            {
              st.leaves.push_back(S);
              st.coef.insert(st.coef.end(), &old.coef[k * n_hyper], &old.coef[(k + 1) * n_hyper]);
            }
            ++k;
          }
        }
      },
      64);

    // 2. space
    tria.prepare_coarsening_and_refinement();
    std::map<CellId, CellState>                                                 persist, refined;
    std::map<CellId, std::array<CellState, GeometryInfo<dim>::max_children_per_cell>> coarsened;
    for (unsigned int c = 0; c < n_cells; ++c)
    {
      const auto &cell = cells[c];
      if (cell->refine_flag_set())
        refined[cell->id()] = std::move(state[c]);
      else if (cell->coarsen_flag_set())
      {
        const auto path                     = cell->id().get_child_indices();
        coarsened[cell->parent()->id()][path[path.size() - 1]] = std::move(state[c]);
      }
      else
        persist[cell->id()] = std::move(state[c]);
    }
    dof_handler.clear();
    tria.execute_coarsening_and_refinement();

    std::array<FullMatrix<double>, GeometryInfo<dim>::max_children_per_cell> P;
    for (unsigned int ch = 0; ch < P.size(); ++ch)
      P[ch] = feX.get_prolongation_matrix(ch, RefinementCase<dim>::isotropic_refinement);
    std::vector<typename Triangulation<dim>::active_cell_iterator> new_cells(tria.n_active_cells());
    for (const auto &cell : tria.active_cell_iterators())
      new_cells[cell->active_cell_index()] = cell;
    std::vector<CellState> transferred(new_cells.size());
    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(new_cells.size()),
      [&](const unsigned int begin, const unsigned int end) {
        for (unsigned int n = begin; n < end; ++n)
        {
          const auto &cell = new_cells[n];
          CellState & st   = transferred[n];
          const auto  pit  = persist.find(cell->id());
          if (pit != persist.end())
          {
            st = pit->second;
            continue;
          }
          const auto rit = cell->level() > 0 ? refined.find(cell->parent()->id()) : refined.end();
          if (rit != refined.end())
          {
            // child ch of a refined cell: same tree, prolongated in space
            const auto         path = cell->id().get_child_indices();
            const unsigned int ch   = path[path.size() - 1];
            st.leaves             = rit->second.leaves;
            st.coef.assign(rit->second.coef.size(), 0.0);
            for (unsigned int k = 0; k < st.leaves.size(); ++k)
              for (unsigned int i = 0; i < nX; ++i)
                for (unsigned int j = 0; j < nX; ++j)
                  if (P[ch](i, j) != 0.0)
                    for (unsigned int b = 0; b < nS; ++b)
                      st.coef[k * n_hyper + i * nS + b] += P[ch](i, j) * rit->second.coef[k * n_hyper + j * nS + b];
            continue;
          }
          // parent of coarsened children: common refinement of their
          // trees; spatial node v is taken from child v (which contains it)
          const auto cit = coarsened.find(cell->id());
          AssertThrow(cit != coarsened.end(), ExcInternalError());
          const auto &children = cit->second;
          st.leaves            = children[0].leaves;
          for (unsigned int ch = 1; ch < children.size(); ++ch)
            st.leaves = common_refinement(st.leaves, children[ch].leaves);
          st.coef.assign(st.leaves.size() * n_hyper, 0.0);
          double tmp[n_hyper];
          for (unsigned int k = 0; k < st.leaves.size(); ++k)
            for (unsigned int v = 0; v < nX; ++v)
            {
              const CellState &  cs = children[v];
              const unsigned int kc = find_leaf(cs.leaves, 0, cs.leaves.size(), st.leaves[k].key);
              restrict_to(&cs.coef[kc * n_hyper], cs.leaves[kc], st.leaves[k], tmp);
              for (unsigned int b = 0; b < nS; ++b)
                st.coef[k * n_hyper + v * nS + b] = tmp[v * nS + b];
            }
        }
      },
      64);
    setup(&transferred);
  }


  // case=source diagnostics: the indicator densities (per unit area) on a
  // 256^2 grid, indicator_grid-<tag>-cycle<k>.csv: eta_x(K)^2 / |K|, the
  // angular jump part and the inflow-resolution part of sum_S eta_Om(K,S)^2
  // / |K|, and |T(K)|, h_K (axis-parallel cells)
  template <int dim>
  void LocalAngleProblem<dim>::indicator_grid(const unsigned int cycle) const
  {
    SpaceAngle::GridRaster grid(256, {"eta_x", "eta_ang_jump", "eta_ang_inflow", "n_ang", "h"});
    for (unsigned int c = 0; c < cells.size(); ++c)
    {
      const double lo[2] = {cells[c]->vertex(0)[0], cells[c]->vertex(0)[1]};
      const double hi[2] = {cells[c]->vertex(3)[0], cells[c]->vertex(3)[1]};
      double       ang   = 0;
      for (const double e : eta_s[c])
        ang += e;
      grid.add_density(0, lo, hi, eta_x[c]);
      grid.add_density(1, lo, hi, ang - eta_s_inflow[c]);
      grid.add_density(2, lo, hi, eta_s_inflow[c]);
      grid.for_points_in_box(lo, hi, [&](const int i, const int j, double, double) {
        grid.fields[3][j * grid.n + i] = leaves[c].size();
        grid.fields[4][j * grid.n + i] = hi[0] - lo[0];
      });
    }
    grid.write("indicator_grid-" + tag + "-cycle" + std::to_string(cycle) + ".csv");
  }


  // ||phi_h - phi||_{L2(D)} (searchlight without scattering, slab case)
  template <int dim>
  double LocalAngleProblem<dim>::scalar_flux_error(double &norm_exact)
  {
    std::vector<std::pair<double, double>> partial(cells.size());
    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(cells.size()),
      [&](const unsigned int begin, const unsigned int end) {
        for (unsigned int c = begin; c < end; ++c)
        {
          const auto &       C     = cells[c];
          const unsigned int n_sub = std::max(
            1, int(std::ceil(C->diameter() / std::sqrt(double(dim)) * (dim == 2 ? 64 : 16) - 1e-8)));
          const QIterated<dim> quad(QGauss<1>(dim == 2 ? 3 : 2), n_sub);
          double               e2 = 0, n2 = 0;
          for (unsigned int q = 0; q < quad.size(); ++q)
          {
            double phi_h = 0;
            for (unsigned int v = 0; v < nX; ++v)
              phi_h += phi(nX * c + v) * feX.shape_value(v, quad.point(q));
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
    cell_error.resize(cells.size());
    for (unsigned int c = 0; c < cells.size(); ++c)
    {
      e2 += partial[c].first;
      n2 += partial[c].second;
      cell_error[c] = std::sqrt(partial[c].first);
    }
    norm_exact = std::sqrt(n2);
    return std::sqrt(e2);
  }


  // max nodal error of the exactly representable solutions:
  // equilibrium I = 1 (also phi = 4 pi), consistency I = linear_solution
  template <int dim>
  double LocalAngleProblem<dim>::test_error() const
  {
    double err = 0;
    for (unsigned int c = 0; c < cells.size(); ++c)
      for (unsigned int k = 0; k < leaves[c].size(); ++k)
      {
        const AngularData<dim> &A = ang_data[leaves[c][k].data];
        const double           *u = coef(c, k);
        for (unsigned int i = 0; i < nX; ++i)
          for (unsigned int b = 0; b < nS; ++b)
          {
            const double ph    = (b & 1u) ? A.phi_hi : A.phi_lo;
            const double mu    = (b >> 1) ? A.mu_hi : A.mu_lo;
            const double exact = mode == Mode::equilibrium_test ?
                                   1.0 :
                                   ProblemData<dim>::linear_solution(cells[c]->vertex(i), ph, mu);
            err = std::max(err, std::abs(u[i * nS + b] - exact));
          }
      }
    if (mode == Mode::equilibrium_test)
      for (unsigned int i = 0; i < phi.size(); ++i)
        err = std::max(err, std::abs(phi(i) / (4 * numbers::PI) - 1.0));
    return err;
  }


  template <int dim>
  void LocalAngleProblem<dim>::output(const unsigned int cycle, const bool last) const
  {
    TimerOutput::Scope t(timer, "output");
    const std::string  name    = "-" + tag + "-cycle" + std::to_string(cycle);
    const unsigned int n_cells = cells.size();

    // intensity in the beam direction (phi0, mu_b), evaluated in each tree
    const double   mu_b = dim == 2 ? 0.05 : data.mu0;
    Vector<double> beam(dof_handler.n_dofs());
    Vector<float>  n_ang(n_cells), max_level(n_cells), level_beam(n_cells), ex(n_cells), err(n_cells);
    {
      const double        hp = 0.5 * numbers::PI, n = double(1u << key_level);
      const auto I = static_cast<std::uint32_t>(
        std::min(std::floor((data.phi0 + numbers::PI) / hp * n), 4 * n - 1));
      const auto J = static_cast<std::uint32_t>(
        std::min(std::floor((mu_b - ProblemData<dim>::mu_min) * n), n_mu_base * n - 1));
      const AngCell fine = make_ang_cell(key_level, I, J);
      for (unsigned int c = 0; c < n_cells; ++c)
      {
        const unsigned int      k = find_leaf(leaves[c], 0, leaves[c].size(), fine.key);
        const AngularData<dim> &A = ang_data[leaves[c][k].data];
        double                  chi[nS];
        q1_basis((data.phi0 - A.phi_lo) / (A.phi_hi - A.phi_lo), (mu_b - A.mu_lo) / (A.mu_hi - A.mu_lo), chi);
        const double *u = coef(c, k);
        for (unsigned int i = 0; i < nX; ++i)
        {
          double v = 0;
          for (unsigned int j = 0; j < nS; ++j)
            v += u[i * nS + j] * chi[j];
          beam(nX * c + i) = v;
        }
        n_ang(c)      = leaves[c].size();
        level_beam(c) = leaves[c][k].level;
        for (const AngCell &S : leaves[c])
          max_level(c) = std::max<float>(max_level(c), S.level);
        ex(c)  = eta_x.size() == n_cells ? std::sqrt(eta_x[c]) : 0.0;
        err(c) = cell_error.size() == n_cells ? cell_error[c] : 0.0;
      }
    }

    if (dim == 2 || last)
    {
      DataOut<dim> data_out;
      data_out.attach_dof_handler(dof_handler);
      data_out.add_data_vector(phi, "scalar_flux");
      data_out.add_data_vector(beam, "intensity_beam_direction");
      data_out.add_data_vector(n_ang, "n_angular_cells");
      data_out.add_data_vector(max_level, "max_angular_level");
      data_out.add_data_vector(level_beam, "angular_level_beam_direction");
      data_out.add_data_vector(ex, "eta_x");
      if (data.has_exact_solution())
        data_out.add_data_vector(err, "error_scalar_flux");
      data_out.build_patches();
      std::ofstream out("solution" + name + (dim == 2 ? ".vtk" : ".vtu"));
      if (dim == 2)
        data_out.write_vtk(out);
      else
        data_out.write_vtu(out);
    }

    // the angular trees of the cells containing a few sample points: on
    // the beam axis near the inflow, in the middle, and away from the beam
    if (data.test_case == ProblemData<dim>::Case::searchlight)
    {
      const Tensor<1, dim>    s = ProblemData<dim>::direction(data.phi0, data.mu0);
      std::vector<Point<dim>> pts;
      for (const double x : {0.06, 0.5})
      {
        Point<dim> p;
        p[0] = x;
        p[1] = data.y0 + x / s[0] * s[1];
        if (dim == 3)
          p[dim - 1] = data.z0 + x / s[0] * s[dim - 1];
        pts.push_back(p);
      }
      Point<dim> off;
      for (unsigned int d = 0; d < dim; ++d)
        off[d] = 0.75;
      off[0] = 0.5;
      off[1] = 0.85;
      pts.push_back(off);
      const GridTools::Cache<dim> cache(tria, mapping);
      std::ofstream               csv("angular_trees" + name + ".csv");
      csv << "point,x,y,z,cell_diameter,phi_lo,phi_hi,mu_lo,mu_hi,level\n";
      for (unsigned int p = 0; p < pts.size(); ++p)
      {
        const auto cp = GridTools::find_active_cell_around_point(cache, pts[p]);
        if (cp.first.state() != IteratorState::valid)
          continue;
        const unsigned int c = cp.first->active_cell_index();
        for (const AngCell &S : leaves[c])
        {
          const AngularData<dim> &A = ang_data[S.data];
          csv << p << ',' << pts[p][0] << ',' << pts[p][1] << ',' << (dim == 3 ? pts[p][dim - 1] : 0.0)
              << ',' << cells[c]->diameter() << ',' << A.phi_lo << ',' << A.phi_hi << ',' << A.mu_lo
              << ',' << A.mu_hi << ',' << int(S.level) << '\n';
        }
      }
    }

    if (dim == 3)
    {
      // 2D slices (CSV): the plane z = 0.5 and the vertical plane through
      // the beam axis y = y0 + x tan(phi0)
      const GridTools::Cache<dim> cache(tria, mapping);
      std::ofstream               csv("slices" + name + ".csv");
      csv << "plane,u,v,x,y,z,scalar_flux,intensity_beam_direction,n_angular_cells\n";
      const unsigned int                                n = 160;
      typename Triangulation<dim>::active_cell_iterator hint;
      for (unsigned int plane = 0; plane < 2; ++plane)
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
            const auto cp = GridTools::find_active_cell_around_point(cache, p, hint);
            if (cp.first.state() != IteratorState::valid)
              continue;
            hint                 = cp.first;
            const unsigned int c = cp.first->active_cell_index();
            double             f = 0, b = 0;
            for (unsigned int k = 0; k < nX; ++k)
            {
              f += phi(nX * c + k) * feX.shape_value(k, cp.second);
              b += beam(nX * c + k) * feX.shape_value(k, cp.second);
            }
            csv << plane << ',' << u << ',' << v << ',' << p[0] << ',' << p[1] << ',' << p[dim - 1]
                << ',' << f << ',' << b << ',' << n_ang(c) << '\n';
          }
    }
  }


  template <int dim>
  void LocalAngleProblem<dim>::run(const unsigned int n_cycles)
  {
    const std::string csv_name = "convergence_" + tag + ".csv";
    std::ofstream     csv(csv_name);
    csv << "cycle,n_spatial_cells,n_hyper_elements,n_dofs,max_angular_level,"
           "mean_angular_cells,source_iterations,error,relative_error,wall_time,"
           "lagged_couplings,max_gmres_steps\n";
    const bool test = mode == Mode::equilibrium_test || mode == Mode::consistency_test;
    std::cout << std::setw(5) << "cycle" << std::setw(10) << "x-cells" << std::setw(11) << "hyper"
              << std::setw(11) << "dofs" << std::setw(6) << "Lang" << std::setw(8) << "|T|"
              << std::setw(5) << "SI" << std::setw(14)
              << (data.has_exact_solution() ? "||phi-phi_h||" : test ? "max nodal err" : "")
              << std::setw(12) << (data.has_exact_solution() ? "relative" : "") << std::setw(10)
              << "time[s]" << std::setw(9) << "lagged" << std::setw(7) << "GMRES" << std::endl;

    for (unsigned int cycle = 0; cycle < n_cycles; ++cycle)
    {
      Timer cycle_timer;
      if (cycle == 0)
      {
        make_initial_mesh();
        setup(nullptr);
      }
      else
      {
        mark(cycle);
        refine();
      }
      {
        TimerOutput::Scope t(timer, "assemble + sweep setup");
        // in 3D one group at a time (the assembled matrix is large until
        // the sweep has been built and the matrix released)
        if (dim == 3)
          for (unsigned int g = 0; g < n_groups; ++g)
            assemble_group(g);
        else
          parallel::apply_to_subranges(
            0u, n_groups, [&](const unsigned int b, const unsigned int e) {
              for (unsigned int g = b; g < e; ++g)
                assemble_group(g);
            },
            1);
      }
      const unsigned int n_si = source_iteration();
      if (!test && cycle + 1 < n_cycles)
        estimate();
      cycle_timer.stop();

      unsigned long n_hyper_el = 0, n_lagged = 0;
      unsigned int  max_level = 0, max_gmres = 0;
      for (const auto &tree : leaves)
      {
        n_hyper_el += tree.size();
        for (const AngCell &S : tree)
          max_level = std::max<unsigned int>(max_level, S.level);
      }
      for (const auto &G : groups)
      {
        n_lagged += G.n_lagged;
        max_gmres = std::max(max_gmres, G.max_iterations);
      }
      const unsigned long n_dofs = n_hyper_el * n_hyper;
      double error = std::numeric_limits<double>::quiet_NaN(), rel = error;
      if (data.has_exact_solution())
      {
        double norm;
        error = scalar_flux_error(norm);
        rel   = error / norm;
      }
      else if (test)
        error = test_error();

      std::cout << std::setw(5) << cycle << std::setw(10) << cells.size() << std::setw(11)
                << n_hyper_el << std::setw(11) << n_dofs << std::setw(6) << max_level
                << std::setw(8) << std::setprecision(3) << double(n_hyper_el) / cells.size()
                << std::setw(5) << n_si << std::scientific << std::setprecision(4) << std::setw(14)
                << error << std::setw(12) << rel << std::defaultfloat << std::setprecision(4)
                << std::setw(10) << cycle_timer.wall_time() << std::setprecision(6) << std::setw(9)
                << n_lagged << std::setw(7) << max_gmres << std::endl;
      csv << cycle << ',' << cells.size() << ',' << n_hyper_el << ',' << n_dofs << ',' << max_level
          << ',' << double(n_hyper_el) / cells.size() << ',' << n_si << ',' << std::setprecision(10)
          << error << ',' << rel << ',' << cycle_timer.wall_time() << ',' << n_lagged << ','
          << max_gmres << '\n';
      csv.flush();
      if (data.test_case == ProblemData<dim>::Case::source)
      {
        // phi_h at points of the spatial mesh: circle metrics and a grid
        const GridTools::Cache<dim>                       cache(tria, mapping);
        typename Triangulation<dim>::active_cell_iterator hint;
        const auto phi_h = [&](const Point<dim> &p) {
          const auto cp = GridTools::find_active_cell_around_point(cache, p, hint);
          if (cp.first.state() != IteratorState::valid)
            return std::numeric_limits<double>::quiet_NaN();
          hint                 = cp.first;
          const unsigned int c = cp.first->active_cell_index();
          double             v = 0;
          for (unsigned int k = 0; k < nX; ++k)
            v += phi(nX * c + k) * feX.shape_value(k, cp.second);
          return v;
        };
        SpaceAngle::write_ray_effect_output(data, phi_h, ".", tag, cycle, n_dofs, std::cout);
        if (dim == 2 && !test && cycle + 1 < n_cycles)
          indicator_grid(cycle);
      }
      output(cycle, cycle + 1 == n_cycles);
    }
    std::cout << "(convergence history written to " << csv_name << ")" << std::endl;
    timer.print_summary();
  }


  template <int dim>
  int run_problem(const std::string &mode_name, std::map<std::string, std::string> &arg,
                  const char *program)
  {
    const unsigned int n_cycles      = std::stoi(arg["cycles"]);
    const unsigned int angular_level = std::stoi(arg["level"]);

    ProblemData<dim> data;
    data.sigma_s = std::stod(arg["sigma"]);
    data.beta    = std::stod(arg["beta"]);

    const std::string phase = arg["phase"];
    if (phase == "iso")
      data.phase_A = {1.0};
    else if (phase == "f2")
      data.phase_A = {1.0, 1.98398, 1.50823, 0.70075, 0.23489, 0.05133, 0.00760, 0.00048};
    else if (phase.rfind("hg:", 0) == 0)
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
    data.harmonics =
      std::make_shared<SphericalHarmonics>(data.phase_A.size() - 1, ProblemData<dim>::mu_symmetric);

    Mode        mode;
    std::string tag = "B-" + mode_name;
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
    else if (mode_name == "consistency")
    {
      mode           = Mode::consistency_test;
      data.test_case = ProblemData<dim>::Case::linear;
      data.beta      = 1.0;
      data.sigma_s   = 0.0;
    }
    else
    {
      std::cerr << "usage: " << program
                << " <space-angle|space-only|equilibrium|consistency> [cycles=8] [sigma=0]"
                   " [phase=iso|f2|hg:<g>:<L>] [case=searchlight|slab|source] [level=2]"
                   " [mesh=square|distorted:<f>|<file>.msh] [dim=2|3] [beta=1]"
                   " [src=0.4375:0.5625]"
                << std::endl;
      return 1;
    }
    if (mode == Mode::space_angle || mode == Mode::space_only)
    {
      if (arg["case"] == "slab")
      {
        data.test_case = ProblemData<dim>::Case::slab;
        data.slab_reference =
          std::make_shared<PlaneParallelReference>(data.beta, data.sigma_s, data.phase_A);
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
    std::cout << "route B (angular tree per spatial cell): " << dim << "D space x 2D angle, mode "
              << mode_name << ", case " << arg["case"] << ", sigma_s = " << data.sigma_s << ", phase "
              << phase << " (L = " << data.phase_A.size() - 1 << ", " << data.harmonics->size()
              << " angular moments), mesh " << arg["mesh"] << ", "
              << dealii::MultithreadInfo::n_threads() << " threads" << std::endl;
    LocalAngleProblem<dim> problem(data, mode, angular_level, arg["mesh"], tag);
    problem.run(n_cycles);
    return 0;
  }
} // namespace SpaceAngleB


int main(int argc, char **argv)
{
  try
  {
    using namespace SpaceAngleB;
    const std::string                  mode_name = argc > 1 ? argv[1] : "space-angle";
    std::map<std::string, std::string> arg       = {{"cycles", "8"},  {"sigma", "0"},
                                              {"phase", "iso"}, {"case", "searchlight"},
                                              {"level", "2"},   {"mesh", "square"},
                                              {"dim", "2"},     {"beta", "1"},
                                              {"src", "0.4375:0.5625"}};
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
