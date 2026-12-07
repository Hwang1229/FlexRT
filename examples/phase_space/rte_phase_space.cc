/* ---------------------------------------------------------------------
 *
 * Steady radiative transfer in phase space X x S on a hyperforest:
 * dx = 2 (4D phase space, directions (phi, mu), mu >= 0 by symmetry) or
 * dx = 3 (5D, full sphere), refined isotropically: a hyper element K x S
 * is split into 2^D children, so spatial and angular resolution are both
 * local in phase space ("route C").
 *
 *   s . grad I + beta I = sigma_s \int p(s.s') I(s') ds' / 4pi + q,
 *   I = g on the inflow boundary,
 *
 * upwind DG with Q_px(K) x Q_ps(S) per hyper element (px=, ps=; default
 * Q1 x Q1: 16 / 32 dofs; per-element degrees px_K >= 1, ps_K >= 0 with
 * hp=1 (hp adaptivity, see refine()) or degrees=random (tests)), strong
 * form: every element integrates its own inflow faces, so element rows
 * are assembled independently (no face loop, no write conflicts).
 *
 * Parallelisation: MPI only. The forest is partitioned along its
 * space-filling curve with trees numbered angle-major, so each rank owns
 * direction sectors (or pieces of them). Linear solver: flexible GMRES on
 * (A - S) I = b (one sweep per iteration) with a transport sweep as
 * preconditioner: block Gauss-Seidel in flow order across all ranks.
 * The sweep is data driven
 * (a rank solves an element as soon as its upwind values, local or from
 * other ranks, are there, and sends values other ranks wait for at once),
 * so it is the exact inverse of A whenever the flow graph has no cycles,
 * for any number of ranks; couplings in cycles (distorted meshes) are
 * lagged. Scattering S via spherical-harmonic moments on the union of all
 * spatial projections ("moment mesh", replicated, MPI_Allreduce).
 *
 * Test cases from <rte/space_angle_common.h>: searchlight (exact
 * solution for sigma_s = 0), slab (1D S_N reference), equilibrium
 * (I = 1), linear (I in the discrete space: exact up to round-off on
 * any mesh, conforming or not) and source (ray-effect benchmark: isotropic
 * box source, beta=..., src=lo:hi, exact uncollided flux; metrics on
 * circles around the source in <output>/ray_effect_<tag>.csv).
 *
 * Optics (rte_optics.h): graded refractive index (angular advection with
 * upwind fluxes on the angular faces, theta rule in polar cells), specular,
 * Fresnel and diffuse walls, Fresnel interfaces between materials.
 * Reflected / refracted directions are located in the forest as phase-space
 * points (Forest::locate_points) and coupled like face neighbours; diffuse
 * walls act through boundary moments on the moment mesh, directionally
 * diffuse (BRDF, rte_brdf.h) walls through the wall traces of the outgoing
 * radiance at the fixed directions of a hemisphere rule. Light trapped
 * between mirrors (plus total internal reflection) makes the lagged
 * couplings of the sweep converge slowly; coarse=mirror adds a coarse-space
 * correction for it (functions independent of the mirror axes). Cases mms,
 * fresnel-eq, diffuse-eq, brdf-eq (round-off), mirror-box,
 * grin-searchlight[-x], parabola (exact ray tracing), grin-layered,
 * grin-radial, grin-slab[2] (benchmarks of Haque et al.), diffuse-box,
 * brdf-box (Wang et al., JQSRT 2023).
 *
 * A posteriori estimation (goal_estimate(), predict()): besides the face
 * jumps, the element residual + inflow jump estimator (estimator=residual)
 * and the dual-weighted residual of a quantity of interest (qoi=disk / ring,
 * estimator=dwr): the discrete adjoint by the transposed operator with a
 * reverse sweep, the enriched adjoint (degrees + 1) from element problems
 * (dwr_adjoint=local) or by reverse sweeps of them (global). hp_rule=enrich
 * decides h / px / ps by element problems with the upwind data fixed
 * (enrich-goal: weighted by the adjoint ones).
 *
 * ---------------------------------------------------------------------
 */

#include <hyperforest/dealii.h>

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/vector.h>
#include <deal.II/lac/vector_memory.h>

#include <rte/rte_material_grid.h>
#include <rte/rte_material_table.h>
#include <rte/space_angle_common.h>

#include "phase_space3.h"
#include "rte_brdf.h"
#include "rte_optics.h"

#include <sys/stat.h>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <queue>
#include <tuple>
#include <set>
#include <sstream>

namespace PhaseSpaceRTE
{
  using namespace dealii;
  using SpaceAngle::PlaneParallelReference;
  using SpaceAngle::ProblemData;
  using SpaceAngle::SphericalHarmonics;
  namespace hf = hyperforest;
  using hf3::PhaseSpaceT;
  using hf3::TensorDGT;

  using VectorType = LinearAlgebra::distributed::Vector<double>;

  struct Parameters
  {
    std::string  mode      = "solve"; // solve | equilibrium | linear
    std::string  test_case = "searchlight";
    std::string  phase     = "iso";
    std::string  mesh      = "square";
    // The box of mesh=square, [box_lo, box_hi]. The default is the unit
    // box, which is built with GridGenerator::hyper_cube exactly as before
    // (bitwise the same triangulation); a different box is built with
    // hyper_rectangle. Only the first dx entries are used.
    std::array<double, 3> box_lo{{0.0, 0.0, 0.0}};
    std::array<double, 3> box_hi{{1.0, 1.0, 1.0}};
    double       sigma     = 0.0;
    unsigned int cycles    = 6;
    unsigned int level     = 2;   // initial uniform level of the trees
    unsigned int max_level = 8;   // finest level
    double       growth    = 1.0; // refined elements ~ growth x N / (2^D - 1)
    bool         uniform   = false;
    double       coarsen   = 1e-4; // coarsen where eta^2 < coarsen x refine threshold
    double       tol       = 1e-10; // GMRES: relative residual
    unsigned int max_its   = 500;   // GMRES: maximal number of iterations
    std::string  walls     = "";    // wall conditions, e.g. "1:s1,2:f1.5,3:d0.5" (see run_problem)
    bool         fresnel   = true;  // Fresnel conditions at index jumps between materials
    double       omega     = 0.0;   // scattering albedo of the graded-index enclosures
    std::string  coarse    = "none"; // coarse space of the preconditioner: none | mirror
    unsigned int px        = 1;      // polynomial degree in space (Q_px on every K)
    unsigned int ps        = 1;      // polynomial degree in angle (Q_ps on every S)
    // the frequency axis (route C): dn = 0 (off) or 1 (the axis of ln(nu))
    unsigned int dn        = 0;      // number of frequency axes
    unsigned int pn        = 0;      // polynomial degree in frequency (Q_pn on every N)
    unsigned int nnu       = 1;      // number of frequency boxes per spatial tree
    double       nu_lo     = 1.0;    // frequency range [nu_lo, nu_hi], log-uniform boxes
    double       nu_hi     = 2.0;
    // the extinction that depends on the frequency: one value per piece of
    // the frequency axis (the pieces are the frequency boxes, or the
    // intervals between the breaks of nu_breaks)
    std::string  nu_beta   = "";
    // the kinks of the coefficients in the frequency (physical values)
    std::string  nu_breaks = "";
    // case=ec-slab: the per-frequency tables (ec_dir) and their meta file
    // (ec_meta: the frequencies XW and the scales of the tables)
    std::string  ec_dir    = "";
    std::string  ec_meta   = "";
    // the relative tolerance of the verification of the frequency boxes
    // (the net loss of the slab is a cancelling quantity: the tolerance
    // of the solver is amplified by the ratio of the terms)
    double       nu_tol    = 1e-10;
    double       coarse_tol = 1e-12; // coarse solves with scattering / diffuse walls: relative residual
    // per-element degrees: hp adaptivity (see refine()), or random degrees in
    // [px, px_max] x [ps_min, ps_max] (exactness tests); otherwise px, ps everywhere
    bool         hp         = false;
    std::string  degrees    = "uniform"; // uniform | random
    unsigned int px_max     = 2;
    unsigned int ps_min     = 0;
    unsigned int ps_max     = 2;
    std::string  hp_split   = "jump";  // direction split for the hp decision: jump | modal
    double       hp_smooth  = 0.5;     // smooth in d: jump_d / top modes_d (and E_p / E_(p-1)) below this
    double       hp_coarsen = 0.05;    // lower a degree where its top-mode energy < hp_coarsen x threshold
    bool         split_out  = false;   // direction-split indicator vs true error (diagnostics)
    // a posteriori estimation beyond the face jumps (see goal_estimate()):
    // the marking indicator, the quantity of interest of the dual-weighted
    // residual, how its enriched adjoint is computed, and the hp decision
    std::string  estimator   = "jump";  // jump | residual | dwr
    std::string  qoi         = "";      // disk:<x0>:<y0>:<r> | ring:<r0>:<w> | far|efar:<r0>:<w> (mean scalar flux / its error)
    std::string  src         = "";      // case=source: the source boxes (tag)
    std::string  dwr_adjoint = "local"; // enriched adjoint of the weights: local (element problems) | global
    std::string  hp_rule     = "modal"; // modal | enrich (local enrichment prediction) | enrich-goal
    bool         est_out     = false;   // per element indicators and true errors (diagnostics)
    bool         ai_out      = false;   // training data for learned estimators (ai_output())
    bool         vtk         = true;    // field output (output(), probes(), indicator_grid())
    std::string  ai_cmd      = "";      // estimator=external: <ai_cmd> <nodes file> <output file>
    double       max_dofs    = 0;       // > 0: no refinement that would exceed this many dofs
    std::string  output    = "runs";
  };


  // small dense LU with partial pivoting, in place: P A = L U
  inline void lu_factor(double *A, int *piv, const unsigned int n)
  {
    for (unsigned int k = 0; k < n; ++k)
    {
      unsigned int p = k;
      for (unsigned int r = k + 1; r < n; ++r)
        if (std::abs(A[r * n + k]) > std::abs(A[p * n + k]))
          p = r;
      piv[k] = p;
      if (p != k)
        for (unsigned int j = 0; j < n; ++j)
          std::swap(A[k * n + j], A[p * n + j]);
      AssertThrow(A[k * n + k] != 0.0, ExcMessage("singular diagonal block"));
      const double inv = 1.0 / A[k * n + k];
      for (unsigned int r = k + 1; r < n; ++r)
      {
        const double l = (A[r * n + k] *= inv);
        if (l != 0.0)
          for (unsigned int j = k + 1; j < n; ++j)
            A[r * n + j] -= l * A[k * n + j];
      }
    }
  }
  // x <- A^{-1} x
  inline void lu_solve(const double *LU, const int *piv, const unsigned int n, double *x)
  {
    for (unsigned int k = 0; k < n; ++k)
      if (piv[k] != int(k))
        std::swap(x[k], x[piv[k]]);
    for (unsigned int r = 1; r < n; ++r)
      for (unsigned int j = 0; j < r; ++j)
        x[r] -= LU[r * n + j] * x[j];
    for (int r = n - 1; r >= 0; --r)
    {
      for (unsigned int j = r + 1; j < n; ++j)
        x[r] -= LU[r * n + j] * x[j];
      x[r] /= LU[r * n + r];
    }
  }
  // largest element block (dofs per element) the fixed scratch arrays allow
  constexpr unsigned int max_block = 1024;

  // y = A x
  inline void lu_vmult(const double *LU, const int *piv, const unsigned int n, const double *x, double *y)
  {
    double z[max_block];
    for (unsigned int r = 0; r < n; ++r)
    {
      double s = 0;
      for (unsigned int j = r; j < n; ++j)
        s += LU[r * n + j] * x[j];
      z[r] = s;
    }
    for (int r = n - 1; r >= 0; --r)
    {
      double s = z[r];
      for (int j = 0; j < r; ++j)
        s += LU[r * n + j] * z[j];
      y[r] = s;
    }
    for (int k = n - 1; k >= 0; --k)
      if (piv[k] != k)
        std::swap(y[k], y[piv[k]]);
  }
  // Y = A X with the nb right-hand sides of X stored row-major (n x nb, the
  // rows of X are the vectors): A = P^T L U is applied to the columns of X
  // without forming A (the factors are applied to the nb vectors at once,
  // so the inner loops run over contiguous rows of length nb)
  inline void lu_vmult_block(const double *   LU,
                             const int *      piv,
                             const unsigned int n,
                             const unsigned int nb,
                             const double *   X,
                             double *         Y)
  {
    for (unsigned int r = 0; r < n; ++r) // Z = U X
    {
      double *yr = Y + size_t(r) * nb;
      for (unsigned int d = 0; d < nb; ++d)
        yr[d] = 0.0;
      for (unsigned int j = r; j < n; ++j)
      {
        const double u = LU[r * n + j];
        if (u != 0.0)
        {
          const double *xj = X + size_t(j) * nb;
          for (unsigned int d = 0; d < nb; ++d)
            yr[d] += u * xj[d];
        }
      }
    }
    for (int r = int(n) - 1; r >= 1; --r) // Y = L Z (unit diagonal, in place: the
    {                                     // rows j < r must still hold Z)
      double *yr = Y + size_t(r) * nb;
      for (unsigned int j = 0; j < unsigned(r); ++j)
      {
        const double l = LU[r * n + j];
        if (l != 0.0)
        {
          const double *yj = Y + size_t(j) * nb;
          for (unsigned int d = 0; d < nb; ++d)
            yr[d] += l * yj[d];
        }
      }
    }
    for (int k = n - 1; k >= 0; --k) // Y = P^T Y
      if (piv[k] != k)
        for (unsigned int d = 0; d < nb; ++d)
          std::swap(Y[size_t(k) * nb + d], Y[size_t(piv[k]) * nb + d]);
  }
  // the transposed operations (A = P^T L U, A^T = U^T L^T P): x <- A^{-T} x
  inline void lu_solve_T(const double *LU, const int *piv, const unsigned int n, double *x)
  {
    for (unsigned int r = 0; r < n; ++r)
    {
      double s = x[r];
      for (unsigned int j = 0; j < r; ++j)
        s -= LU[j * n + r] * x[j];
      x[r] = s / LU[r * n + r];
    }
    for (int r = n - 1; r >= 0; --r)
      for (unsigned int j = r + 1; j < n; ++j)
        x[r] -= LU[j * n + r] * x[j];
    for (int k = n - 1; k >= 0; --k)
      if (piv[k] != k)
        std::swap(x[k], x[piv[k]]);
  }
  // y = A^T x
  inline void lu_vmult_T(const double *LU, const int *piv, const unsigned int n, const double *x, double *y)
  {
    double z[max_block];
    std::copy(x, x + n, z);
    for (unsigned int k = 0; k < n; ++k)
      if (piv[k] != int(k))
        std::swap(z[k], z[piv[k]]);
    for (unsigned int r = 0; r < n; ++r)
    {
      double s = z[r];
      for (unsigned int j = r + 1; j < n; ++j)
        s += LU[j * n + r] * z[j];
      y[r] = s;
    }
    for (int r = n - 1; r >= 0; --r)
    {
      double s = 0;
      for (int j = 0; j <= r; ++j)
        s += LU[j * n + r] * y[j];
      y[r] = s;
    }
  }


  template <int dx, int ds, int dn>
  class Problem
  {
  public:
    static constexpr int D = dx + ds + dn;
    using CellD           = hf::Cell<D>;

    Problem(const ProblemData<dx> &data, const Optics<dx> &optics, const Parameters &prm);
    ~Problem();
    void run();
    // the errors of the last cycle: the relative L2 errors and the maximal
    // nodal error (the comparison with the two-factor phase space)
    double phi_rel = 0, I_rel = 0, max_nodal_err = 0;
    // true after the first refinement (the mesh of the frequency boxes then
    // differs from the one of the two-factor phase space)
    bool   refined = false;
    // the relative L2 error of the intensity in the frequency box k
    double nu_rel(const unsigned int k) const
    {
      return nu_I_norm[k] > 0 ? nu_I_err[k] / nu_I_norm[k] : 0.0;
    }
    // the net loss of the slab of every frequency box (case=ec-slab, the
    // integral over the frequency) and its measure (the physical width of
    // the box); the total net loss of the run
    const std::vector<double> &nu_net_losses() const
    {
      return nu_net_loss;
    }
    const std::vector<double> &nu_measures() const
    {
      return nu_measure;
    }
    double net_loss() const
    {
      return ec_net_loss;
    }

    // ---- the coupling to the fluid solver (radhydro) ----
    // The transport problem of the coupling: one steady (quasi-static)
    // solve per fluid step on the material grid of the fluid solver
    // (rte_material_grid.h). The mesh and the operators are built once by
    // coupling_setup(); every fluid step is set_material_grid() +
    // solve_transport() + radiation_cells() / escape_power().
    // set_material_field() must come first (the coefficients of the
    // material grid are read through the shared field).
    void set_material_field(std::shared_ptr<rte_coupling::MaterialField> field);
    void coupling_setup();
    // fluid -> transport: one record per coupling cell; throws if a leaf of
    // the transport mesh is not contained in one coupling cell
    void set_material_grid(const coupling::Grid &                     grid,
                           const std::vector<coupling::MaterialCell> &cells);
    // the coefficients of the leaves after a change of the material field
    // (a new group, a new time step of the Fleck-Cummings factor): the
    // scattering coefficient of every leaf and whether there is scattering
    void refresh_material_coefficients();
    // the solution of the previous solve is not an initial guess of the next
    // one (every group of the coupling, and every solve with a Fleck-Cummings
    // factor, is a problem of its own: the operator of the previous solve is
    // not the operator of this one)
    void reset_solution();
    // assemble + solve on the current material grid; returns the number of
    // GMRES iterations
    unsigned int solve_transport();
    // transport -> fluid: one record per coupling cell (flat index order)
    void radiation_cells(std::vector<coupling::RadiationCell> &out) const;
    // the escaping power through every boundary id (2 dx values; without
    // the factor 2 pi) and its histogram over the (phi, mu) bins
    void escape_power(std::vector<double> &per_boundary,
                      std::vector<double> &hist,
                      const int            nphi,
                      const int            nmu) const;
    // the maximal nodal error of the intensity against a reference
    // I(x, phi, mu) (the nodes of the space-angle basis); the optional mask
    // selects the nodes that are taken into account
    double max_nodal_error(const std::function<double(const Point<dx> &, double, double)> &ref,
                           const std::function<bool(const Point<dx> &, double, double)> &mask = {}) const;

    // operators for GMRES
    void vmult(VectorType &dst, const VectorType &src) const;        // (A - S) src
    void sweep(VectorType &dst, const VectorType &src) const;        // ~ A^{-1}
    void precondition(VectorType &dst, const VectorType &src) const; // coarse correction + sweep
    // the transposed operator and sweep (adjoint problems of the estimators)
    void vmult_T(VectorType &dst, const VectorType &src) const; // A^T src
    void sweep_T(VectorType &dst, const VectorType &src) const; // reverse local sweep, block Jacobi across ranks
    // the same on the coarse space of coarse=mirror (rank 0)
    void mirror_vmult(Vector<double> &dst, const Vector<double> &src) const; // P^T (A - S) P src
    void mirror_sweep(Vector<double> &dst, const Vector<double> &src) const; // ~ (P^T A P)^{-1} src
    // the operator and the preconditioner of the solve per frequency box
    // (dn >= 1), public for the operator wrappers
    void box_vmult(VectorType &dst, const VectorType &src) const;      // A src on the box
    void box_precondition(VectorType &dst, const VectorType &src) const; // coarse correction + sweep

  private:
    struct Geo
    {
      int       tree;
      Point<dx> lo;
      double    h;
    };
    struct AngularData
    {
      unsigned int                    ps = 1, nS = 4; // angular degree, basis functions
      const hf::TensorLagrange<ds> *  S  = nullptr;
      double                      lo[2], hi[2];
      std::vector<Tensor<1, dx>>  s;          // 3x3 Gauss directions
      std::vector<double>         w, phi, mu; // weights incl. dphi dmu
      std::vector<double>         psi;        // [q * nS + j]
      std::vector<double>         dpsi;       // [(q * nS + j) * 2 + {0, 1}]: d/dphi, d/dmu
      bool                        polar = false; // touches mu = +-1 (theta rule)
      FullMatrix<double>          mom;        // \int_S R_k psi_j
      std::vector<Tensor<1, dx>>  fs;         // fine rule for the inflow data
      std::vector<double>         fw, fphi, fmu, fpsi;
    };
    struct OffBlock
    {
      int32_t col; // >= 0: local element, < 0: ghost -col-1
      int8_t  frow, fcol;
      int64_t offset;
    };

    // Couplings that are not face neighbours (specular / Fresnel walls,
    // Fresnel interfaces): the inflow value at (x, s) on face f is
    // sum coef I(x, s_t) over target directions s_t (reflected, refracted),
    // located in the forest as phase-space points.
    struct Coupling
    {
      double                coef;
      CellD                 point; // phase-space point (max level) of the source value
      std::array<double, D> X;     // its tree coordinates (units of root_len)
      int                   fcol;  // face of the source leaf on the wall / interface
      double                phi, mu;
    };
    // 0: plain (neighbour or boundary with given inflow), 1: reflecting wall,
    // 2: Fresnel interface (index jump between materials)
    int  face_kind(const CellD &c, const int f, int &bid) const;
    void face_couplings(const CellD &c, const int f, const int kind, const int bid,
                        const std::array<double, D> &xi, const Point<dx> &x, const Tensor<1, 3> &nn,
                        const double phi, const double mu, std::vector<Coupling> &out, double &ext) const;
    template <typename F>
    void for_each_coupling_point(const int32_t i, const int f, const int kind, const int bid, F &&fn) const;
    double inflow_value(const Point<dx> &x, const double phi, const double mu, const int bid) const
    {
      if (optics.mms)
        return optics.exact(x, phi, mu);
      return optics.inflow ? optics.inflow(x, phi, mu, bid) : data.inflow(x, phi, mu, bid);
    }
    double source_value(const Point<dx> &x, const double phi, const double mu, const unsigned int m) const
    {
      return optics.source ? optics.source(x, phi, mu, m) : data.volume_source(x, phi, mu);
    }
    // the coefficients that depend on the frequency: the nu-aware callback,
    // the fallback to the one without the frequency
    bool nu_aware() const
    {
      return optics.extinction_nu || optics.source_nu || optics.inflow_nu || optics.exact_nu;
    }
    double extinction_value(const Point<dx> &x, const double phi, const double mu, const double nu,
                            const unsigned int m) const
    {
      if (optics.extinction_nu)
        return optics.extinction_nu(x, phi, mu, nu, m);
      if (optics.extinction)
        return optics.extinction(x, phi, mu, m);
      return data.beta;
    }
    double source_nu_value(const Point<dx> &x, const double phi, const double mu, const double nu,
                           const unsigned int m) const
    {
      if (optics.source_nu)
        return optics.source_nu(x, phi, mu, nu, m);
      return source_value(x, phi, mu, m);
    }
    double inflow_nu_value(const Point<dx> &x, const double phi, const double mu, const double nu,
                           const int bid) const
    {
      if (optics.mms)
        return optics.exact_nu ? optics.exact_nu(x, phi, mu, nu) : optics.exact(x, phi, mu);
      if (optics.inflow_nu)
        return optics.inflow_nu(x, phi, mu, nu, bid);
      return inflow_value(x, phi, mu, bid);
    }

    // ---- the axisymmetric geometry (ProblemData::axisym) ----
    // the in-plane components (xi, mu) of the direction (phi, mu), or the
    // Cartesian direction
    Tensor<1, dx> direction(const double phi, const double mu) const
    {
      return data.axisym ? ProblemData<dx>::direction_axisym(phi, mu) : ProblemData<dx>::direction(phi, mu);
    }
    // the weight r of the volume and face measures
    double rad(const Point<dx> &x) const
    {
      return data.axisym ? x[0] : 1.0;
    }
    // the factor of the integrals over the computed directions: 2 for the
    // mu-symmetric 2D problems, and for the axisymmetric geometry (the
    // mirror symmetry phi -> -phi)
    double moment_factor() const
    {
      return (data.axisym || ProblemData<dx>::mu_symmetric) ? 2.0 : 1.0;
    }
    // (dphi/ds, dmu/ds): the graded index, or the axisymmetric geometry,
    // where the r-weighted equation carries -eta dI/dphi
    void angular_velocity_at(const Tensor<1, dx> &gl, const double phi, const double mu, double &vphi,
                             double &vmu) const
    {
      if (data.axisym)
        {
          vphi = -ProblemData<dx>::eta_axisym(phi, mu);
          vmu  = 0.0;
          return;
        }
      angular_velocity(gl, phi, mu, vphi, vmu);
    }

    void make_coarse_mesh(Triangulation<dx> &tria) const;
    void setup();
    void build_angular_data();
    void build_moment_mesh();
    void assemble();
    void build_sweep_order();
    void build_parallel_sweep(const std::vector<int32_t> &pos, const std::vector<double> &prio);
    void solve_element(const int32_t i, double *y, const double *r) const;
    unsigned int solve();
    void compute_moment_coefficients(const VectorType &src, std::vector<double> &coef) const;
    void apply_scattering(const VectorType &src, VectorType &dst) const;
    void estimate();
    void refine(const unsigned int cycle);
    void errors(double &phi_err, double &phi_norm, double &I_err, double &I_norm, double &max_err);
    void output(const unsigned int cycle) const;
    // the diagnostics per frequency box (dn >= 1)
    void nu_diagnostics();

    Geo geo(const CellD &c) const
    {
      Geo g;
      ps.spatial_box(c, g.tree, g.lo, g.h);
      return g;
    }
    // x(xi) and J = dx/dxi of the spatial factor
    void map(const Geo &g, const double *xi, Point<dx> &x, Tensor<2, dx> &J) const
    {
      Point<dx> zeta;
      for (int d = 0; d < dx; ++d)
        zeta[d] = g.lo[d] + g.h * xi[d];
      ps.space.map(g.tree, zeta, x, J);
      J *= g.h;
    }

    MPI_Comm                   comm;
    const unsigned int         rank;
    ConditionalOStream         pcout;
    const ProblemData<dx> &    data;
    const Optics<dx>           optics;
    const Parameters           prm;
    std::string                tag;
    Triangulation<dx>          coarse_space;
    std::unique_ptr<PhaseSpaceT<dx, ds, dn>> ps_ptr;
    const PhaseSpaceT<dx, ds, dn> &   ps;
    std::unique_ptr<hf::Forest<D>> forest;
    std::vector<unsigned int>      tree_material; // material id of every spatial tree

    // Per-element degrees: element i has the basis Q_px(K) x Q_ps(S) of its
    // degree code px * 16 + ps (dcode[i]; ghosts: gcode). Uniform px, ps
    // unless hp / degrees=random.
    struct ElementFE
    {
      ElementFE(const unsigned int px, const unsigned int ps, const unsigned int pn);
      const TensorDGT<dx, ds, dn> fe;
      const unsigned int         px, ps, pn, nX, nS, nN, n;
      // the number of the dof (ix, is, in) and its inverse: the dofs of the
      // spatial, the angular and the frequency factor are consecutive
      unsigned int dof(const unsigned int ix, const unsigned int is, const unsigned int in) const
      {
        return (ix * nS + is) * nN + in;
      }
      void split(const unsigned int j, unsigned int &ix, unsigned int &is, unsigned int &in) const
      {
        in = j % nN;
        is = (j / nN) % nS;
        ix = j / (nN * nS);
      }
      // Gauss points per axis of the element rules: space px + 1 (exact for
      // the affine mass / transport terms), angle ps + 2 (s(phi, mu) is not
      // polynomial). Q1 x Q1: 2 and 3. Faces between different degrees take
      // the higher rule.
      const unsigned int                            nqx, nqs;
      std::array<std::vector<unsigned int>, 2 * D>  face_dofs; // hyper dofs on face f (spatial f < 2 dx)
      std::array<std::vector<unsigned int>, 2 * dx> xface;     // spatial dofs on the spatial face f
      std::vector<double>                           TX, TS;    // 1D Legendre transforms (modal indicator)
    };
    static unsigned int degree_code(const unsigned int px, const unsigned int ps)
    {
      return px * 16 + ps;
    }
    std::vector<std::unique_ptr<const ElementFE>> fes; // by degree code, created on demand
    void                                          ensure_fe(const unsigned int code);
    std::vector<uint8_t>                          dcode, gcode;
    std::vector<uint8_t>                          raised; // hp: degree raised in the last refine (bit 0 x, bit 1 s)
    const ElementFE &efe(const int32_t i) const // local element
    {
      return *fes[dcode[i]];
    }
    const ElementFE &cfe(const int32_t col) const // column of an OffBlock: local >= 0, ghost < 0
    {
      return *fes[col >= 0 ? dcode[col] : gcode[-col - 1]];
    }
    bool uniform_degrees() const; // collective
    const ElementFE &base_fe() const // px, ps of the parameters (coarse=mirror: everywhere)
    {
      return *fes[degree_code(prm.px, prm.ps)];
    }
    // highest degrees of all elements (rules of the reflection couplings)
    unsigned int mpx_all = 1, mps_all = 1;
    unsigned int coupling_nqx(const ElementFE &E) const
    {
      return std::max(E.px, mpx_all) + 1;
    }
    unsigned int coupling_nqs(const ElementFE &E) const
    {
      return std::max(E.ps, mps_all) + 2;
    }

    std::shared_ptr<const Utilities::MPI::Partitioner> partitioner;
    hf::DofLayout                                      layout; // dof offsets of the elements
    unsigned int                                       max_n = 0; // largest local element block
    VectorType                                         solution, rhs;
    double *ldofs(VectorType &v, const int32_t i) const
    {
      return v.begin() + layout.local_start[i];
    }
    const double *ldofs(const VectorType &v, const int32_t i) const
    {
      return v.begin() + layout.local_start[i];
    }

    // matrix: LU of the diagonal blocks, inflow blocks on face dofs
    std::vector<double>   diag;
    std::vector<int64_t>  diag_start; // element i: diag[diag_start[i] ...], n_i x n_i
    std::vector<int>      piv;        // element i: piv[local_start[i] ...]
    std::vector<int64_t>  row_start;
    std::vector<OffBlock> offs;
    std::vector<double>   off_vals;
    std::vector<int32_t>  order;   // sweep order of the local elements
    std::vector<char>     honored; // per off-block: coupling used by the sweep (else lagged)
    int64_t               n_lagged = 0;

    // parallel sweep: an element is solved as soon as its honored inflow
    // couplings are available; values read by other ranks are sent right
    // away (batched), so the sweep is block Gauss-Seidel across ranks too
    MPI_Comm                                sweep_comm;
    std::vector<int>                        send_ranks, recv_ranks, recv_index;
    std::vector<int32_t>                    n_deps;            // honored couplings per element
    std::vector<int32_t>                    down_start, down;  // element -> local readers
    std::vector<int32_t>                    rout_start;        // element -> remote readers:
    std::vector<std::pair<int32_t, int32_t>> rout;             //   (send rank, slot there)
    std::vector<int32_t>                    recv_start, recv_ghost; // slot -> ghost
    std::vector<int32_t>                    gread_start, gread;     // ghost -> local readers
    std::vector<int32_t>                    sweep_order, sweep_key; // preferred order, position
    std::vector<int32_t>                    sweep_depth;       // rank crossings downstream
    mutable std::vector<double>             ghost_vals;        // ghost j at layout.ghost_start[j]
    mutable unsigned int                    n_sweeps = 0;
    mutable double                          sweep_time = 0, sweep_wait = 0; // [s]

    // the key of the angular data: the angular cell, the frequency cell and
    // the degrees (the frequency cell is a dummy without a frequency axis)
    using AngKey = std::tuple<hf::Cell<ds>, hf::Cell<(dn > 0 ? dn : 1)>, unsigned int, unsigned int>;
    // angular data, shared by the elements with the same angular factor
    std::vector<AngularData> ang;    // per (angular cell, ps)
    std::vector<int32_t>     ang_of; // local element -> ang
    // the frequency factor: the mass matrix of the basis on the reference box
    // and its row sums (the physical width of the box multiplies them)
    std::vector<double> nu_mass, nu_row;
    // The pieces of the frequency interval of a leaf (the kinks of the
    // coefficients in the frequency, optics.nu_breaks): every piece is
    // integrated with its own rule and its own coefficient value. The
    // measure of a piece is its physical width in nu; the rule is the Gauss
    // rule (pn + 1 points) in the reference coordinate of the leaf.
    struct NuSegment
    {
      double              lo = 0.0, hi = 1.0; // the reference coordinate of the leaf
      double              width = 1.0;        // the physical width (nu)
      std::vector<double> pt;                 // the rule in the reference coordinate
      std::vector<double> wt;                 // its weights (the reference length included)
      std::vector<double> nu;                 // the frequency of every point
      double              nu_mid = 1.0;        // the frequency in the middle of the piece
    };
    // the pieces of the frequency interval of the leaf c (one without breaks)
    void nu_segments(const CellD &c, std::vector<NuSegment> &out) const;
    // the mass matrix of the frequency basis on a piece (and its row sums):
    // the reference integrals over the piece
    void nu_segment_matrices(const NuSegment &sg, std::vector<double> &mass, std::vector<double> &row) const;
    // the diagnostics per frequency box (dn >= 1): the net loss of the slab
    // (case=ec-slab) and its measure (the physical width of the box)
    mutable std::vector<double> nu_net_loss, nu_wall_out, nu_f0, nu_f1, nu_measure;
    // the total net loss of the last run (case=ec-slab) and the wall outflow
    mutable double ec_net_loss = 0.0, ec_wall_out = 0.0;
    // the diagnostics per frequency box (dn >= 1): the relative L2 error of
    // the intensity, the maximal nodal error, the number of dofs and the
    // maximal level of every box
    std::vector<double>  nu_I_err, nu_I_norm, nu_max_err;
    std::vector<int64_t> nu_dofs;
    std::vector<int>     nu_level;

    // moment mesh: all spatial projections and their ancestors (sorted),
    // replicated on all ranks
    // replicated on all ranks; basis Q_mpx on every node, mpx = the highest
    // spatial degree (an element of lower degree enters through xembed:
    // nested spaces, exact)
    std::vector<hf::Cell<dx>>                 mnodes;
    std::vector<std::array<int32_t, 1 << dx>> mchildren; // -1: leaf
    std::vector<int32_t>                      mleaves;
    unsigned int                              mpx = 0, nXm = 0;
    std::unique_ptr<hf::TensorLagrange<dx>>   mX;
    std::array<std::vector<unsigned int>, 2 * dx> mxface; // Q_mpx dofs on face f
    std::vector<FullMatrix<double>>           xembed; // by px < mpx: nXm x nX(px), Q_px basis at the Q_mpx nodes
    std::vector<double>                       mmass; // nXm x nXm per leaf
    std::vector<int32_t>                      knode; // local element -> node of K
    std::array<FullMatrix<double>, 1 << dx>   prolong; // Q_mpx, parent -> child
    std::vector<double>                       scatter_coef;
    std::vector<double>                       scatter_w; // sigma_s A_l/(2l+1) (+ kappa_reemit for l = 0)
    bool                                      any_scattering = false;
    // the coupling (rte_material_grid.h): the material field and, per local
    // element, its scattering coefficient and its coupling cell
    std::shared_ptr<rte_coupling::MaterialField> mat_field;
    std::vector<double>                          leaf_sigma; // sigma_s of every local element
    std::vector<std::size_t>                     leaf_cell;  // its coupling cell (flat index)
    unsigned int                              n_mom;

    // diffuse walls: outgoing flux q(x) = \int_{s.n > 0} (s.n) I ds on the
    // wall faces of the moment mesh (face traces of Q1), pushed down and
    // pulled up like the moments; I_in = rho_d / pi q
    struct DiffuseFace
    {
      int32_t             cell, slot;
      int                 f;
      double              rho;
      std::vector<double> wout, win; // \int_S (s.n)_+ psi_j, \int_S (s.n)_- psi_j
    };
    std::vector<std::array<int32_t, 2 * dx>>      mbslot; // node, face -> slot or -1
    int32_t                                       n_bslots = 0;
    std::vector<double>                           bmass;  // leaf slots: face mass nXf x nXf
    std::vector<DiffuseFace>                      dfaces;
    void apply_diffuse(const VectorType &src, VectorType &dst) const;

    // directionally diffuse (BRDF) walls, rte_brdf.h: the panel moments
    // m_k(x) = \int_P L_k I(x, .) of the outgoing radiance for the panel rule
    // of the wall frame (coarse boundary face), as face traces on the wall
    // slots of the moment mesh (gathered, pushed down and pulled up like q of
    // the diffuse walls); I_in(x, s) = sum_k F(s, s'_k) m_k(x), lagged in the
    // sweep. Column brdf_K: the outgoing flux (diagnostics).
    struct BrdfCell // per (angular cell, frame)
    {
      std::vector<int>    k;    // panel nodes s'_k the cell contributes to
      std::vector<double> psi;  // m_k += sum_j psi[m * nS + j] u_j
      std::vector<double> wout; // \int_S (s.n)_+ psi_j
      std::vector<double> W;    // \int_S (s.n)_- psi_j F(s, s'_k), [j * K + k]; empty: no inflow
    };
    struct BrdfFace
    {
      int32_t cell, slot;
      int     f;
      int32_t data; // BrdfCell
    };
    std::vector<BrdfFrame>             bframes;
    std::map<std::pair<int, int>, int> bframe_of; // (spatial tree, face) -> frame
    unsigned int                       brdf_K = 0;
    std::vector<BrdfCell>              bcells;
    std::vector<BrdfFace>              bfaces;
    void build_brdf();
    void brdf_traces(const VectorType &src, std::vector<double> &integ) const;
    // integ of brdf_traces at the face dof b of the element's own basis
    // (Q_px: the transpose of the embedding into Q_mpx)
    const double *brdf_element_trace(const ElementFE &E, const BrdfFace &bf, const unsigned int b,
                                     const std::vector<double> &integ, std::vector<double> &buf) const
    {
      const unsigned int nXf = mxface[0].size(), K1 = brdf_K + 1;
      if (E.px == mpx)
        return &integ[(size_t(bf.slot) * nXf + b) * K1];
      buf.assign(K1, 0.0);
      for (unsigned int a = 0; a < nXf; ++a)
      {
        const double e = xembed[E.px](mxface[bf.f][a], E.xface[bf.f][b]);
        for (unsigned int k = 0; k < K1 && e != 0.0; ++k)
          buf[k] += e * integ[(size_t(bf.slot) * nXf + a) * K1 + k];
      }
      return buf.data();
    }
    void apply_brdf(const VectorType &src, VectorType &dst) const;
    void brdf_balance() const;
    void probes(const unsigned int cycle) const;
    void ray_effect_output(const unsigned int cycle) const; // case=source
    void indicator_grid(const unsigned int cycle) const;    // case=source diagnostics

    // coarse=mirror: light trapped between two parallel mirrors (walls 2d,
    // 2d+1 specular with rho_s = 1) fills the mirror axes, so the modes the
    // sweep converges slowly lie in the functions that do not depend on these
    // coordinates (plane-parallel problems: the solution itself). Coarse
    // space: such functions, Q1 on the coarsest boxes of the other phase-
    // space coordinates (the projections of the leaves). Galerkin operator
    // P^T A P of the block part, held by rank 0 and solved there by FGMRES
    // with a block Gauss-Seidel sweep; scattering and diffuse walls through
    // the fine operator (all ranks). The coarse sweep solves the mirror
    // images of a box together (the mirror cycles) and lags the reflections
    // at material interfaces first (the cycles of total internal reflection).
    struct MirrorCoarse
    {
      std::array<bool, dx> axis{};   // the mirror axes (collapsed)
      std::vector<CellD>   boxes;    // coarse boxes, mirror coordinates 0, sorted
      std::vector<int32_t> of_local; // local element -> box
      unsigned int         nb = 0, size = 0; // dofs per box, in all
      // rank 0: block rows of the Galerkin operator (nb x nb blocks), their
      // use in the sweep (0 lagged, 1 honored, 2 in the group's diagonal),
      // groups of mirror images with their LU, sweep order of the groups
      std::vector<int64_t> row_start;
      std::vector<int32_t> col;
      std::vector<char>    use;
      std::vector<double>  val;
      std::vector<int32_t> group_start, group_box, group_order;
      std::vector<int64_t> lu_start;
      std::vector<double>  lu;
      std::vector<int>     piv;
      double               setup_time = 0;
      mutable unsigned int n_solves = 0, n_inner = 0;
    };
    std::unique_ptr<MirrorCoarse> mirror;
    // The structure of the Galerkin operator of the mirror coarse space:
    // the rows, the columns, the kind of every block, the groups of the
    // mirror images, their use in the sweep and the sweep order. They
    // depend only on the geometry of the phase space (the couplings between
    // the coarse boxes and their kind), not on the coefficients. With a
    // frequency axis (dn >= 1) they are the same for every frequency box:
    // they are computed once and reused, and only the values of the blocks
    // and their LU are computed with the box.
    struct MirrorStruct
    {
      bool                 valid = false;
      unsigned int         nb = 0;
      std::vector<int64_t> row_start;
      std::vector<int32_t> col;
      std::vector<int32_t> kinds;
      std::vector<char>    use;
      std::vector<int32_t> group_of_box; // the group of every box
      std::vector<int32_t> group_start, group_box, group_order;
      std::vector<int64_t> lu_start;
    };
    std::unique_ptr<MirrorStruct> mirror_struct;
    // setup_mirror(box): the coarse space of the whole phase space (box < 0,
    // dn = 0) or of one frequency box (box >= 0, dn >= 1). The coarse basis
    // of a frequency box is constant in the frequency inside a tree, so the
    // coarse operator of a box is block diagonal in the frequency and the
    // boxes of different frequency boxes do not couple.
    void    setup_mirror(const int box = -1);
    int32_t mirror_box(const CellD &c) const;
    void    mirror_prolongation(const CellD &c, const int32_t box, double *P) const;
    void    mirror_restrict(const VectorType &r, Vector<double> &rc) const;
    void    mirror_prolongate(const Vector<double> &ec, VectorType &z) const;
    void    mirror_fine(const Vector<double> &x, Vector<double> &y) const;
    void    mirror_solve(Vector<double> &ec, const Vector<double> &rc) const;

    // The solve per frequency box (dn >= 1). The frequency axis has no
    // transport coupling, so the frequency boxes are independent blocks of
    // the operator: every box is solved on its own, with its own Krylov
    // basis (the memory of the basis is the size of the box, not of the
    // whole phase space), its own convergence test, its own transport
    // sweep and its own coarse space (built and released with the box, so
    // that the coarse operators of all the boxes are never in memory at
    // the same time).
    struct BoxSolve
    {
      int                  id = -1; // the frequency box
      int32_t              i0 = 0, i1 = 0; // its local cells (a range)
      std::vector<int32_t> order;          // its flow order (the local indices)
      int32_t              n_ghost = 0;   // its ghosts (the ones it reads)
      unsigned int         its = 0;        // the iterations of the box
      double               t_solve = 0;    // its solve time [s]
    };
    BoxSolve box;
    // the communicator of the coarse space: the whole phase space (dn = 0)
    // or the ranks that own a cell of the frequency box (dn >= 1). The
    // coarse operator of a box lives on the root of that communicator.
    MPI_Comm op_comm   = MPI_COMM_WORLD;
    MPI_Comm box_comm  = MPI_COMM_NULL; // the ranks that own a cell of the box
    int      op_rank   = 0; // the rank in op_comm
    int      op_root   = 0; // the rank in op_comm that holds the coarse operator
    void    build_box(const int k);
    void    box_sweep(VectorType &dst, const VectorType &src) const;
    void    box_restrict(const VectorType &r, Vector<double> &rc) const;
    void    box_prolongate(const Vector<double> &ec, VectorType &z) const;
    unsigned int solve_by_box();

    std::vector<double> eta2;
    std::vector<double> eta2_space; // spatial-face part of eta2 (diagnostics)
    // direction split from the tensor-product structure: energy (physical
    // L2^2) of the Legendre modes of top degree in x (any spatial axis at
    // px) and in s, i.e. ||u - P u||^2 for the projection P to degree px - 1
    // in x (ps - 1 in s); decay = E(p) / E(p - 1) of the mode energies by
    // highest degree in that direction (-1 if p < 2)
    struct ModalSplit
    {
      double top_x = 0, top_s = 0, decay_x = -1, decay_s = -1, total = 0;
    };
    std::vector<ModalSplit> modal;
    double                  phi_err_fine = 0; // errors(): phi error with 4 x 4 sub-cells of the leaves
    ModalSplit              modal_split(const int32_t i, const double *u) const;
    void                    split_output(const unsigned int cycle) const; // split_out=1
    void                    hp_stats(const unsigned int cycle) const;     // degrees, near-field dofs

    // ---- estimators beyond the face jumps (goal_estimate(); estimator=residual|dwr,
    // hp_rule=enrich|enrich-goal): element residuals, the dual-weighted residual
    // of a quantity of interest and element problems with the upwind data
    // fixed. Non-graded media, sigma_s = 0, no reflecting walls.
    void make_angular_data(const CellD &c, const ElementFE &E, AngularData &A, const bool full) const;
    // J(I) = \int w(x) phi(x) dx / \int w dx, phi = \int I ds, with a smooth
    // (C^1) weight: disk cos^2(pi rho / 2r) for rho = |x - c| < r; ring
    // cos^2(pi (rho - r) / 2w) for |rho - r| < w. far (oracle, case=source):
    // w = s(rho) (phi - phi_h)(x), W = 1, with the cut-off s = 1 for rho >= r,
    // cos^2(pi (r - rho) / 2w) for r - w < rho < r, 0 inside; then
    // J(I) - J(u_h) = \int s (phi - phi_h)^2 dx, the far-field error of the
    // scalar flux, and the DWR contributions split it among the elements.
    // efar (computable): the same with phi~ of the enriched forward solution
    // (degrees px + 1, ps + 1) in place of the exact phi
    struct Qoi
    {
      int       type = 0; // 0 none, 1 disk, 2 ring, 3 far / efar
      bool      enriched = false; // efar
      Point<dx> c;
      double    r = 0, w = 0, W = 1; // W = \int w dx
      double    weight(const Point<dx> &x) const // type 3: the cut-off s
      {
        const double rho = x.distance(c);
        if (type == 1)
          return rho < r ? std::pow(std::cos(0.5 * numbers::PI * rho / r), 2) : 0.0;
        if (type == 3)
          return rho >= r ? 1.0 : rho > r - w ? std::pow(std::cos(0.5 * numbers::PI * (r - rho) / w), 2) : 0.0;
        return std::abs(rho - r) < w ? std::pow(std::cos(0.5 * numbers::PI * (rho - r) / w), 2) : 0.0;
      }
      double reach() const // the support lies in |x - c| < reach()
      {
        return type == 1 ? r : r + w;
      }
      double width() const // the length scale of the weight
      {
        return type == 1 ? r : w;
      }
    };
    Qoi                 qoi;
    double              J_exact = 0, J_h = 0;
    VectorType          adjoint, qoi_vec; // discrete adjoint: A^T z_h = j, j_i = J(psi_i)
    unsigned int        adjoint_its = 0;
    std::vector<double> eta_res2, eta_dwr; // per element: residual estimator^2, signed DWR contribution
    std::vector<double> ind;               // the marking indicator (estimator != jump)
    double              dwr_defect = 0;    // sum_K r_K(u_h)(z_h): Galerkin orthogonality up to quadrature
    double              dwr_check  = 0;    // |j.u_h - z_h.b| / |j.u_h| (discrete duality)
    unsigned int        enriched_its = 0, enriched_solves = 0; // dwr_adjoint=global
    VectorType          enriched;          // dwr_adjoint=global: z~ of degrees (px + 1, ps + 1)
    hf::DofLayout       elayout;
    std::shared_ptr<const Utilities::MPI::Partitioner> epartitioner;
    std::vector<QGauss<1>> gauss1; // by number of points
    bool local_problems_ok() const;
    void setup_qoi();
    void qoi_spatial(const CellD &c, const ElementFE &E, double *jx) const; // (2 /) W \int_c w v_ix dx
    // qoi=far / efar: the reference flux phi_r (far: exact, on a far_n^2
    // cell-centred grid with bilinear interpolation; efar: phi~ of the
    // enriched forward solution u~), phi_h (moment coefficients of u_h) and
    // the weight s (phi_r - phi_h) at the points of a Gauss rule with far_m
    // points per axis on every leaf of the moment mesh ([leaf * far_m^dx + q]);
    // the spatial integrals by spatial cell and degree (cache); \int s
    // (phi - phi_h)^2 (exact, when known), \int s (phi_r - phi_h)^2 (estimate),
    // \int s (phi_r - phi_h) (phi - phi_h) (= J - J_h for efar)
    unsigned int         far_n = 0, far_m = 0;
    std::vector<double>  far_exact, far_coef, far_ref, far_w;
    std::vector<int32_t> far_leaf; // by moment node: its index in mleaves, or -1
    mutable std::map<std::array<int64_t, dx + 3>, std::vector<double>> far_cache;
    double               far_err2 = 0, far_est2 = 0, far_cross = 0;
    VectorType           enriched_u; // efar: u~ (layout elayout)
    unsigned int         efwd_its = 0, efwd_solves = 0;
    double               far_exact_at(const Point<dx> &x) const;
    double               far_phi_h(const int32_t node, const double *xi) const;
    double               far_ref_at(const int32_t leaf, const double *xi) const; // efar: phi~ inside the leaf
    void                 far_spatial(const CellD &c, const ElementFE &E, double *jx) const;
    void                 enriched_forward();
    void                 far_prepare();
    void solve_adjoint();
    void enriched_adjoint();
    void goal_estimate(const unsigned int cycle, const double I_err, const double I_norm);
    void est_output(const unsigned int cycle) const;
    void ai_output(const unsigned int cycle) const; // ai_out=1: training data for learned estimators

    // a DG function on the mesh as the local problems see it: coefficients of
    // the owned and the ghost elements and their degree codes (+ shift)
    struct Field
    {
      const double *              owned = nullptr, *ghost = nullptr;
      const hf::DofLayout *       lay   = nullptr;
      const std::vector<uint8_t> *lc = nullptr, *gc = nullptr;
      unsigned int                shift = 0; // enriched: + 17 = (px + 1, ps + 1)
      const double *coefs(const bool g, const int32_t j) const
      {
        return g ? ghost + lay->ghost_start[j] : owned + lay->local_start[j];
      }
      unsigned int code(const bool g, const int32_t j) const
      {
        return (g ? (*gc)[j] : (*lc)[j]) + shift;
      }
    };
    Field field(const VectorType &v) const // u_h, z_h (ghost values up to date)
    {
      return Field{v.begin(), v.begin() + layout.n_owned(), &layout, &dcode, &gcode, 0};
    }
    mutable std::map<AngKey, AngularData> ang_cache;
    const AngularData &angular_data(const CellD &c, const ElementFE &E) const; // cached, without moments
    // reference rule (m Gauss points per axis) of the spatial factor of c,
    // composite on the pieces cut by the faces of the box source
    void spatial_rule(const CellD &c, const unsigned int m, std::vector<std::array<double, dx>> &xi,
                      std::vector<double> &w) const;
    // element problem on the cell c in element i (K itself or a child of K)
    using SiblingFn = std::function<const double *(const int child)>;
    void local_problem(const int32_t i, const CellD &c, const ElementFE &E, const bool adjoint, const Field *outside,
                       const SiblingFn &sibling, double *A, double *b) const;
    // residual of u_h on element i tested with z~ (degrees Ep) and z_h: r_K(u_h)(.)
    void element_residual(const int32_t i, const Field &U, const ElementFE &Ep, const double *zt, const double *zh,
                          double &res2, double &jump2, double &r_zt, double &r_zh) const;
    // enrichment prediction: ||u_o - u_0||^2 (and the same for the adjoint) of
    // the options o = px + 1, ps + 1, h (2^D children), u_0 at the current degrees
    void predict(const int32_t i, const Field &U, const Field *Z, std::array<double, 3> &du,
                 std::array<double, 3> &dz) const;
    unsigned int        last_its = 0;
    mutable TimerOutput timer;
  };


  template <int dx, int ds, int dn>
  Problem<dx, ds, dn>::Problem(const ProblemData<dx> &data, const Optics<dx> &optics, const Parameters &prm)
    : comm(MPI_COMM_WORLD)
    , rank(Utilities::MPI::this_mpi_process(comm))
    , pcout(std::cout, rank == 0)
    , data(data)
    , optics(optics)
    , prm(prm)
    , ps_ptr([&] {
      make_coarse_mesh(coarse_space);
      // the frequency axis of the brick is the axis of ln(nu): the boxes are
      // log-uniform in nu
      std::array<int, dn>    n_nu{};
      std::array<double, dn> nu_lo{}, nu_hi{};
      if constexpr (dn >= 1)
        {
          n_nu[0] = prm.nnu;
          nu_lo[0] = std::log(prm.nu_lo);
          nu_hi[0] = std::log(prm.nu_hi);
        }
      // the angular root box: phi in [-pi, pi] (periodic) and mu in [mu_min, 1]
      // in Cartesian geometry; phi in [0, pi] and mu in [-1, 1], neither
      // periodic, in the axisymmetric geometry
      const std::array<int, 2>    n_ang = data.axisym ? std::array<int, 2>{2, 2} :
                                                     std::array<int, 2>{4, dx == 3 ? 2 : 1};
      const std::array<double, 2> a_lo =
        data.axisym ? std::array<double, 2>{0.0, -1.0} :
                      std::array<double, 2>{-numbers::PI, ProblemData<dx>::mu_min};
      const std::array<double, 2> a_hi  = {numbers::PI, 1.0};
      const std::array<bool, 2>   a_per = {!data.axisym, false};
      return std::make_unique<PhaseSpaceT<dx, ds, dn>>(coarse_space, n_ang, a_lo, a_hi, a_per, n_nu, nu_lo, nu_hi,
                                                       true, true);
    }())
    , ps(*ps_ptr)
    , timer(comm, pcout, TimerOutput::never, TimerOutput::wall_times)
  {
    forest = std::make_unique<hf::Forest<D>>(comm, ps.connectivity, prm.level);
    MPI_Comm_dup(comm, &sweep_comm);
    // the coarse space of the whole phase space lives on the rank 0 of the
    // whole phase space (dn = 0); the coarse space of a frequency box
    // lives on the root of the ranks of the box (dn >= 1)
    op_comm = comm;
    op_rank = rank;
    op_root = 0;
    for (auto cell = coarse_space.begin(0); cell != coarse_space.end(0); ++cell)
    {
      tree_material.resize(std::max<size_t>(tree_material.size(), cell->index() + 1));
      tree_material[cell->index()] = cell->material_id();
    }
    // initial degrees: px, ps; degrees=random: drawn per leaf from a hash of
    // the leaf (independent of the partition)
    ensure_fe(degree_code(prm.px, prm.ps));
    dcode.assign(forest->n_local(), degree_code(prm.px, prm.ps));
    if (prm.degrees == "random")
      for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const CellD &c = forest->local_cell(i);
        uint64_t     h = 88172645463325252ull;
        for (int d = 0; d < D; ++d)
          h = (h ^ uint32_t(c.x[d])) * 1099511628211ull;
        h        = ((h ^ c.tree) * 1099511628211ull) >> 11;
        dcode[i] = degree_code(prm.px + h % (prm.px_max - prm.px + 1),
                               prm.ps_min + (h / 7) % (prm.ps_max - prm.ps_min + 1));
      }
    raised.assign(forest->n_local(), 0);
    for (unsigned int k = 0; k <= 24; ++k)
      gauss1.emplace_back(std::max(1u, k));
    const SphericalHarmonics &Y = *data.harmonics;
    n_mom                       = Y.size();
    for (unsigned int k = 0; k < n_mom; ++k)
    {
      scatter_coef.push_back(data.phase_A[Y.degree[k]] / (2.0 * Y.degree[k] + 1.0));
      scatter_w.push_back(data.sigma_s * scatter_coef[k] + (k == 0 ? optics.kappa_reemit : 0.0));
      any_scattering = any_scattering || scatter_w[k] != 0.0;
    }
    // the scattering coefficient of every element: the constant
    // data.sigma_s until a material grid is set (the coupling)
    leaf_sigma.assign(forest->n_local(), data.sigma_s);
  }


  template <int dx, int ds, int dn>
  Problem<dx, ds, dn>::ElementFE::ElementFE(const unsigned int px, const unsigned int ps, const unsigned int pn)
    : fe(px, ps, pn)
    , px(px)
    , ps(ps)
    , pn(pn)
    , nX(fe.nX)
    , nS(fe.nS)
    , nN(fe.nN)
    , n(fe.n)
    , nqx(px + 1)
    , nqs(ps + 2)
  {
    AssertThrow(n <= max_block && nS <= 64,
                ExcMessage("element too large: (px + 1)^dx (ps + 1)^2 <= 1024 and (ps + 1)^2 <= 64"));
    for (int f = 0; f < 2 * dx; ++f)
      for (const unsigned int ix : fe.X.face_dofs(f))
        for (unsigned int is = 0; is < nS; ++is)
          for (unsigned int in = 0; in < nN; ++in)
            face_dofs[f].push_back(dof(ix, is, in));
    // the angular faces; the frequency faces (dn >= 1) have no coupling and
    // no inflow data, their dofs are listed for the bookkeeping only
    for (int f = 2 * dx; f < 2 * dx + 2 * ds; ++f)
      for (unsigned int ix = 0; ix < nX; ++ix)
        for (const unsigned int is : fe.S.face_dofs(f - 2 * dx))
          for (unsigned int in = 0; in < nN; ++in)
            face_dofs[f].push_back(dof(ix, is, in));
    if constexpr (dn >= 1)
      for (int f = 2 * dx + 2 * ds; f < 2 * D; ++f)
        for (unsigned int ix = 0; ix < nX; ++ix)
          for (unsigned int is = 0; is < nS; ++is)
            for (const unsigned int in : fe.N.face_dofs(f - 2 * dx - 2 * ds))
              face_dofs[f].push_back(dof(ix, is, in));
    for (int f = 0; f < 2 * dx; ++f)
      xface[f] = fe.X.face_dofs(f);
    TX = fe.X.legendre_transform();
    TS = fe.S.legendre_transform();
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::ensure_fe(const unsigned int code)
  {
    if (fes.size() <= code)
      fes.resize(code + 1);
    if (!fes[code])
      fes[code] = std::make_unique<const ElementFE>(code / 16, code % 16, prm.pn);
  }


  template <int dx, int ds, int dn>
  bool Problem<dx, ds, dn>::uniform_degrees() const
  {
    int lo = 1 << 30, hi = -1;
    for (const uint8_t c : dcode)
    {
      lo = std::min<int>(lo, c);
      hi = std::max<int>(hi, c);
    }
    lo = Utilities::MPI::min(lo, comm);
    hi = Utilities::MPI::max(hi, comm);
    return lo == hi;
  }


  template <int dx, int ds, int dn>
  Problem<dx, ds, dn>::~Problem()
  {
    MPI_Comm_free(&sweep_comm);
  }


  // spatial coarse mesh: the unit square / cube as one tree, a distorted
  // 8^dx mesh or a gmsh mesh (every coarse cell is a tree); boundary ids
  // 0 .. 2dx-1 on the faces of the unit square / cube, 2dx elsewhere
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::make_coarse_mesh(Triangulation<dx> &tria) const
  {
    if (prm.mesh == "square")
    {
      bool unit = true;
      for (int d = 0; d < dx; ++d)
        unit = unit && prm.box_lo[std::size_t(d)] == 0.0 && prm.box_hi[std::size_t(d)] == 1.0;
      if (unit)
        GridGenerator::hyper_cube(tria, 0.0, 1.0); // the default, bitwise unchanged
      else
        {
          Point<dx> lo, hi;
          for (int d = 0; d < dx; ++d)
            {
              lo[d] = prm.box_lo[std::size_t(d)];
              hi[d] = prm.box_hi[std::size_t(d)];
            }
          GridGenerator::hyper_rectangle(tria, lo, hi);
        }
    }
    else if (prm.mesh.rfind("layers:", 0) == 0)
    {
      // N layers in x (one tree each), material id = layer index
      std::vector<unsigned int> rep(dx, 1);
      rep[0] = std::stoi(prm.mesh.substr(7));
      Point<dx> one;
      for (int d = 0; d < dx; ++d)
        one[d] = 1.0;
      GridGenerator::subdivided_hyper_rectangle(tria, rep, Point<dx>(), one);
      for (const auto &cell : tria.active_cell_iterators())
        cell->set_material_id(static_cast<unsigned int>(cell->center()[0] * rep[0]));
    }
    else
    {
      Triangulation<dx> mesh;
      if (prm.mesh.rfind("distorted:", 0) == 0)
      {
        GridGenerator::hyper_cube(mesh, 0.0, 1.0);
        mesh.refine_global(3);
        GridTools::distort_random(std::stod(prm.mesh.substr(10)), mesh, true, 1);
      }
      else
      {
        std::ifstream in(prm.mesh);
        AssertThrow(in, ExcMessage("cannot open mesh file " + prm.mesh));
        GridIn<dx> grid_in;
        grid_in.attach_triangulation(mesh);
        grid_in.read_msh(in);
      }
      GridGenerator::flatten_triangulation(mesh, tria);
    }
    // the bounding box: 2d = {x_d = lo_d}, 2d + 1 = {x_d = hi_d}, 2dx elsewhere
    Point<dx> lo, hi;
    {
      bool first = true;
      for (const auto &cell : tria.active_cell_iterators())
        for (unsigned int v = 0; v < cell->n_vertices(); ++v)
          {
            const Point<dx> &pv = cell->vertex(v);
            for (unsigned int d = 0; d < dx; ++d)
              {
                lo[d] = first ? pv[d] : std::min(lo[d], pv[d]);
                hi[d] = first ? pv[d] : std::max(hi[d], pv[d]);
              }
            first = false;
          }
    }
    for (const auto &cell : tria.active_cell_iterators())
      for (const unsigned int f : cell->face_indices())
        if (cell->at_boundary(f))
        {
          const Point<dx>    c  = cell->face(f)->center();
          types::boundary_id id = 2 * dx;
          for (unsigned int d = 0; d < dx && id == 2 * dx; ++d)
            if (std::abs(c[d] - lo[d]) < 1e-10 * (hi[d] - lo[d]))
              id = 2 * d;
            else if (std::abs(c[d] - hi[d]) < 1e-10 * (hi[d] - lo[d]))
              id = 2 * d + 1;
          cell->face(f)->set_boundary_id(id);
        }
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::setup()
  {
    TimerOutput::Scope t(timer, "setup");
    forest->build_ghost_layer();
    // the per-element coefficients of the coupling follow the mesh: the
    // constant data.sigma_s until a material grid is set (set_material_grid
    // must come after the last setup(), the coupling does not refine)
    leaf_sigma.assign(forest->n_local(), data.sigma_s);
    leaf_cell.assign(forest->n_local(), 0);
    for (const uint8_t c : dcode)
      ensure_fe(c);
    mpx_all = mps_all = 0;
    for (const uint8_t c : dcode)
    {
      mpx_all = std::max(mpx_all, c / 16u);
      mps_all = std::max(mps_all, c % 16u);
    }
    mpx_all = Utilities::MPI::max(mpx_all, comm);
    mps_all = Utilities::MPI::max(mps_all, comm);
    build_angular_data();
    // the frequency factor: the mass matrix and the row sums of the basis on
    // the reference box (the width of the box multiplies them)
    nu_mass.assign(1, 1.0);
    nu_row.assign(1, 1.0);
    if constexpr (dn >= 1)
    {
      const unsigned int   nN = base_fe().nN;
      const dealii::QGauss<1> qn(prm.pn + 1);
      nu_mass.assign(nN * nN, 0.0);
      nu_row.assign(nN, 0.0);
      std::vector<double> v(nN);
      for (unsigned int k = 0; k < qn.size(); ++k)
      {
        double xi[1] = {qn.point(k)[0]};
        base_fe().fe.N.values(xi, v.data());
        for (unsigned int i = 0; i < nN; ++i)
        {
          nu_row[i] += qn.weight(k) * v[i];
          for (unsigned int j = 0; j < nN; ++j)
            nu_mass[i * nN + j] += qn.weight(k) * v[i] * v[j];
        }
      }
    }
    // the leaves holding reflected / refracted directions join the ghost layer
    {
      std::vector<CellD> points;
      for (int32_t i = 0; i < forest->n_local(); ++i)
        for (int f = 0; f < 2 * dx; ++f)
        {
          int       bid;
          const int kind = face_kind(forest->local_cell(i), f, bid);
          if (kind > 0)
            for_each_coupling_point(i, f, kind, bid,
                                    [&](const std::array<double, D> &, const Point<dx> &, const double,
                                        const double, const double, const std::vector<Coupling> &cps,
                                        const double) {
                                      for (const auto &cp : cps)
                                        points.push_back(cp.point);
                                    });
        }
      if (Utilities::MPI::max(int(points.size()), comm) > 0)
        forest->locate_points(points);
    }
    gcode.resize(forest->n_ghosts());
    forest->exchange_ghost_data(dcode.data(), gcode.data(), 1);
    for (const uint8_t c : gcode)
      ensure_fe(c);
    std::vector<unsigned int> n_dofs(forest->n_local());
    max_n = 0;
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      n_dofs[i] = efe(i).n;
      max_n     = std::max(max_n, n_dofs[i]);
    }
    partitioner = hf::make_partitioner(*forest, n_dofs, layout);
    VectorType old;
    old.swap(solution);
    solution.reinit(partitioner);
    if (old.size() == solution.size() && old.locally_owned_size() == solution.locally_owned_size())
      solution.copy_locally_owned_data_from(old);
    rhs.reinit(partitioner);
    // the moment mesh and the BRDF walls are across the frequency: they are
    // not built with a frequency axis (dn >= 1)
    if constexpr (dn == 0)
      {
        build_moment_mesh();
        build_brdf();
      }
  }


  // The pieces of the frequency interval of the leaf c: the kinks of the
  // coefficients (optics.nu_breaks) inside the interval split it. The
  // measure of a piece is its physical width in nu; the rule is the Gauss
  // rule (pn + 1 points) in the reference coordinate of the leaf. Without
  // kinks the whole interval is one piece.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::nu_segments(const CellD &c, std::vector<NuSegment> &out) const
  {
    out.clear();
    if constexpr (dn == 0)
      return; // no frequency axis: the coefficients do not depend on the frequency
    std::array<double, dn> lo, hi;
    ps.nu_box(c, lo, hi);
    const double lna = std::log(lo[0]), lnb = std::log(hi[0]);
    // the kinks inside the interval, in the reference coordinate of the leaf
    // (a kink at a boundary of the interval belongs to neither piece)
    std::vector<double> cuts{0.0};
    for (const double b : optics.nu_breaks)
      if (b > lo[0] * (1.0 + 1e-12) && b < hi[0] * (1.0 - 1e-12))
        cuts.push_back((std::log(b) - lna) / (lnb - lna));
    std::sort(cuts.begin(), cuts.end());
    cuts.push_back(1.0);
    const dealii::QGauss<1> qn(prm.pn + 1);
    for (size_t k = 0; k + 1 < cuts.size(); ++k)
      {
        NuSegment sg;
        sg.lo     = cuts[k];
        sg.hi     = cuts[k + 1];
        const double a = lna + sg.lo * (lnb - lna), b = lna + sg.hi * (lnb - lna);
        // the physical bounds of the piece (the ends of the interval of the
        // leaf are exact: the width of the leaf is then the width of the
        // phase space, ps.nu_width)
        const double pa = (sg.lo == 0.0) ? lo[0] : std::exp(a);
        const double pb = (sg.hi == 1.0) ? hi[0] : std::exp(b);
        sg.width          = pb - pa;
        sg.nu_mid         = std::exp(0.5 * (a + b));
        for (unsigned int m = 0; m < qn.size(); ++m)
          {
            const double t = sg.lo + (sg.hi - sg.lo) * qn.point(m)[0];
            sg.pt.push_back(t);
            sg.wt.push_back(qn.weight(m) * (sg.hi - sg.lo));
            sg.nu.push_back(std::exp(lna + t * (lnb - lna)));
          }
        out.push_back(sg);
      }
  }


  // the mass matrix of the frequency basis on a piece of the frequency
  // interval and its row sums (the reference integrals over the piece)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::nu_segment_matrices(const NuSegment &sg, std::vector<double> &mass,
                                                std::vector<double> &row) const
  {
    const unsigned int nN = base_fe().nN;
    mass.assign(nN * nN, 0.0);
    row.assign(nN, 0.0);
    if constexpr (dn >= 1)
      {
        std::vector<double> v(nN);
        for (size_t m = 0; m < sg.pt.size(); ++m)
          {
            double xi[1] = {sg.pt[m]};
            base_fe().fe.N.values(xi, v.data());
            for (unsigned int i = 0; i < nN; ++i)
            {
              row[i] += sg.wt[m] * v[i];
              for (unsigned int j = 0; j < nN; ++j)
                mass[i * nN + j] += sg.wt[m] * v[i] * v[j];
            }
          }
      }
    else
      {
        mass[0] = 1.0;
        row[0]  = 1.0;
      }
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::build_angular_data()
  {
    std::map<AngKey, int32_t> index;
    ang.clear();
    ang_of.resize(forest->n_local());
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const ElementFE &E   = efe(i);
      const auto key = std::make_tuple(ps.angular_cell(forest->local_cell(i)),
                                       ps.nu_cell(forest->local_cell(i)), E.ps, E.pn);
      const auto       it  = index.find(key);
      if (it != index.end())
      {
        ang_of[i] = it->second;
        continue;
      }
      ang_of[i] = index[key] = ang.size();
      ang.emplace_back();
      make_angular_data(forest->local_cell(i), E, ang.back(), true);
    }
  }


  // Angular data of the angular factor of c for the basis of E: rule,
  // directions, basis values and derivatives; with full also the moments
  // \int_S R_k psi_j and the fine rule for the inflow data (the local
  // problems of the estimators need neither)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::make_angular_data(const CellD &c, const ElementFE &E, AngularData &A, const bool full) const
  {
    const SphericalHarmonics &Y = *data.harmonics;
    {
      A.ps           = E.ps;
      A.nS           = E.nS;
      A.S            = &E.fe.S;
      const unsigned int nS = E.nS, nqs = E.nqs;
      const QGauss<2>    q(nqs);
      std::array<double, 2> lo, hi;
      ps.angular_box(c, lo, hi);
      for (int d = 0; d < 2; ++d)
      {
        A.lo[d] = lo[d];
        A.hi[d] = hi[d];
      }
      const double hphi = hi[0] - lo[0], hmu = hi[1] - lo[1];
      const auto   fill = [&](const Quadrature<2> &quad, std::vector<Tensor<1, dx>> &s,
                            std::vector<double> &w, std::vector<double> &phis,
                            std::vector<double> &mus, std::vector<double> &psi) {
        s.resize(quad.size());
        w.resize(quad.size());
        phis.resize(quad.size());
        mus.resize(quad.size());
        psi.resize(quad.size() * nS);
        for (unsigned int k = 0; k < quad.size(); ++k)
        {
          phis[k] = lo[0] + hphi * quad.point(k)[0];
          mus[k]  = lo[1] + hmu * quad.point(k)[1];
          s[k]    = direction(phis[k], mus[k]);
          w[k]    = quad.weight(k) * hphi * hmu;
          const double xi[2] = {quad.point(k)[0], quad.point(k)[1]};
          A.S->values(xi, &psi[k * nS]);
        }
      };
      // In graded media dphi/ds ~ 1/sqrt(1 - mu^2) is singular at the poles:
      // cells touching mu = +-1 are integrated in theta (mu = cos theta),
      // where d mu / sqrt(1 - mu^2) = d theta is smooth.
      A.polar = optics.graded && (hi[1] >= 1.0 - 1e-12 || lo[1] <= -1.0 + 1e-12);
      std::vector<double> cuts{0.0}; // pieces of [lo, hi] in mu between the breaks
      for (const double m : optics.mu_breaks)
        if (m > lo[1] + 1e-12 * hmu && m < hi[1] - 1e-12 * hmu)
          cuts.push_back((m - lo[1]) / hmu);
      cuts.push_back(1.0);
      if (!A.polar && cuts.size() > 2)
      {
        const QGauss<1>       g(nqs);
        std::vector<Point<2>> pts;
        std::vector<double>   wts;
        for (size_t p = 0; p + 1 < cuts.size(); ++p)
          for (unsigned int b = 0; b < nqs; ++b)
            for (unsigned int a = 0; a < nqs; ++a)
            {
              pts.emplace_back(g.point(a)[0], cuts[p] + (cuts[p + 1] - cuts[p]) * g.point(b)[0]);
              wts.push_back(g.weight(a) * g.weight(b) * (cuts[p + 1] - cuts[p]));
            }
        fill(Quadrature<2>(pts, wts), A.s, A.w, A.phi, A.mu, A.psi);
      }
      else if (!A.polar)
        fill(q, A.s, A.w, A.phi, A.mu, A.psi);
      else
      {
        const QGauss<1> g3(nqs);
        const double    th_lo = std::acos(std::min(1.0, hi[1])), th_hi = std::acos(std::max(-1.0, lo[1]));
        A.s.clear();
        A.w.clear();
        A.phi.clear();
        A.mu.clear();
        A.psi.clear();
        for (unsigned int b = 0; b < nqs; ++b)
          for (unsigned int a = 0; a < nqs; ++a)
          {
            const double phi = lo[0] + hphi * g3.point(a)[0];
            const double th  = th_lo + (th_hi - th_lo) * g3.point(b)[0];
            const double mu  = std::cos(th);
            A.phi.push_back(phi);
            A.mu.push_back(mu);
            A.s.push_back(direction(phi, mu));
            A.w.push_back(g3.weight(a) * hphi * g3.weight(b) * (th_hi - th_lo) * std::sin(th));
            const double xi[2] = {(phi - lo[0]) / hphi, (mu - lo[1]) / hmu};
            A.psi.resize(A.psi.size() + nS);
            A.S->values(xi, &A.psi[A.psi.size() - nS]);
          }
      }
      A.dpsi.resize(A.w.size() * nS * 2);
      for (unsigned int k = 0; k < A.w.size(); ++k)
      {
        const double                       xi[2] = {(A.phi[k] - lo[0]) / hphi, (A.mu[k] - lo[1]) / hmu};
        std::vector<double>                v(nS);
        std::vector<Tensor<1, 2>>          gr(nS);
        A.S->values(xi, v.data(), gr.data());
        for (unsigned int j = 0; j < nS; ++j)
        {
          A.dpsi[(k * nS + j) * 2]     = gr[j][0] / hphi;
          A.dpsi[(k * nS + j) * 2 + 1] = gr[j][1] / hmu;
        }
      }
      if (!full)
        return;

      // angular moments in (phi, theta), where R_lm is smooth (psi_j is a
      // polynomial of degree ps in mu = cos theta: more points for ps > 1)
      A.mom.reinit(n_mom, nS);
      const QGauss<1>     g(std::max(4u, Y.L / 2 + 3) + 2 * std::max(1u, E.ps) - 2);
      const double        th_lo = std::acos(std::min(1.0, hi[1]));
      const double        th_hi = std::acos(std::max(-1.0, lo[1]));
      const unsigned int  n_p   = std::max(1, int(std::ceil(hphi / (numbers::PI / 8))));
      const unsigned int  n_t   = std::max(1, int(std::ceil((th_hi - th_lo) / (numbers::PI / 16))));
      const double        hp = hphi / n_p, ht = (th_hi - th_lo) / n_t;
      std::vector<double> R(n_mom), chi(nS);
      for (unsigned int a = 0; a < n_p; ++a)
        for (unsigned int qa = 0; qa < g.size(); ++qa)
          for (unsigned int b = 0; b < n_t; ++b)
            for (unsigned int qb = 0; qb < g.size(); ++qb)
            {
              const double phi = lo[0] + (a + g.point(qa)[0]) * hp;
              const double th  = th_lo + (b + g.point(qb)[0]) * ht;
              const double mu  = std::cos(th);
              const double w   = g.weight(qa) * hp * g.weight(qb) * ht * std::sin(th);
              Y.evaluate(phi, mu, R.data());
              const double xi[2] = {(phi - lo[0]) / hphi, (mu - lo[1]) / hmu};
              A.S->values(xi, chi.data());
              for (unsigned int k = 0; k < n_mom; ++k)
                for (unsigned int j = 0; j < nS; ++j)
                  A.mom(k, j) += w * R[k] * chi[j];
            }

      // fine rule for the inflow data (sub-cells of at most pi/64 x 1/32 in
      // the searchlight case, the beam is pi/8 x 0.3 wide)
      if (optics.inflow || optics.mms || data.inflow_in_angular_cell(lo[0], hi[0], lo[1], hi[1]))
      {
        unsigned int n_sub = 1;
        if (data.test_case == ProblemData<dx>::Case::searchlight && !optics.inflow && !optics.mms)
          n_sub = std::min(32u, static_cast<unsigned int>(std::ceil(
                                  std::max(hphi / (numbers::PI / 64), hmu / (1.0 / 32)))));
        else if (optics.inflow_dphi > 0)
          n_sub = std::min(32u, static_cast<unsigned int>(std::ceil(hphi / optics.inflow_dphi)));
        fill(QIterated<2>(QGauss<1>(nqs), n_sub), A.fs, A.fw, A.fphi, A.fmu, A.fpsi);
      }
    }
  }


  // The union of the spatial factors of all elements, with all ancestors:
  // a tree per coarse spatial cell whose leaves refine every spatial factor.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::build_moment_mesh()
  {
    using CellX = hf::Cell<dx>;
    std::vector<CellX> mine;
    mine.reserve(forest->n_local());
    for (const auto &c : forest->local_cells())
      mine.push_back(ps.spatial_cell(c));
    std::sort(mine.begin(), mine.end());
    mine.erase(std::unique(mine.begin(), mine.end()), mine.end());

    // gather all spatial factors
    const unsigned int P = Utilities::MPI::n_mpi_processes(comm);
    int                bytes = mine.size() * sizeof(CellX);
    std::vector<int>   counts(P), displs(P, 0);
    MPI_Allgather(&bytes, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    for (unsigned int r = 1; r < P; ++r)
      displs[r] = displs[r - 1] + counts[r - 1];
    std::vector<CellX> all((displs.back() + counts.back()) / sizeof(CellX));
    MPI_Allgatherv(mine.data(), bytes, MPI_BYTE, all.data(), counts.data(), displs.data(), MPI_BYTE,
                   comm);

    // refined nodes: strict ancestors of the spatial factors
    std::vector<CellX> refined;
    for (const auto &k : all)
      for (CellX p = k; p.level > 0;)
      {
        p = p.parent();
        refined.push_back(p);
      }
    std::sort(refined.begin(), refined.end());
    refined.erase(std::unique(refined.begin(), refined.end()), refined.end());

    // depth-first from the roots, children in Morton order: sorted nodes
    mnodes.clear();
    mchildren.clear();
    mleaves.clear();
    std::function<int32_t(const CellX &)> visit = [&](const CellX &c) -> int32_t {
      const int32_t id = mnodes.size();
      mnodes.push_back(c);
      mchildren.emplace_back();
      mchildren[id].fill(-1);
      if (std::binary_search(refined.begin(), refined.end(), c))
        for (int ch = 0; ch < (1 << dx); ++ch)
        {
          const int32_t cid  = visit(c.child(ch));
          mchildren[id][ch] = cid;
        }
      else
        mleaves.push_back(id);
      return id;
    };
    for (int t = 0; t < int(coarse_space.n_cells(0)); ++t)
    {
      CellX root;
      root.tree = t;
      visit(root);
    }

    knode.resize(forest->n_local());
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const CellX k  = ps.spatial_cell(forest->local_cell(i));
      const auto  it = std::lower_bound(mnodes.begin(), mnodes.end(), k);
      Assert(it != mnodes.end() && *it == k, ExcInternalError());
      knode[i] = it - mnodes.begin();
    }

    // basis Q_mpx (mpx = the highest spatial degree): prolongation to the
    // children (values of the parent's basis at the child's nodes) and the
    // embedding of the lower degrees (values at the Q_mpx nodes)
    if (mpx != mpx_all)
    {
      mpx = mpx_all;
      mX  = std::make_unique<hf::TensorLagrange<dx>>(mpx);
      nXm = mX->n;
      for (int f = 0; f < 2 * dx; ++f)
        mxface[f] = mX->face_dofs(f);
      std::vector<double> v(nXm);
      for (unsigned int c = 0; c < (1u << dx); ++c)
      {
        prolong[c].reinit(nXm, nXm);
        for (unsigned int i = 0; i < nXm; ++i)
        {
          double xi[dx];
          mX->node(i, xi);
          for (int d = 0; d < dx; ++d)
            xi[d] = 0.5 * (xi[d] + ((c >> d) & 1));
          mX->values(xi, v.data());
          for (unsigned int j = 0; j < nXm; ++j)
            prolong[c](i, j) = v[j];
        }
      }
      xembed.assign(mpx, FullMatrix<double>());
      for (unsigned int p = 1; p < mpx; ++p)
      {
        const hf::TensorLagrange<dx> Xp(p);
        xembed[p].reinit(nXm, Xp.n);
        std::vector<double> w(Xp.n);
        for (unsigned int a = 0; a < nXm; ++a)
        {
          double xi[dx];
          mX->node(a, xi);
          Xp.values(xi, w.data());
          for (unsigned int b = 0; b < Xp.n; ++b)
            xembed[p](a, b) = w[b];
        }
      }
    }
    const unsigned int nX = nXm;

    // diffuse walls: slots of the node faces on them, face mass of the leaves,
    // angular weights of the local elements touching them
    mbslot.assign(mnodes.size(), std::array<int32_t, 2 * dx>());
    for (auto &a : mbslot)
      a.fill(-1);
    n_bslots = 0;
    dfaces.clear();
    for (size_t p = 0; p < mnodes.size(); ++p)
      for (int f = 0; f < 2 * dx; ++f)
      {
        const int t = ps.tree(mnodes[p].tree, 0, 0);
        if (mnodes[p].touches_root_face(f) && ps.connectivity->neighbor(t, f).tree < 0 &&
            (optics.diffuse(ps.connectivity->boundary_id(t, f)) || optics.brdf(ps.connectivity->boundary_id(t, f))))
          mbslot[p][f] = n_bslots++;
      }
    {
      const unsigned int nXf = mxface[0].size();
      bmass.assign(size_t(n_bslots) * nXf * nXf, 0.0);
      const unsigned int  nq1 = std::max(3u, mpx + 1);
      const QGauss<1>     g3(nq1);
      std::vector<double> v(nX);
      for (const int32_t p : mleaves)
        for (int f = 0; f < 2 * dx; ++f)
          if (mbslot[p][f] >= 0)
          {
            CellD c;
            c.tree  = ps.tree(mnodes[p].tree, 0, 0);
            c.level = mnodes[p].level;
            for (int d = 0; d < dx; ++d)
              c.x[d] = mnodes[p].x[d];
            const Geo g = geo(c);
            unsigned  nq = 1;
            for (int d = 0; d < dx - 1; ++d)
              nq *= nq1;
            for (unsigned int q = 0; q < nq; ++q)
            {
              double       xi[dx], w = 1;
              unsigned int r = q;
              for (int d = 0; d < dx; ++d)
                if (d == f / 2)
                  xi[d] = f & 1;
                else
                {
                  xi[d] = g3.point(r % nq1)[0];
                  w *= g3.weight(r % nq1);
                  r /= nq1;
                }
              Point<dx>     x;
              Tensor<2, dx> J;
              map(g, xi, x, J);
              const Tensor<2, dx> cof = cofactor(J);
              Tensor<1, dx>       Nv;
              for (int a = 0; a < dx; ++a)
                Nv[a] = cof[a][f / 2];
              mX->values(xi, v.data());
              double *M = &bmass[size_t(mbslot[p][f]) * nXf * nXf];
              for (unsigned int a = 0; a < nXf; ++a)
                for (unsigned int b = 0; b < nXf; ++b)
                  M[a * nXf + b] += w * Nv.norm() * v[mxface[f][a]] * v[mxface[f][b]];
            }
          }
      for (int32_t i = 0; i < forest->n_local(); ++i)
        for (int f = 0; f < 2 * dx; ++f)
          if (mbslot[knode[i]][f] >= 0 &&
              optics.diffuse(ps.connectivity->boundary_id(forest->local_cell(i).tree, f)))
          {
            const CellD &      c  = forest->local_cell(i);
            const AngularData &AD = ang[ang_of[i]];
            const unsigned int nS = AD.nS, nqs = efe(i).nqs;
            std::vector<double> psi(nS);
            DiffuseFace        df;
            df.cell = i;
            df.f    = f;
            df.slot = mbslot[knode[i]][f];
            df.rho  = optics.walls.at(ps.connectivity->boundary_id(c.tree, f)).rho_d;
            df.wout.assign(nS, 0.0);
            df.win.assign(nS, 0.0);
            double xi[dx];
            for (int d = 0; d < dx; ++d)
              xi[d] = 0.5;
            xi[f / 2] = f & 1;
            Point<dx>     x;
            Tensor<2, dx> J;
            map(geo(c), xi, x, J);
            const Tensor<2, dx> cof = cofactor(J);
            Tensor<1, 3>        nn;
            for (int a = 0; a < dx; ++a)
              nn[a] = ((f & 1) ? 1.0 : -1.0) * cof[a][f / 2];
            nn /= nn.norm();
            const double hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
            // incoming: the rule of the boundary terms of the matrix (Gauss
            // with nqs points in phi and mu), so that I = 1 is reproduced;
            // outgoing: accurately (composite Gauss in phi and theta, where
            // sqrt(1 - mu^2) = sin theta is smooth), so that its hemispherical
            // sum is pi
            const QGauss<2> q3(nqs);
            for (unsigned int q = 0; q < q3.size(); ++q)
            {
              const double sn = dir3(AD.lo[0] + hphi * q3.point(q)[0], AD.lo[1] + hmu * q3.point(q)[1]) * nn;
              const double xs[2] = {q3.point(q)[0], q3.point(q)[1]};
              AD.S->values(xs, psi.data());
              for (unsigned int j = 0; j < nS; ++j)
                df.win[j] += q3.weight(q) * hphi * hmu * psi[j] * std::max(0.0, -sn);
            }
            const QIterated<1> g5(QGauss<1>(6), 4);
            const double       th_lo = std::acos(std::min(1.0, AD.hi[1])), th_hi = std::acos(std::max(-1.0, AD.lo[1]));
            for (unsigned int a = 0; a < g5.size(); ++a)
              for (unsigned int b = 0; b < g5.size(); ++b)
              {
                const double phi = AD.lo[0] + hphi * g5.point(a)[0];
                const double th  = th_lo + (th_hi - th_lo) * g5.point(b)[0];
                const double mu  = std::cos(th);
                const double w   = g5.weight(a) * hphi * g5.weight(b) * (th_hi - th_lo) * std::sin(th);
                const double sn  = dir3(phi, mu) * nn;
                if (sn <= 0)
                  continue;
                const double xs[2] = {(phi - AD.lo[0]) / hphi, (mu - AD.lo[1]) / hmu};
                AD.S->values(xs, psi.data());
                for (unsigned int j = 0; j < nS; ++j)
                  df.wout[j] += w * psi[j] * sn;
              }
            dfaces.push_back(df);
          }
    }

    // physical mass matrices of the leaves
    mmass.assign(mleaves.size() * nX * nX, 0.0);
    const QGauss<dx>    q(std::max(3u, mpx + 2));
    std::vector<double> v(nX);
    for (size_t l = 0; l < mleaves.size(); ++l)
    {
      CellD c;
      c.tree  = ps.tree(mnodes[mleaves[l]].tree, 0, 0);
      c.level = mnodes[mleaves[l]].level;
      for (int d = 0; d < dx; ++d)
        c.x[d] = mnodes[mleaves[l]].x[d];
      const Geo g = geo(c);
      for (unsigned int k = 0; k < q.size(); ++k)
      {
        double xi[dx];
        for (int d = 0; d < dx; ++d)
          xi[d] = q.point(k)[d];
        Point<dx>     x;
        Tensor<2, dx> J;
        map(g, xi, x, J);
        mX->values(xi, v.data());
        const double JxW = determinant(J) * q.weight(k) * rad(x);
        for (unsigned int i = 0; i < nX; ++i)
          for (unsigned int j = 0; j < nX; ++j)
            mmass[(l * nX + i) * nX + j] += JxW * v[i] * v[j];
      }
    }
  }


  template <int dx, int ds, int dn>
  int Problem<dx, ds, dn>::face_kind(const CellD &c, const int f, int &bid) const
  {
    bid = -1;
    if (!c.touches_root_face(f))
      return 0;
    const auto &tf = ps.connectivity->neighbor(c.tree, f);
    if (tf.tree < 0)
    {
      bid = ps.connectivity->boundary_id(c.tree, f);
      return optics.reflecting(bid) ? 1 : 0;
    }
    if (!optics.fresnel_interfaces || !optics.n)
      return 0;
    const unsigned int mc = tree_material[ps.tree_x(c.tree)], mj = tree_material[ps.tree_x(tf.tree)];
    if (mc == mj)
      return 0;
    double xi[dx];
    for (int d = 0; d < dx; ++d)
      xi[d] = 0.5;
    xi[f / 2] = f & 1;
    Point<dx>     x;
    Tensor<2, dx> J;
    map(geo(c), xi, x, J);
    return std::abs(optics.n(x, mc) - optics.n(x, mj)) > 1e-12 ? 2 : 0;
  }


  // Target directions of the inflow direction s = s(phi, mu) at the point x
  // (reference coordinates xi of c) of face f, outward unit normal nn:
  //  wall:      rho I(x, s_r), rho = rho_s or Fresnel towards n_ext, plus the
  //             transmitted exterior intensity (returned in ext)
  //  interface: rho_k I_k(x, s_r) + tau_j (n_k / n_j)^2 I_j(x, s_i)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::face_couplings(const CellD &c, const int f, const int kind, const int bid,
                                       const std::array<double, D> &xi, const Point<dx> &x,
                                       const Tensor<1, 3> &nn, const double phi, const double mu,
                                       std::vector<Coupling> &out, double &ext) const
  {
    const auto add = [&](const bool across, const Tensor<1, 3> &st, const double coef) {
      if (coef == 0.0)
        return;
      Coupling cp;
      cp.coef = coef;
      angles3(st, cp.phi, cp.mu);
      // angular tree (brick) and position in it
      double   e[2];
      int      ia[2];
      for (int d = 0; d < 2; ++d)
      {
        const double w = (ps.ang_hi[d] - ps.ang_lo[d]) / ps.n_ang[d];
        e[d]           = ((d == 0 ? cp.phi : cp.mu) - ps.ang_lo[d]) / w;
        ia[d]          = std::min(std::max(int(std::floor(e[d])), 0), ps.n_ang[d] - 1);
        e[d] -= ia[d];
      }
      const int tb = ia[0] + ps.n_ang[0] * ia[1];
      int       tx = ps.tree_x(c.tree);
      cp.fcol      = f;
      for (int d = 0; d < dx; ++d)
        cp.X[d] = c.x[d] + xi[d] * double(c.length());
      if (across)
      {
        const auto &tf = ps.connectivity->neighbor(c.tree, f);
        const auto  T  = tf.affine(f);
        const auto  Y  = cp.X;
        for (int d = 0; d < dx; ++d)
          cp.X[T.perm[d]] = T.a[d] * Y[d] + double(T.b[d]);
        tx      = ps.tree_x(tf.tree);
        cp.fcol = tf.face;
      }
      cp.X[dx]     = e[0] * hf::root_len;
      cp.X[dx + 1] = e[1] * hf::root_len;
      if constexpr (dn >= 1) // the frequency coordinate of the point: the
        cp.X[dx + ds] = c.x[dx + ds] + xi[dx + ds] * double(c.length());
      const int tn = ps.tree_n(c.tree);
      cp.point.level = hf::max_level;
      cp.point.tree  = ps.tree(tx, tb, tn);
      for (int d = 0; d < D; ++d)
        cp.point.x[d] = int32_t(std::min<double>(std::max(std::floor(cp.X[d]), 0.0), hf::root_len - 1.0));
      out.push_back(cp);
    };
    const Tensor<1, 3> s   = dir3(phi, mu);
    const double       cth = -(s * nn);
    const double       nc  = optics.index(x, tree_material[ps.tree_x(c.tree)]);
    if (kind == 1)
    {
      const auto &W = optics.walls.at(bid);
      add(false, reflect(s, nn), W.fresnel ? fresnel_reflectance(cth, nc, W.n_ext) : W.rho_s);
      Tensor<1, 3> si;
      if (W.fresnel && W.I_ext != 0.0 && incident_direction(s, nn, nc, W.n_ext, si))
        ext += (1.0 - fresnel_reflectance(-(si * nn), W.n_ext, nc)) * std::pow(nc / W.n_ext, 2) * W.I_ext;
      return;
    }
    const auto & tf = ps.connectivity->neighbor(c.tree, f);
    const double nj = optics.index(x, tree_material[ps.tree_x(tf.tree)]);
    add(false, reflect(s, nn), fresnel_reflectance(cth, nc, nj));
    Tensor<1, 3> si;
    if (incident_direction(s, nn, nc, nj, si))
      add(true, si, (1.0 - fresnel_reflectance(-(si * nn), nj, nc)) * std::pow(nc / nj, 2));
  }


  // The inflow quadrature points of face f of element i with their
  // couplings: fn(xi, x, weight = -(s.n) dA dOmega, phi, mu, couplings, ext).
  // Rules finer than on plain faces (the targets change leaf within the face).
  template <int dx, int ds, int dn>
  template <typename F>
  void Problem<dx, ds, dn>::for_each_coupling_point(const int32_t i, const int f, const int kind, const int bid,
                                                F &&fn) const
  {
    const CellD &      c   = forest->local_cell(i);
    const Geo          g   = geo(c);
    const AngularData &AD  = ang[ang_of[i]];
    const int          nrm = f / 2;
    const double       sign = (f & 1) ? 1.0 : -1.0;
    const double       hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
    // the measure of the frequency factor (the physical width of its box;
    // 1 without a frequency axis): the couplings do not move the frequency,
    // so the whole weight of the face carries it
    const double       dnu  = ps.nu_width(c);
    // the targets may have higher degrees: the rule of the highest one
    const QIterated<1> qx1(QGauss<1>(coupling_nqx(efe(i))), 2), qa1(QGauss<1>(coupling_nqs(efe(i))), 2);
    // the frequency axis has its own rule (as on the plain faces): the angular
    // rule would refine the coupling points twelvefold without refining the
    // target (the frequency factor does not move the direction)
    const QGauss<1> qn(prm.pn + 1);
    // the pieces of the frequency interval of the leaf (the coefficients
    // depend on the frequency): the frequency axis of the coupling points
    // follows them
    std::vector<NuSegment> segs;
    if (nu_aware())
      nu_segments(c, segs);
    std::array<int, D> axes;
    int                ntan = 0;
    unsigned int       nq   = 1;
    for (int d = 0; d < D; ++d)
      if (d != nrm && (segs.empty() || d < dx + ds))
      {
        axes[ntan++] = d;
        nq *= d < dx ? qx1.size() : (d < dx + ds ? qa1.size() : qn.size());
      }
    std::vector<Coupling> cps;
    // the point xi with the weight w (without the frequency factor) and the
    // measure of the frequency factor wnu
    const auto point = [&](std::array<double, D> &xi, const double w, const double wnu) {
      Point<dx>     x;
      Tensor<2, dx> J;
      map(g, xi.data(), x, J);
      const Tensor<2, dx> cof = cofactor(J);
      Tensor<1, dx>       N;
      for (int a = 0; a < dx; ++a)
        N[a] = sign * cof[a][nrm];
      const double phi = AD.lo[0] + hphi * xi[dx];
      const double mu  = AD.lo[1] + hmu * xi[dx + 1];
      const double sn  = direction(phi, mu) * N;
      if (sn >= 0)
        return;
      Tensor<1, 3> nn;
      for (int a = 0; a < dx; ++a)
        nn[a] = N[a] / N.norm();
      cps.clear();
      double ext = 0;
      face_couplings(c, f, kind, bid, xi, x, nn, phi, mu, cps, ext);
      fn(xi, x, -sn * w * hphi * hmu * wnu, phi, mu, cps, ext);
    };
    for (unsigned int q = 0; q < nq; ++q)
    {
      std::array<double, D> xi;
      double                w = 1;
      unsigned int          r = q;
      xi[nrm]                 = f & 1;
      for (int k = 0; k < ntan; ++k)
      {
        const int            d    = axes[k];
        const Quadrature<1> &rule = d < dx ? static_cast<const Quadrature<1> &>(qx1)
                                   : (d < dx + ds ? static_cast<const Quadrature<1> &>(qa1)
                                                 : static_cast<const Quadrature<1> &>(qn));
        const unsigned       m    = r % rule.size();
        r /= rule.size();
        xi[d] = rule.point(m)[0];
        w *= rule.weight(m);
      }
      if (segs.empty())
      {
        // the frequency axis has its own rule (it is one of the axes above)
        point(xi, w, dnu);
        continue;
      }
      for (const NuSegment &sg : segs)
      {
        const double mu_sg = sg.width / (sg.hi - sg.lo);
        for (size_t m = 0; m < sg.pt.size(); ++m)
        {
          if constexpr (dn >= 1)
            xi[dx + ds] = sg.pt[m];
          point(xi, w, sg.wt[m] * mu_sg);
        }
      }
    }
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::assemble()
  {
    TimerOutput::Scope t(timer, "assemble");
    const int32_t      N = forest->n_local();
    diag_start.assign(N + 1, 0);
    for (int32_t i = 0; i < N; ++i)
      diag_start[i + 1] = diag_start[i] + int64_t(efe(i).n) * efe(i).n;
    diag.assign(diag_start[N], 0.0);
    piv.assign(layout.n_owned(), 0);
    row_start.assign(N + 1, 0);
    offs.clear();
    off_vals.clear();
    rhs = 0;

    // Gauss rules by number of points; spatial volume rules (px + 1 points
    // per axis) with the basis values and reference gradients, by px
    std::vector<QGauss<1>> gauss;
    for (unsigned int k = 0; k <= 2 * hf::TensorLagrange<dx>::max_p + 2; ++k)
      gauss.emplace_back(std::max(1u, k));
    struct VolumeRule
    {
      QGauss<dx>                              q;
      std::vector<std::vector<double>>        val;
      std::vector<std::vector<Tensor<1, dx>>> grad;
    };
    std::vector<std::unique_ptr<VolumeRule>> vrules;
    unsigned int                             mX_ = 1, mS_ = 1;
    for (const auto &E : fes)
      if (E)
      {
        mX_ = std::max(mX_, E->nX);
        mS_ = std::max(mS_, E->nS);
        if (vrules.size() <= E->px)
          vrules.resize(E->px + 1);
        if (vrules[E->px])
          continue;
        vrules[E->px] = std::make_unique<VolumeRule>(VolumeRule{QGauss<dx>(E->nqx), {}, {}});
        VolumeRule &V = *vrules[E->px];
        V.val.assign(V.q.size(), std::vector<double>(E->nX));
        V.grad.assign(V.q.size(), std::vector<Tensor<1, dx>>(E->nX));
        for (unsigned int q = 0; q < V.q.size(); ++q)
        {
          double xi[dx];
          for (int d = 0; d < dx; ++d)
            xi[d] = V.q.point(q)[d];
          E->fe.X.values(xi, V.val[q].data(), V.grad[q].data());
        }
      }
    unsigned int       mNN_ = 1;
    for (const auto &E : fes)
      if (E)
        mNN_ = std::max(mNN_, E->nN);
    const unsigned int mN_ = mX_ * mS_ * mNN_;
    const QIterated<1>     qt_fine(QGauss<1>(3), 4);
    const QGauss<1>        qn(prm.pn + 1); // the rule of the frequency factor
    const double           beta = data.beta;
    const bool             searchlight = data.test_case == ProblemData<dx>::Case::searchlight;
    std::vector<double>    vx(mX_), vs(mS_), vxg(mX_), vsg(mS_), vc(mN_), vg(mN_);
    std::vector<double>    vn(mNN_, 1.0), vng(mNN_, 1.0); // the frequency basis
    std::vector<Tensor<1, dx>> gx(mX_);
    std::vector<double>    G(mX_ * mX_), A(size_t(mN_) * mN_);
    std::vector<hf::FaceNeighbor<D>> nbs;
    std::vector<double>              B;
    const auto nb_fe = [&](const hf::FaceNeighbor<D> &nb) -> const ElementFE & {
      return nb.ghost ? *fes[gcode[nb.index]] : efe(nb.index);
    };

    for (int32_t i = 0; i < N; ++i)
    {
      const CellD &      c  = forest->local_cell(i);
      const Geo          g  = geo(c);
      const AngularData &AD = ang[ang_of[i]];
      const ElementFE &  E  = efe(i);
      const unsigned int nX = E.nX, nS = E.nS, nN = E.nN, n = E.n;
      // the frequency factor: the physical width of the frequency box of the
      // element (the measure of the factor; 1 without a frequency axis)
      const double       dnu = ps.nu_width(c);
      // the pieces of the frequency interval of the element (the kinks of
      // the coefficients in the frequency) and their mass matrices: they
      // are used only when the coefficients depend on the frequency
      std::vector<NuSegment>              segs;
      std::vector<std::vector<double>>    seg_mass, seg_row;
      if (nu_aware())
      {
        nu_segments(c, segs);
        for (const auto &sg : segs)
        {
          seg_mass.emplace_back();
          seg_row.emplace_back();
          nu_segment_matrices(sg, seg_mass.back(), seg_row.back());
        }
      }
      const auto &       face_dofs = E.face_dofs;
      // the physical bounds of the frequency box of the element: the
      // frequency of a point of the element
      std::array<double, dn> nlo{}, nhi{};
      if constexpr (dn >= 1)
        ps.nu_box(c, nlo, nhi);
      const auto nu_of = [&](const double xin) -> double {
        if constexpr (dn >= 1)
          return std::exp(std::log(nlo[0]) + xin * (std::log(nhi[0]) - std::log(nlo[0])));
        else
          return 1.0;
      };
      const QGauss<dx> & qvol      = vrules[E.px]->q;
      const auto &       qx_val    = vrules[E.px]->val;
      const auto &       qx_grad   = vrules[E.px]->grad;
      std::fill(A.begin(), A.begin() + size_t(n) * n, 0.0);
      double *b = ldofs(rhs, i);

      // volume: (s . grad u + beta u) v and the volume source
      std::vector<Point<dx>>                  xq(qvol.size());
      std::vector<double>                     JxW(qvol.size());
      std::vector<std::vector<Tensor<1, dx>>> grad(qvol.size(), std::vector<Tensor<1, dx>>(nX));
      for (unsigned int q = 0; q < qvol.size(); ++q)
      {
        double xi[dx];
        for (int d = 0; d < dx; ++d)
          xi[d] = qvol.point(q)[d];
        Tensor<2, dx> J;
        map(g, xi, xq[q], J);
        JxW[q]                     = determinant(J) * qvol.weight(q);
        const Tensor<2, dx> JinvT = transpose(invert(J));
        for (unsigned int j = 0; j < nX; ++j)
          grad[q][j] = JinvT * qx_grad[q][j];
      }
      const unsigned int mat = tree_material[g.tree];
      // case=source: the box source integrated exactly over the part of an
      // axis-parallel element inside it (isotropic: the angular factor is
      // \int_S psi_j by the angular rule); pointwise otherwise
      std::vector<double> box_source;
      if (data.test_case == ProblemData<dx>::Case::source && !optics.source)
      {
        Point<dx> corners[1 << dx], lo, hi;
        for (int v = 0; v < (1 << dx); ++v)
        {
          double xi[dx];
          for (int d = 0; d < dx; ++d)
            xi[d] = (v >> d) & 1;
          Tensor<2, dx> J;
          map(g, xi, corners[v], J);
        }
        if (SpaceAngle::axis_parallel_box(corners, lo, hi))
        {
          std::vector<Point<dx>> xs;
          std::vector<double>    ws, vv(nX);
          data.source_quadrature(lo, hi, xs, ws);
          box_source.assign(nX, 0.0);
          for (unsigned int q = 0; q < xs.size(); ++q)
          {
            double xi[dx];
            for (int d = 0; d < dx; ++d)
              xi[d] = xs[q][d];
            E.fe.X.values(xi, vv.data());
            for (unsigned int ix = 0; ix < nX; ++ix)
              box_source[ix] += data.source_Q / (4 * numbers::PI) * ws[q] * vv[ix];
          }
        }
      }
      for (unsigned int a = 0; a < AD.w.size(); ++a)
      {
        const double *psi = &AD.psi[a * nS];
        if (!optics.graded && !data.axisym)
        {
          if (!segs.empty())
          {
            // the coefficients depend on the frequency: the element is
            // assembled piece by piece (the pieces of the frequency
            // interval of the leaf, between the kinks of the
            // coefficients). The measure of a piece is its physical width
            // in nu, the mass matrix its reference integral.
            for (size_t isg = 0; isg < segs.size(); ++isg)
            {
              const NuSegment &         sg    = segs[isg];
              const std::vector<double> &mass  = seg_mass[isg];
              const double               mu_sg = sg.width / (sg.hi - sg.lo);
              std::fill(G.begin(), G.end(), 0.0);
              for (unsigned int q = 0; q < qvol.size(); ++q)
              {
                const double bq = extinction_value(xq[q], AD.phi[a], AD.mu[a], sg.nu_mid, mat);
                for (unsigned int ix = 0; ix < nX; ++ix)
                {
                  const double vi = qx_val[q][ix] * JxW[q] * rad(xq[q]);
                  for (unsigned int jx = 0; jx < nX; ++jx)
                    G[ix * nX + jx] += vi * (AD.s[a] * grad[q][jx] + bq * qx_val[q][jx]);
                }
              }
              for (unsigned int ix = 0; ix < nX; ++ix)
                for (unsigned int is = 0; is < nS; ++is)
                  for (unsigned int jx = 0; jx < nX; ++jx)
                  {
                    const double gij = AD.w[a] * psi[is] * G[ix * nX + jx] * mu_sg;
                    for (unsigned int js = 0; js < nS; ++js)
                      for (unsigned int in = 0; in < nN; ++in)
                        for (unsigned int jn = 0; jn < nN; ++jn)
                          A[E.dof(ix, is, in) * n + E.dof(jx, js, jn)] += gij * psi[js] * mass[in * nN + jn];
                  }
            }
          }
          else
          {
            std::fill(G.begin(), G.end(), 0.0);
            for (unsigned int q = 0; q < qvol.size(); ++q)
            {
              const double bq = optics.extinction ? optics.extinction(xq[q], AD.phi[a], AD.mu[a], mat) : beta;
              for (unsigned int ix = 0; ix < nX; ++ix)
              {
                const double vi = qx_val[q][ix] * JxW[q] * rad(xq[q]);
                for (unsigned int jx = 0; jx < nX; ++jx)
                  G[ix * nX + jx] += vi * (AD.s[a] * grad[q][jx] + bq * qx_val[q][jx]);
              }
            }
            for (unsigned int ix = 0; ix < nX; ++ix)
              for (unsigned int is = 0; is < nS; ++is)
                for (unsigned int jx = 0; jx < nX; ++jx)
                {
                  const double gij = AD.w[a] * psi[is] * G[ix * nX + jx] * dnu;
                  for (unsigned int js = 0; js < nS; ++js)
                    for (unsigned int in = 0; in < nN; ++in)
                      for (unsigned int jn = 0; jn < nN; ++jn)
                        A[E.dof(ix, is, in) * n + E.dof(jx, js, jn)] += gij * psi[js] * nu_mass[in * nN + jn];
                }
          }
        }
        else
        {
          // graded index: + (dphi/ds d/dphi + dmu/ds d/dmu) u - 2 (g.s) u
          const double *dpsi = &AD.dpsi[a * nS * 2];
          for (unsigned int q = 0; q < qvol.size(); ++q)
          {
            Tensor<1, dx> gl;
            if (!data.axisym)
              gl = optics.grad_ln_n(xq[q], mat);
            double vphi, vmu;
            angular_velocity_at(gl, AD.phi[a], AD.mu[a], vphi, vmu);
            double react = beta - 2.0 * (gl * AD.s[a]);
            // axisymmetric: the extinction of the material grid (the coupling)
            if (data.axisym && optics.extinction)
              react = optics.extinction(xq[q], AD.phi[a], AD.mu[a], mat);
            double       ang_d[64];
            for (unsigned int js = 0; js < nS; ++js)
              ang_d[js] = vphi * dpsi[js * 2] + vmu * dpsi[js * 2 + 1];
            for (unsigned int ix = 0; ix < nX; ++ix)
              for (unsigned int is = 0; is < nS; ++is)
              {
                const double vi = qx_val[q][ix] * psi[is] * JxW[q] * AD.w[a];
                // the spatial and absorption terms carry the weight r, the
                // angular term -eta dI/dphi of the r-weighted equation does not
                const double vr = vi * rad(xq[q]);
                double *     Ar = &A[(ix * nS + is) * n];
                for (unsigned int jx = 0; jx < nX; ++jx)
                {
                  const double sp = AD.s[a] * grad[q][jx] + react * qx_val[q][jx];
                  for (unsigned int js = 0; js < nS; ++js)
                    Ar[jx * nS + js] += vr * sp * psi[js] + vi * qx_val[q][jx] * ang_d[js];
                }
              }
          }
        }
        if (!segs.empty())
        {
          // the source depends on the frequency: it is integrated piece by
          // piece (the pieces of the frequency interval of the leaf)
          for (size_t isg = 0; isg < segs.size(); ++isg)
          {
            const NuSegment &         sg    = segs[isg];
            const std::vector<double> &row   = seg_row[isg];
            const double               mu_sg = sg.width / (sg.hi - sg.lo);
            if (!box_source.empty())
              for (unsigned int ix = 0; ix < nX; ++ix)
                for (unsigned int is = 0; is < nS; ++is)
                  for (unsigned int in = 0; in < nN; ++in)
                    b[E.dof(ix, is, in)] += AD.w[a] * box_source[ix] * psi[is] * mu_sg * row[in];
            for (unsigned int q = 0; q < qvol.size() && box_source.empty(); ++q)
            {
              const double src = source_nu_value(xq[q], AD.phi[a], AD.mu[a], sg.nu_mid, mat);
              if (src != 0.0)
                for (unsigned int ix = 0; ix < nX; ++ix)
                  for (unsigned int is = 0; is < nS; ++is)
                    for (unsigned int in = 0; in < nN; ++in)
                      b[E.dof(ix, is, in)] +=
                        rad(xq[q]) * JxW[q] * AD.w[a] * src * qx_val[q][ix] * psi[is] * mu_sg * row[in];
            }
          }
        }
        else
        {
          if (!box_source.empty())
            for (unsigned int ix = 0; ix < nX; ++ix)
              for (unsigned int is = 0; is < nS; ++is)
                for (unsigned int in = 0; in < nN; ++in)
                  b[E.dof(ix, is, in)] += AD.w[a] * box_source[ix] * psi[is] * dnu * nu_row[in];
          for (unsigned int q = 0; q < qvol.size() && box_source.empty(); ++q)
          {
            const double src = source_value(xq[q], AD.phi[a], AD.mu[a], mat);
            if (src != 0.0)
              for (unsigned int ix = 0; ix < nX; ++ix)
                for (unsigned int is = 0; is < nS; ++is)
                  for (unsigned int in = 0; in < nN; ++in)
                    b[E.dof(ix, is, in)] +=
                      rad(xq[q]) * JxW[q] * AD.w[a] * src * qx_val[q][ix] * psi[is] * dnu * nu_row[in];
          }
        }
      }

      // inflow faces (s . n < 0) of the spatial faces: -(s.n) (u - u_ext) v
      for (int f = 0; f < 2 * dx; ++f)
      {
        int       bid;
        const int kind = face_kind(c, f, bid);
        if (kind > 0)
        {
          // reflecting wall / Fresnel interface: the diagonal term, the
          // couplings to the leaves of the target directions, and the data
          // (exterior radiation; for manufactured solutions the residual of
          // the exact solution)
          std::map<std::pair<int32_t, int>, std::vector<double>> blocks;
          for_each_coupling_point(
            i, f, kind, bid,
            [&](const std::array<double, D> &xi, const Point<dx> &x, const double ww, const double phi,
                const double mu, const std::vector<Coupling> &cps, const double ext) {
              E.fe.X.values(xi.data(), vx.data());
              E.fe.S.values(xi.data() + dx, vs.data());
              if constexpr (dn >= 1)
                E.fe.N.values(xi.data() + dx + ds, vn.data());
              for (unsigned int ix = 0; ix < nX; ++ix)
                for (unsigned int is = 0; is < nS; ++is)
                  for (unsigned int in = 0; in < nN; ++in)
                    vc[E.dof(ix, is, in)] = vx[ix] * vs[is] * vn[in];
              const auto &rows = face_dofs[f];
              for (const unsigned int a : rows)
                for (const unsigned int bb : rows)
                  A[a * n + bb] += ww * vc[a] * vc[bb];
              double gdata = 0;
              double nu_pt = 1.0;
              if constexpr (dn >= 1)
                nu_pt = nu_of(xi[dx + ds]);
              if (optics.mms)
                gdata = optics.exact_nu ? optics.exact_nu(x, phi, mu, nu_pt) : optics.exact(x, phi, mu);
              else
                gdata = ext + (kind == 1 ? inflow_nu_value(x, phi, mu, nu_pt, bid) : 0.0);
              for (const auto &cp : cps)
              {
                const hf::LeafRef L = forest->find_leaf(cp.point);
                AssertThrow(L.index >= 0, ExcMessage("coupling target not in the ghost layer"));
                const CellD &    gc = forest->cell(L);
                const ElementFE &Eg = L.ghost ? *fes[gcode[L.index]] : efe(L.index);
                double           xg[D];
                for (int d = 0; d < D; ++d)
                  xg[d] = (cp.X[d] - gc.x[d]) / double(gc.length());
                Eg.fe.X.values(xg, vxg.data());
                Eg.fe.S.values(xg + dx, vsg.data());
                if constexpr (dn >= 1)
                  Eg.fe.N.values(xg + dx + ds, vng.data());
                const auto &cols = Eg.face_dofs[cp.fcol];
                if (optics.mms)
                  gdata -= cp.coef * (optics.exact_nu ? optics.exact_nu(x, cp.phi, cp.mu, nu_pt)
                                                       : optics.exact(x, cp.phi, cp.mu));
                if (!L.ghost && L.index == i) // the reflected direction lies in the element itself
                {
                  for (const unsigned int a : rows)
                    for (const unsigned int jb : cols)
                    {
                      unsigned int jx, js, jn;
                      Eg.split(jb, jx, js, jn);
                      A[a * n + jb] -= ww * cp.coef * vc[a] * vxg[jx] * vsg[js] * vng[jn];
                    }
                  continue;
                }
                auto &Bk = blocks[{L.ghost ? -L.index - 1 : L.index, cp.fcol}];
                Bk.resize(rows.size() * cols.size(), 0.0);
                for (unsigned int ia = 0; ia < rows.size(); ++ia)
                {
                  const double va = ww * cp.coef * vc[rows[ia]];
                  for (unsigned int jb = 0; jb < cols.size(); ++jb)
                  {
                    unsigned int jx, js, jn;
                    Eg.split(cols[jb], jx, js, jn);
                    Bk[ia * cols.size() + jb] -= va * vxg[jx] * vsg[js] * vng[jn];
                  }
                }
              }
              if (gdata != 0.0)
                for (const unsigned int a : rows)
                  b[a] += ww * gdata * vc[a];
            });
          for (const auto &kv : blocks)
          {
            offs.push_back({kv.first.first, int8_t(f), int8_t(kv.first.second), int64_t(off_vals.size())});
            off_vals.insert(off_vals.end(), kv.second.begin(), kv.second.end());
          }
          continue;
        }
        forest->face_neighbors(i, f, nbs);
        const int    nrm  = f / 2;
        const double sign = (f & 1) ? 1.0 : -1.0;
        // one piece per neighbour; at the boundary the whole face
        const size_t n_pieces = nbs.empty() ? 1 : nbs.size();
        for (size_t p = 0; p < n_pieces; ++p)
        {
          std::array<double, D> lo, hi;
          if (nbs.empty())
            for (int d = 0; d < D; ++d)
            {
              lo[d] = d == nrm ? (f & 1) : 0.0;
              hi[d] = d == nrm ? (f & 1) : 1.0;
            }
          else
          {
            lo = nbs[p].lo;
            hi = nbs[p].hi;
          }
          const int        nfc = nbs.empty() ? 0 : nbs[p].face;
          const ElementFE &En  = nbs.empty() ? E : nb_fe(nbs[p]);
          B.assign(face_dofs[f].size() * En.face_dofs[nfc].size(), 0.0);
          bool any = false;
          // tensor rule: tangential x axes (qt), angular axes (qs), frequency
          // axes (qn); the higher degree of the two sides
          const QGauss<1> &qt = gauss[std::max(E.px, En.px) + 1], &qs = gauss[std::max(E.ps, En.ps) + 2];
          int          ntan = 0;
          unsigned int nq   = 1;
          std::array<int, D> axes;
          for (int d = 0; d < D; ++d)
            if (d != nrm)
            {
              axes[ntan++] = d;
              nq *= d < dx ? qt.size() : (d < dx + ds ? qs.size() : qn.size());
            }
          for (unsigned int q = 0; q < nq; ++q)
          {
            std::array<double, D> xi;
            double                w = 1;
            unsigned int          r = q;
            xi[nrm]                 = f & 1;
            for (int k = 0; k < ntan; ++k)
            {
              const int        d    = axes[k];
              const QGauss<1> &rule = d < dx ? qt : (d < dx + ds ? qs : qn);
              const unsigned   m    = r % rule.size();
              r /= rule.size();
              xi[d] = lo[d] + (hi[d] - lo[d]) * rule.point(m)[0];
              // the measure of the frequency factor is the physical width of
              // its box (the reference width of the axis is 1)
              w *= rule.weight(m) * (d < dx + ds ? (hi[d] - lo[d]) : dnu);
            }
            Point<dx>     x;
            Tensor<2, dx> J;
            map(g, xi.data(), x, J);
            const Tensor<2, dx> cof = cofactor(J);
            Tensor<1, dx>       N;
            for (int a = 0; a < dx; ++a)
              N[a] = sign * cof[a][nrm];
            const double phi = AD.lo[0] + (AD.hi[0] - AD.lo[0]) * xi[dx];
            const double mu  = AD.lo[1] + (AD.hi[1] - AD.lo[1]) * xi[dx + 1];
            const double sn  = direction(phi, mu) * N;
            if (sn >= 0)
              continue;
            const double ww = -sn * w * rad(x) * (AD.hi[0] - AD.lo[0]) * (AD.hi[1] - AD.lo[1]);
            E.fe.X.values(xi.data(), vx.data());
            E.fe.S.values(xi.data() + dx, vs.data());
            if constexpr (dn >= 1)
              E.fe.N.values(xi.data() + dx + ds, vn.data());
            for (unsigned int ix = 0; ix < nX; ++ix)
              for (unsigned int is = 0; is < nS; ++is)
                for (unsigned int in = 0; in < nN; ++in)
                  vc[E.dof(ix, is, in)] = vx[ix] * vs[is] * vn[in];
            for (const unsigned int a : face_dofs[f])
              for (const unsigned int bb : face_dofs[f])
                A[a * n + bb] += ww * vc[a] * vc[bb];
            if (!nbs.empty())
            {
              const auto xn = nbs[p].map(xi);
              En.fe.X.values(xn.data(), vxg.data());
              En.fe.S.values(xn.data() + dx, vsg.data());
              if constexpr (dn >= 1)
                En.fe.N.values(xn.data() + dx + ds, vng.data());
              const auto &cols = En.face_dofs[nfc];
              for (unsigned int ia = 0; ia < face_dofs[f].size(); ++ia)
              {
                const double va = ww * vc[face_dofs[f][ia]];
                for (unsigned int jb = 0; jb < cols.size(); ++jb)
                {
                  unsigned int jx, js, jn;
                  En.split(cols[jb], jx, js, jn);
                  B[ia * cols.size() + jb] -= va * vxg[jx] * vsg[js] * vng[jn];
                }
              }
              any = true;
            }
          }
          if (any)
          {
            offs.push_back({nbs[p].ghost ? -nbs[p].index - 1 : nbs[p].index, int8_t(f), int8_t(nfc),
                            int64_t(off_vals.size())});
            off_vals.insert(off_vals.end(), B.begin(), B.end());
          }
        }

        // inflow data on boundary faces, with fine rules where needed
        if (!nbs.empty() || AD.fw.empty())
          continue;
        bid = ps.connectivity->boundary_id(c.tree, f);
        if (!optics.inflow && !optics.mms && !data.inflow_on_boundary(bid))
          continue;
        const Quadrature<1> &qx1 = searchlight ? static_cast<const Quadrature<1> &>(qt_fine) :
                                                 static_cast<const Quadrature<1> &>(gauss[E.nqx]);
        unsigned int nqx = 1;
        for (int d = 0; d < dx - 1; ++d)
          nqx *= qx1.size();
        // the frequency direction of the face: no flux across it, but the
        // measure of the face carries the width of the frequency box
        unsigned int nqn = 1;
        if constexpr (dn >= 1)
          nqn = qn.size();
        nqx *= nqn;
        if (!segs.empty())
        {
          // the inflow data depends on the frequency: it is evaluated piece
          // by piece (the pieces of the frequency interval of the leaf)
          unsigned int nqs = 1;
          for (int d = 0; d < dx - 1; ++d)
            nqs *= qx1.size();
          for (unsigned int q = 0; q < nqs; ++q)
          {
            double       xi[D];
            double       w = 1;
            unsigned int r = q;
            for (int d = 0; d < dx; ++d)
              if (d == nrm)
                xi[d] = f & 1;
              else
              {
                const unsigned m = r % qx1.size();
                r /= qx1.size();
                xi[d] = qx1.point(m)[0];
                w *= qx1.weight(m);
              }
            for (const NuSegment &sg : segs)
            {
              const double mu_sg = sg.width / (sg.hi - sg.lo);
              for (size_t m = 0; m < sg.pt.size(); ++m)
              {
                if constexpr (dn >= 1)
                  xi[dx + ds] = sg.pt[m];
                const double wn = w * (sg.wt[m] * mu_sg);
                Point<dx>     x;
                Tensor<2, dx> J;
                map(g, xi, x, J);
                const Tensor<2, dx> cof = cofactor(J);
                Tensor<1, dx>       N;
                for (int a = 0; a < dx; ++a)
                  N[a] = sign * cof[a][nrm];
                E.fe.X.values(xi, vx.data());
                E.fe.N.values(xi + dx + ds, vn.data());
                for (unsigned int a = 0; a < AD.fw.size(); ++a)
                {
                  const double sn = AD.fs[a] * N;
                  if (sn >= 0)
                    continue;
                  const double gval = inflow_nu_value(x, AD.fphi[a], AD.fmu[a], sg.nu[m], bid);
                  if (gval == 0.0)
                    continue;
                  const double  ww  = -sn * gval * rad(x) * wn * AD.fw[a];
                  const double *psi = &AD.fpsi[a * nS];
                  for (unsigned int ix = 0; ix < nX; ++ix)
                    for (unsigned int is = 0; is < nS; ++is)
                      for (unsigned int in = 0; in < nN; ++in)
                        b[E.dof(ix, is, in)] += ww * vx[ix] * psi[is] * vn[in];
                }
              }
            }
          }
          continue;
        }
        for (unsigned int q = 0; q < nqx; ++q)
        {
          double       xi[D];
          double       w = 1;
          unsigned int r = q;
          for (int d = 0; d < dx; ++d)
            if (d == nrm)
              xi[d] = f & 1;
            else
            {
              const unsigned m = r % qx1.size();
              r /= qx1.size();
              xi[d] = qx1.point(m)[0];
              w *= qx1.weight(m);
            }
          if constexpr (dn >= 1)
            {
              const unsigned m = r % qn.size();
              r /= qn.size();
              xi[dx + ds] = qn.point(m)[0];
              w *= qn.weight(m) * dnu;
            }
          Point<dx>     x;
          Tensor<2, dx> J;
          map(g, xi, x, J);
          const Tensor<2, dx> cof = cofactor(J);
          Tensor<1, dx>       N;
          for (int a = 0; a < dx; ++a)
            N[a] = sign * cof[a][nrm];
          E.fe.X.values(xi, vx.data());
          if constexpr (dn >= 1)
            E.fe.N.values(xi + dx + ds, vn.data());
          for (unsigned int a = 0; a < AD.fw.size(); ++a)
          {
            const double sn = AD.fs[a] * N;
            if (sn >= 0)
              continue;
            const double gval = inflow_value(x, AD.fphi[a], AD.fmu[a], bid);
            if (gval == 0.0)
              continue;
            const double  ww  = -sn * gval * rad(x) * w * AD.fw[a];
            const double *psi = &AD.fpsi[a * nS];
            for (unsigned int ix = 0; ix < nX; ++ix)
              for (unsigned int is = 0; is < nS; ++is)
                for (unsigned int in = 0; in < nN; ++in)
                  b[E.dof(ix, is, in)] += ww * vx[ix] * psi[is] * vn[in];
          }
        }
      }

      // graded index: upwind flux on the angular faces, inflow where the
      // angular velocity (dphi/ds, dmu/ds) points into the element; the sign
      // is taken per quadrature point (it changes within a face). The
      // frequency faces (dn >= 1) carry no flux and no inflow data: they are
      // not part of the loop.
      if (optics.graded || data.axisym)
        for (int f = 2 * dx; f < 2 * dx + 2 * ds; ++f)
        {
          forest->face_neighbors(i, f, nbs); // empty at mu = mu_min, 1: no flux there
          const int    a_n  = f / 2 - dx;   // 0: face phi = const, 1: mu = const
          const int    a_t  = 1 - a_n;      // tangential angular axis
          const double sign = (f & 1) ? 1.0 : -1.0;
          const double hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
          for (const auto &nb : nbs)
          {
            const ElementFE &Enb = nb_fe(nb);
            const double     tlo = nb.lo[dx + a_t], thi = nb.hi[dx + a_t];
            // tangential rule; in theta where a phi-face reaches a pole
            std::vector<double> tp, tw; // reference coordinate, weight in physical units
            const QGauss<1> &   g3 = gauss[std::max(E.ps, Enb.ps) + 2];
            const double        mu_lo = AD.lo[1] + hmu * tlo, mu_hi = AD.lo[1] + hmu * thi;
            if (a_t == 1 && (mu_hi >= 1.0 - 1e-12 || mu_lo <= -1.0 + 1e-12))
            {
              const double th_lo = std::acos(std::min(1.0, mu_hi)), th_hi = std::acos(std::max(-1.0, mu_lo));
              for (unsigned int k = 0; k < g3.size(); ++k)
              {
                const double th = th_lo + (th_hi - th_lo) * g3.point(k)[0];
                tp.push_back((std::cos(th) - AD.lo[1]) / hmu);
                tw.push_back(g3.weight(k) * (th_hi - th_lo) * std::sin(th));
              }
            }
            else
              for (unsigned int k = 0; k < g3.size(); ++k)
              {
                tp.push_back(tlo + (thi - tlo) * g3.point(k)[0]);
                tw.push_back(g3.weight(k) * (thi - tlo) * (a_t == 0 ? hphi : hmu));
              }
            B.assign(face_dofs[f].size() * Enb.face_dofs[nb.face].size(), 0.0);
            bool any = false;
            // spatial points: the part of K next to the neighbour (a finer
            // neighbour covers only a sub-box of K), with the rule of the
            // higher spatial degree; the volume points if that is all of K
            bool full = Enb.px <= E.px;
            for (int d = 0; d < dx; ++d)
              full = full && nb.lo[d] == 0.0 && nb.hi[d] == 1.0;
            std::vector<std::array<double, dx>> sxi;
            std::vector<Point<dx>>              sx;
            std::vector<double>                 sJxW;
            std::vector<std::vector<double>>    sval;
            if (!full)
            {
              const QGauss<dx> qsub(std::max(E.px, Enb.px) + 1);
              for (unsigned int q = 0; q < qsub.size(); ++q)
              {
                std::array<double, dx> xs;
                double                 w = qsub.weight(q);
                for (int d = 0; d < dx; ++d)
                {
                  xs[d] = nb.lo[d] + (nb.hi[d] - nb.lo[d]) * qsub.point(q)[d];
                  w *= nb.hi[d] - nb.lo[d];
                }
                Point<dx>     x;
                Tensor<2, dx> J;
                map(g, xs.data(), x, J);
                sxi.push_back(xs);
                sx.push_back(x);
                sJxW.push_back(determinant(J) * w);
                sval.emplace_back(nX);
                E.fe.X.values(xs.data(), sval.back().data());
              }
            }
            const unsigned int n_sp = full ? qvol.size() : sx.size();
            for (unsigned int q = 0; q < n_sp; ++q)
            {
              Tensor<1, dx> gl;
              if (!data.axisym)
                gl = optics.grad_ln_n(full ? xq[q] : sx[q], mat);
              const double        JxWq = full ? JxW[q] : sJxW[q];
              const auto &        valq = full ? qx_val[q] : sval[q];
              for (unsigned int k = 0; k < tp.size(); ++k)
              {
                std::array<double, D> xi;
                for (int d = 0; d < dx; ++d)
                  xi[d] = full ? qvol.point(q)[d] : sxi[q][d];
                xi[dx + a_n] = f & 1;
                xi[dx + a_t] = tp[k];
                const double phi = AD.lo[0] + hphi * xi[dx], mu = AD.lo[1] + hmu * xi[dx + 1];
                double       vphi, vmu;
                angular_velocity_at(gl, phi, mu, vphi, vmu);
                const double vn = sign * (a_n == 0 ? vphi : vmu);
                if (vn >= 0)
                  continue;
                const double ww = -vn * JxWq * tw[k];
                E.fe.S.values(xi.data() + dx, vs.data());
                for (unsigned int ix = 0; ix < nX; ++ix)
                  for (unsigned int is = 0; is < nS; ++is)
                    vc[ix * nS + is] = valq[ix] * vs[is];
                for (const unsigned int a : face_dofs[f])
                  for (const unsigned int bb : face_dofs[f])
                    A[a * n + bb] += ww * vc[a] * vc[bb];
                const auto xn = nb.map(xi);
                Enb.fe.X.values(xn.data(), vxg.data());
                Enb.fe.S.values(xn.data() + dx, vsg.data());
                const auto &cols = Enb.face_dofs[nb.face];
                for (unsigned int ia = 0; ia < face_dofs[f].size(); ++ia)
                {
                  const double va = ww * vc[face_dofs[f][ia]];
                  for (unsigned int jb = 0; jb < cols.size(); ++jb)
                    B[ia * cols.size() + jb] -= va * vxg[cols[jb] / Enb.nS] * vsg[cols[jb] % Enb.nS];
                }
                any = true;
              }
            }
            if (any)
            {
              if (!nb.ghost && nb.index == i) // periodic phi with a single angular cell
              {
                for (unsigned int ia = 0; ia < face_dofs[f].size(); ++ia)
                  for (unsigned int jb = 0; jb < face_dofs[nb.face].size(); ++jb)
                    A[face_dofs[f][ia] * n + face_dofs[nb.face][jb]] += B[ia * face_dofs[nb.face].size() + jb];
                continue;
              }
              offs.push_back({nb.ghost ? -nb.index - 1 : nb.index, int8_t(f), int8_t(nb.face),
                              int64_t(off_vals.size())});
              off_vals.insert(off_vals.end(), B.begin(), B.end());
            }
          }
        }

      std::copy(A.begin(), A.begin() + size_t(n) * n, diag.begin() + diag_start[i]);
      lu_factor(&diag[diag_start[i]], &piv[layout.local_start[i]], n);
      row_start[i + 1] = offs.size();
    }
    t.stop();
    build_sweep_order();
  }


  // Flow order of the local elements: topological order of the inflow
  // couplings (Kahn); cycles (faces where s.n changes sign within S on
  // distorted meshes) are broken at the waiting element of smallest
  // priority = mean direction . centre.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::build_sweep_order()
  {
    TimerOutput::Scope   t(timer, "sweep schedule");
    const int32_t        N = forest->n_local();
    std::vector<int32_t> indeg(N, 0), out_start(N + 1, 0), out;
    for (int32_t i = 0; i < N; ++i)
      for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
        if (offs[k].col >= 0 && offs[k].col != i)
        {
          ++indeg[i];
          ++out_start[offs[k].col + 1];
        }
    for (int32_t i = 0; i < N; ++i)
      out_start[i + 1] += out_start[i];
    out.resize(out_start[N]);
    {
      std::vector<int32_t> pos(out_start.begin(), out_start.end() - 1);
      for (int32_t i = 0; i < N; ++i)
        for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
          if (offs[k].col >= 0 && offs[k].col != i)
            out[pos[offs[k].col]++] = i;
    }
    std::vector<double> prio(N);
    for (int32_t i = 0; i < N; ++i)
    {
      const AngularData &AD = ang[ang_of[i]];
      const Geo          g  = geo(forest->local_cell(i));
      const double       xi[dx == 2 ? 2 : 3] = {0.5, 0.5};
      double             xc[3]               = {0.5, 0.5, 0.5};
      Point<dx>          x;
      Tensor<2, dx>      J;
      (void)xi;
      map(g, xc, x, J);
      prio[i] = direction(0.5 * (AD.lo[0] + AD.hi[0]), 0.5 * (AD.lo[1] + AD.hi[1])) * x;
    }
    using Item = std::pair<double, int32_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> ready;
    std::set<Item>                                                    waiting;
    std::vector<char>                                                 done(N, 0), queued(N, 0);
    for (int32_t i = 0; i < N; ++i)
      if (indeg[i] == 0)
      {
        ready.push({prio[i], i});
        queued[i] = 1;
      }
      else
        waiting.insert({prio[i], i});
    order.clear();
    order.reserve(N);
    while (int32_t(order.size()) < N)
    {
      if (ready.empty())
      {
        const Item it = *waiting.begin(); // break a cycle
        waiting.erase(waiting.begin());
        ready.push(it);
        queued[it.second] = 1;
      }
      const int32_t i = ready.top().second;
      ready.pop();
      if (done[i])
        continue;
      done[i] = 1;
      order.push_back(i);
      for (int32_t k = out_start[i]; k < out_start[i + 1]; ++k)
      {
        const int32_t j = out[k];
        if (--indeg[j] == 0 && !queued[j])
        {
          waiting.erase({prio[j], j});
          ready.push({prio[j], j});
          queued[j] = 1;
        }
      }
    }
    // couplings to elements later in the order are lagged by the sweep
    std::vector<int32_t> pos(N);
    for (int32_t k = 0; k < N; ++k)
      pos[order[k]] = k;
    honored.assign(offs.size(), 1);
    n_lagged = 0;
    for (int32_t i = 0; i < N; ++i)
      for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
        if (offs[k].col >= 0 && pos[offs[k].col] > pos[i])
        {
          honored[k] = 0;
          ++n_lagged;
        }
    build_parallel_sweep(pos, prio);
    n_lagged = Utilities::MPI::sum(n_lagged, comm);
  }


  // Schedule of the parallel sweep. Couplings to elements of other ranks
  // are honored (waited for) unless they close a cycle across ranks. A dry
  // run of the sweep in bulk-synchronous rounds (element indices instead of
  // values) finds such cycles; when every rank waits, the remote couplings
  // of the waiting element of smallest priority are lagged, as in the local
  // ordering. Without cycles (axis-parallel faces) the parallel sweep is
  // the exact inverse of the block-triangular A on any partition.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::build_parallel_sweep(const std::vector<int32_t> &pos,
                                             const std::vector<double> & prio)
  {
    const int32_t      N  = forest->n_local();
    const int32_t      NG = forest->n_ghosts();
    const unsigned int P  = Utilities::MPI::n_mpi_processes(comm);
    send_ranks.clear();
    recv_ranks.clear();
    if (P == 1)
      return;

    // the ghosts read by local elements, grouped by owner: one slot each
    std::vector<char> read(NG, 0);
    for (const auto &ob : offs)
      if (ob.col < 0)
        read[-ob.col - 1] = 1;
    std::map<int, std::vector<int32_t>> by_owner;
    for (int32_t g = 0; g < NG; ++g)
      if (read[g])
        by_owner[forest->ghost_owner_rank(g)].push_back(g);
    std::map<unsigned int, std::vector<int32_t>> requests; // owner -> its local indices
    recv_index.assign(P, -1);
    recv_start.assign(1, 0);
    recv_ghost.clear();
    for (const auto &og : by_owner)
    {
      const int q   = og.first;
      const auto &gs = og.second;
      recv_index[q] = recv_ranks.size();
      recv_ranks.push_back(q);
      auto &req = requests[q];
      for (const int32_t g : gs)
      {
        recv_ghost.push_back(g);
        req.push_back(forest->ghost_remote_index(g));
      }
      recv_start.push_back(recv_ghost.size());
    }
    // who reads the local elements: slot p of send rank d is element
    // send_slots[d][p]; element -> (d, p)
    std::vector<std::vector<int32_t>> send_slots;
    for (auto &rl : Utilities::MPI::some_to_some(comm, requests))
    {
      send_ranks.push_back(rl.first);
      send_slots.push_back(std::move(rl.second));
    }
    rout_start.assign(N + 1, 0);
    for (const auto &list : send_slots)
      for (const int32_t j : list)
        ++rout_start[j + 1];
    for (int32_t i = 0; i < N; ++i)
      rout_start[i + 1] += rout_start[i];
    rout.resize(rout_start[N]);
    {
      std::vector<int32_t> fill(rout_start.begin(), rout_start.end() - 1);
      for (int32_t d = 0; d < int32_t(send_slots.size()); ++d)
        for (int32_t p = 0; p < int32_t(send_slots[d].size()); ++p)
          rout[fill[send_slots[d][p]]++] = {d, p};
    }

    // local honored couplings source -> reader; remote ones ghost -> reader
    std::vector<int32_t> nloc(N, 0), nrem(N, 0), rk_start(NG + 1, 0), rk_row;
    down_start.assign(N + 1, 0);
    for (int32_t i = 0; i < N; ++i)
      for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
        if (offs[k].col < 0)
        {
          ++nrem[i];
          ++rk_start[-offs[k].col];
        }
        else if (offs[k].col != i && honored[k])
        {
          ++nloc[i];
          ++down_start[offs[k].col + 1];
        }
    for (int32_t i = 0; i < N; ++i)
      down_start[i + 1] += down_start[i];
    for (int32_t g = 0; g < NG; ++g)
      rk_start[g + 1] += rk_start[g];
    down.resize(down_start[N]);
    rk_row.resize(rk_start[NG]);
    {
      std::vector<int32_t> fill(down_start.begin(), down_start.end() - 1);
      std::vector<int32_t> rfill(rk_start.begin(), rk_start.end() - 1);
      for (int32_t i = 0; i < N; ++i)
        for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
          if (offs[k].col < 0)
            rk_row[rfill[-offs[k].col - 1]++] = i;
          else if (offs[k].col != i && honored[k])
            down[fill[offs[k].col]++] = i;
    }

    // dry run: rounds of (local sweep as far as possible, exchange of the
    // indices of the elements done that other ranks read)
    std::priority_queue<int32_t, std::vector<int32_t>, std::greater<int32_t>> ready; // by pos
    std::set<std::pair<double, int32_t>> waiting; // (prio, pos): only remote values missing
    std::vector<char>                 done(N, 0), arrived(NG, 0);
    std::vector<std::vector<int32_t>> outbox(send_ranks.size());
    std::vector<MPI_Request>          reqs(send_ranks.size());
    std::vector<int32_t>              inbuf;
    int32_t                           n_done = 0;
    for (int32_t i = 0; i < N; ++i)
      if (nloc[i] == 0 && nrem[i] == 0)
        ready.push(pos[i]);
      else if (nloc[i] == 0)
        waiting.insert({prio[i], pos[i]});
    for (int round = 0;; ++round)
    {
      while (!ready.empty())
      {
        const int32_t i = order[ready.top()];
        ready.pop();
        done[i] = 1;
        ++n_done;
        for (int32_t k = down_start[i]; k < down_start[i + 1]; ++k)
        {
          const int32_t j = down[k];
          if (--nloc[j] == 0 && nrem[j] == 0)
            ready.push(pos[j]);
          else if (nloc[j] == 0)
            waiting.insert({prio[j], pos[j]});
        }
        for (int32_t k = rout_start[i]; k < rout_start[i + 1]; ++k)
          outbox[rout[k].first].push_back(rout[k].second);
      }
      const int tag = 16384 + round % 16384;
      for (size_t d = 0; d < send_ranks.size(); ++d)
        MPI_Isend(outbox[d].data(), outbox[d].size(), MPI_INT32_T, send_ranks[d], tag, sweep_comm,
                  &reqs[d]);
      for (size_t s = 0; s < recv_ranks.size(); ++s)
      {
        MPI_Status st;
        int        count;
        MPI_Probe(recv_ranks[s], tag, sweep_comm, &st);
        MPI_Get_count(&st, MPI_INT32_T, &count);
        inbuf.resize(count);
        MPI_Recv(inbuf.data(), count, MPI_INT32_T, recv_ranks[s], tag, sweep_comm, MPI_STATUS_IGNORE);
        for (const int32_t p : inbuf)
        {
          const int32_t g = recv_ghost[recv_start[s] + p];
          arrived[g]      = 1;
          for (int32_t k = rk_start[g]; k < rk_start[g + 1]; ++k)
          {
            const int32_t i = rk_row[k];
            if (!done[i] && --nrem[i] == 0 && nloc[i] == 0)
            {
              waiting.erase({prio[i], pos[i]});
              ready.push(pos[i]);
            }
          }
        }
      }
      MPI_Waitall(reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);
      for (auto &o : outbox)
        o.clear();
      int64_t state[2] = {N - n_done, int64_t(ready.size())};
      MPI_Allreduce(MPI_IN_PLACE, state, 2, MPI_INT64_T, MPI_SUM, comm);
      if (state[0] == 0)
        break;
      if (state[1] > 0)
        continue;
      // every rank waits for another one: break the cycle
      const int32_t best = waiting.empty() ? -1 : order[waiting.begin()->second];
      struct
      {
        double v;
        int    r;
      } mine{best < 0 ? std::numeric_limits<double>::max() : prio[best], int(rank)}, winner;
      MPI_Allreduce(&mine, &winner, 1, MPI_DOUBLE_INT, MPI_MINLOC, comm);
      AssertThrow(winner.v < std::numeric_limits<double>::max(), ExcInternalError());
      if (winner.r == int(rank))
      {
        for (int64_t k = row_start[best]; k < row_start[best + 1]; ++k)
          if (offs[k].col < 0 && !arrived[-offs[k].col - 1])
          {
            honored[k] = 0;
            ++n_lagged;
          }
        nrem[best] = 0;
        waiting.erase(waiting.begin());
        ready.push(pos[best]);
      }
    }

    // honored couplings per element; ghost -> readers through honored ones
    n_deps.assign(N, 0);
    gread_start.assign(NG + 1, 0);
    for (int32_t i = 0; i < N; ++i)
      for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
        if (honored[k] && offs[k].col != i)
        {
          ++n_deps[i];
          if (offs[k].col < 0)
            ++gread_start[-offs[k].col];
        }
    for (int32_t g = 0; g < NG; ++g)
      gread_start[g + 1] += gread_start[g];
    gread.resize(gread_start[NG]);
    {
      std::vector<int32_t> fill(gread_start.begin(), gread_start.end() - 1);
      for (int32_t i = 0; i < N; ++i)
        for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
          if (honored[k] && offs[k].col < 0)
            gread[fill[-offs[k].col - 1]++] = i;
    }
    // preferred order among the ready elements: by the number of rank
    // crossings downstream (the values that start the longest chains of
    // waiting ranks first), then angular cell by angular cell (KBA-like: the
    // values of one direction cone leave while the next is swept), within
    // it the local flow order. The depths come from a backward sweep in
    // rounds: depth(i) = max over readers j of depth(j) (+1 across ranks).
    std::vector<int32_t>              depth(N, 0), rdepth(N, 0);
    std::vector<std::vector<int32_t>> dbuf_out(recv_ranks.size()), dbuf_in(send_ranks.size());
    std::vector<MPI_Request>          dreqs(recv_ranks.size());
    for (int round = 0;; ++round)
    {
      for (int32_t k = N - 1; k >= 0; --k) // honored local couplings follow pos
      {
        const int32_t i = order[k];
        int32_t       d = rdepth[i];
        for (int32_t m = down_start[i]; m < down_start[i + 1]; ++m)
          d = std::max(d, depth[down[m]]);
        depth[i] = d;
      }
      const int tag = 8192 + round % 8192;
      for (size_t s = 0; s < recv_ranks.size(); ++s)
      {
        dbuf_out[s].assign(recv_start[s + 1] - recv_start[s], 0);
        for (int32_t p = 0; p < int32_t(dbuf_out[s].size()); ++p)
        {
          const int32_t g = recv_ghost[recv_start[s] + p];
          for (int32_t m = gread_start[g]; m < gread_start[g + 1]; ++m)
            dbuf_out[s][p] = std::max(dbuf_out[s][p], depth[gread[m]] + 1);
        }
        MPI_Isend(dbuf_out[s].data(), dbuf_out[s].size(), MPI_INT32_T, recv_ranks[s], tag, sweep_comm,
                  &dreqs[s]);
      }
      int changed = 0;
      for (size_t d = 0; d < send_ranks.size(); ++d)
      {
        dbuf_in[d].resize(send_slots[d].size());
        MPI_Recv(dbuf_in[d].data(), dbuf_in[d].size(), MPI_INT32_T, send_ranks[d], tag, sweep_comm,
                 MPI_STATUS_IGNORE);
        for (size_t p = 0; p < send_slots[d].size(); ++p)
          if (dbuf_in[d][p] > rdepth[send_slots[d][p]])
          {
            rdepth[send_slots[d][p]] = dbuf_in[d][p];
            changed                 = 1;
          }
      }
      MPI_Waitall(dreqs.size(), dreqs.data(), MPI_STATUSES_IGNORE);
      if (Utilities::MPI::max(changed, comm) == 0)
        break;
    }
    std::vector<hf::Cell<ds>> acell(N);
    for (int32_t i = 0; i < N; ++i)
      acell[i] = ps.angular_cell(forest->local_cell(i));
    sweep_order.resize(N);
    std::iota(sweep_order.begin(), sweep_order.end(), 0);
    std::sort(sweep_order.begin(), sweep_order.end(), [&](const int32_t a, const int32_t b) {
      if (depth[a] != depth[b])
        return depth[a] > depth[b];
      if (!(acell[a] == acell[b]))
        return acell[a] < acell[b];
      return pos[a] < pos[b];
    });
    sweep_key.resize(N);
    sweep_depth.resize(N);
    for (int32_t k = 0; k < N; ++k)
    {
      sweep_key[sweep_order[k]] = k;
      sweep_depth[k]            = depth[sweep_order[k]];
    }
    ghost_vals.assign(layout.ghost_start.back(), 0.0);
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::vmult(VectorType &dst, const VectorType &src) const
  {
    src.update_ghost_values();
    const int32_t N     = forest->n_local();
    const double *s_loc = src.begin();
    double        xg[max_block], y[max_block];
    for (int32_t i = 0; i < N; ++i)
    {
      const ElementFE &E = efe(i);
      double *         d = ldofs(dst, i);
      lu_vmult(&diag[diag_start[i]], &piv[layout.local_start[i]], E.n, ldofs(src, i), d);
      for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
      {
        const OffBlock &ob   = offs[k];
        const double *  xs   = ob.col >= 0 ? s_loc + layout.local_start[ob.col] :
                                             s_loc + layout.n_owned() + layout.ghost_start[-ob.col - 1];
        const auto &    rows = E.face_dofs[ob.frow];
        const auto &    cols = cfe(ob.col).face_dofs[ob.fcol];
        for (unsigned int j = 0; j < cols.size(); ++j)
          xg[j] = xs[cols[j]];
        const double *Bv = &off_vals[ob.offset];
        for (unsigned int a = 0; a < rows.size(); ++a)
        {
          double s = 0;
          for (unsigned int j = 0; j < cols.size(); ++j)
            s += Bv[a * cols.size() + j] * xg[j];
          y[a] = s;
        }
        for (unsigned int a = 0; a < rows.size(); ++a)
          d[rows[a]] += y[a];
      }
    }
    src.zero_out_ghost_values();
    if (n_bslots > 0)
      apply_diffuse(src, dst);
    if (brdf_K > 0)
      apply_brdf(src, dst);
    if (any_scattering)
    {
      VectorType tmp(partitioner);
      apply_scattering(src, tmp);
      dst -= tmp;
    }
  }


  // y_i = A_ii^{-1} (r_i - sum over honored inflow couplings A_ij y_j)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::solve_element(const int32_t i, double *y, const double *r) const
  {
    const ElementFE &E  = efe(i);
    const unsigned   n  = E.n;
    double *         yi = y + layout.local_start[i];
    double           xg[max_block];
    std::copy(r + layout.local_start[i], r + layout.local_start[i + 1], yi);
    for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
    {
      if (!honored[k])
        continue; // lagged
      const OffBlock &ob   = offs[k];
      const double *  xs   = ob.col >= 0 ? y + layout.local_start[ob.col] : &ghost_vals[layout.ghost_start[-ob.col - 1]];
      const auto &    rows = E.face_dofs[ob.frow];
      const auto &    cols = cfe(ob.col).face_dofs[ob.fcol];
      for (unsigned int j = 0; j < cols.size(); ++j)
        xg[j] = xs[cols[j]];
      const double *Bv = &off_vals[ob.offset];
      for (unsigned int a = 0; a < rows.size(); ++a)
      {
        double s = 0;
        for (unsigned int j = 0; j < cols.size(); ++j)
          s += Bv[a * cols.size() + j] * xg[j];
        yi[rows[a]] -= s;
      }
    }
    lu_solve(&diag[diag_start[i]], &piv[layout.local_start[i]], n, yi);
  }


  // Transport sweep. Without couplings to other ranks: the local flow
  // order. Otherwise data driven: solve the ready element (honored inflow
  // couplings available) that comes first in sweep_order, send values read
  // by other ranks in small batches as they are computed, and receive
  // whatever arrives in between. The result does not depend on the timing:
  // every honored coupling is waited for, lagged ones are never read.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::sweep(VectorType &dst, const VectorType &src) const
  {
    double *      y   = dst.begin();
    const double *r   = src.begin();
    const int     tag = n_sweeps++ % 8192;
    const double  t0  = MPI_Wtime();
    if (send_ranks.empty() && recv_ranks.empty())
    {
      for (const int32_t i : order)
        solve_element(i, y, r);
      sweep_time += MPI_Wtime() - t0;
      return;
    }

    const int32_t        N     = forest->n_local();
    const size_t         batch = 16 * (max_n + 1); // values of 16 elements
    std::vector<int32_t> deps(n_deps);
    std::priority_queue<int32_t, std::vector<int32_t>, std::greater<int32_t>> ready;
    for (int32_t i = 0; i < N; ++i)
      if (deps[i] == 0)
        ready.push(sweep_key[i]);

    std::vector<std::vector<double>> out(send_ranks.size());
    std::deque<std::vector<double>>  in_flight;
    std::vector<MPI_Request>         reqs;
    const auto                       flush = [&](const size_t d) {
      if (out[d].empty())
        return;
      in_flight.push_back(std::move(out[d]));
      out[d] = std::vector<double>();
      out[d].reserve(batch);
      reqs.emplace_back();
      MPI_Isend(in_flight.back().data(), in_flight.back().size(), MPI_DOUBLE, send_ranks[d], tag,
                sweep_comm, &reqs.back());
    };
    std::vector<double> in;
    int32_t             received = 0;
    const auto          receive  = [&](const bool block) {
      MPI_Status st;
      int        flag = 1, count;
      if (block)
        MPI_Probe(MPI_ANY_SOURCE, tag, sweep_comm, &st);
      else
        MPI_Iprobe(MPI_ANY_SOURCE, tag, sweep_comm, &flag, &st);
      if (!flag)
        return false;
      MPI_Get_count(&st, MPI_DOUBLE, &count);
      in.resize(count);
      MPI_Recv(in.data(), count, MPI_DOUBLE, st.MPI_SOURCE, tag, sweep_comm, MPI_STATUS_IGNORE);
      const int32_t *slot = &recv_ghost[recv_start[recv_index[st.MPI_SOURCE]]];
      for (int c = 0; c < count;)
      {
        const int32_t g  = slot[int32_t(in[c])];
        const int     ng = layout.n_ghost_dofs(g);
        std::copy(&in[c + 1], &in[c + 1 + ng], &ghost_vals[layout.ghost_start[g]]);
        c += ng + 1;
        ++received;
        for (int32_t k = gread_start[g]; k < gread_start[g + 1]; ++k)
          if (--deps[gread[k]] == 0)
            ready.push(sweep_key[gread[k]]);
      }
      return true;
    };

    int32_t last_depth = 0;
    for (int32_t n_done = 0; n_done < N;)
    {
      if (ready.empty())
      {
        for (size_t d = 0; d < out.size(); ++d)
          flush(d);
        const double t1 = MPI_Wtime();
        receive(true);
        sweep_wait += MPI_Wtime() - t1;
        continue;
      }
      const int32_t key = ready.top();
      ready.pop();
      if (sweep_depth[key] < last_depth) // the more urgent values leave now
        for (size_t d = 0; d < out.size(); ++d)
          flush(d);
      last_depth      = sweep_depth[key];
      const int32_t i = sweep_order[key];
      solve_element(i, y, r);
      ++n_done;
      for (int32_t k = down_start[i]; k < down_start[i + 1]; ++k)
        if (--deps[down[k]] == 0)
          ready.push(sweep_key[down[k]]);
      for (int32_t k = rout_start[i]; k < rout_start[i + 1]; ++k)
      {
        auto &o = out[rout[k].first];
        o.push_back(rout[k].second);
        o.insert(o.end(), y + layout.local_start[i], y + layout.local_start[i + 1]);
        if (o.size() >= batch)
          flush(rout[k].first);
      }
      if ((n_done & 31) == 0)
        while (receive(false))
          ;
    }
    for (size_t d = 0; d < out.size(); ++d)
      flush(d);
    const double t1 = MPI_Wtime();
    while (received < int32_t(recv_ghost.size())) // values only lagged couplings read
      receive(true);
    MPI_Waitall(reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);
    sweep_wait += MPI_Wtime() - t1;
    sweep_time += MPI_Wtime() - t0;
  }


  // coef[node][ix][k] = \int R_k u(x, s) ds at the nodes of every moment
  // mesh node, pushed down to the leaves (exact: nested Q1 spaces)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::compute_moment_coefficients(const VectorType &src, std::vector<double> &coef) const
  {
    const double        factor = moment_factor();
    const unsigned int  nX     = nXm;
    std::vector<double> ce;
    coef.assign(mnodes.size() * nX * n_mom, 0.0);
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const ElementFE &         E = efe(i);
      const FullMatrix<double> &M = ang[ang_of[i]].mom;
      const double *            u = ldofs(src, i);
      double *                  c = &coef[size_t(knode[i]) * nX * n_mom];
      if (E.px != mpx) // Q_px coefficients, embedded below
      {
        ce.assign(E.nX * n_mom, 0.0);
        c = ce.data();
      }
      for (unsigned int ix = 0; ix < E.nX; ++ix)
        for (unsigned int is = 0; is < E.nS; ++is)
        {
          const double v = factor * u[ix * E.nS + is];
          for (unsigned int k = 0; k < n_mom; ++k)
            c[ix * n_mom + k] += v * M(k, is);
        }
      if (E.px != mpx)
      {
        const FullMatrix<double> &Em = xembed[E.px];
        double *                  cm = &coef[size_t(knode[i]) * nX * n_mom];
        for (unsigned int a = 0; a < nX; ++a)
          for (unsigned int b = 0; b < E.nX; ++b)
            if (Em(a, b) != 0.0)
              for (unsigned int k = 0; k < n_mom; ++k)
                cm[a * n_mom + k] += Em(a, b) * ce[b * n_mom + k];
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, coef.data(), coef.size(), MPI_DOUBLE, MPI_SUM, comm);
    for (size_t p = 0; p < mnodes.size(); ++p) // preorder: parents first
      if (mchildren[p][0] >= 0)
        for (int ch = 0; ch < (1 << dx); ++ch)
        {
          const double *pc = &coef[p * nX * n_mom];
          double *      cc = &coef[size_t(mchildren[p][ch]) * nX * n_mom];
          for (unsigned int i = 0; i < nX; ++i)
            for (unsigned int j = 0; j < nX; ++j)
              for (unsigned int k = 0; k < n_mom; ++k)
                cc[i * n_mom + k] += prolong[ch](i, j) * pc[j * n_mom + k];
        }
  }


  // dst -= rho_d / pi \int_S (s.n)_- psi \int_F q phi dA, q = outgoing flux
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::apply_diffuse(const VectorType &src, VectorType &dst) const
  {
    const unsigned int  nXf    = mxface[0].size();
    const double        factor = moment_factor();
    std::vector<double> q(size_t(n_bslots) * nXf, 0.0), integ(size_t(n_bslots) * nXf, 0.0);
    for (const auto &df : dfaces)
    {
      const ElementFE &E = efe(df.cell);
      const auto &     xf = E.xface[df.f];
      const double *   u  = ldofs(src, df.cell);
      for (unsigned int b = 0; b < xf.size(); ++b)
      {
        double v = 0;
        for (unsigned int j = 0; j < E.nS; ++j)
          v += df.wout[j] * u[xf[b] * E.nS + j];
        if (E.px == mpx)
          q[size_t(df.slot) * nXf + b] += factor * v;
        else // the trace of Q_px in Q_mpx
          for (unsigned int a = 0; a < nXf; ++a)
            q[size_t(df.slot) * nXf + a] += factor * xembed[E.px](mxface[df.f][a], xf[b]) * v;
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, q.data(), q.size(), MPI_DOUBLE, MPI_SUM, comm);
    // face prolongation: the restriction of the volume one to the face dofs
    for (size_t p = 0; p < mnodes.size(); ++p) // parents first
      if (mchildren[p][0] >= 0)
        for (int f = 0; f < 2 * dx; ++f)
          if (mbslot[p][f] >= 0)
            for (int ch = 0; ch < (1 << dx); ++ch)
              if (((ch >> (f / 2)) & 1) == (f & 1))
              {
                const double *pq = &q[size_t(mbslot[p][f]) * nXf];
                double *      cq = &q[size_t(mbslot[mchildren[p][ch]][f]) * nXf];
                for (unsigned int a = 0; a < nXf; ++a)
                  for (unsigned int b = 0; b < nXf; ++b)
                    cq[a] += prolong[ch](mxface[f][a], mxface[f][b]) * pq[b];
              }
    for (const int32_t p : mleaves)
      for (int f = 0; f < 2 * dx; ++f)
        if (mbslot[p][f] >= 0)
        {
          const double *M  = &bmass[size_t(mbslot[p][f]) * nXf * nXf];
          const double *pq = &q[size_t(mbslot[p][f]) * nXf];
          double *      I  = &integ[size_t(mbslot[p][f]) * nXf];
          for (unsigned int a = 0; a < nXf; ++a)
            for (unsigned int b = 0; b < nXf; ++b)
              I[a] += M[a * nXf + b] * pq[b];
        }
    for (size_t p = mnodes.size(); p-- > 0;) // children first
      if (mchildren[p][0] >= 0)
        for (int f = 0; f < 2 * dx; ++f)
          if (mbslot[p][f] >= 0)
            for (int ch = 0; ch < (1 << dx); ++ch)
              if (((ch >> (f / 2)) & 1) == (f & 1))
              {
                double *      I  = &integ[size_t(mbslot[p][f]) * nXf];
                const double *Ic = &integ[size_t(mbslot[mchildren[p][ch]][f]) * nXf];
                for (unsigned int b = 0; b < nXf; ++b)
                  for (unsigned int a = 0; a < nXf; ++a)
                    I[a] += prolong[ch](mxface[f][b], mxface[f][a]) * Ic[b];
              }
    for (const auto &df : dfaces)
    {
      const ElementFE &E  = efe(df.cell);
      const auto &     xf = E.xface[df.f];
      double *         d  = ldofs(dst, df.cell);
      const double *   I  = &integ[size_t(df.slot) * nXf];
      for (unsigned int b = 0; b < xf.size(); ++b)
      {
        double Ib = E.px == mpx ? I[b] : 0.0;
        if (E.px != mpx)
          for (unsigned int a = 0; a < nXf; ++a)
            Ib += xembed[E.px](mxface[df.f][a], xf[b]) * I[a];
        for (unsigned int j = 0; j < E.nS; ++j)
          d[xf[b] * E.nS + j] -= df.rho / numbers::PI * df.win[j] * Ib;
      }
    }
  }


  // BRDF walls: the hemisphere rules of the wall frames (once); per local
  // element on such a wall the directions s'_k in its angular cell and the
  // inflow weights (with the angular rule of the boundary terms of the
  // matrix, 3x3 Gauss, on walls with specular couplings that of
  // for_each_coupling_point, so that I = 1 is reproduced with the emission
  // 1 - albedo)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::build_brdf()
  {
    bcells.clear();
    bfaces.clear();
    if (bframes.empty())
      for (unsigned int t = 0; t < coarse_space.n_cells(0); ++t)
        for (int f = 0; f < 2 * dx; ++f)
        {
          CellD c;
          c.tree = ps.tree(t, 0, 0);
          if (ps.connectivity->neighbor(c.tree, f).tree >= 0 ||
              !optics.brdf(ps.connectivity->boundary_id(c.tree, f)))
            continue;
          // outward normal at the centre of the coarse face
          double xi[dx];
          for (int d = 0; d < dx; ++d)
            xi[d] = 0.5;
          xi[f / 2] = f & 1;
          Point<dx>     x;
          Tensor<2, dx> J;
          map(geo(c), xi, x, J);
          const Tensor<2, dx> cof = cofactor(J);
          Tensor<1, 3>        nn;
          for (int a = 0; a < dx; ++a)
            nn[a] = ((f & 1) ? 1.0 : -1.0) * cof[a][f / 2];
          nn /= nn.norm();
          const auto &W              = optics.walls.at(ps.connectivity->boundary_id(c.tree, f));
          bframe_of[{int(t), f}] = bframes.size();
          bframes.push_back(make_brdf_frame(nn, dx == 2, optics.brdf_level, W.a_b, W.rho_b, optics.brdf_literal));
        }
    brdf_K = bframes.empty() ? 0 : bframes[0].size();
    if (brdf_K == 0)
      return;

    std::map<std::pair<int32_t, int>, int32_t> index; // (angular cell, frame) -> bcells
    const QIterated<1>                         g5(QGauss<1>(6), 4);
    for (int32_t i = 0; i < forest->n_local(); ++i)
      for (int f = 0; f < 2 * dx; ++f)
      {
        const CellD &c    = forest->local_cell(i);
        const int    slot = mbslot[knode[i]][f];
        if (slot < 0)
          continue;
        const auto fit = bframe_of.find({ps.tree_x(c.tree), f});
        if (fit == bframe_of.end())
          continue;
        int        bid;
        const auto key = std::make_pair(ang_of[i], fit->second);
        auto       it  = index.find(key);
        if (it == index.end())
        {
          it                    = index.emplace(key, int32_t(bcells.size())).first;
          const AngularData &AD = ang[ang_of[i]];
          const unsigned int nS = AD.nS;
          // the angular rules of the boundary terms of the matrix
          const QGauss<2>     q3(efe(i).nqs);
          const QIterated<2>  q6(QGauss<1>(coupling_nqs(efe(i))), 2);
          std::vector<double> psi(nS);
          const BrdfFrame &  F  = bframes[fit->second];
          BrdfCell           B;
          const double       hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
          // moments m_k = \int_P L_k u dphi dxi of the panels P of the cell:
          // a cell containing panels, at their Gauss nodes; a cell inside a
          // panel, with a 4x4 Gauss rule on the cell (in theta in polar panels)
          const int a0 = int(std::round((AD.lo[0] - F.phi0) / F.dphi));
          const int b0 = int(std::round((AD.lo[1] - F.mu0) / F.dmu));
          if (hphi > 0.75 * F.dphi) // dyadic: hphi >= dphi or hphi <= dphi / 2
          {
            const int na = int(std::round(hphi / F.dphi)), nb = int(std::round(hmu / F.dmu));
            for (int b = b0; b < b0 + nb; ++b)
              for (int a = a0; a < a0 + na; ++a)
                if (F.first[a + F.nphi * b] >= 0)
                  for (unsigned int m = 0; m < F.g * F.g; ++m)
                  {
                    const unsigned int k     = F.first[a + F.nphi * b] + m;
                    const double       xs[2] = {(F.phi[k] - AD.lo[0]) / hphi, (F.mu[k] - AD.lo[1]) / hmu};
                    AD.S->values(xs, psi.data());
                    B.k.push_back(k);
                    for (unsigned int j = 0; j < nS; ++j)
                      B.psi.push_back(F.w[k] * psi[j]);
                  }
          }
          else
          {
            const int a = int(std::floor((0.5 * (AD.lo[0] + AD.hi[0]) - F.phi0) / F.dphi));
            const int b = int(std::floor((0.5 * (AD.lo[1] + AD.hi[1]) - F.mu0) / F.dmu));
            if (F.first[a + F.nphi * b] >= 0)
            {
              const QGauss<1>     g4(std::max(4u, AD.ps + 3));
              const bool          polar = F.polar(b);
              double              pth_lo = 0, pth_hi = 0;
              const double        th_lo = std::acos(std::min(1.0, AD.hi[1])), th_hi = std::acos(std::max(-1.0, AD.lo[1]));
              std::vector<double> G(size_t(F.g * F.g) * nS, 0.0);
              if (polar)
                F.theta_range(b, pth_lo, pth_hi);
              for (unsigned int qb = 0; qb < g4.size(); ++qb)
                for (unsigned int qa = 0; qa < g4.size(); ++qa)
                {
                  const double phi = AD.lo[0] + hphi * g4.point(qa)[0];
                  double       mu, w, tx;
                  if (polar)
                  {
                    const double th = th_lo + (th_hi - th_lo) * g4.point(qb)[0];
                    mu              = std::cos(th);
                    w               = g4.weight(qa) * hphi * g4.weight(qb) * (th_hi - th_lo);
                    tx              = (th - pth_lo) / (pth_hi - pth_lo);
                  }
                  else
                  {
                    mu = AD.lo[1] + hmu * g4.point(qb)[0];
                    w  = g4.weight(qa) * hphi * g4.weight(qb) * hmu;
                    tx = (mu - F.mu0) / F.dmu - b;
                  }
                  const double tp    = (phi - F.phi0) / F.dphi - a;
                  const double xs[2] = {(phi - AD.lo[0]) / hphi, (mu - AD.lo[1]) / hmu};
                  AD.S->values(xs, psi.data());
                  for (unsigned int r = 0; r < F.g; ++r)
                    for (unsigned int p = 0; p < F.g; ++p)
                    {
                      const double L = w * F.lagrange(p, tp) * F.lagrange(r, tx);
                      for (unsigned int j = 0; j < nS; ++j)
                        G[(r * F.g + p) * nS + j] += L * psi[j];
                    }
                }
              for (unsigned int m = 0; m < F.g * F.g; ++m)
              {
                B.k.push_back(F.first[a + F.nphi * b] + m);
                B.psi.insert(B.psi.end(), &G[m * nS], &G[m * nS] + nS);
              }
            }
          }
          // inflow weights
          const Quadrature<2> &qa = face_kind(c, f, bid) > 0 ? static_cast<const Quadrature<2> &>(q6) :
                                                               static_cast<const Quadrature<2> &>(q3);
          std::vector<double>  Wt(size_t(nS) * brdf_K, 0.0);
          bool                 inflow = false;
          for (unsigned int q = 0; q < qa.size(); ++q)
          {
            const Tensor<1, 3> s  = dir3(AD.lo[0] + hphi * qa.point(q)[0], AD.lo[1] + hmu * qa.point(q)[1]);
            const double       sn = s * F.n;
            if (sn >= 0)
              continue;
            inflow             = true;
            const double xs[2] = {qa.point(q)[0], qa.point(q)[1]};
            AD.S->values(xs, psi.data());
            const double w = qa.weight(q) * hphi * hmu * (-sn);
            for (unsigned int k = 0; k < brdf_K; ++k)
            {
              const double kw = w * F.kernel(s, k);
              for (unsigned int j = 0; j < nS; ++j)
                Wt[j * brdf_K + k] += kw * psi[j];
            }
          }
          if (inflow)
            B.W = std::move(Wt);
          // outgoing flux weights, as DiffuseFace::wout
          B.wout.assign(nS, 0.0);
          const double th_lo = std::acos(std::min(1.0, AD.hi[1])), th_hi = std::acos(std::max(-1.0, AD.lo[1]));
          for (unsigned int a = 0; a < g5.size(); ++a)
            for (unsigned int b = 0; b < g5.size(); ++b)
            {
              const double phi = AD.lo[0] + hphi * g5.point(a)[0];
              const double th  = th_lo + (th_hi - th_lo) * g5.point(b)[0];
              const double mu  = std::cos(th);
              const double sn  = dir3(phi, mu) * F.n;
              if (sn <= 0)
                continue;
              const double xs[2] = {(phi - AD.lo[0]) / hphi, (mu - AD.lo[1]) / hmu};
              AD.S->values(xs, psi.data());
              for (unsigned int j = 0; j < nS; ++j)
                B.wout[j] += g5.weight(a) * hphi * g5.weight(b) * (th_hi - th_lo) * std::sin(th) * psi[j] * sn;
            }
          bcells.push_back(std::move(B));
        }
        bfaces.push_back({i, slot, f, it->second});
      }
  }


  // integ[slot][a][k] = \int_F m_k phi_a dA on every wall face of the moment
  // mesh, m_k(x) the panel moments of I(x, .) (k < brdf_K; k = brdf_K: the
  // outgoing flux \int (s.n)_+ I ds), gathered from the elements and pushed
  // down to the leaves (exact: nested Q1 traces)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::brdf_traces(const VectorType &src, std::vector<double> &integ) const
  {
    const unsigned int  nXf = mxface[0].size(), K1 = brdf_K + 1;
    const double        factor = moment_factor();
    std::vector<double> J(size_t(n_bslots) * nXf * K1, 0.0), Jb(K1);
    for (const auto &bf : bfaces)
    {
      const BrdfCell & B  = bcells[bf.data];
      const ElementFE &E  = efe(bf.cell);
      const unsigned   nS = E.nS;
      const auto &     xf = E.xface[bf.f];
      const double *   u  = ldofs(src, bf.cell);
      for (unsigned int b = 0; b < xf.size(); ++b)
      {
        const double *ua = u + xf[b] * nS;
        double *      Ja = E.px == mpx ? &J[(size_t(bf.slot) * nXf + b) * K1] : Jb.data();
        if (E.px != mpx)
          std::fill(Jb.begin(), Jb.end(), 0.0);
        for (size_t m = 0; m < B.k.size(); ++m)
        {
          double v = 0;
          for (unsigned int j = 0; j < nS; ++j)
            v += B.psi[m * nS + j] * ua[j];
          Ja[B.k[m]] += v;
        }
        double v = 0;
        for (unsigned int j = 0; j < nS; ++j)
          v += B.wout[j] * ua[j];
        Ja[brdf_K] += factor * v;
        if (E.px != mpx) // the trace of Q_px in Q_mpx
          for (unsigned int a = 0; a < nXf; ++a)
          {
            const double e = xembed[E.px](mxface[bf.f][a], xf[b]);
            if (e != 0.0)
              for (unsigned int k = 0; k < K1; ++k)
                J[(size_t(bf.slot) * nXf + a) * K1 + k] += e * Jb[k];
          }
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, J.data(), J.size(), MPI_DOUBLE, MPI_SUM, comm);
    for (size_t p = 0; p < mnodes.size(); ++p) // parents first
      if (mchildren[p][0] >= 0)
        for (int f = 0; f < 2 * dx; ++f)
          if (mbslot[p][f] >= 0)
            for (int ch = 0; ch < (1 << dx); ++ch)
              if (((ch >> (f / 2)) & 1) == (f & 1))
              {
                const double *pq = &J[size_t(mbslot[p][f]) * nXf * K1];
                double *      cq = &J[size_t(mbslot[mchildren[p][ch]][f]) * nXf * K1];
                for (unsigned int a = 0; a < nXf; ++a)
                  for (unsigned int b = 0; b < nXf; ++b)
                  {
                    const double P = prolong[ch](mxface[f][a], mxface[f][b]);
                    if (P != 0.0)
                      for (unsigned int k = 0; k < K1; ++k)
                        cq[a * K1 + k] += P * pq[b * K1 + k];
                  }
              }
    integ.assign(J.size(), 0.0);
    for (const int32_t p : mleaves)
      for (int f = 0; f < 2 * dx; ++f)
        if (mbslot[p][f] >= 0)
        {
          const size_t  s = mbslot[p][f];
          const double *M = &bmass[s * nXf * nXf];
          for (unsigned int a = 0; a < nXf; ++a)
            for (unsigned int b = 0; b < nXf; ++b)
              for (unsigned int k = 0; k < K1; ++k)
                integ[(s * nXf + a) * K1 + k] += M[a * nXf + b] * J[(s * nXf + b) * K1 + k];
        }
    for (size_t p = mnodes.size(); p-- > 0;) // children first
      if (mchildren[p][0] >= 0)
        for (int f = 0; f < 2 * dx; ++f)
          if (mbslot[p][f] >= 0)
            for (int ch = 0; ch < (1 << dx); ++ch)
              if (((ch >> (f / 2)) & 1) == (f & 1))
              {
                double *      I  = &integ[size_t(mbslot[p][f]) * nXf * K1];
                const double *Ic = &integ[size_t(mbslot[mchildren[p][ch]][f]) * nXf * K1];
                for (unsigned int b = 0; b < nXf; ++b)
                  for (unsigned int a = 0; a < nXf; ++a)
                  {
                    const double P = prolong[ch](mxface[f][b], mxface[f][a]);
                    if (P != 0.0)
                      for (unsigned int k = 0; k < K1; ++k)
                        I[a * K1 + k] += P * Ic[b * K1 + k];
                  }
              }
  }


  // dst -= \int_F \int_S (s.n)_- psi_j phi_a sum_k F(s, s'_k) m_k dA ds
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::apply_brdf(const VectorType &src, VectorType &dst) const
  {
    std::vector<double> integ, Ib;
    brdf_traces(src, integ);
    for (const auto &bf : bfaces)
    {
      const BrdfCell &B = bcells[bf.data];
      if (B.W.empty())
        continue;
      const ElementFE &E  = efe(bf.cell);
      const auto &     xf = E.xface[bf.f];
      double *         d  = ldofs(dst, bf.cell);
      for (unsigned int b = 0; b < xf.size(); ++b)
      {
        const double *I = brdf_element_trace(E, bf, b, integ, Ib);
        for (unsigned int j = 0; j < E.nS; ++j)
        {
          const double *Wj = &B.W[size_t(j) * brdf_K];
          double        v  = 0;
          for (unsigned int k = 0; k < brdf_K; ++k)
            v += Wj[k] * I[k];
          d[xf[b] * E.nS + j] -= v;
        }
      }
    }
  }


  // Energy balance of the BRDF walls: the incident flux \int\int (s.n)_+ I
  // (exact on the angular cells, and with the hemisphere rule) and the
  // reflected flux into the domain (with the inflow rule of the matrix)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::brdf_balance() const
  {
    std::vector<double> integ, Ib;
    brdf_traces(solution, integ);
    const unsigned int nXf = mxface[0].size(), K1 = brdf_K + 1;
    const double       factor = moment_factor();
    double             in_cells = 0, in_rule = 0, out = 0;
    for (const int32_t p : mleaves)
      for (int f = 0; f < 2 * dx; ++f)
      {
        const auto it = bframe_of.find({int(mnodes[p].tree), f});
        if (mbslot[p][f] < 0 || it == bframe_of.end())
          continue;
        const BrdfFrame &F = bframes[it->second];
        for (unsigned int a = 0; a < nXf; ++a)
        {
          const double *I = &integ[(size_t(mbslot[p][f]) * nXf + a) * K1];
          in_cells += I[brdf_K];
          for (unsigned int k = 0; k < brdf_K; ++k)
            in_rule += factor * F.fac[k] * I[k];
        }
      }
    for (const auto &bf : bfaces)
    {
      const BrdfCell & B = bcells[bf.data];
      const ElementFE &E = efe(bf.cell);
      if (!B.W.empty())
        for (unsigned int b = 0; b < E.xface[bf.f].size(); ++b)
        {
          const double *I = brdf_element_trace(E, bf, b, integ, Ib);
          for (unsigned int j = 0; j < E.nS; ++j)
            for (unsigned int k = 0; k < brdf_K; ++k)
              out += factor * B.W[size_t(j) * brdf_K + k] * I[k];
        }
    }
    out = Utilities::MPI::sum(out, comm);
    pcout << "      BRDF walls: incident flux " << std::setprecision(6) << in_cells << " (angular cells), "
          << in_rule << " (panel rule, " << brdf_K << " nodes), reflected " << out
          << ", reflected / incident = " << out / in_cells << std::endl;
  }


  // dst = S src: sigma_s sum_k A_l/(2l+1) \int_S R_k psi \int_K M_k phi
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::apply_scattering(const VectorType &src, VectorType &dst) const
  {
    std::vector<double> coef;
    compute_moment_coefficients(src, coef);
    const unsigned int  nX = nXm;
    std::vector<double> integ(mnodes.size() * nX * n_mom, 0.0), Ie;
    for (size_t l = 0; l < mleaves.size(); ++l)
    {
      const double *M = &mmass[l * nX * nX];
      const double *m = &coef[size_t(mleaves[l]) * nX * n_mom];
      double *      I = &integ[size_t(mleaves[l]) * nX * n_mom];
      for (unsigned int i = 0; i < nX; ++i)
        for (unsigned int j = 0; j < nX; ++j)
          for (unsigned int k = 0; k < n_mom; ++k)
            I[i * n_mom + k] += M[i * nX + j] * m[j * n_mom + k];
    }
    for (size_t p = mnodes.size(); p-- > 0;) // children first
      if (mchildren[p][0] >= 0)
        for (int ch = 0; ch < (1 << dx); ++ch)
        {
          double *      I  = &integ[p * nX * n_mom];
          const double *Ic = &integ[size_t(mchildren[p][ch]) * nX * n_mom];
          for (unsigned int j = 0; j < nX; ++j)
            for (unsigned int i = 0; i < nX; ++i)
              for (unsigned int k = 0; k < n_mom; ++k)
                I[i * n_mom + k] += prolong[ch](j, i) * Ic[j * n_mom + k];
        }
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const ElementFE &         E = efe(i);
      const FullMatrix<double> &M = ang[ang_of[i]].mom;
      const double *            I = &integ[size_t(knode[i]) * nX * n_mom];
      double *                  d = ldofs(dst, i);
      if (E.px != mpx) // test functions of Q_px: sums of those of Q_mpx
      {
        const FullMatrix<double> &Em = xembed[E.px];
        Ie.assign(E.nX * n_mom, 0.0);
        for (unsigned int a = 0; a < nX; ++a)
          for (unsigned int b = 0; b < E.nX; ++b)
            if (Em(a, b) != 0.0)
              for (unsigned int k = 0; k < n_mom; ++k)
                Ie[b * n_mom + k] += Em(a, b) * I[a * n_mom + k];
        I = Ie.data();
      }
      for (unsigned int ix = 0; ix < E.nX; ++ix)
        for (unsigned int is = 0; is < E.nS; ++is)
        {
          double v = 0;
          // the scattering coefficient of the element (constant on its
          // spatial cell, so it factors out of the moment integral);
          // scatter_w[k] = data.sigma_s * scatter_coef[k] + kappa_reemit
          for (unsigned int k = 0; k < n_mom; ++k)
            v += (leaf_sigma[i] * scatter_coef[k] + (k == 0 ? optics.kappa_reemit : 0.0)) * M(k, is) *
                 I[ix * n_mom + k];
          d[ix * E.nS + is] = v;
        }
    }
  }


  template <int dx, int ds, int dn>
  struct SystemOperator
  {
    static constexpr int    nds = ds; // angular dimension of the operator
    const Problem<dx, ds, dn> &p;
    void                    vmult(VectorType &dst, const VectorType &src) const
    {
      p.vmult(dst, src);
    }
  };
  template <int dx, int ds, int dn>
  struct Preconditioner
  {
    static constexpr int    nds = ds; // angular dimension of the operator
    const Problem<dx, ds, dn> &p;
    void                    vmult(VectorType &dst, const VectorType &src) const
    {
      p.precondition(dst, src);
    }
  };
  template <int dx, int ds, int dn>
  struct BoxOperator
  {
    static constexpr int    nds = ds; // angular dimension of the operator
    const Problem<dx, ds, dn> &p;
    void                    vmult(VectorType &dst, const VectorType &src) const
    {
      p.box_vmult(dst, src);
    }
  };
  template <int dx, int ds, int dn>
  struct BoxPreconditioner
  {
    static constexpr int    nds = ds; // angular dimension of the operator
    const Problem<dx, ds, dn> &p;
    void                    vmult(VectorType &dst, const VectorType &src) const
    {
      p.box_precondition(dst, src);
    }
  };
  template <int dx, int ds, int dn>
  struct MirrorOperator
  {
    static constexpr int    nds = ds; // angular dimension of the operator
    const Problem<dx, ds, dn> &p;
    void                    vmult(Vector<double> &dst, const Vector<double> &src) const
    {
      p.mirror_vmult(dst, src);
    }
  };
  template <int dx, int ds, int dn>
  struct MirrorSweep
  {
    static constexpr int    nds = ds; // angular dimension of the operator
    const Problem<dx, ds, dn> &p;
    void                    vmult(Vector<double> &dst, const Vector<double> &src) const
    {
      p.mirror_sweep(dst, src);
    }
  };


  // Right-preconditioned flexible GMRES (Saad 1993), restarted after m
  // steps. It keeps z_j = P^{-1} v_j, so the update x += Z y needs no further
  // preconditioner application: SolverGMRES applies P once more per restart
  // cycle, i.e. with the exact sweep two sweeps per solve instead of one.
  // Convergence test (every step, and with the true residual at every
  // restart), Gram-Schmidt with re-orthogonalization, Givens rotations and
  // the iteration count follow SolverGMRES; deal.II's SolverFGMRES (9.5)
  // tests convergence only from the second step on. With must_converge =
  // false, reaching the iteration limit is not an error (inner solves).
  template <int ds, typename VT, typename MatrixType, typename PreconditionerType>
  void fgmres(const MatrixType &        A,
              VT &                      x,
              const VT &                b,
              const PreconditionerType &P,
              SolverControl &           control,
              const unsigned int        m,
              const bool                must_converge = true)
  {
    // the operator and the preconditioner must act on the angular
    // dimension of the caller
    static_assert(MatrixType::nds == ds, "fgmres: operator with a different angular dimension");
    static_assert(PreconditionerType::nds == ds, "fgmres: preconditioner with a different angular dimension");
    // basis vectors from deal.II's pool, reused by the next solve
    GrowingVectorMemory<VT>                         memory;
    std::vector<typename VectorMemory<VT>::Pointer> pool;
    std::vector<VT *>                               V, Z;
    const auto                                              allocate = [&]() {
      pool.emplace_back(memory);
      pool.back()->reinit(x, true);
      return pool.back().get();
    };
    FullMatrix<double>   H(m, m);
    Vector<double>       gamma(m + 1), cs(m), sn(m), h(m + 1), y(m);
    const double         eps             = std::numeric_limits<double>::epsilon();
    bool                 reorthogonalize = false;
    unsigned int         step            = 0;
    double               rho             = 0;
    SolverControl::State state           = SolverControl::iterate;
    V.push_back(allocate());
    VT &r = *V[0];
    for (;;)
    {
      A.vmult(r, x);
      r.sadd(-1., 1., b);
      rho   = r.l2_norm();
      state = control.check(step, rho);
      if (state != SolverControl::iterate)
        break;
      gamma    = 0;
      gamma(0) = rho;
      r *= 1. / rho;
      unsigned int dim = 0;
      for (unsigned int j = 0; j < m && state == SolverControl::iterate; ++j)
      {
        ++step;
        if (Z.size() == j)
        {
          Z.push_back(allocate());
          V.push_back(allocate());
        }
        P.vmult(*Z[j], *V[j]);
        A.vmult(*V[j + 1], *Z[j]);
        dim = j + 1;

        // modified Gram-Schmidt; a second pass from the first loss of
        // orthogonality on (checked every 5th step)
        VT &         w        = *V[j + 1];
        const bool   consider = !reorthogonalize && j % 5 == 4;
        const double w_start  = consider ? w.l2_norm() : 0.;
        double       s        = 0;
        for (unsigned int i = 0; i <= j; ++i)
          h(i) = 0;
        for (int pass = 0; pass < 2; ++pass)
        {
          double hi = w * *V[0];
          h(0) += hi;
          for (unsigned int i = 1; i <= j; ++i)
          {
            hi = w.add_and_dot(-hi, *V[i - 1], *V[i]);
            h(i) += hi;
          }
          s = std::sqrt(w.add_and_dot(-hi, *V[j], w));
          if (pass == 0 && consider && !(s > 10. * w_start * std::sqrt(eps)))
            reorthogonalize = true;
          if (!reorthogonalize)
            break;
        }
        h(j + 1) = s;
        if (s != 0)
          w *= 1. / s;

        // Givens rotations: H upper triangular, |gamma(j+1)| = residual
        for (unsigned int i = 0; i < j; ++i)
        {
          const double t = h(i);
          h(i)           = cs(i) * t + sn(i) * h(i + 1);
          h(i + 1)       = -sn(i) * t + cs(i) * h(i + 1);
        }
        const double r = 1. / std::sqrt(h(j) * h(j) + h(j + 1) * h(j + 1));
        sn(j)          = h(j + 1) * r;
        cs(j)          = h(j) * r;
        h(j)           = cs(j) * h(j) + sn(j) * h(j + 1);
        gamma(j + 1)   = -sn(j) * gamma(j);
        gamma(j) *= cs(j);
        for (unsigned int i = 0; i <= j; ++i)
          H(i, j) = h(i);
        rho   = std::fabs(gamma(j + 1));
        state = control.check(step, rho);
      }
      for (int i = int(dim) - 1; i >= 0; --i)
      {
        double t = gamma(i);
        for (unsigned int k = i + 1; k < dim; ++k)
          t -= H(i, k) * y(k);
        y(i) = t / H(i, i);
      }
      for (unsigned int i = 0; i < dim; ++i)
        x.add(y(i), *Z[i]);
      if (state != SolverControl::iterate)
        break;
    }
    AssertThrow(state == SolverControl::success || (!must_converge && state == SolverControl::failure),
                SolverControl::NoConvergence(step, rho));
  }


  // The coarse space of coarse=mirror (see MirrorCoarse): mirror axes,
  // boxes, Galerkin operator on rank 0, groups of mirror images and the
  // order of the coarse sweep
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::setup_mirror(const int box_id)
  {
    TimerOutput::Scope t(timer, "coarse space");
    Timer              clock;
    AssertThrow(!prm.hp && prm.degrees == "uniform", ExcMessage("coarse=mirror needs uniform degrees"));
    const ElementFE &  E0 = base_fe();
    const unsigned int n = E0.n, nS = E0.nS;
    const auto &       face_dofs = E0.face_dofs;
    if (!mirror)
    {
      mirror   = std::make_unique<MirrorCoarse>();
      bool any = false;
      for (int d = 0; d < dx; ++d)
      {
        bool m = true;
        for (int side = 0; side < 2; ++side)
        {
          const auto it = optics.walls.find(2 * d + side);
          m = m && it != optics.walls.end() && it->second.rho_s == 1.0 && !it->second.fresnel &&
              it->second.rho_d == 0.0 && it->second.a_b == 0.0;
        }
        mirror->axis[d] = m;
        any             = any || m;
      }
      AssertThrow(any, ExcMessage("coarse=mirror needs a pair of mirrors: walls 2d and 2d+1 with rho_s = 1"));
      // functions of the other coordinates only are in the DG space if every
      // coarse cell spans [0, 1] along the mirror axes (one tree across)
      for (const auto &cell : coarse_space.active_cell_iterators())
        for (unsigned int v = 0; v < cell->n_vertices(); ++v)
          for (int d = 0; d < dx; ++d)
            if (mirror->axis[d])
            {
              const Point<dx> &p  = cell->vertex(v);
              const Point<dx> &q  = cell->vertex(v & ~(1u << d));
              bool             ok = std::abs(p[d] - double((v >> d) & 1)) < 1e-12;
              for (int e = 0; e < dx; ++e)
                ok = ok && (e == d || std::abs(p[e] - q[e]) < 1e-12);
              AssertThrow(ok, ExcMessage("coarse=mirror: the coarse cells must span [0, 1] along the mirror axes"));
            }
    }
    if (!mirror_struct)
      mirror_struct = std::make_unique<MirrorStruct>();
    MirrorCoarse &M = *mirror;

    // the cells of the coarse space: all the local cells (dn = 0) or the
    // cells of one frequency box (dn >= 1: the coarse space of a box is
    // built and released with the box)
    const int32_t c0 = box_id >= 0 ? box.i0 : 0;
    const int32_t c1 = box_id >= 0 ? box.i1 : forest->n_local();

    // boxes: the maximal projections of the leaves (dyadic, so they tile
    // the projected phase space)
    std::vector<CellD> mine;
    for (int32_t i = c0; i < c1; ++i)
    {
      CellD p = forest->local_cell(i);
      for (int d = 0; d < dx; ++d)
        if (M.axis[d])
          p.x[d] = 0;
      if constexpr (dn >= 1) // the coarse basis is constant in the frequency
        for (int d = 0; d < dn; ++d)
          p.x[dx + ds + d] = 0;
      mine.push_back(p);
    }
    std::sort(mine.begin(), mine.end());
    mine.erase(std::unique(mine.begin(), mine.end()), mine.end());
    const unsigned int P     = Utilities::MPI::n_mpi_processes(op_comm);
    int                bytes = mine.size() * sizeof(CellD);
    std::vector<int>   counts(P), displs(P, 0);
    MPI_Allgather(&bytes, 1, MPI_INT, counts.data(), 1, MPI_INT, op_comm);
    for (unsigned int r = 1; r < P; ++r)
      displs[r] = displs[r - 1] + counts[r - 1];
    std::vector<CellD> all((displs.back() + counts.back()) / sizeof(CellD));
    MPI_Allgatherv(mine.data(), bytes, MPI_BYTE, all.data(), counts.data(), displs.data(), MPI_BYTE, op_comm);
    std::sort(all.begin(), all.end());
    all.erase(std::unique(all.begin(), all.end()), all.end());
    M.boxes.clear();
    for (const auto &p : all)
    {
      bool maximal = true;
      for (CellD q = p; q.level > 0 && maximal;)
      {
        q       = q.parent();
        maximal = !std::binary_search(all.begin(), all.end(), q);
      }
      if (maximal)
        M.boxes.push_back(p);
    }
    unsigned int n_kept = 0;
    for (int d = 0; d < dx; ++d)
      n_kept += !M.axis[d];
    M.nb   = (1u << n_kept) * nS;
    M.size = M.boxes.size() * M.nb;
    M.of_local.assign(forest->n_local(), -1);
    for (int32_t i = c0; i < c1; ++i)
      M.of_local[i] = mirror_box(forest->local_cell(i));

    // Galerkin products P_i^T A_ij P_j of the local rows; blocks from mirror
    // reflections (kind 1) and reflections at interfaces (kind 2) are marked
    const unsigned int nb = M.nb;
    struct Block
    {
      int                 kind = 0;
      std::vector<double> v;
    };
    std::map<std::pair<int32_t, int32_t>, Block> blocks;
    std::vector<double> Pi(n * nb), Pj(n * nb), Ai(n * n), T(n * nb), e(n), col(n);
    const int32_t        cell0 = c0;
    const auto add = [&](const int32_t I, const int32_t J, const int kind, const std::vector<unsigned int> *rows) {
      Block &blk = blocks[{I, J}];
      blk.kind |= kind;
      blk.v.resize(nb * nb, 0.0);
      const unsigned int nr = rows ? rows->size() : n;
      for (unsigned int a = 0; a < nr; ++a)
      {
        const double *pa = &Pi[(rows ? (*rows)[a] : a) * nb];
        for (unsigned int b = 0; b < nb; ++b)
          if (pa[b] != 0.0)
            for (unsigned int d = 0; d < nb; ++d)
              blk.v[b * nb + d] += pa[b] * T[a * nb + d];
      }
    };
    for (int32_t i = cell0; i < c1; ++i)
    {
      const CellD & c = forest->local_cell(i);
      const int32_t I = M.of_local[i];
      mirror_prolongation(c, I, Pi.data());
      if constexpr (dn >= 1)
        // the frequency boxes: T = A_ii Pi straight from the LU of A_ii (the
        // factors are applied to the nb columns of Pi, A_ii is never formed).
        // The same product as the path below, up to round-off; that path is
        // kept for dn = 0 unchanged.
        lu_vmult_block(&diag[size_t(i) * n * n], &piv[size_t(i) * n], n, nb, Pi.data(), T.data());
      else
      {
        for (unsigned int k = 0; k < n; ++k) // A_ii from its LU
        {
          std::fill(e.begin(), e.end(), 0.0);
          e[k] = 1;
          lu_vmult(&diag[size_t(i) * n * n], &piv[size_t(i) * n], n, e.data(), col.data());
          for (unsigned int a = 0; a < n; ++a)
            Ai[a * n + k] = col[a];
        }
        std::fill(T.begin(), T.end(), 0.0);
        for (unsigned int a = 0; a < n; ++a)
          for (unsigned int c2 = 0; c2 < n; ++c2)
            if (Ai[a * n + c2] != 0.0)
              for (unsigned int d = 0; d < nb; ++d)
                T[a * nb + d] += Ai[a * n + c2] * Pi[c2 * nb + d];
      }
      add(I, I, 0, nullptr);
      for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
      {
        const OffBlock &ob = offs[k];
        const CellD &   cj = ob.col >= 0 ? forest->local_cell(ob.col) : forest->ghost_cells()[-ob.col - 1];
        const int32_t   J  = mirror_box(cj);
        mirror_prolongation(cj, J, Pj.data());
        int kind = 0, bid;
        if (ob.frow < 2 * dx)
        {
          const int fk = face_kind(c, ob.frow, bid);
          if (fk == 1 && bid < 2 * dx && M.axis[bid / 2])
            kind = 1;
          else if (fk == 2 && ob.fcol == ob.frow)
            kind = 2;
        }
        const auto &  rows = face_dofs[ob.frow];
        const auto &  cols = face_dofs[ob.fcol];
        const double *B    = &off_vals[ob.offset];
        std::fill(T.begin(), T.begin() + rows.size() * nb, 0.0);
        for (unsigned int a = 0; a < rows.size(); ++a)
          for (unsigned int c2 = 0; c2 < cols.size(); ++c2)
            if (B[a * cols.size() + c2] != 0.0)
              for (unsigned int d = 0; d < nb; ++d)
                T[a * nb + d] += B[a * cols.size() + c2] * Pj[cols[c2] * nb + d];
        add(I, J, kind, &rows);
      }
    }

    // to rank 0: (I, J, kind, values)
    std::vector<double> buf;
    buf.reserve(blocks.size() * (3 + nb * nb));
    for (const auto &kv : blocks)
    {
      buf.push_back(kv.first.first);
      buf.push_back(kv.first.second);
      buf.push_back(kv.second.kind);
      buf.insert(buf.end(), kv.second.v.begin(), kv.second.v.end());
    }
    blocks.clear();
    int cnt = buf.size();
    MPI_Gather(&cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, op_root, op_comm);
    std::vector<double> allb;
    if (op_rank == op_root)
    {
      for (unsigned int r = 1; r < P; ++r)
        displs[r] = displs[r - 1] + counts[r - 1];
      allb.resize(size_t(displs.back()) + counts.back());
    }
    MPI_Gatherv(buf.data(), cnt, MPI_DOUBLE, allb.data(), counts.data(), displs.data(), MPI_DOUBLE, op_root,
                op_comm);
    buf = std::vector<double>();
    if (op_rank == op_root)
    {
      for (size_t p = 0; p < allb.size(); p += 3 + nb * nb)
      {
        Block &blk = blocks[{int32_t(allb[p]), int32_t(allb[p + 1])}];
        blk.kind |= int(allb[p + 2]);
        blk.v.resize(nb * nb, 0.0);
        for (unsigned int a = 0; a < nb * nb; ++a)
          blk.v[a] += allb[p + 3 + a];
      }
      allb = std::vector<double>();
      const int32_t NB = M.boxes.size();
      // The structure of the operator (the rows, the columns, the kind of
      // every block, the groups of the mirror images, their use in the sweep
      // and the sweep order) depends only on the geometry of the phase space
      // (the couplings between the coarse boxes and their kind), not on the
      // coefficients. With a frequency axis it is the same for every
      // frequency box: it is computed once and reused. Only the values of
      // the blocks and their LU depend on the coefficients of the box.
      MirrorStruct &S = *mirror_struct;
      bool          same = S.valid && S.nb == nb && (int32_t)S.col.size() == (int32_t)blocks.size() &&
                  S.row_start.size() == (size_t)NB + 1;
      if (same) // the same blocks, in the same rows, with the same kind
      {
        std::vector<int64_t> rs(NB + 1, 0);
        for (const auto &kv : blocks)
          ++rs[kv.first.first + 1];
        for (int32_t I = 0; I < NB; ++I)
          rs[I + 1] += rs[I];
        same = (rs == S.row_start);
        if (same)
        {
          size_t q = 0;
          for (const auto &kv : blocks)
          {
            if (S.col[q] != kv.first.second || S.kinds[q] != kv.second.kind)
            {
              same = false;
              break;
            }
            ++q;
          }
        }
      }
      if (same)
      {
        // the cached structure
        M.row_start   = S.row_start;
        M.col         = S.col;
        M.use         = S.use;
        M.group_start = S.group_start;
        M.group_box   = S.group_box;
        M.group_order = S.group_order;
        M.lu_start    = S.lu_start;
        // the values of the blocks: they depend on the coefficients
        M.val.clear();
        M.val.reserve(blocks.size() * nb * nb);
        for (const auto &kv : blocks)
          M.val.insert(M.val.end(), kv.second.v.begin(), kv.second.v.end());
        blocks.clear();
      }
      else
      {
        S.nb = nb;
        S.row_start.assign(NB + 1, 0);
        S.col.clear();
        S.kinds.clear();
        for (const auto &kv : blocks) // sorted by rows
        {
          ++S.row_start[kv.first.first + 1];
          S.col.push_back(kv.first.second);
          S.kinds.push_back(kv.second.kind);
        }
        for (int32_t I = 0; I < NB; ++I)
          S.row_start[I + 1] += S.row_start[I];

      // groups: the mirror images of a box (connected by mirror blocks), at
      // most 2^(mirror axes) boxes (on meshes that are not mirror-symmetric
      // the remaining mirror couplings are ordinary ones)
        std::vector<int32_t> root(NB), gsize(NB, 1);
        std::iota(root.begin(), root.end(), 0);
        const auto find = [&](int32_t a) {
          while (root[a] != a)
            a = root[a] = root[root[a]];
          return a;
        };
        int32_t max_group = 1;
        for (int d = 0; d < dx; ++d)
          max_group *= M.axis[d] ? 2 : 1;
        for (int32_t I = 0; I < NB; ++I)
          for (int64_t q = S.row_start[I]; q < S.row_start[I + 1]; ++q)
            if (S.kinds[q] & 1)
            {
              const int32_t a = find(I), b = find(S.col[q]);
              if (a != b && gsize[a] + gsize[b] <= max_group)
              {
                root[a] = b;
                gsize[b] += gsize[a];
              }
            }
        S.group_of_box.assign(NB, -1);
        S.group_start.assign(1, 0);
        S.group_box.clear();
        {
          std::map<int32_t, std::vector<int32_t>> members;
          for (int32_t I = 0; I < NB; ++I)
            members[find(I)].push_back(I);
          for (const auto &m : members)
          {
            for (const int32_t I : m.second)
            {
              S.group_of_box[I] = S.group_start.size() - 1;
              S.group_box.push_back(I);
            }
            S.group_start.push_back(S.group_box.size());
          }
        }
        const int32_t NG = S.group_start.size() - 1;

        // the blocks in the diagonal of a group (use 2): the LU of the
        // groups' diagonal blocks is factored below, with the values of the
        // blocks (which depend on the coefficients of the box)
        S.use.assign(S.col.size(), 0);
        S.lu_start.assign(NG + 1, 0);
        for (int32_t g = 0; g < NG; ++g)
        {
          const int64_t k = S.group_start[g + 1] - S.group_start[g];
          S.lu_start[g + 1] = S.lu_start[g] + k * nb * k * nb;
        }
        for (int32_t g = 0; g < NG; ++g)
          for (unsigned int a = 0; a < (unsigned int)(S.group_start[g + 1] - S.group_start[g]); ++a)
          {
            const int32_t I = S.group_box[S.group_start[g] + a];
            for (int64_t q = S.row_start[I]; q < S.row_start[I + 1]; ++q)
              if (S.group_of_box[S.col[q]] == g)
                S.use[q] = 2;
          }

        // sweep order of the groups: flow order (Kahn) without the interface
        // reflections; remaining cycles broken at the waiting group of smallest
        // priority = mean direction . centre, as on the fine level
        std::vector<double> prio(NG, std::numeric_limits<double>::max());
        for (int32_t g = 0; g < NG; ++g)
          for (int64_t a = S.group_start[g]; a < S.group_start[g + 1]; ++a)
          {
            const CellD &         B = M.boxes[S.group_box[a]];
            std::array<double, 2> lo, hi;
            ps.angular_box(B, lo, hi);
            double        xc[3] = {0.5, 0.5, 0.5};
            Point<dx>     x;
            Tensor<2, dx> J;
            map(geo(B), xc, x, J);
            prio[g] = std::min(prio[g], direction(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])) * x);
          }
        std::vector<int32_t> indeg(NG, 0), out_start(NG + 1, 0), out;
        const auto           edge = [&](const int32_t I, const int64_t q) {
          return S.use[q] != 2 && !(S.kinds[q] & 2) && S.group_of_box[S.col[q]] != S.group_of_box[I];
        };
        for (int32_t I = 0; I < NB; ++I)
          for (int64_t q = S.row_start[I]; q < S.row_start[I + 1]; ++q)
            if (edge(I, q))
            {
              ++indeg[S.group_of_box[I]];
              ++out_start[S.group_of_box[S.col[q]] + 1];
            }
        for (int32_t g = 0; g < NG; ++g)
          out_start[g + 1] += out_start[g];
        out.resize(out_start[NG]);
        {
          std::vector<int32_t> fill(out_start.begin(), out_start.end() - 1);
          for (int32_t I = 0; I < NB; ++I)
            for (int64_t q = S.row_start[I]; q < S.row_start[I + 1]; ++q)
              if (edge(I, q))
                out[fill[S.group_of_box[S.col[q]]]++] = S.group_of_box[I];
        }
        using Item = std::pair<double, int32_t>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> ready;
        std::set<Item>                                                    waiting;
        std::vector<char>                                                 queued(NG, 0);
        for (int32_t g = 0; g < NG; ++g)
          if (indeg[g] == 0)
          {
            ready.push({prio[g], g});
            queued[g] = 1;
          }
          else
            waiting.insert({prio[g], g});
        S.group_order.clear();
        while (int32_t(S.group_order.size()) < NG)
        {
          if (ready.empty())
          {
            const Item it = *waiting.begin();
            waiting.erase(waiting.begin());
            ready.push(it);
            queued[it.second] = 1;
          }
          const int32_t g = ready.top().second;
          ready.pop();
          S.group_order.push_back(g);
          for (int32_t k = out_start[g]; k < out_start[g + 1]; ++k)
          {
            const int32_t h = out[k];
            if (--indeg[h] == 0 && !queued[h])
            {
              waiting.erase({prio[h], h});
              ready.push({prio[h], h});
              queued[h] = 1;
            }
          }
        }
        std::vector<int32_t> pos(NG);
        for (int32_t k = 0; k < NG; ++k)
          pos[S.group_order[k]] = k;
        for (int32_t I = 0; I < NB; ++I)
          for (int64_t q = S.row_start[I]; q < S.row_start[I + 1]; ++q)
            if (S.use[q] != 2)
              S.use[q] = pos[S.group_of_box[S.col[q]]] < pos[S.group_of_box[I]];
        S.valid = true;
        // the structure of the operator
        M.row_start   = S.row_start;
        M.col         = S.col;
        M.use         = S.use;
        M.group_start = S.group_start;
        M.group_box   = S.group_box;
        M.group_order = S.group_order;
        M.lu_start    = S.lu_start;
        // the values of the blocks: they depend on the coefficients of the box
        M.val.clear();
        M.val.reserve(blocks.size() * nb * nb);
        for (const auto &kv : blocks)
          M.val.insert(M.val.end(), kv.second.v.begin(), kv.second.v.end());
        blocks.clear();
      }
      // LU of the groups' diagonal blocks: the values depend on the
      // coefficients of the box
      const int32_t NG = M.group_start.size() - 1;
      M.lu.assign(M.lu_start[NG], 0.0);
      M.piv.assign(M.group_box.size() * nb, 0);
      for (int32_t g = 0; g < NG; ++g)
      {
        const unsigned int k  = M.group_start[g + 1] - M.group_start[g];
        double *           Lg = &M.lu[M.lu_start[g]];
        for (unsigned int a = 0; a < k; ++a)
        {
          const int32_t I = M.group_box[M.group_start[g] + a];
          for (int64_t q = M.row_start[I]; q < M.row_start[I + 1]; ++q)
            if (S.group_of_box[M.col[q]] == g)
            {
              const unsigned int c2 = std::find(&M.group_box[M.group_start[g]], &M.group_box[M.group_start[g + 1]],
                                                M.col[q]) -
                                      &M.group_box[M.group_start[g]];
              for (unsigned int r = 0; r < nb; ++r)
                for (unsigned int s = 0; s < nb; ++s)
                  Lg[(a * nb + r) * k * nb + c2 * nb + s] = M.val[q * nb * nb + r * nb + s];
            }
        }
        lu_factor(Lg, &M.piv[M.group_start[g] * nb], k * nb);
      }
    }
    M.setup_time = Utilities::MPI::max(clock.wall_time(), comm);
    M.n_solves = M.n_inner = 0;
  }


  // the box containing the projection of c
  template <int dx, int ds, int dn>
  int32_t Problem<dx, ds, dn>::mirror_box(const CellD &c) const
  {
    CellD p = c;
    for (int d = 0; d < dx; ++d)
      if (mirror->axis[d])
        p.x[d] = 0;
    if constexpr (dn >= 1) // the coarse basis is constant in the frequency
      for (int d = 0; d < dn; ++d)
        p.x[dx + ds + d] = 0;
    for (;;)
    {
      const auto it = std::lower_bound(mirror->boxes.begin(), mirror->boxes.end(), p);
      if (it != mirror->boxes.end() && *it == p)
        return it - mirror->boxes.begin();
      AssertThrow(p.level > 0, ExcInternalError());
      p = p.parent();
    }
  }


  // P[a * nb + b] = coarse basis function b of the box at the node a of
  // element c: constant along the mirror axes, Q1 in the other coordinates
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::mirror_prolongation(const CellD &c, const int32_t box, double *P) const
  {
    const ElementFE &  E0    = base_fe();
    const unsigned int nX = E0.nX, nS = E0.nS;
    const unsigned int nN = E0.nN;
    const auto &       fe    = E0.fe;
    const CellD &      B     = mirror->boxes[box];
    const double       scale = double(c.length()) / B.length();
    const unsigned int nbx   = mirror->nb / nS;
    double             vs[64];
    for (unsigned int ix = 0; ix < nX; ++ix)
      for (unsigned int is = 0; is < nS; ++is)
      {
        double xi[D];
        fe.X.node(ix, xi);
        fe.S.node(is, xi + dx);
        if constexpr (dn >= 1) // the coarse basis is constant in the frequency
          for (int d = 0; d < dn; ++d)
            xi[dx + ds + d] = 0.0;
        for (int d = 0; d < D; ++d)
          xi[d] = scale * xi[d] + double(c.x[d] - B.x[d]) / B.length();
        fe.S.values(xi + dx, vs);
        double *row = P + size_t(ix * nS + is) * mirror->nb;
        for (unsigned int jb = 0; jb < nbx; ++jb)
        {
          double       vx  = 1;
          unsigned int bit = 0;
          for (int d = 0; d < dx; ++d)
            if (!mirror->axis[d])
              vx *= ((jb >> bit++) & 1) ? xi[d] : 1.0 - xi[d];
          for (unsigned int js = 0; js < nS; ++js)
            row[jb * nS + js] = vx * vs[js];
        }
        if constexpr (dn >= 1)
          for (unsigned int in = 1; in < nN; ++in)
            std::copy(row, row + mirror->nb, P + size_t((ix * nS + is) * nN + in) * mirror->nb);
      }
  }


  // rc = P^T r on rank 0 (the coarse test functions are sums of fine ones)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::mirror_restrict(const VectorType &r, Vector<double> &rc) const
  {
    const unsigned int  nb = mirror->nb, n = base_fe().n;
    std::vector<double> P(n * nb);
    rc.reinit(mirror->size);
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const int32_t b = mirror->of_local[i];
      mirror_prolongation(forest->local_cell(i), b, P.data());
      const double *ri = r.begin() + size_t(i) * n;
      double *      rb = rc.begin() + size_t(b) * nb;
      for (unsigned int a = 0; a < n; ++a)
        if (ri[a] != 0.0)
          for (unsigned int k = 0; k < nb; ++k)
            rb[k] += P[a * nb + k] * ri[a];
    }
    MPI_Reduce(op_rank == op_root ? MPI_IN_PLACE : rc.begin(), rc.begin(), rc.size(), MPI_DOUBLE, MPI_SUM, op_root,
               op_comm);
  }


  // z = P ec (ec on all ranks)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::mirror_prolongate(const Vector<double> &ec, VectorType &z) const
  {
    const unsigned int  nb = mirror->nb, n = base_fe().n;
    std::vector<double> P(n * nb);
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const int32_t b = mirror->of_local[i];
      mirror_prolongation(forest->local_cell(i), b, P.data());
      const double *eb = ec.begin() + size_t(b) * nb;
      double *      zi = z.begin() + size_t(i) * n;
      for (unsigned int a = 0; a < n; ++a)
      {
        double v = 0;
        for (unsigned int k = 0; k < nb; ++k)
          v += P[a * nb + k] * eb[k];
        zi[a] = v;
      }
    }
  }


  // y = -P^T (S + D) P x on rank 0 (D: diffuse and BRDF walls), x given by
  // rank 0 (all ranks call this)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::mirror_fine(const Vector<double> &x, Vector<double> &y) const
  {
    Vector<double> xa(mirror->size);
    if (op_rank == op_root)
      xa = x;
    MPI_Bcast(xa.begin(), xa.size(), MPI_DOUBLE, op_root, op_comm);
    VectorType z(partitioner), w(partitioner);
    mirror_prolongate(xa, z);
    if (n_bslots > 0)
      apply_diffuse(z, w);
    if (brdf_K > 0)
      apply_brdf(z, w);
    if (any_scattering)
    {
      VectorType s(partitioner);
      apply_scattering(z, s);
      w -= s;
    }
    mirror_restrict(w, y);
  }


  // dst = P^T (A - S) P src (rank 0; the other ranks wait in mirror_solve)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::mirror_vmult(Vector<double> &dst, const Vector<double> &src) const
  {
    const MirrorCoarse &M  = *mirror;
    const unsigned int  nb = M.nb;
    if (any_scattering || n_bslots > 0 || brdf_K > 0)
    {
      int go = 1;
      MPI_Bcast(&go, 1, MPI_INT, op_root, op_comm);
      mirror_fine(src, dst);
    }
    else
      dst.reinit(src.size());
    for (size_t I = 0; I + 1 < M.row_start.size(); ++I)
      for (int64_t q = M.row_start[I]; q < M.row_start[I + 1]; ++q)
      {
        const double *B = &M.val[q * nb * nb];
        const double *x = src.begin() + size_t(M.col[q]) * nb;
        double *      y = dst.begin() + I * nb;
        for (unsigned int r = 0; r < nb; ++r)
        {
          double s = 0;
          for (unsigned int c = 0; c < nb; ++c)
            s += B[r * nb + c] * x[c];
          y[r] += s;
        }
      }
  }


  // block Gauss-Seidel sweep over the groups of the coarse operator (rank 0)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::mirror_sweep(Vector<double> &y, const Vector<double> &r) const
  {
    const MirrorCoarse &M  = *mirror;
    const unsigned int  nb = M.nb;
    double              rhs[max_block];
    y.reinit(r.size());
    for (const int32_t g : M.group_order)
    {
      const unsigned int k = M.group_start[g + 1] - M.group_start[g];
      for (unsigned int a = 0; a < k; ++a)
      {
        const int32_t I = M.group_box[M.group_start[g] + a];
        for (unsigned int c = 0; c < nb; ++c)
          rhs[a * nb + c] = r[size_t(I) * nb + c];
        for (int64_t q = M.row_start[I]; q < M.row_start[I + 1]; ++q)
          if (M.use[q] == 1)
          {
            const double *B  = &M.val[q * nb * nb];
            const double *yj = y.begin() + size_t(M.col[q]) * nb;
            for (unsigned int c = 0; c < nb; ++c)
            {
              double s = 0;
              for (unsigned int d = 0; d < nb; ++d)
                s += B[c * nb + d] * yj[d];
              rhs[a * nb + c] -= s;
            }
          }
      }
      lu_solve(&M.lu[M.lu_start[g]], &M.piv[M.group_start[g] * nb], k * nb, rhs);
      for (unsigned int a = 0; a < k; ++a)
        std::copy(rhs + a * nb, rhs + (a + 1) * nb, y.begin() + size_t(M.group_box[M.group_start[g] + a]) * nb);
    }
  }


  // ec = (P^T (A - S) P)^{-1} rc: FGMRES on rank 0 (rc there), ec on all
  // ranks; the other ranks serve the fine terms of mirror_vmult meanwhile
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::mirror_solve(Vector<double> &ec, const Vector<double> &rc) const
  {
    ++mirror->n_solves;
    ec.reinit(mirror->size);
    const bool fine = any_scattering || n_bslots > 0 || brdf_K > 0;
    if (op_rank == op_root)
    {
      SolverControl control(5000, prm.coarse_tol * rc.l2_norm());
      if (rc.l2_norm() > 0)
        fgmres<ds>(MirrorOperator<dx, ds, dn>{*this}, ec, rc, MirrorSweep<dx, ds, dn>{*this}, control, 100, false);
      mirror->n_inner += control.last_step();
      int go = 0;
      if (fine)
        MPI_Bcast(&go, 1, MPI_INT, op_root, op_comm);
    }
    else if (fine)
      for (;;)
      {
        int go;
        MPI_Bcast(&go, 1, MPI_INT, op_root, op_comm);
        if (!go)
          break;
        Vector<double> x, y;
        mirror_fine(x, y);
      }
    MPI_Bcast(ec.begin(), ec.size(), MPI_DOUBLE, op_root, op_comm);
  }


  // Without a coarse space: one transport sweep. With coarse=mirror: the
  // coarse correction first (exact if the residual is mirror-invariant), then
  // a sweep on the remaining residual.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::precondition(VectorType &dst, const VectorType &src) const
  {
    if (!mirror)
    {
      sweep(dst, src);
      return;
    }
    Vector<double> rc, ec;
    mirror_restrict(src, rc);
    mirror_solve(ec, rc);
    VectorType z(partitioner), t(partitioner);
    mirror_prolongate(ec, z);
    vmult(t, z);
    t.sadd(-1., 1., src);
    sweep(dst, t);
    dst += z;
  }


  // ---------------------------------------------------------------------
  // The solve per frequency box (dn >= 1)
  //
  // The frequency axis has no transport coupling: the cells of a
  // frequency box couple only to the cells of the same box. The boxes are
  // independent blocks of the operator and every box is solved on its
  // own: with its own Krylov basis (the memory of the basis is the size
  // of the box, not of the whole phase space), its own convergence test,
  // its own transport sweep and its own coarse space (built with the box
  // and released with it, so that the coarse operators of the boxes are
  // never in memory at the same time). The ranks that own no cell of the
  // box take part in the collectives but do no work.
  // ---------------------------------------------------------------------

  // The state of a frequency box: its local cells (a range of the local
  // cells: the global order is by tree and the trees of a frequency box
  // are consecutive), its flow order and its ghosts.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::build_box(const int k)
  {
    const int32_t N  = forest->n_local();
    int32_t       i0 = N, i1 = 0;
    for (int32_t i = 0; i < N; ++i)
      if (ps.tree_n(forest->local_cell(i).tree) == k)
      {
        if (i0 == N)
          i0 = i;
        i1 = i + 1;
      }
    box.id = k;
    box.i0 = i0;
    box.i1 = i1;
    // the flow order of the box: the flow order of the whole phase space
    // restricted to the box is a flow order of the box (the couplings
    // never leave the box)
    box.order.clear();
    for (const int32_t i : order)
      if (i >= i0 && i < i1)
        box.order.push_back(i);
    // the ghosts of the box: the ones its cells read
    box.n_ghost = 0;
    {
      std::vector<char> seen(forest->n_ghosts(), 0);
      for (int32_t i = i0; i < i1; ++i)
        for (int64_t j = row_start[i]; j < row_start[i + 1]; ++j)
          if (offs[j].col < 0)
          {
            const int32_t g = -offs[j].col - 1;
            if (!seen[g])
            {
              seen[g] = 1;
              ++box.n_ghost;
            }
          }
    }
  }


  // dst = A src on the box: the same as vmult(), with the cells outside
  // the box left at zero (the operator is block diagonal in the frequency:
  // the frequency axis has no transport coupling). The scattering and the
  // diffuse and BRDF walls are not built with a frequency axis.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::box_vmult(VectorType &dst, const VectorType &src) const
  {
    dst = 0;
    src.update_ghost_values();
    const double *s_loc = src.begin();
    double        xg[max_block], y[max_block];
    for (int32_t i = box.i0; i < box.i1; ++i)
    {
      const ElementFE &E = efe(i);
      double *         d = ldofs(dst, i);
      lu_vmult(&diag[diag_start[i]], &piv[layout.local_start[i]], E.n, ldofs(src, i), d);
      for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
      {
        const OffBlock &ob   = offs[k];
        const double *  xs   = ob.col >= 0 ? s_loc + layout.local_start[ob.col] :
                                            s_loc + layout.n_owned() + layout.ghost_start[-ob.col - 1];
        const auto &    rows = E.face_dofs[ob.frow];
        const auto &    cols = cfe(ob.col).face_dofs[ob.fcol];
        for (unsigned int j = 0; j < cols.size(); ++j)
          xg[j] = xs[cols[j]];
        const double *Bv = &off_vals[ob.offset];
        for (unsigned int a = 0; a < rows.size(); ++a)
        {
          double s = 0;
          for (unsigned int j = 0; j < cols.size(); ++j)
            s += Bv[a * cols.size() + j] * xg[j];
          y[a] = s;
        }
        for (unsigned int a = 0; a < rows.size(); ++a)
          d[rows[a]] += y[a];
      }
    }
    src.zero_out_ghost_values();
  }


  // The transport sweep of the box. The couplings never leave the box, so
  // the schedule of the whole phase space is used: the cells of the box
  // are solved in the same order and the same way as in the sweep of the
  // whole phase space, the values of the other boxes are never read.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::box_sweep(VectorType &dst, const VectorType &src) const
  {
    double *      y   = dst.begin();
    const double *r   = src.begin();
    const int     tag = n_sweeps++ % 8192;
    const double  t0  = MPI_Wtime();
    dst = 0; // the cells outside the box
    if (send_ranks.empty() && recv_ranks.empty())
    {
      for (const int32_t i : box.order)
        solve_element(i, y, r);
      sweep_time += MPI_Wtime() - t0;
      return;
    }

    const size_t         batch = 16 * (max_n + 1); // values of 16 elements
    std::vector<int32_t> deps(n_deps);
    std::priority_queue<int32_t, std::vector<int32_t>, std::greater<int32_t>> ready;
    for (const int32_t i : box.order)
      if (deps[i] == 0)
        ready.push(sweep_key[i]);

    std::vector<std::vector<double>> out(send_ranks.size());
    std::deque<std::vector<double>>  in_flight;
    std::vector<MPI_Request>         reqs;
    const auto                       flush = [&](const size_t d) {
      if (out[d].empty())
        return;
      in_flight.push_back(std::move(out[d]));
      out[d] = std::vector<double>();
      out[d].reserve(batch);
      reqs.emplace_back();
      MPI_Isend(in_flight.back().data(), in_flight.back().size(), MPI_DOUBLE, send_ranks[d], tag,
                sweep_comm, &reqs.back());
    };
    std::vector<double> in;
    int32_t             received = 0;
    const auto          receive  = [&](const bool block) {
      MPI_Status st;
      int        flag = 1, count;
      if (block)
        MPI_Probe(MPI_ANY_SOURCE, tag, sweep_comm, &st);
      else
        MPI_Iprobe(MPI_ANY_SOURCE, tag, sweep_comm, &flag, &st);
      if (!flag)
        return false;
      MPI_Get_count(&st, MPI_DOUBLE, &count);
      in.resize(count);
      MPI_Recv(in.data(), count, MPI_DOUBLE, st.MPI_SOURCE, tag, sweep_comm, MPI_STATUS_IGNORE);
      const int32_t *slot = &recv_ghost[recv_start[recv_index[st.MPI_SOURCE]]];
      for (int c = 0; c < count;)
      {
        const int32_t g  = slot[int32_t(in[c])];
        const int     ng = layout.n_ghost_dofs(g);
        std::copy(&in[c + 1], &in[c + 1 + ng], &ghost_vals[layout.ghost_start[g]]);
        c += ng + 1;
        ++received;
        for (int32_t k = gread_start[g]; k < gread_start[g + 1]; ++k)
          if (--deps[gread[k]] == 0)
            ready.push(sweep_key[gread[k]]);
      }
      return true;
    };

    int32_t last_depth = 0;
    for (int32_t n_done = 0; n_done < int32_t(box.order.size());)
    {
      if (ready.empty())
      {
        for (size_t d = 0; d < out.size(); ++d)
          flush(d);
        const double t1 = MPI_Wtime();
        receive(true);
        sweep_wait += MPI_Wtime() - t1;
        continue;
      }
      const int32_t key = ready.top();
      ready.pop();
      if (sweep_depth[key] < last_depth) // the more urgent values leave now
        for (size_t d = 0; d < out.size(); ++d)
          flush(d);
      last_depth      = sweep_depth[key];
      const int32_t i  = sweep_order[key];
      solve_element(i, y, r);
      ++n_done;
      for (int32_t k = down_start[i]; k < down_start[i + 1]; ++k)
        if (--deps[down[k]] == 0)
          ready.push(sweep_key[down[k]]);
      for (int32_t k = rout_start[i]; k < rout_start[i + 1]; ++k)
      {
        auto &o = out[rout[k].first];
        o.push_back(rout[k].second);
        o.insert(o.end(), y + layout.local_start[i], y + layout.local_start[i + 1]);
        if (o.size() >= batch)
          flush(rout[k].first);
      }
      if ((n_done & 31) == 0)
        while (receive(false))
          ;
    }
    for (size_t d = 0; d < out.size(); ++d)
      flush(d);
    const double t1 = MPI_Wtime();
    while (received < box.n_ghost) // the values of the ghosts of the box
      receive(true);
    MPI_Waitall(reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);
    sweep_wait += MPI_Wtime() - t1;
    sweep_time += MPI_Wtime() - t0;
  }


  // rc = P^T r on rank 0 (the coarse test functions are sums of fine ones)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::box_restrict(const VectorType &r, Vector<double> &rc) const
  {
    const unsigned int  nb = mirror->nb, n = base_fe().n;
    std::vector<double> P(n * nb);
    rc.reinit(mirror->size);
    for (int32_t i = box.i0; i < box.i1; ++i)
    {
      const int32_t b = mirror->of_local[i];
      mirror_prolongation(forest->local_cell(i), b, P.data());
      const double *ri = r.begin() + layout.local_start[i];
      double *      rb = rc.begin() + size_t(b) * nb;
      for (unsigned int a = 0; a < n; ++a)
        if (ri[a] != 0.0)
          for (unsigned int k = 0; k < nb; ++k)
            rb[k] += P[a * nb + k] * ri[a];
    }
    MPI_Reduce(op_rank == op_root ? MPI_IN_PLACE : rc.begin(), rc.begin(), rc.size(), MPI_DOUBLE, MPI_SUM, op_root,
               op_comm);
  }


  // z = P ec (ec on all ranks)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::box_prolongate(const Vector<double> &ec, VectorType &z) const
  {
    const unsigned int  nb = mirror->nb, n = base_fe().n;
    std::vector<double> P(n * nb);
    z = 0; // the cells outside the box
    for (int32_t i = box.i0; i < box.i1; ++i)
    {
      const int32_t b = mirror->of_local[i];
      mirror_prolongation(forest->local_cell(i), b, P.data());
      const double *eb = ec.begin() + size_t(b) * nb;
      double *      zi = z.begin() + layout.local_start[i];
      for (unsigned int a = 0; a < n; ++a)
      {
        double v = 0;
        for (unsigned int k = 0; k < nb; ++k)
          v += P[a * nb + k] * eb[k];
        zi[a] = v;
      }
    }
  }


  // The preconditioner of the box: without a coarse space one transport
  // sweep, with coarse=mirror the coarse correction of the box first and
  // then a sweep on the remaining residual.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::box_precondition(VectorType &dst, const VectorType &src) const
  {
    if (!mirror)
    {
      box_sweep(dst, src);
      return;
    }
    Vector<double> rc, ec;
    box_restrict(src, rc);
    mirror_solve(ec, rc);
    VectorType z(partitioner), t(partitioner);
    box_prolongate(ec, z);
    box_vmult(t, z);
    t.sadd(-1., 1., src);
    box_sweep(dst, t);
    dst += z;
  }


  // The solve of the frequency boxes: every box is solved on its own.
  template <int dx, int ds, int dn>
  unsigned int Problem<dx, ds, dn>::solve_by_box()
  {
    TimerOutput::Scope t(timer, "solve");
    // the exactly representable cases start from zero (the transferred
    // solution would already be exact)
    if (data.test_case == ProblemData<dx>::Case::equilibrium ||
        data.test_case == ProblemData<dx>::Case::linear || optics.discrete)
      solution = 0;
    unsigned int its = 0;
    double       t_setup = 0;
    // the work vectors of the boxes: the solution and the right hand side
    // of the box (the cells outside the box are zero)
    VectorType xb(partitioner), rb(partitioner);
    for (unsigned int k = 0; k < prm.nnu; ++k)
    {
      build_box(int(k));
      const int32_t nc      = box.i1 - box.i0;
      unsigned int  its_box = 0;
      double        t_box = 0, t_coarse = 0, nboxes = 0, ndofs = 0;
      // the coarse space of the box: it is built with the box and
      // released with it, so that the coarse operators of the boxes are
      // never in memory at the same time. All the ranks take part in the
      // collectives, the ranks that own no cell of the box contribute
      // nothing.
      if (prm.coarse == "mirror")
      {
        mirror.reset();
        setup_mirror(int(k));
        t_coarse = mirror->setup_time;
        nboxes   = mirror->boxes.size();
        ndofs    = mirror->size;
      }
      // the right hand side and the initial guess of the box (the cells
      // outside the box are zero: the operator is block diagonal in the
      // frequency)
      xb = 0;
      rb = 0;
      for (int32_t i = box.i0; i < box.i1; ++i)
      {
        std::copy(rhs.begin() + layout.local_start[i], rhs.begin() + layout.local_start[i + 1],
                  rb.begin() + layout.local_start[i]);
        std::copy(solution.begin() + layout.local_start[i], solution.begin() + layout.local_start[i + 1],
                  xb.begin() + layout.local_start[i]);
      }
      const double bnorm = rb.l2_norm();
      if (bnorm == 0)
      {
        for (int32_t i = box.i0; i < box.i1; ++i)
          std::fill(solution.begin() + layout.local_start[i], solution.begin() + layout.local_start[i + 1], 0.0);
      }
      else
      {
        SolverControl control(prm.max_its, prm.tol * bnorm);
        Timer          clock;
        fgmres<ds>(BoxOperator<dx, ds, dn>{*this}, xb, rb, BoxPreconditioner<dx, ds, dn>{*this}, control, 98);
        its_box = control.last_step();
        t_box   = clock.wall_time();
        // the solution of the box back into the global vector
        for (int32_t i = box.i0; i < box.i1; ++i)
        {
          const unsigned int n = base_fe().n;
          for (unsigned int a = 0; a < n; ++a)
            solution.begin()[layout.local_start[i] + a] += xb.begin()[layout.local_start[i] + a];
        }
      }
      // the report of the box
      double tmax[5] = {t_box, t_coarse, nboxes, ndofs,
                        double(mirror ? mirror->n_inner : 0u)};
      MPI_Allreduce(MPI_IN_PLACE, tmax, 5, MPI_DOUBLE, MPI_MAX, comm);
      its += its_box;
      t_setup += tmax[1];
      if (rank == 0)
        pcout << "      frequency box " << k << ": " << its_box << " iterations, " << std::setprecision(3) << tmax[0]
              << " s";
      if (rank == 0 && prm.coarse == "mirror")
        pcout << ", coarse space " << tmax[2] << " boxes, " << tmax[3] << " dofs, setup " << tmax[1] << " s, "
              << static_cast<unsigned int>(tmax[4]) << " coarse inner iterations";
      if (rank == 0)
        pcout << std::endl;
    }
    if (rank == 0 && prm.coarse == "mirror")
      pcout << "      coarse space of the boxes: " << t_setup << " s in total" << std::endl;
    return its;
  }


  template <int dx, int ds, int dn>
  unsigned int Problem<dx, ds, dn>::solve()
  {
    TimerOutput::Scope t(timer, "solve");
    // the frequency boxes are independent blocks of the operator: every
    // box is solved on its own (dn >= 1). The scattering is not built
    // with a frequency axis, so the blocks of the operator are the
    // elements themselves.
    if constexpr (dn >= 1)
      if (!any_scattering)
        return solve_by_box();
    // the exactly representable cases start from zero (the transferred
    // solution would already be exact)
    if (data.test_case == ProblemData<dx>::Case::equilibrium ||
        data.test_case == ProblemData<dx>::Case::linear || optics.discrete)
      solution = 0;
    const double       bnorm = rhs.l2_norm();
    if (bnorm == 0)
    {
      solution = 0;
      return 0;
    }
    if (prm.coarse == "mirror")
      setup_mirror();
    SolverControl control(prm.max_its, prm.tol * bnorm);
    fgmres<ds>(SystemOperator<dx, ds, dn>{*this}, solution, rhs, Preconditioner<dx, ds, dn>{*this}, control, 98);
    return control.last_step();
  }


  // ---------------------------------------------------------------------
  // Estimators beyond the face jumps (goal_estimate(), predict())
  //
  // Upwind DG in strong form: a(u, v) = sum_K \int_K (s.grad u + beta u) v
  // + \int_{dK-} |s.n| (u - u_up) v, with u_up = g on the inflow boundary,
  // and l(v) = \int q v. Element residual R = q - s.grad u_h - beta u_h,
  // r(u_h)(v) = l(v) - a(u_h, v) = sum_K r_K(u_h)(v) with
  //   r_K(u_h)(v) = \int_K R v + \int_{dK-} |s.n| (u_up - u_h) v.
  // The form is adjoint consistent, so for a linear J with adjoint z
  // (a(v, z) = J(v), transport along -s, z = 0 on the outflow boundary):
  //   J(u) - J(u_h) = r(u_h)(z) = r(u_h)(z - z_h)  for any z_h in V_h.
  // Indicators:
  //   residual  eta_K^2 = h_K^2 ||R||_K^2 + h_K || |s.n|^1/2 [u_h] ||_{dK-}^2
  //             (h_K the spatial size; L2-type estimate for transport)
  //   dwr       eta_K = r_K(u_h)(z~ - z_h): z_h the discrete adjoint
  //             (A^T z_h = j), z~ an enriched adjoint of degrees (px + 1,
  //             ps + 1), either from element problems with the downwind
  //             data z_h (dwr_adjoint=local) or from the enriched adjoint
  //             problem itself, solved by reverse sweeps of the element
  //             problems (dwr_adjoint=global; block Jacobi across ranks, exact
  //             in finitely many sweeps without cycles).
  // Element problems: with the data from outside the cell fixed (upwind for
  // the primal, downwind for the adjoint problem), the local Galerkin problem
  // on the cell in any basis; with the current basis it reproduces u_h|K
  // (up to quadrature). predict() solves it with px + 1, ps + 1 and on the
  // 2^D children (mini sweep) and returns ||u_o - u_0||^2 (and the same for
  // the adjoint): the error reduction the option would give if the upwind
  // data were exact (energy-type Pythagoras of nested Galerkin spaces).
  // ---------------------------------------------------------------------

  template <int dx, int ds, int dn>
  struct TransposedOperator
  {
    static constexpr int    nds = ds; // angular dimension of the operator
    const Problem<dx, ds, dn> &p;
    void                    vmult(VectorType &dst, const VectorType &src) const
    {
      p.vmult_T(dst, src);
    }
  };
  template <int dx, int ds, int dn>
  struct TransposedSweep
  {
    static constexpr int    nds = ds; // angular dimension of the operator
    const Problem<dx, ds, dn> &p;
    void                    vmult(VectorType &dst, const VectorType &src) const
    {
      p.sweep_T(dst, src);
    }
  };


  template <int dx, int ds, int dn>
  bool Problem<dx, ds, dn>::local_problems_ok() const
  {
    return !optics.graded && optics.walls.empty() && !(optics.fresnel_interfaces && optics.n) && !any_scattering &&
           !optics.mms && prm.coarse == "none";
  }


  // qoi=disk:x0:y0:r | ring:r0:w (ring around the centre of the box source /
  // of the unit square): the normalisation W and the exact value from the
  // exact scalar flux, in polar coordinates around the centre (40 Gauss
  // points in the radius, 256 / 2048 equal steps in the angle)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::setup_qoi()
  {
    if (prm.qoi.empty())
      return;
    AssertThrow(dx == 2, ExcMessage("qoi= is implemented for dim=2 (4D phase space)"));
    std::vector<double> v;
    std::string         kind;
    {
      std::stringstream ss(prm.qoi);
      std::string       item;
      std::getline(ss, kind, ':');
      while (std::getline(ss, item, ':'))
        v.push_back(std::stod(item));
    }
    if (kind == "disk")
    {
      AssertThrow(v.size() == 3, ExcMessage("qoi=disk:<x0>:<y0>:<r>"));
      qoi.type = 1;
      qoi.c[0] = v[0];
      qoi.c[1] = v[1];
      qoi.r    = v[2];
    }
    else if (kind == "ring")
    {
      AssertThrow(v.size() == 2, ExcMessage("qoi=ring:<r0>:<w>"));
      qoi.type = 2;
      for (int d = 0; d < dx; ++d)
        qoi.c[d] = data.test_case == ProblemData<dx>::Case::source ? data.source_centre(d) : 0.5;
      qoi.r = v[0];
      qoi.w = v[1];
      AssertThrow(qoi.w > 0 && qoi.w < qoi.r, ExcMessage("qoi ring: 0 < w < r0"));
    }
    else if (kind == "far" || kind == "efar")
    {
      const bool known = data.test_case == ProblemData<dx>::Case::source && data.has_exact_solution();
      AssertThrow(v.size() == 2 && v[1] > 0 && v[1] <= v[0], ExcMessage("qoi=far|efar:<r0>:<w>, 0 < w <= r0"));
      AssertThrow(kind == "efar" || known, ExcMessage("qoi=far needs case=source with sigma = 0 (the exact scalar flux)"));
      qoi.type     = 3;
      qoi.enriched = kind == "efar";
      for (int d = 0; d < dx; ++d)
        qoi.c[d] = data.test_case == ProblemData<dx>::Case::source ? data.source_centre(d) : 0.5;
      qoi.r = v[0];
      qoi.w = v[1];
      qoi.W = 1;
      Timer t;
      if (known) // exact errors (far: the weight; efar: diagnostics)
      {
        const unsigned int P = Utilities::MPI::n_mpi_processes(comm);
        far_n                = 1024;
        far_exact.assign(far_n * far_n, 0.0);
        for (unsigned int k = rank; k < far_n * far_n; k += P)
        {
          Point<dx> x;
          x[0] = (k % far_n + 0.5) / far_n;
          x[1] = (k / far_n + 0.5) / far_n;
          if (qoi.weight(x) > 0 || x.distance(qoi.c) > qoi.r - qoi.w - 2.0 / far_n)
            far_exact[k] = data.exact_scalar_flux(x);
        }
        MPI_Allreduce(MPI_IN_PLACE, far_exact.data(), far_exact.size(), MPI_DOUBLE, MPI_SUM, comm);
      }
      J_exact = std::numeric_limits<double>::quiet_NaN(); // per cycle
      pcout << "quantity of interest " << prm.qoi << ": \\int s (phi_r - phi_h) phi dx with phi_r = "
            << (qoi.enriched ? "phi~ (enriched forward solution)" : "phi (exact, oracle)");
      if (known)
        pcout << "; exact flux on a " << far_n << "^2 grid in " << std::setprecision(3) << t.wall_time() << " s";
      pcout << std::endl;
      return;
    }
    else
      AssertThrow(false, ExcMessage("qoi=disk:<x0>:<y0>:<r> | ring:<r0>:<w> | far|efar:<r0>:<w>"));
    const double       r0 = qoi.type == 1 ? 0.0 : qoi.r - qoi.w, r1 = qoi.reach();
    const QGauss<1>    gr(40);
    const unsigned int na = qoi.type == 1 ? 256 : 2048;
    const unsigned int P  = Utilities::MPI::n_mpi_processes(comm);
    const bool         exact = data.has_exact_solution() && !optics.exact && !optics.inflow && !optics.source;
    double             sum[2] = {0, 0};
    unsigned int       k      = 0;
    for (unsigned int a = 0; a < na; ++a)
      for (unsigned int q = 0; q < gr.size(); ++q, ++k)
        if (k % P == rank)
        {
          const double rho = r0 + (r1 - r0) * gr.point(q)[0], an = 2 * numbers::PI * (a + 0.5) / na;
          Point<dx>    x   = qoi.c;
          x[0] += rho * std::cos(an);
          x[1] += rho * std::sin(an);
          const double w = gr.weight(q) * (r1 - r0) * rho * 2 * numbers::PI / na * qoi.weight(x);
          sum[0] += w;
          if (exact && w != 0.0)
            sum[1] += w * data.exact_scalar_flux(x);
        }
    MPI_Allreduce(MPI_IN_PLACE, sum, 2, MPI_DOUBLE, MPI_SUM, comm);
    qoi.W   = sum[0];
    J_exact = exact ? sum[1] / sum[0] : std::numeric_limits<double>::quiet_NaN();
    bool inside = true;
    for (int d = 0; d < dx; ++d)
      inside = inside && qoi.c[d] - r1 >= 0 && qoi.c[d] + r1 <= 1;
    pcout << "quantity of interest " << prm.qoi << ": mean scalar flux with a smooth weight, W = " << std::setprecision(8)
          << qoi.W << ", exact J = " << std::setprecision(10) << J_exact << (inside ? "" : " (support leaves the unit square!)")
          << std::endl;
  }


  // jx[ix] = (2 /) W \int_c w(x) v_ix(x) dx (2: the symmetric half mu < 0 of
  // the 4D phase space), on 4 x (cell size / width of w) copies of a Gauss rule
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::qoi_spatial(const CellD &c, const ElementFE &E, double *jx) const
  {
    if (qoi.type == 3)
      return far_spatial(c, E, jx);
    std::fill(jx, jx + E.nX, 0.0);
    if (qoi.type == 0)
      return;
    const Geo g = geo(c);
    Point<dx> lo, hi;
    for (int v = 0; v < (1 << dx); ++v)
    {
      double xi[dx];
      for (int d = 0; d < dx; ++d)
        xi[d] = (v >> d) & 1;
      Point<dx>     x;
      Tensor<2, dx> J;
      map(g, xi, x, J);
      for (int d = 0; d < dx; ++d)
      {
        lo[d] = v == 0 ? x[d] : std::min(lo[d], x[d]);
        hi[d] = v == 0 ? x[d] : std::max(hi[d], x[d]);
      }
    }
    double dmin2 = 0, dmax2 = 0, h = 0;
    for (int d = 0; d < dx; ++d)
    {
      const double a = std::max({lo[d] - qoi.c[d], 0.0, qoi.c[d] - hi[d]});
      const double b = std::max(std::abs(lo[d] - qoi.c[d]), std::abs(hi[d] - qoi.c[d]));
      dmin2 += a * a;
      dmax2 += b * b;
      h = std::max(h, hi[d] - lo[d]);
    }
    if (std::sqrt(dmin2) >= qoi.reach() || (qoi.type == 2 && std::sqrt(dmax2) <= qoi.r - qoi.w))
      return;
    const unsigned int  n_sub = std::min(32, std::max(1, int(std::ceil(4 * h / qoi.width()))));
    const QIterated<dx> q(gauss1[E.px + 2], n_sub);
    const double        factor = (moment_factor()) / qoi.W;
    std::vector<double> vv(E.nX);
    for (unsigned int k = 0; k < q.size(); ++k)
    {
      double xi[dx];
      for (int d = 0; d < dx; ++d)
        xi[d] = q.point(k)[d];
      Point<dx>     x;
      Tensor<2, dx> J;
      map(g, xi, x, J);
      const double wq = qoi.weight(x);
      if (wq == 0.0)
        continue;
      E.fe.X.values(xi, vv.data());
      const double f = factor * wq * determinant(J) * q.weight(k);
      for (unsigned int ix = 0; ix < E.nX; ++ix)
        jx[ix] += f * vv[ix];
    }
  }


  // qoi=far: the exact scalar flux, bilinear on the cell-centred grid
  template <int dx, int ds, int dn>
  double Problem<dx, ds, dn>::far_exact_at(const Point<dx> &x) const
  {
    const int    n = far_n;
    const double u = x[0] * n - 0.5, v = x[1] * n - 0.5;
    const int    i = std::min(n - 2, std::max(0, int(std::floor(u))));
    const int    j = std::min(n - 2, std::max(0, int(std::floor(v))));
    const double a = std::min(1.0, std::max(0.0, u - i)), b = std::min(1.0, std::max(0.0, v - j));
    const double *f = &far_exact[size_t(j) * n + i];
    return (1 - b) * ((1 - a) * f[0] + a * f[1]) + b * ((1 - a) * f[n] + a * f[n + 1]);
  }


  // phi_h at the reference point xi of the moment-mesh node (far_coef)
  template <int dx, int ds, int dn>
  double Problem<dx, ds, dn>::far_phi_h(const int32_t node, const double *xi) const
  {
    std::vector<double> v(nXm);
    mX->values(xi, v.data());
    double phi = 0;
    for (unsigned int i = 0; i < nXm; ++i)
      phi += far_coef[(size_t(node) * nXm + i) * n_mom] * v[i];
    return std::sqrt(4 * numbers::PI) * phi;
  }


  // efar: phi~ at the reference point xi of a leaf, by Lagrange
  // interpolation of its values at the far_m^dx Gauss points (exact: phi~
  // has degree <= max px + 1 < far_m on the leaf)
  template <int dx, int ds, int dn>
  double Problem<dx, ds, dn>::far_ref_at(const int32_t leaf, const double *xi) const
  {
    const QGauss<1> &   g1 = gauss1[far_m];
    const unsigned int  m  = far_m;
    std::vector<double> L(dx * m);
    for (int d = 0; d < dx; ++d)
      for (unsigned int j = 0; j < m; ++j)
      {
        double l = 1;
        for (unsigned int k = 0; k < m; ++k)
          if (k != j)
            l *= (xi[d] - g1.point(k)[0]) / (g1.point(j)[0] - g1.point(k)[0]);
        L[d * m + j] = l;
      }
    unsigned int nq = 1;
    for (int d = 0; d < dx; ++d)
      nq *= m;
    double sum = 0;
    for (unsigned int q = 0; q < nq; ++q)
    {
      double       l = 1;
      unsigned int r = q;
      for (int d = 0; d < dx; ++d)
      {
        l *= L[d * m + r % m];
        r /= m;
      }
      sum += l * far_ref[size_t(leaf) * nq + q];
    }
    return sum;
  }


  // qoi=far / efar: jx[ix] = (2 /) W \int_k s (phi_r - phi_h) v_ix dx on the
  // spatial cell k of c, leaf by leaf of the moment mesh below k with the
  // stored weights (phi_h is a polynomial on each leaf); if k is finer than
  // the moment mesh (children in element problems), on k inside the leaf
  // that contains it. Cached by spatial cell and degree until the next cycle.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::far_spatial(const CellD &c, const ElementFE &E, double *jx) const
  {
    using CellX   = hf::Cell<dx>;
    const CellX k = ps.spatial_cell(c);
    std::array<int64_t, dx + 3> key;
    key[0] = k.tree;
    key[1] = k.level;
    key[2] = E.px;
    for (int d = 0; d < dx; ++d)
      key[3 + d] = k.x[d];
    const auto hit = far_cache.find(key);
    if (hit != far_cache.end())
    {
      std::copy(hit->second.begin(), hit->second.end(), jx);
      return;
    }
    std::fill(jx, jx + E.nX, 0.0);
    CellX a   = k;
    auto  pos = std::lower_bound(mnodes.begin(), mnodes.end(), a);
    while (pos == mnodes.end() || !(*pos == a))
    {
      AssertThrow(a.level > 0, ExcInternalError());
      a   = a.parent();
      pos = std::lower_bound(mnodes.begin(), mnodes.end(), a);
    }
    const int32_t       node   = pos - mnodes.begin();
    const Geo           g      = geo(c);
    const unsigned int  m      = far_m;
    const QGauss<1> &   g1     = gauss1[m];
    const double        factor = (moment_factor()) / qoi.W;
    std::vector<double> vv(E.nX);
    unsigned int        nq = 1;
    for (int d = 0; d < dx; ++d)
      nq *= m;
    const auto add = [&](const double *xi, const double w, const double wq) {
      Point<dx>     x;
      Tensor<2, dx> J;
      map(g, xi, x, J);
      E.fe.X.values(xi, vv.data());
      const double f = factor * wq * determinant(J) * w;
      for (unsigned int ix = 0; ix < E.nX; ++ix)
        jx[ix] += f * vv[ix];
    };
    if (a.level == k.level) // the leaves below k: the stored weights
    {
      std::vector<int32_t> stack(1, node);
      while (!stack.empty())
      {
        const int32_t p = stack.back();
        stack.pop_back();
        if (mchildren[p][0] >= 0)
        {
          for (int ch = 0; ch < (1 << dx); ++ch)
            stack.push_back(mchildren[p][ch]);
          continue;
        }
        const CellX &l    = mnodes[p];
        const double size = double(l.length()) / k.length();
        for (unsigned int q = 0; q < nq; ++q)
        {
          const double wq = far_w[size_t(far_leaf[p]) * nq + q];
          if (wq == 0.0)
            continue;
          double       xi[dx], w = 1;
          unsigned int r = q;
          for (int d = 0; d < dx; ++d)
          {
            xi[d] = (double(l.x[d] - k.x[d]) + g1.point(r % m)[0] * l.length()) / k.length();
            w *= size * g1.weight(r % m);
            r /= m;
          }
          add(xi, w, wq);
        }
      }
    }
    else // k inside the leaf a
      for (unsigned int q = 0; q < nq; ++q)
      {
        double       xi[dx], xl[dx], w = 1;
        unsigned int r = q;
        for (int d = 0; d < dx; ++d)
        {
          xi[d] = g1.point(r % m)[0];
          w *= g1.weight(r % m);
          xl[d] = (k.x[d] + xi[d] * k.length() - double(a.x[d])) / a.length();
          r /= m;
        }
        Point<dx>     x;
        Tensor<2, dx> J;
        map(g, xi, x, J);
        const double sw = qoi.weight(x);
        if (sw == 0.0)
          continue;
        const double ref = qoi.enriched ? far_ref_at(far_leaf[node], xl) : far_exact_at(x);
        add(xi, w, sw * (ref - far_phi_h(node, xl)));
      }
    far_cache[key].assign(jx, jx + E.nX);
  }


  // qoi=efar: the forward problem in the enriched space (degrees px + 1,
  // ps + 1 on every element) by forward sweeps of the element problems with
  // the enriched upwind data, as enriched_adjoint() in the reverse direction
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::enriched_forward()
  {
    TimerOutput::Scope        t(timer, "goal: enriched forward");
    const int32_t             N = forest->n_local();
    std::vector<unsigned int> ne(N);
    for (int32_t i = 0; i < N; ++i)
      ne[i] = fes[dcode[i] + 17]->n;
    epartitioner = hf::make_partitioner(*forest, ne, elayout);
    enriched_u.reinit(epartitioner);
    const Field     UT{enriched_u.begin(), enriched_u.begin() + elayout.n_owned(), &elayout, &dcode, &gcode, 17};
    const SiblingFn none = [](int) -> const double * { return nullptr; };
    // local elements downstream of every local element (rows that read it)
    std::vector<std::vector<int32_t>> down(N);
    for (int32_t r = 0; r < N; ++r)
      for (int64_t m = row_start[r]; m < row_start[r + 1]; ++m)
        if (offs[m].col >= 0 && offs[m].col != r)
          down[offs[m].col].push_back(r);
    std::vector<char>                now(N), done(N), pending(N, 1), next(N), gchanged(forest->n_ghosts(), 0);
    std::vector<double>              A, b, gold;
    std::vector<int>                 pv;
    std::vector<hf::FaceNeighbor<D>> nbs;
    const auto changed = [](const double *a, const double *c, const unsigned int n) {
      double d = 0, m = 0;
      for (unsigned int r = 0; r < n; ++r)
      {
        d = std::max(d, std::abs(a[r] - c[r]));
        m = std::max(m, std::max(std::abs(a[r]), std::abs(c[r])));
      }
      return char(d > 1e-12 * m);
    };
    efwd_solves = 0;
    for (efwd_its = 1;; ++efwd_its)
    {
      std::fill(now.begin(), now.end(), 0);
      std::fill(done.begin(), done.end(), 0);
      std::fill(next.begin(), next.end(), 0);
      for (int32_t k = 0; k < N; ++k)
      {
        const int32_t i    = order[k];
        bool          need = pending[i];
        for (int f = 0; f < 2 * dx && !need; ++f)
        {
          forest->face_neighbors(i, f, nbs);
          for (const auto &nb : nbs)
            need = need || (nb.ghost ? gchanged[nb.index] : now[nb.index]);
        }
        done[i] = 1;
        if (!need)
          continue;
        const ElementFE &Ep = *fes[dcode[i] + 17];
        A.resize(size_t(Ep.n) * Ep.n);
        b.resize(Ep.n);
        pv.resize(Ep.n);
        local_problem(i, forest->local_cell(i), Ep, false, &UT, none, A.data(), b.data());
        lu_factor(A.data(), pv.data(), Ep.n);
        lu_solve(A.data(), pv.data(), Ep.n, b.data());
        double *u = enriched_u.begin() + elayout.local_start[i];
        now[i]    = changed(u, b.data(), Ep.n);
        std::copy(b.begin(), b.end(), u);
        ++efwd_solves;
        if (now[i]) // a downstream element solved already in this sweep: a cycle
          for (const int32_t d : down[i])
            if (done[d])
              next[d] = 1;
      }
      std::swap(pending, next);
      const double *gv = enriched_u.begin() + elayout.n_owned();
      gold.assign(gv, gv + elayout.ghost_start.back());
      enriched_u.update_ghost_values();
      int64_t n_changed = 0;
      for (int32_t j = 0; j < forest->n_ghosts(); ++j)
      {
        gchanged[j] = changed(&gold[elayout.ghost_start[j]], gv + elayout.ghost_start[j], elayout.n_ghost_dofs(j));
        n_changed += gchanged[j];
      }
      for (int32_t i = 0; i < N; ++i)
        n_changed += pending[i];
      if (Utilities::MPI::sum(n_changed, comm) == 0 || efwd_its >= 200)
        break;
    }
    efwd_solves = Utilities::MPI::sum(efwd_solves, comm);
  }


  // qoi=far / efar, once per cycle before the adjoint: phi_h (moment
  // coefficients), efar: u~ and phi~ at the leaf points, the weights
  // s (phi_r - phi_h) at the leaf points and the integrals far_err2,
  // far_est2, far_cross over the leaves
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::far_prepare()
  {
    using CellX = hf::Cell<dx>;
    compute_moment_coefficients(solution, far_coef);
    far_cache.clear();
    far_m                 = mpx + 4;
    const unsigned int m  = far_m;
    const QGauss<1> &  g1 = gauss1[m];
    unsigned int       nq = 1;
    for (int d = 0; d < dx; ++d)
      nq *= m;
    far_leaf.assign(mnodes.size(), -1);
    for (size_t t = 0; t < mleaves.size(); ++t)
      far_leaf[mleaves[t]] = t;
    far_ref.assign(mleaves.size() * nq, 0.0);
    if (qoi.enriched)
    {
      enriched_forward();
      TimerOutput::Scope  t(timer, "goal: enriched forward");
      const double        factor = moment_factor();
      std::vector<double> vv, sp, ux;
      for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const ElementFE &  Ep = *fes[dcode[i] + 17];
        const CellD &      K  = forest->local_cell(i);
        const AngularData &AD = angular_data(K, Ep);
        sp.assign(Ep.nS, 0.0);
        for (unsigned int a = 0; a < AD.w.size(); ++a)
          for (unsigned int is = 0; is < Ep.nS; ++is)
            sp[is] += AD.w[a] * AD.psi[a * Ep.nS + is];
        const double *u = enriched_u.begin() + elayout.local_start[i];
        ux.assign(Ep.nX, 0.0);
        for (unsigned int ix = 0; ix < Ep.nX; ++ix)
          for (unsigned int is = 0; is < Ep.nS; ++is)
            ux[ix] += factor * u[ix * Ep.nS + is] * sp[is];
        vv.resize(Ep.nX);
        const CellX &        k = mnodes[knode[i]];
        std::vector<int32_t> stack(1, knode[i]);
        while (!stack.empty())
        {
          const int32_t p = stack.back();
          stack.pop_back();
          if (mchildren[p][0] >= 0)
          {
            for (int ch = 0; ch < (1 << dx); ++ch)
              stack.push_back(mchildren[p][ch]);
            continue;
          }
          const CellX &l = mnodes[p];
          for (unsigned int q = 0; q < nq; ++q)
          {
            double       xi[dx];
            unsigned int r = q;
            for (int d = 0; d < dx; ++d)
            {
              xi[d] = (double(l.x[d] - k.x[d]) + g1.point(r % m)[0] * l.length()) / k.length();
              r /= m;
            }
            Ep.fe.X.values(xi, vv.data());
            double v = 0;
            for (unsigned int ix = 0; ix < Ep.nX; ++ix)
              v += ux[ix] * vv[ix];
            far_ref[size_t(far_leaf[p]) * nq + q] += v;
          }
        }
      }
      MPI_Allreduce(MPI_IN_PLACE, far_ref.data(), far_ref.size(), MPI_DOUBLE, MPI_SUM, comm);
    }
    const unsigned int P = Utilities::MPI::n_mpi_processes(comm);
    far_w.assign(mleaves.size() * nq, 0.0);
    double sums[3] = {0, 0, 0};
    for (size_t t = rank; t < mleaves.size(); t += P)
    {
      const int32_t p = mleaves[t];
      CellD         c;
      c.tree  = ps.tree(mnodes[p].tree, 0, 0);
      c.level = mnodes[p].level;
      for (int d = 0; d < dx; ++d)
        c.x[d] = mnodes[p].x[d];
      const Geo g = geo(c);
      for (unsigned int q = 0; q < nq; ++q)
      {
        double       xi[dx], w = 1;
        unsigned int r = q;
        for (int d = 0; d < dx; ++d)
        {
          xi[d] = g1.point(r % m)[0];
          w *= g1.weight(r % m);
          r /= m;
        }
        Point<dx>     x;
        Tensor<2, dx> J;
        map(g, xi, x, J);
        const double sw = qoi.weight(x);
        if (sw == 0.0)
          continue;
        const double phih = far_phi_h(p, xi), jw = sw * determinant(J) * w;
        const double ex   = far_n > 0 ? far_exact_at(x) : 0.0;
        const double ref  = qoi.enriched ? far_ref[t * nq + q] : ex;
        far_w[t * nq + q] = sw * (ref - phih);
        sums[0] += jw * (ex - phih) * (ex - phih);
        sums[1] += jw * (ref - phih) * (ref - phih);
        sums[2] += jw * (ref - phih) * (ex - phih);
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, far_w.data(), far_w.size(), MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPI_DOUBLE, MPI_SUM, comm);
    far_err2  = far_n > 0 ? sums[0] : std::numeric_limits<double>::quiet_NaN();
    far_est2  = sums[1];
    far_cross = far_n > 0 ? sums[2] : std::numeric_limits<double>::quiet_NaN();
  }


  // dst = A^T src (the block part; no scattering / diffuse walls)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::vmult_T(VectorType &dst, const VectorType &src) const
  {
    dst = 0; // with the ghost entries, which collect the couplings to other ranks
    const int32_t N = forest->n_local();
    double *      dl = dst.begin();
    double        y[max_block];
    for (int32_t i = 0; i < N; ++i)
    {
      const ElementFE &E = efe(i);
      const double *   s = ldofs(src, i);
      lu_vmult_T(&diag[diag_start[i]], &piv[layout.local_start[i]], E.n, s, y);
      double *d = dl + layout.local_start[i];
      for (unsigned int r = 0; r < E.n; ++r)
        d[r] += y[r];
      for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
      {
        const OffBlock &ob   = offs[k];
        const auto &    rows = E.face_dofs[ob.frow];
        const auto &    cols = cfe(ob.col).face_dofs[ob.fcol];
        double *        dj   = ob.col >= 0 ? dl + layout.local_start[ob.col] :
                                             dl + layout.n_owned() + layout.ghost_start[-ob.col - 1];
        const double *  Bv   = &off_vals[ob.offset];
        for (unsigned int a = 0; a < rows.size(); ++a)
        {
          const double sa = s[rows[a]];
          if (sa != 0.0)
            for (unsigned int j = 0; j < cols.size(); ++j)
              dj[cols[j]] += Bv[a * cols.size() + j] * sa;
        }
      }
    }
    dst.compress(VectorOperation::add);
  }


  // L^T y = r for the local part L of the sweep (diagonal blocks and the
  // honored local couplings): in reverse flow order y_i = D_i^-T (r_i - sum
  // over the readers j of i of B_ji^T y_j); couplings to other ranks are
  // dropped (block Jacobi across ranks, FGMRES converges in about as many
  // iterations as rank crossings along the characteristics)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::sweep_T(VectorType &dst, const VectorType &src) const
  {
    dst = src;
    double *y = dst.begin();
    for (int32_t k = int32_t(order.size()) - 1; k >= 0; --k)
    {
      const int32_t    i  = order[k];
      const ElementFE &E  = efe(i);
      double *         yi = y + layout.local_start[i];
      lu_solve_T(&diag[diag_start[i]], &piv[layout.local_start[i]], E.n, yi);
      for (int64_t m = row_start[i]; m < row_start[i + 1]; ++m)
      {
        const OffBlock &ob = offs[m];
        if (!honored[m] || ob.col < 0 || ob.col == i)
          continue;
        const auto &  rows = E.face_dofs[ob.frow];
        const auto &  cols = efe(ob.col).face_dofs[ob.fcol];
        double *      yj   = y + layout.local_start[ob.col];
        const double *Bv   = &off_vals[ob.offset];
        for (unsigned int a = 0; a < rows.size(); ++a)
        {
          const double ya = yi[rows[a]];
          if (ya != 0.0)
            for (unsigned int j = 0; j < cols.size(); ++j)
              yj[cols[j]] -= Bv[a * cols.size() + j] * ya;
        }
      }
    }
  }


  // the discrete adjoint A^T z_h = j of the quantity of interest
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::solve_adjoint()
  {
    TimerOutput::Scope t(timer, "goal: adjoint");
    AssertThrow(!any_scattering && n_bslots == 0 && brdf_K == 0,
                ExcMessage("the adjoint solve supports sigma_s = 0 without diffuse / BRDF walls"));
    qoi_vec.reinit(partitioner);
    std::vector<double> jx(max_n), sp(64);
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const ElementFE &  E  = efe(i);
      const AngularData &AD = ang[ang_of[i]];
      qoi_spatial(forest->local_cell(i), E, jx.data());
      bool any = false;
      for (unsigned int ix = 0; ix < E.nX; ++ix)
        any = any || jx[ix] != 0.0;
      if (!any)
        continue;
      std::fill(sp.begin(), sp.begin() + E.nS, 0.0);
      for (unsigned int a = 0; a < AD.w.size(); ++a)
        for (unsigned int is = 0; is < E.nS; ++is)
          sp[is] += AD.w[a] * AD.psi[a * E.nS + is];
      double *j = ldofs(qoi_vec, i);
      for (unsigned int ix = 0; ix < E.nX; ++ix)
        for (unsigned int is = 0; is < E.nS; ++is)
          j[ix * E.nS + is] = jx[ix] * sp[is];
    }
    adjoint.reinit(partitioner);
    J_h = qoi_vec * solution;
    const double jn = qoi_vec.l2_norm();
    adjoint_its     = 0;
    if (jn == 0)
      return;
    SolverControl control(prm.max_its, prm.tol * jn);
    fgmres<ds>(TransposedOperator<dx, ds, dn>{*this}, adjoint, qoi_vec, TransposedSweep<dx, ds, dn>{*this}, control, 98);
    adjoint_its = control.last_step();
    // discrete duality j.u_h = z_h.b (up to the two solver tolerances)
    dwr_check = std::abs(J_h - adjoint * rhs) / std::max(std::abs(J_h), 1e-300);
  }


  template <int dx, int ds, int dn>
  const typename Problem<dx, ds, dn>::AngularData &Problem<dx, ds, dn>::angular_data(const CellD &c, const ElementFE &E) const
  {
    const auto key = std::make_tuple(ps.angular_cell(c), ps.nu_cell(c), E.ps, E.pn);
    auto       it  = ang_cache.find(key);
    if (it == ang_cache.end())
    {
      it = ang_cache.emplace(key, AngularData()).first;
      make_angular_data(c, E, it->second, false);
    }
    return it->second;
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::spatial_rule(const CellD &c, const unsigned int m, std::vector<std::array<double, dx>> &xi,
                                     std::vector<double> &w) const
  {
    std::array<std::vector<double>, dx> br;
    for (int d = 0; d < dx; ++d)
      br[d] = {0.0, 1.0};
    if (data.test_case == ProblemData<dx>::Case::source && !optics.source)
    {
      const Geo g = geo(c);
      Point<dx> corners[1 << dx], lo, hi;
      for (int v = 0; v < (1 << dx); ++v)
      {
        double xr[dx];
        for (int d = 0; d < dx; ++d)
          xr[d] = (v >> d) & 1;
        Tensor<2, dx> J;
        map(g, xr, corners[v], J);
      }
      if (SpaceAngle::axis_parallel_box(corners, lo, hi))
        for (int d = 0; d < dx; ++d)
        {
          data.for_each_source_box([&](const typename ProblemData<dx>::SourceBox &b) {
            for (const double e : {b.lo[d], b.hi[d]})
            {
              const double t = (e - lo[d]) / (hi[d] - lo[d]);
              if (t > 1e-12 && t < 1.0 - 1e-12)
                br[d].push_back(t);
            }
          });
          std::sort(br[d].begin(), br[d].end());
          br[d].erase(std::unique(br[d].begin(), br[d].end()), br[d].end());
        }
    }
    const QGauss<1> &                   g1 = gauss1[m];
    std::array<std::vector<double>, dx> pt, wt;
    for (int d = 0; d < dx; ++d)
      for (size_t p = 0; p + 1 < br[d].size(); ++p)
        for (unsigned int q = 0; q < g1.size(); ++q)
        {
          pt[d].push_back(br[d][p] + (br[d][p + 1] - br[d][p]) * g1.point(q)[0]);
          wt[d].push_back(g1.weight(q) * (br[d][p + 1] - br[d][p]));
        }
    size_t total = 1;
    for (int d = 0; d < dx; ++d)
      total *= pt[d].size();
    xi.resize(total);
    w.resize(total);
    for (size_t k = 0; k < total; ++k)
    {
      size_t r = k;
      w[k]     = 1;
      for (int d = 0; d < dx; ++d)
      {
        xi[k][d] = pt[d][r % pt[d].size()];
        w[k] *= wt[d][r % pt[d].size()];
        r /= pt[d].size();
      }
    }
  }


  // Faces of a cell c in element K as pieces with a single source of the
  // values outside: a sibling inside K (-1), the domain boundary (-2), or
  // the face neighbour nbs[p] of K; [lo, hi] in the reference coordinates of c
  template <int D>
  struct LocalPiece
  {
    std::array<double, D> lo, hi;
    int                   nb;
  };

  // Tensor rule on the face piece [lo, hi] (normal axis nrm at side): m_x
  // Gauss points on the tangential spatial axes, m_s on the angular ones,
  // each repeated `copies` times; calls fn(xi, w) with the reference weight
  template <int D, int dx, typename F>
  void for_face_points(const std::vector<QGauss<1>> &gauss1, const std::array<double, D> &lo,
                       const std::array<double, D> &hi, const int nrm, const int side, const unsigned int m_x,
                       const unsigned int m_s, const unsigned int copies, F &&fn)
  {
    std::array<std::vector<double>, D> pt, wt;
    for (int d = 0; d < D; ++d)
    {
      if (d == nrm)
      {
        pt[d] = {double(side)};
        wt[d] = {1.0};
        continue;
      }
      const QGauss<1> &g = gauss1[d < dx ? m_x : m_s];
      const double     h = (hi[d] - lo[d]) / copies;
      for (unsigned int c = 0; c < copies; ++c)
        for (unsigned int q = 0; q < g.size(); ++q)
        {
          pt[d].push_back(lo[d] + h * (c + g.point(q)[0]));
          wt[d].push_back(g.weight(q) * h);
        }
    }
    size_t total = 1;
    for (int d = 0; d < D; ++d)
      total *= pt[d].size();
    std::array<double, D> xi;
    for (size_t k = 0; k < total; ++k)
    {
      size_t r = k;
      double w = 1;
      for (int d = 0; d < D; ++d)
      {
        xi[d] = pt[d][r % pt[d].size()];
        w *= wt[d][r % pt[d].size()];
        r /= pt[d].size();
      }
      fn(xi, w);
    }
  }


  // The element problem on the cell c of element i (K itself, or a child of
  // K) with the basis E (A: n x n, a_c(psi_j, psi_i) at [i n + j], not
  // factored; nullptr: data only). Data b: primal (adjoint = false) the
  // source and \int_{dc-} |s.n| u_out v; adjoint the quantity of interest
  // and \int_{dc+} |s.n| z_out v. Values outside c: siblings in K from
  // `sibling` (by child id), beyond K the field `outside` of the face
  // neighbours of K, on the domain boundary the inflow data (primal) or 0.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::local_problem(const int32_t i, const CellD &c, const ElementFE &E, const bool adjoint,
                                      const Field *outside, const SiblingFn &sibling, double *A, double *b) const
  {
    const CellD &      K  = forest->local_cell(i);
    const Geo          g  = geo(c);
    const AngularData &AD = angular_data(c, E);
    const unsigned int nX = E.nX, nS = E.nS, n = E.n;
    const double       hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
    const unsigned int mat  = tree_material[g.tree];
    if (A)
      std::fill(A, A + size_t(n) * n, 0.0);
    std::fill(b, b + n, 0.0);
    std::vector<std::array<double, dx>> xs;
    std::vector<double>                 ws, vx(nX);

    // volume: (s . grad u + beta u) v (as in assemble())
    if (A)
    {
      spatial_rule(c, E.nqx, xs, ws);
      const unsigned int                      nq = xs.size();
      std::vector<std::vector<double>>        val(nq, std::vector<double>(nX));
      std::vector<std::vector<Tensor<1, dx>>> grad(nq, std::vector<Tensor<1, dx>>(nX));
      std::vector<double>                     JxW(nq), G(nX * nX);
      std::vector<Point<dx>>                  xq(nq);
      std::vector<Tensor<1, dx>>              gr(nX);
      for (unsigned int q = 0; q < nq; ++q)
      {
        Point<dx>     x;
        Tensor<2, dx> J;
        map(g, xs[q].data(), x, J);
        xq[q]                     = x;
        JxW[q]                    = determinant(J) * ws[q];
        const Tensor<2, dx> JinvT = transpose(invert(J));
        E.fe.X.values(xs[q].data(), val[q].data(), gr.data());
        for (unsigned int j = 0; j < nX; ++j)
          grad[q][j] = JinvT * gr[j];
      }
      for (unsigned int a = 0; a < AD.w.size(); ++a)
      {
        const double *psi = &AD.psi[a * nS];
        if (data.axisym)
        {
          // the angular term -eta dI/dphi of the r-weighted equation (the
          // weight r is in JxW); the upwind fluxes on the angular faces are
          // not part of the element problem
          const double *dpsi = &AD.dpsi[a * nS * 2];
          double        vphi, vmu;
          angular_velocity_at(Tensor<1, dx>(), AD.phi[a], AD.mu[a], vphi, vmu);
          double ang_d[64];
          for (unsigned int js = 0; js < nS; ++js)
            ang_d[js] = vphi * dpsi[js * 2] + vmu * dpsi[js * 2 + 1];
          for (unsigned int q = 0; q < nq; ++q)
            for (unsigned int ix = 0; ix < nX; ++ix)
              for (unsigned int is = 0; is < nS; ++is)
                {
                  const double vi = val[q][ix] * psi[is] * JxW[q] * AD.w[a];
                  const double vr = vi * rad(xq[q]); // the angular term carries no r
                  double *     Ar = A + size_t(ix * nS + is) * n + 0;
                  for (unsigned int jx = 0; jx < nX; ++jx)
                    {
                      const double sp = AD.s[a] * grad[q][jx] + data.beta * val[q][jx];
                      for (unsigned int js = 0; js < nS; ++js)
                        Ar[jx * nS + js] += vr * sp * psi[js] + vi * val[q][jx] * ang_d[js];
                    }
                }
          continue;
        }
        std::fill(G.begin(), G.end(), 0.0);
        for (unsigned int q = 0; q < nq; ++q)
          for (unsigned int ix = 0; ix < nX; ++ix)
          {
            const double vi = val[q][ix] * JxW[q] * rad(xq[q]);
            for (unsigned int jx = 0; jx < nX; ++jx)
              G[ix * nX + jx] += vi * (AD.s[a] * grad[q][jx] + data.beta * val[q][jx]);
          }
        for (unsigned int ix = 0; ix < nX; ++ix)
          for (unsigned int is = 0; is < nS; ++is)
            for (unsigned int jx = 0; jx < nX; ++jx)
            {
              const double gij = AD.w[a] * psi[is] * G[ix * nX + jx];
              double *     Ar  = A + size_t(ix * nS + is) * n + jx * nS;
              for (unsigned int js = 0; js < nS; ++js)
                Ar[js] += gij * psi[js];
            }
      }
    }

    // volume data: the source (cut at the faces of the box source), the
    // weight of the quantity of interest
    if (!adjoint)
    {
      spatial_rule(c, E.px + 2, xs, ws);
      for (unsigned int q = 0; q < xs.size(); ++q)
      {
        Point<dx>     x;
        Tensor<2, dx> J;
        map(g, xs[q].data(), x, J);
        const double JxW = determinant(J) * ws[q] * rad(x);
        bool         got = false;
        for (unsigned int a = 0; a < AD.w.size(); ++a)
        {
          const double src = source_value(x, AD.phi[a], AD.mu[a], mat);
          if (src == 0.0)
            continue;
          if (!got)
            E.fe.X.values(xs[q].data(), vx.data());
          got = true;
          for (unsigned int ix = 0; ix < nX; ++ix)
            for (unsigned int is = 0; is < nS; ++is)
              b[ix * nS + is] += JxW * AD.w[a] * src * vx[ix] * AD.psi[a * nS + is];
        }
      }
    }
    else if (qoi.type > 0)
    {
      qoi_spatial(c, E, vx.data());
      for (unsigned int a = 0; a < AD.w.size(); ++a)
        for (unsigned int ix = 0; ix < nX; ++ix)
          if (vx[ix] != 0.0)
            for (unsigned int is = 0; is < nS; ++is)
              b[ix * nS + is] += vx[ix] * AD.w[a] * AD.psi[a * nS + is];
    }

    // spatial faces: inflow mass terms (matrix), outside values (data)
    const double          tK = double(c.length()) / K.length();
    std::array<double, D> oK;
    for (int d = 0; d < D; ++d)
      oK[d] = double(c.x[d] - K.x[d]) / K.length();
    std::vector<hf::FaceNeighbor<D>> nbs;
    std::vector<LocalPiece<D>>       pieces;
    std::vector<double>              vs(nS), vc(n);
    for (int f = 0; f < 2 * dx; ++f)
    {
      const int    nrm  = f / 2;
      const double sign = (f & 1) ? 1.0 : -1.0;
      const bool   on_K = (f & 1) ? oK[nrm] + tK > 1.0 - 1e-12 : oK[nrm] < 1e-12;
      LocalPiece<D> full;
      for (int d = 0; d < D; ++d)
      {
        full.lo[d] = 0.0;
        full.hi[d] = 1.0;
      }
      pieces.clear();
      int bid = -1;
      if (!on_K)
      {
        full.nb = -1;
        pieces.push_back(full);
      }
      else
      {
        forest->face_neighbors(i, f, nbs);
        if (nbs.empty())
        {
          full.nb = -2;
          pieces.push_back(full);
          bid = ps.connectivity->boundary_id(K.tree, f);
        }
        for (size_t p = 0; p < nbs.size(); ++p)
        {
          LocalPiece<D> P;
          P.nb       = p;
          bool empty = false;
          for (int d = 0; d < D; ++d)
          {
            P.lo[d] = d == nrm ? 0.0 : std::max(0.0, (nbs[p].lo[d] - oK[d]) / tK);
            P.hi[d] = d == nrm ? 0.0 : std::min(1.0, (nbs[p].hi[d] - oK[d]) / tK);
            empty   = empty || (d != nrm && P.hi[d] <= P.lo[d] + 1e-12);
          }
          if (!empty)
            pieces.push_back(P);
        }
      }
      const bool data_face = !adjoint && bid >= 0 && (optics.inflow || data.inflow_on_boundary(bid));
      const unsigned int m_x = std::max(E.px, mpx_all) + 1, m_s = std::max(E.ps, mps_all) + 2;
      for (const LocalPiece<D> &P : pieces)
        for_face_points<D, dx>(
          gauss1, P.lo, P.hi, nrm, f & 1, m_x, m_s, data_face ? 4 : 1, [&](const std::array<double, D> &xi, const double w) {
            Point<dx>     x;
            Tensor<2, dx> J;
            map(g, xi.data(), x, J);
            const Tensor<2, dx> cof = cofactor(J);
            Tensor<1, dx>       N;
            for (int a = 0; a < dx; ++a)
              N[a] = sign * cof[a][nrm];
            const double phi = AD.lo[0] + hphi * xi[dx], mu = AD.lo[1] + hmu * xi[dx + 1];
            const double sn  = direction(phi, mu) * N;
            const bool   in  = sn < 0;
            const bool   need_data = sn != 0.0 && in != adjoint && (P.nb != -2 || data_face);
            if (!(in && A) && !need_data)
              return;
            E.fe.X.values(xi.data(), vx.data());
            E.fe.S.values(xi.data() + dx, vs.data());
            for (const unsigned int a : E.face_dofs[f])
              vc[a] = vx[a / nS] * vs[a % nS];
            const double ww = std::abs(sn) * w * rad(x) * hphi * hmu;
            if (in && A)
              for (const unsigned int a : E.face_dofs[f])
                for (const unsigned int bb : E.face_dofs[f])
                  A[size_t(a) * n + bb] += ww * vc[a] * vc[bb];
            if (!need_data)
              return;
            double val = 0;
            if (P.nb == -1)
            {
              const double *        cs = sibling(c.child_id() ^ (1 << nrm));
              std::array<double, D> xo = xi;
              xo[nrm]                  = 1.0 - xo[nrm];
              val                      = E.fe.value(cs, xo.data());
            }
            else if (P.nb == -2)
              val = inflow_value(x, phi, mu, bid);
            else
            {
              const auto &          nb = nbs[P.nb];
              std::array<double, D> xk;
              for (int d = 0; d < D; ++d)
                xk[d] = oK[d] + tK * xi[d];
              const auto xn = nb.map(xk);
              val = fes[outside->code(nb.ghost, nb.index)]->fe.value(outside->coefs(nb.ghost, nb.index), xn.data());
            }
            if (val != 0.0)
              for (const unsigned int a : E.face_dofs[f])
                b[a] += ww * val * vc[a];
          });
    }
  }


  // r_K(u_h)(z~) and r_K(u_h)(z_h) on the same rule (z~: degrees of Ep, z_h:
  // of the element; either may be nullptr), ||R||_K^2 and the inflow jumps
  // \int_{dK-} |s.n| [u_h]^2; Gauss rules of Ep (cut at the faces of the box
  // source; on inflow boundaries with data 4 copies)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::element_residual(const int32_t i, const Field &U, const ElementFE &Ep, const double *zt,
                                         const double *zh, double &res2, double &jump2, double &r_zt,
                                         double &r_zh) const
  {
    const CellD &      K  = forest->local_cell(i);
    const Geo          g  = geo(K);
    const ElementFE &  E  = efe(i);
    const AngularData &AP = angular_data(K, Ep);
    const double       hphi = AP.hi[0] - AP.lo[0], hmu = AP.hi[1] - AP.lo[1];
    const unsigned int mat = tree_material[g.tree], nX = E.nX, nS = E.nS, nA = AP.w.size();
    const double *     u = U.coefs(false, i);
    res2 = jump2 = r_zt = r_zh = 0;
    // u_h, z_h, z~ contracted with the angular basis at the angular points
    std::vector<double> tu(nA * nX), tz(nA * nX, 0.0), tt(nA * Ep.nX, 0.0), vs(nS);
    for (unsigned int a = 0; a < nA; ++a)
    {
      const double xs[2] = {(AP.phi[a] - AP.lo[0]) / hphi, (AP.mu[a] - AP.lo[1]) / hmu};
      E.fe.S.values(xs, vs.data());
      for (unsigned int ix = 0; ix < nX; ++ix)
      {
        double su = 0, sz = 0;
        for (unsigned int is = 0; is < nS; ++is)
        {
          su += u[ix * nS + is] * vs[is];
          if (zh)
            sz += zh[ix * nS + is] * vs[is];
        }
        tu[a * nX + ix] = su;
        tz[a * nX + ix] = sz;
      }
      if (zt)
        for (unsigned int ix = 0; ix < Ep.nX; ++ix)
        {
          double s = 0;
          for (unsigned int is = 0; is < Ep.nS; ++is)
            s += zt[ix * Ep.nS + is] * AP.psi[a * Ep.nS + is];
          tt[a * Ep.nX + ix] = s;
        }
    }
    std::vector<std::array<double, dx>> xs;
    std::vector<double>                 ws, vx(nX), vxp(Ep.nX);
    std::vector<Tensor<1, dx>>          gref(nX), gx(nX);
    spatial_rule(K, Ep.px + 1, xs, ws);
    for (unsigned int q = 0; q < xs.size(); ++q)
    {
      Point<dx>     x;
      Tensor<2, dx> J;
      map(g, xs[q].data(), x, J);
      const double        JxW   = determinant(J) * ws[q];
      const Tensor<2, dx> JinvT = transpose(invert(J));
      E.fe.X.values(xs[q].data(), vx.data(), gref.data());
      for (unsigned int ix = 0; ix < nX; ++ix)
        gx[ix] = JinvT * gref[ix];
      if (zt)
        Ep.fe.X.values(xs[q].data(), vxp.data());
      for (unsigned int a = 0; a < nA; ++a)
      {
        double uq = 0, su = 0, zq = 0, tq = 0;
        for (unsigned int ix = 0; ix < nX; ++ix)
        {
          uq += vx[ix] * tu[a * nX + ix];
          su += (AP.s[a] * gx[ix]) * tu[a * nX + ix];
          zq += vx[ix] * tz[a * nX + ix];
        }
        if (zt)
          for (unsigned int ix = 0; ix < Ep.nX; ++ix)
            tq += vxp[ix] * tt[a * Ep.nX + ix];
        // the residual of the r-weighted equation: r (q - s.grad u - kappa u)
        // + eta dI/dphi
        double       R  = rad(x) * (source_value(x, AP.phi[a], AP.mu[a], mat) - su - data.beta * uq);
        if (data.axisym)
        {
          const double *dpsi = &AP.dpsi[a * nS * 2];
          double        du   = 0;
          for (unsigned int ix = 0; ix < nX; ++ix)
            {
              double s = 0;
              for (unsigned int is = 0; is < nS; ++is)
                s += u[ix * nS + is] * dpsi[is * 2];
              du += vx[ix] * s;
            }
          R += ProblemData<dx>::eta_axisym(AP.phi[a], AP.mu[a]) * du;
        }
        const double wa = JxW * AP.w[a];
        res2 += wa * R * R;
        r_zt += wa * R * tq;
        r_zh += wa * R * zq;
      }
    }
    // inflow faces
    std::vector<hf::FaceNeighbor<D>> nbs;
    for (int f = 0; f < 2 * dx; ++f)
    {
      const int    nrm  = f / 2;
      const double sign = (f & 1) ? 1.0 : -1.0;
      forest->face_neighbors(i, f, nbs);
      const int  bid       = nbs.empty() ? ps.connectivity->boundary_id(K.tree, f) : -1;
      const bool data_face = bid >= 0 && (optics.inflow || data.inflow_on_boundary(bid));
      const unsigned int m_x = std::max(Ep.px, mpx_all) + 1, m_s = std::max(Ep.ps, mps_all) + 2;
      for (size_t p = 0; p < std::max<size_t>(1, nbs.size()); ++p)
      {
        std::array<double, D> lo, hi;
        for (int d = 0; d < D; ++d)
        {
          lo[d] = nbs.empty() ? 0.0 : nbs[p].lo[d];
          hi[d] = nbs.empty() ? 1.0 : nbs[p].hi[d];
        }
        for_face_points<D, dx>(gauss1, lo, hi, nrm, f & 1, m_x, m_s, data_face ? 4 : 1,
                               [&](const std::array<double, D> &xi, const double w) {
                                 Point<dx>     x;
                                 Tensor<2, dx> J;
                                 map(g, xi.data(), x, J);
                                 const Tensor<2, dx> cof = cofactor(J);
                                 Tensor<1, dx>       N;
                                 for (int a = 0; a < dx; ++a)
                                   N[a] = sign * cof[a][nrm];
                                 const double phi = AP.lo[0] + hphi * xi[dx], mu = AP.lo[1] + hmu * xi[dx + 1];
                                 const double sn  = direction(phi, mu) * N;
                                 if (sn >= 0)
                                   return;
                                 double uo = 0;
                                 if (!nbs.empty())
                                 {
                                   const auto xn = nbs[p].map(xi);
                                   uo = fes[U.code(nbs[p].ghost, nbs[p].index)]->fe.value(
                                     U.coefs(nbs[p].ghost, nbs[p].index), xn.data());
                                 }
                                 else if (data_face)
                                   uo = inflow_value(x, phi, mu, bid);
                                 const double jmp = uo - E.fe.value(u, xi.data());
                                 const double ww  = -sn * w * rad(x) * hphi * hmu;
                                 jump2 += ww * jmp * jmp;
                                 if (zt)
                                   r_zt += ww * jmp * Ep.fe.value(zt, xi.data());
                                 if (zh)
                                   r_zh += ww * jmp * E.fe.value(zh, xi.data());
                               });
      }
    }
  }


  // dwr_adjoint=global: the adjoint in the enriched space (degrees px + 1,
  // ps + 1 on every element) by reverse sweeps of the element problems with
  // the enriched downwind data: exact within a rank (reverse flow order), the
  // values of other ranks from the previous sweep; after the first sweep only
  // the elements whose face neighbours changed are solved again, until no
  // value changes by more than 1e-12 relative (without cycles: as many
  // sweeps as rank crossings along the characteristics, plus one)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::enriched_adjoint()
  {
    TimerOutput::Scope        t(timer, "goal: enriched adjoint");
    const int32_t             N = forest->n_local();
    std::vector<unsigned int> ne(N);
    for (int32_t i = 0; i < N; ++i)
      ne[i] = fes[dcode[i] + 17]->n;
    epartitioner = hf::make_partitioner(*forest, ne, elayout);
    enriched.reinit(epartitioner);
    const Field ZT{enriched.begin(), enriched.begin() + elayout.n_owned(), &elayout, &dcode, &gcode, 17};
    const SiblingFn                  none = [](int) -> const double * { return nullptr; };
    // now: changed in this sweep; done: solved in this sweep; pending: a face
    // neighbour changed after the element was solved (cycles in the flow
    // graph of a rank, distorted meshes), so it is solved again next sweep
    std::vector<char>                now(N), done(N), pending(N, 1), next(N), gchanged(forest->n_ghosts(), 0);
    std::vector<double>              A, b, gold;
    std::vector<int>                 pv;
    std::vector<hf::FaceNeighbor<D>> nbs;
    // a change that matters: above 1e-12 of the element's largest value
    // (exact after finitely many sweeps without cycles; with cycles the
    // iteration converges to this tolerance)
    const auto changed = [](const double *a, const double *c, const unsigned int n) {
      double d = 0, m = 0;
      for (unsigned int r = 0; r < n; ++r)
      {
        d = std::max(d, std::abs(a[r] - c[r]));
        m = std::max(m, std::max(std::abs(a[r]), std::abs(c[r])));
      }
      return char(d > 1e-12 * m);
    };
    enriched_solves = 0;
    for (enriched_its = 1;; ++enriched_its)
    {
      std::fill(now.begin(), now.end(), 0);
      std::fill(done.begin(), done.end(), 0);
      std::fill(next.begin(), next.end(), 0);
      for (int32_t k = N - 1; k >= 0; --k)
      {
        const int32_t i    = order[k];
        bool          need = pending[i];
        for (int f = 0; f < 2 * dx && !need; ++f)
        {
          forest->face_neighbors(i, f, nbs);
          for (const auto &nb : nbs)
            need = need || (nb.ghost ? gchanged[nb.index] : now[nb.index]);
        }
        done[i] = 1;
        if (!need)
          continue;
        const ElementFE &Ep = *fes[dcode[i] + 17];
        A.resize(size_t(Ep.n) * Ep.n);
        b.resize(Ep.n);
        pv.resize(Ep.n);
        local_problem(i, forest->local_cell(i), Ep, true, &ZT, none, A.data(), b.data());
        lu_factor(A.data(), pv.data(), Ep.n);
        lu_solve_T(A.data(), pv.data(), Ep.n, b.data());
        double *z = enriched.begin() + elayout.local_start[i];
        now[i]    = changed(z, b.data(), Ep.n);
        std::copy(b.begin(), b.end(), z);
        ++enriched_solves;
        // the adjoint of an upstream neighbour c (i reads c: a coupling of
        // row i) reads z~_i; solved already in this sweep: a cycle
        if (now[i])
          for (int64_t m = row_start[i]; m < row_start[i + 1]; ++m)
            if (offs[m].col >= 0 && offs[m].col != i && done[offs[m].col])
              next[offs[m].col] = 1;
      }
      std::swap(pending, next);
      const double *gv = enriched.begin() + elayout.n_owned();
      gold.assign(gv, gv + elayout.ghost_start.back());
      enriched.update_ghost_values();
      int64_t n_changed = 0;
      for (int32_t j = 0; j < forest->n_ghosts(); ++j)
      {
        gchanged[j] = changed(&gold[elayout.ghost_start[j]], gv + elayout.ghost_start[j], elayout.n_ghost_dofs(j));
        n_changed += gchanged[j];
      }
      for (int32_t i = 0; i < N; ++i)
        n_changed += pending[i];
      if (Utilities::MPI::sum(n_changed, comm) == 0 || enriched_its >= 200)
        break;
    }
    enriched_solves = Utilities::MPI::sum(enriched_solves, comm);
  }


  // The estimators of the current solution: residual eta_K^2, the DWR
  // contributions eta_K (qoi=), the marking indicator `ind`; a line of
  // estimators-<tag>.csv per cycle (global values, effectivities against
  // the exact errors when known), est-<tag>-cycle<k>.csv with est_out=1
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::goal_estimate(const unsigned int cycle, const double I_err, const double I_norm)
  {
    AssertThrow(local_problems_ok(), ExcMessage("estimator=residual|dwr, hp_rule=enrich* need non-graded media, "
                                                "sigma_s = 0, no reflecting walls / interfaces, coarse=none"));
    const int32_t N = forest->n_local();
    for (const uint8_t c : dcode)
      ensure_fe(c + 17);
    for (const uint8_t c : gcode)
      ensure_fe(c + 17);
    for (const uint8_t c : dcode)
    {
      if (c / 16u < prm.px_max)
        ensure_fe(c + 16);
      if (c % 16u < prm.ps_max)
        ensure_fe(c + 1);
    }
    const bool goal = qoi.type > 0;
    if (goal)
    {
      if (qoi.type == 3) // the weight depends on phi_h (and phi~) of this cycle
        far_prepare();
      solve_adjoint();
      if (qoi.type == 3)
        J_exact = far_n == 0 ? std::numeric_limits<double>::quiet_NaN() :
                               J_h + (qoi.enriched ? far_cross : far_err2);
      if (prm.dwr_adjoint == "global")
        enriched_adjoint();
    }
    TimerOutput::Scope t(timer, "goal: estimators");
    solution.update_ghost_values();
    if (goal)
      adjoint.update_ghost_values();
    const Field         U = field(solution), Z = field(adjoint);
    const SiblingFn     none = [](int) -> const double * { return nullptr; };
    std::vector<double> A, zt;
    std::vector<int>    pv;
    eta_res2.assign(N, 0.0);
    eta_dwr.assign(N, 0.0);
    double defect = 0;
    for (int32_t i = 0; i < N; ++i)
    {
      const CellD &    K  = forest->local_cell(i);
      const ElementFE &Ep = *fes[dcode[i] + 17];
      const double *   zp = nullptr;
      if (goal && prm.dwr_adjoint == "global")
        zp = enriched.begin() + elayout.local_start[i];
      else if (goal)
      {
        A.resize(size_t(Ep.n) * Ep.n);
        zt.resize(Ep.n);
        pv.resize(Ep.n);
        local_problem(i, K, Ep, true, &Z, none, A.data(), zt.data());
        lu_factor(A.data(), pv.data(), Ep.n);
        lu_solve_T(A.data(), pv.data(), Ep.n, zt.data());
        zp = zt.data();
      }
      double res2, jump2, r_zt, r_zh;
      element_residual(i, U, Ep, zp, goal ? Z.coefs(false, i) : nullptr, res2, jump2, r_zt, r_zh);
      double        xc[dx];
      Point<dx>     x;
      Tensor<2, dx> J;
      for (int d = 0; d < dx; ++d)
        xc[d] = 0.5;
      map(geo(K), xc, x, J);
      const double h = std::pow(std::abs(determinant(J)), 1.0 / dx);
      eta_res2[i]    = h * h * res2 + h * jump2;
      eta_dwr[i]     = r_zt - r_zh;
      defect += r_zh;
    }
    // mode=linear: the exact solution lies in every local space, so the
    // residual vanishes and the element problems reproduce u_h; with uniform
    // degrees (the rules of assemble()) the element adjoint problem at the
    // current degrees reproduces z_h
    const bool exact_case = data.test_case == ProblemData<dx>::Case::linear;
    const bool uniform    = exact_case && uniform_degrees();
    double     pred_max = 0, zloc_max = 0, unorm = 0;
    if (exact_case)
      for (int32_t i = 0; i < N; ++i)
      {
        unorm += modal[i].total;
        if (prm.hp_rule != "modal")
        {
          std::array<double, 3> du, dz;
          predict(i, U, nullptr, du, dz);
          for (int o = 0; o < 3; ++o)
            pred_max = std::max(pred_max, du[o] / std::max(modal[i].total, 1e-300));
        }
        if (goal && uniform)
        {
          const ElementFE &E = efe(i);
          A.resize(size_t(E.n) * E.n);
          zt.resize(E.n);
          pv.resize(E.n);
          local_problem(i, forest->local_cell(i), E, true, &Z, none, A.data(), zt.data());
          lu_factor(A.data(), pv.data(), E.n);
          lu_solve_T(A.data(), pv.data(), E.n, zt.data());
          const double *zh = Z.coefs(false, i);
          for (unsigned int r = 0; r < E.n; ++r)
            zloc_max = std::max(zloc_max, std::abs(zt[r] - zh[r]));
        }
      }
    solution.zero_out_ghost_values();
    if (goal)
      adjoint.zero_out_ghost_values();
    if (prm.estimator == "residual")
      ind = eta_res2;
    else if (prm.estimator == "dwr")
    {
      ind.resize(N);
      for (int32_t i = 0; i < N; ++i)
        ind[i] = std::abs(eta_dwr[i]);
    }
    double s[5] = {0, 0, 0, 0, defect};
    for (int32_t i = 0; i < N; ++i)
    {
      s[0] += eta2.size() == size_t(N) ? eta2[i] : 0.0;
      s[1] += eta_res2[i];
      s[2] += eta_dwr[i];
      s[3] += std::abs(eta_dwr[i]);
    }
    MPI_Allreduce(MPI_IN_PLACE, s, 5, MPI_DOUBLE, MPI_SUM, comm);
    dwr_defect             = s[4];
    if (exact_case)
    {
      unorm    = std::sqrt(Utilities::MPI::sum(unorm, comm));
      pred_max = Utilities::MPI::max(pred_max, comm);
      zloc_max = Utilities::MPI::max(zloc_max, comm) / std::max(adjoint.linfty_norm(), 1e-300);
      const double r1 = std::sqrt(s[1]) / unorm, r2 = goal ? s[3] / std::abs(J_h) : 0.0;
      pcout << "      check (exact solution): residual eta / ||u_h|| " << std::scientific << std::setprecision(2) << r1
            << ", sum |eta_K| / |J| " << r2 << ", duality " << (goal ? dwr_check : 0.0)
            << ", element problems: max ||u_o - u_0||^2 / ||u_0||^2 " << pred_max
            << ", max |z_0 - z_h| / max |z_h| " << zloc_max << std::defaultfloat << std::endl;
      AssertThrow(r1 < 1e-10 && r2 < 1e-10 && (!goal || dwr_check < 1e-10) && pred_max < 1e-20 && zloc_max < 1e-10,
                  ExcMessage("estimators: the exact solution is not reproduced"));
    }
    const double eta_jump = std::sqrt(s[0]), eta_res = std::sqrt(s[1]), J_err = J_exact - J_h;
    pcout << "      estimators: jump " << std::scientific << std::setprecision(3) << eta_jump << ", residual "
          << eta_res;
    if (I_norm > 0)
      pcout << " (/ ||I - I_h|| = " << std::defaultfloat << std::setprecision(3) << eta_jump / I_err << ", "
            << eta_res / I_err << ")";
    if (goal)
      pcout << std::scientific << std::setprecision(4) << "; J_h = " << J_h << ", J - J_h = " << J_err
            << ", DWR r(u_h)(z~) " << s[2] + dwr_defect << " (effectivity " << std::defaultfloat
            << std::setprecision(3) << (s[2] + dwr_defect) / J_err << "; without the defect " << s[2] / J_err
            << "), sum |eta_K| " << std::scientific << s[3] << ", orthogonality defect r(u_h)(z_h) "
            << std::setprecision(2) << dwr_defect << ", duality " << dwr_check << std::defaultfloat
            << ", adjoint its " << adjoint_its;
    if (goal && prm.dwr_adjoint == "global")
      pcout << ", enriched sweeps " << enriched_its << " (" << enriched_solves << " element solves)";
    pcout << std::endl;
    if (qoi.type == 3)
    {
      pcout << "      scalar-flux error \\int s (phi - phi_h)^2: " << std::scientific << std::setprecision(4);
      if (far_n > 0)
        pcout << far_err2 << " (exact)";
      if (qoi.enriched)
        pcout << (far_n > 0 ? ", " : "") << "with phi~ " << far_est2
              << (far_n > 0 ? " (ratio " + std::to_string(far_est2 / far_err2) + ")" : std::string())
              << "; enriched forward: " << efwd_its << " sweeps, " << efwd_solves << " element solves";
      pcout << std::defaultfloat << std::endl;
    }
    if (rank == 0)
    {
      std::ofstream out(prm.output + "/estimators-" + tag + ".csv", cycle == 0 ? std::ios::out : std::ios::app);
      if (cycle == 0)
        out << "cycle,elements,dofs,I_err,I_norm,eta_jump,eta_res,J_exact,J_h,eta_dwr,eta_dwr_abs,defect,duality,"
               "adjoint_its,enriched_its,enriched_solves,far_err2,far_est2\n";
      out << cycle << ',' << forest->n_global() << ',' << layout.n_global << std::setprecision(12) << ',' << I_err
          << ',' << I_norm << ',' << eta_jump << ',' << eta_res << ',' << J_exact << ',' << J_h << ',' << s[2] << ','
          << s[3] << ',' << dwr_defect << ',' << dwr_check << ',' << adjoint_its << ',' << enriched_its << ','
          << enriched_solves << ',' << far_err2 << ',' << far_est2 << '\n';
    }
    if (prm.est_out)
      est_output(cycle);
    if (prm.ai_out)
      ai_output(cycle);
    // estimator=external (learned estimators): rank 0 runs <ai_cmd> <nodes
    // file of ai_output()> <file>, which writes one float64 indicator per
    // element in the global order; all ranks read their part
    if (prm.estimator == "external")
    {
      TimerOutput::Scope t(timer, "goal: external estimator");
      const std::string  nodes = prm.output + "/ai-" + tag + "-cycle" + std::to_string(cycle) + ".nodes";
      const std::string  pred  = prm.output + "/ai-" + tag + "-cycle" + std::to_string(cycle) + ".pred";
      int                status = 0;
      if (rank == 0)
        status = std::system((prm.ai_cmd + " '" + nodes + "' '" + pred + "'").c_str());
      MPI_Bcast(&status, 1, MPI_INT, 0, comm);
      AssertThrow(status == 0, ExcMessage("estimator=external: " + prm.ai_cmd + " failed"));
      std::ifstream in(pred, std::ios::binary);
      AssertThrow(in.good(), ExcMessage("estimator=external: no " + pred));
      ind.assign(N, 0.0);
      in.seekg(std::streamoff(forest->global_index(0) * sizeof(double)));
      in.read(reinterpret_cast<char *>(ind.data()), N * sizeof(double));
      AssertThrow(in.gcount() == std::streamsize(N * sizeof(double)), ExcMessage("estimator=external: short " + pred));
    }
  }


  // est_out=1: one row per element (gathered to rank 0): centre, angular
  // centre and size, level, degrees, the indicators (eta^2 of the jumps, its
  // spatial part, residual eta^2, signed DWR eta) and the true local error
  // ||I - u_h||^2_K (searchlight / source: exact intensity at m^D Gauss
  // points, m = max(px, ps) + 3); <output>/est-<tag>-cycle<k>.csv
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::est_output(const unsigned int cycle) const
  {
    constexpr int       nf    = 14;
    const bool          exact = (data.test_case == ProblemData<dx>::Case::searchlight ||
                        data.test_case == ProblemData<dx>::Case::source) &&
                       data.has_exact_solution();
    std::vector<double> rows;
    rows.reserve(size_t(forest->n_local()) * nf);
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const CellD &      c  = forest->local_cell(i);
      const Geo          g  = geo(c);
      const AngularData &AD = ang[ang_of[i]];
      const ElementFE &  E  = efe(i);
      const double       hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
      double             err = 0;
      if (exact)
      {
        const unsigned int m = std::max(E.px, E.ps) + 3;
        const QGauss<1> &  gq = gauss1[m];
        unsigned int       np = 1;
        for (int d = 0; d < D; ++d)
          np *= m;
        for (unsigned int q = 0; q < np; ++q)
        {
          double       xi[D], w = 1;
          unsigned int r = q;
          for (int d = 0; d < D; ++d)
          {
            xi[d] = gq.point(r % m)[0];
            w *= gq.weight(r % m);
            r /= m;
          }
          Point<dx>     x;
          Tensor<2, dx> J;
          map(g, xi, x, J);
          const double e = data.exact_intensity(x, AD.lo[0] + xi[dx] * hphi, AD.lo[1] + xi[dx + 1] * hmu) -
                           E.fe.value(ldofs(solution, i), xi);
          err += w * determinant(J) * hphi * hmu * e * e;
        }
      }
      double        xc[dx];
      Point<dx>     x;
      Tensor<2, dx> J;
      for (int d = 0; d < dx; ++d)
        xc[d] = 0.5;
      map(g, xc, x, J);
      const double v[nf] = {x[0],
                            x[1],
                            0.5 * (AD.lo[0] + AD.hi[0]),
                            0.5 * (AD.lo[1] + AD.hi[1]),
                            hphi,
                            std::pow(std::abs(determinant(J)), 1.0 / dx),
                            double(c.level),
                            double(E.px),
                            double(E.ps),
                            eta2[i],
                            eta2_space[i],
                            eta_res2[i],
                            eta_dwr[i],
                            err};
      rows.insert(rows.end(), v, v + nf);
    }
    const unsigned int P   = Utilities::MPI::n_mpi_processes(comm);
    int                cnt = rows.size();
    std::vector<int>   counts(P), displs(P, 0);
    MPI_Gather(&cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
    std::vector<double> all;
    if (rank == 0)
    {
      for (unsigned int r = 1; r < P; ++r)
        displs[r] = displs[r - 1] + counts[r - 1];
      all.resize(size_t(displs.back()) + counts.back());
    }
    MPI_Gatherv(rows.data(), cnt, MPI_DOUBLE, all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, comm);
    if (rank != 0)
      return;
    std::ofstream out(prm.output + "/est-" + tag + "-cycle" + std::to_string(cycle) + ".csv");
    out << "x,y,phi,mu,hphi,hx,level,px,ps,eta_jump2,eta_jump2_x,eta_res2,eta_dwr,err2\n" << std::setprecision(6);
    for (size_t k = 0; k < all.size(); k += nf)
    {
      for (int j = 0; j < nf; ++j)
        out << (j ? "," : "") << all[k + j];
      out << '\n';
    }
  }


  // ai_out=1: training data for learned estimators, after goal_estimate()
  // (rank 0 writes; float64, row major):
  //   <output>/ai-<tag>-cycle<k>.nodes  one row per element (AI_NODE_COLUMNS)
  //   <output>/ai-<tag>-cycle<k>.edges  one row per upwind coupling j -> i
  //                                     (AI_EDGE_COLUMNS): face of i, level
  //                                     difference, Frobenius norm of the block
  //   <output>/ai-<tag>.json            the columns
  // Features are cheap at run time (geometry, data, u_h, jump / residual
  // indicators, modal energies); labels: the DWR contribution eta_K of the
  // quantity of interest (qoi=efar / far: of the scalar-flux error) and the
  // true local error ||I - u_h||^2_K when the exact solution is known.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::ai_output(const unsigned int cycle) const
  {
    static const char *node_columns[] = {"gid",      "x",        "y",       "phi",      "mu",      "hphi",
                                         "hmu",      "hx",       "level",   "px",       "ps",      "beta_hx",
                                         "q_mean",   "u_mean",   "u_rms",   "eta_jump2", "eta_jump2_x",
                                         "eta_res2", "top_x",    "top_s",   "decay_x",  "decay_s", "phi_h",
                                         "eta_goal", "err2",     "measure"};
    static const char *edge_columns[] = {"src_gid", "dst_gid", "axis", "side", "dlevel", "block_norm"};
    constexpr int      nf = sizeof(node_columns) / sizeof(node_columns[0]);
    constexpr int      ne = sizeof(edge_columns) / sizeof(edge_columns[0]);
    const bool         exact = (data.test_case == ProblemData<dx>::Case::searchlight ||
                        data.test_case == ProblemData<dx>::Case::source) &&
                       data.has_exact_solution();
    const bool          goal = qoi.type > 0;
    std::vector<double> coef;
    compute_moment_coefficients(solution, coef);
    std::vector<double> nodes, edges, vm(nXm);
    nodes.reserve(size_t(forest->n_local()) * nf);
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const CellD &      c  = forest->local_cell(i);
      const Geo          g  = geo(c);
      const AngularData &AD = ang[ang_of[i]];
      const ElementFE &  E  = efe(i);
      const double *     u  = ldofs(solution, i);
      const double       hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
      // mean and true error by a Gauss rule with m points per axis
      const unsigned int m  = std::max(E.px, E.ps) + (exact ? 3 : 1);
      const QGauss<1> &  gq = gauss1[m];
      unsigned int       np = 1;
      for (int d = 0; d < D; ++d)
        np *= m;
      double mean = 0, meas = 0, err = 0;
      for (unsigned int q = 0; q < np; ++q)
      {
        double       xi[D], w = 1;
        unsigned int r = q;
        for (int d = 0; d < D; ++d)
        {
          xi[d] = gq.point(r % m)[0];
          w *= gq.weight(r % m);
          r /= m;
        }
        Point<dx>     x;
        Tensor<2, dx> J;
        map(g, xi, x, J);
        const double jw = w * determinant(J) * hphi * hmu, v = E.fe.value(u, xi);
        mean += jw * v;
        meas += jw;
        if (exact)
        {
          const double e = data.exact_intensity(x, AD.lo[0] + xi[dx] * hphi, AD.lo[1] + xi[dx + 1] * hmu) - v;
          err += jw * e * e;
        }
      }
      double        xc[dx];
      Point<dx>     x;
      Tensor<2, dx> J;
      for (int d = 0; d < dx; ++d)
        xc[d] = 0.5;
      map(g, xc, x, J);
      const double hx = std::pow(std::abs(determinant(J)), 1.0 / dx);
      // mean emission density on the spatial cell (axis-parallel cells)
      double q_mean = 0;
      if (data.test_case == ProblemData<dx>::Case::source)
      {
        Point<dx> corners[1 << dx], lo, hi;
        for (int v = 0; v < (1 << dx); ++v)
        {
          double xr[dx];
          for (int d = 0; d < dx; ++d)
            xr[d] = (v >> d) & 1;
          Tensor<2, dx> Jv;
          map(g, xr, corners[v], Jv);
        }
        if (SpaceAngle::axis_parallel_box(corners, lo, hi))
        {
          std::vector<Point<dx>> xs;
          std::vector<double>    ws;
          data.source_quadrature(lo, hi, xs, ws);
          double area = 1;
          for (int d = 0; d < dx; ++d)
            area *= hi[d] - lo[d];
          for (const double w : ws)
            q_mean += data.source_Q / (4 * numbers::PI) * w / area;
        }
      }
      else
        q_mean = data.q_source;
      // phi_h at the centre of the spatial cell (moment mesh)
      mX->values(xc, vm.data());
      double phih = 0;
      for (unsigned int k = 0; k < nXm; ++k)
        phih += coef[(size_t(knode[i]) * nXm + k) * n_mom] * vm[k];
      phih *= std::sqrt(4 * numbers::PI);
      const ModalSplit &ms     = modal[i];
      const double      row[nf] = {double(forest->global_index(i)),
                              x[0],
                              x[1],
                              0.5 * (AD.lo[0] + AD.hi[0]),
                              0.5 * (AD.lo[1] + AD.hi[1]),
                              hphi,
                              hmu,
                              hx,
                              double(c.level),
                              double(E.px),
                              double(E.ps),
                              data.beta * hx,
                              q_mean,
                              mean / meas,
                              std::sqrt(ms.total / meas),
                              eta2[i],
                              eta2_space[i],
                              eta_res2.empty() ? 0.0 : eta_res2[i],
                              ms.top_x,
                              ms.top_s,
                              ms.decay_x,
                              ms.decay_s,
                              phih,
                              goal ? eta_dwr[i] : std::numeric_limits<double>::quiet_NaN(),
                              exact ? err : std::numeric_limits<double>::quiet_NaN(),
                              meas};
      nodes.insert(nodes.end(), row, row + nf);
      for (int64_t k = row_start[i]; k < row_start[i + 1]; ++k)
      {
        const OffBlock &ob = offs[k];
        const int64_t   src =
          ob.col >= 0 ? forest->global_index(ob.col) : forest->ghost_global_index(-ob.col - 1);
        const int    lev = ob.col >= 0 ? forest->local_cell(ob.col).level : forest->ghost_cells()[-ob.col - 1].level;
        const size_t nb  = E.face_dofs[ob.frow].size() * cfe(ob.col).face_dofs[ob.fcol].size();
        double       bn  = 0;
        for (size_t t = 0; t < nb; ++t)
          bn += off_vals[ob.offset + t] * off_vals[ob.offset + t];
        const double erow[ne] = {double(src), row[0], double(ob.frow / 2), double(ob.frow % 2),
                                 double(lev - c.level), std::sqrt(bn)};
        edges.insert(edges.end(), erow, erow + ne);
      }
    }
    const auto gather = [&](const std::vector<double> &mine, std::vector<double> &all) {
      const unsigned int P = Utilities::MPI::n_mpi_processes(comm);
      long long          cnt = mine.size();
      std::vector<long long> counts(P);
      MPI_Gather(&cnt, 1, MPI_LONG_LONG, counts.data(), 1, MPI_LONG_LONG, 0, comm);
      if (rank == 0)
      {
        long long tot = 0;
        for (const auto n : counts)
          tot += n;
        all.resize(tot);
        std::copy(mine.begin(), mine.end(), all.begin());
        long long off = cnt;
        for (unsigned int r = 1; r < P; ++r)
        {
          MPI_Recv(all.data() + off, int(counts[r]), MPI_DOUBLE, r, 77, comm, MPI_STATUS_IGNORE);
          off += counts[r];
        }
      }
      else
        MPI_Send(mine.data(), int(cnt), MPI_DOUBLE, 0, 77, comm);
    };
    std::vector<double> all_nodes, all_edges;
    gather(nodes, all_nodes);
    gather(edges, all_edges);
    if (rank != 0)
      return;
    const std::string base = prm.output + "/ai-" + tag;
    std::ofstream(base + "-cycle" + std::to_string(cycle) + ".nodes", std::ios::binary)
      .write(reinterpret_cast<const char *>(all_nodes.data()), all_nodes.size() * sizeof(double));
    std::ofstream(base + "-cycle" + std::to_string(cycle) + ".edges", std::ios::binary)
      .write(reinterpret_cast<const char *>(all_edges.data()), all_edges.size() * sizeof(double));
    std::ofstream js(base + ".json");
    js << "{\"node_columns\": [";
    for (int j = 0; j < nf; ++j)
      js << (j ? ", " : "") << '"' << node_columns[j] << '"';
    js << "], \"edge_columns\": [";
    for (int j = 0; j < ne; ++j)
      js << (j ? ", " : "") << '"' << edge_columns[j] << '"';
    js << "], \"qoi\": \"" << prm.qoi << "\", \"src\": \"" << prm.src << "\", \"beta\": " << data.beta
       << ", \"case\": \"" << prm.test_case << "\"}\n";
  }


  // Enrichment prediction on element i: the element problem (upwind data
  // from u_h, downwind data from z_h) at the current degrees (u_0, z_0), with
  // px + 1, with ps + 1 and on the 2^D children (a mini sweep over the
  // spatial children of each angular child in flow order, the adjoint in
  // reverse order; without angular advection the angular children do not
  // couple). du[o] = ||u_o -
  // u_0||^2_{K x S}, dz[o] the same for the adjoint (Z != nullptr); -1 where
  // the option is not allowed (px_max, ps_max, max_level).
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::predict(const int32_t i, const Field &U, const Field *Z, std::array<double, 3> &du,
                                std::array<double, 3> &dz) const
  {
    const CellD &     K  = forest->local_cell(i);
    const ElementFE & E  = efe(i);
    const unsigned    n  = E.n;
    const SiblingFn   none = [](int) -> const double * { return nullptr; };
    du.fill(-1.0);
    dz.fill(-1.0);
    std::vector<double> A(size_t(n) * n), u0(n), z0(n);
    std::vector<int>    pv(n);
    local_problem(i, K, E, false, &U, none, A.data(), u0.data());
    lu_factor(A.data(), pv.data(), n);
    lu_solve(A.data(), pv.data(), n, u0.data());
    if (Z)
    {
      local_problem(i, K, E, true, Z, none, nullptr, z0.data());
      lu_solve_T(A.data(), pv.data(), n, z0.data());
    }
    // \int_c (v_a - v_0)^2 for v_a on the cell c (basis Ea), v_0 on K (basis E)
    const auto diff2 = [&](const CellD &c, const ElementFE &Ea, const double *va, const double *v0) {
      const Geo             g = geo(c);
      std::array<double, 2> alo, ahi;
      ps.angular_box(c, alo, ahi);
      const double          meas_s = (ahi[0] - alo[0]) * (ahi[1] - alo[1]);
      const double          tK     = double(c.length()) / K.length();
      std::array<double, D> oK;
      for (int d = 0; d < D; ++d)
        oK[d] = double(c.x[d] - K.x[d]) / K.length();
      const unsigned int mx = std::max(Ea.px, E.px) + 1, ms = std::max(Ea.ps, E.ps) + 1;
      unsigned int       np = 1;
      for (int d = 0; d < D; ++d)
        np *= d < dx ? mx : ms;
      double sum = 0;
      for (unsigned int q = 0; q < np; ++q)
      {
        double       xi[D], xk[D], w = 1;
        unsigned int r = q;
        for (int d = 0; d < D; ++d)
        {
          const QGauss<1> &gq = gauss1[d < dx ? mx : ms];
          xi[d]               = gq.point(r % gq.size())[0];
          w *= gq.weight(r % gq.size());
          r /= gq.size();
          xk[d] = oK[d] + tK * xi[d];
        }
        Point<dx>     x;
        Tensor<2, dx> J;
        map(g, xi, x, J);
        const double e = Ea.fe.value(va, xi) - E.fe.value(v0, xk);
        sum += w * determinant(J) * meas_s * e * e;
      }
      return sum;
    };
    // p options
    for (int o = 0; o < 2; ++o)
    {
      if ((o == 0 && E.px >= prm.px_max) || (o == 1 && E.ps >= prm.ps_max))
        continue;
      const ElementFE &Eo = *fes[dcode[i] + (o == 0 ? 16 : 1)];
      std::vector<double> Ao(size_t(Eo.n) * Eo.n), uo(Eo.n), zo(Eo.n);
      std::vector<int>    po(Eo.n);
      local_problem(i, K, Eo, false, &U, none, Ao.data(), uo.data());
      lu_factor(Ao.data(), po.data(), Eo.n);
      lu_solve(Ao.data(), po.data(), Eo.n, uo.data());
      du[o] = diff2(K, Eo, uo.data(), u0.data());
      if (Z)
      {
        local_problem(i, K, Eo, true, Z, none, nullptr, zo.data());
        lu_solve_T(Ao.data(), po.data(), Eo.n, zo.data());
        dz[o] = diff2(K, Eo, zo.data(), z0.data());
      }
    }
    // h option: the children, mini sweeps per angular child
    if (K.level >= int(prm.max_level))
      return;
    constexpr int                    nc = 1 << D, ncx = 1 << dx;
    std::vector<std::vector<double>> Ac(nc), uc(nc), zc(nc);
    std::vector<std::vector<int>>    pc(nc);
    const SiblingFn                  sib_u = [&](const int k) -> const double * { return uc[k].data(); };
    const SiblingFn                  sib_z = [&](const int k) -> const double * { return zc[k].data(); };
    du[2]                                  = 0;
    dz[2]                                  = Z ? 0.0 : -1.0;
    // axis-parallel K: ordering the spatial children by s . (their centre)
    // for the mean direction s of an angular child is an upwind order;
    // otherwise Gauss-Seidel passes until the children no longer change
    bool affine;
    {
      Point<dx> corners[1 << dx], lo, hi;
      for (int v = 0; v < (1 << dx); ++v)
      {
        double xr[dx];
        for (int d = 0; d < dx; ++d)
          xr[d] = (v >> d) & 1;
        Tensor<2, dx> J;
        map(geo(K), xr, corners[v], J);
      }
      affine = SpaceAngle::axis_parallel_box(corners, lo, hi);
    }
    const auto change = [](const std::vector<double> &a, const std::vector<double> &c) {
      double d = 0, m = 0;
      for (size_t r = 0; r < a.size(); ++r)
      {
        d = std::max(d, std::abs(a[r] - c[r]));
        m = std::max(m, std::abs(c[r]));
      }
      return d > 1e-13 * m;
    };
    std::vector<double> prev(n);
    for (int a = 0; a < (1 << ds); ++a)
    {
      std::array<double, 2> alo, ahi;
      ps.angular_box(K.child(a << dx), alo, ahi);
      const Tensor<1, dx> s = direction(0.5 * (alo[0] + ahi[0]), 0.5 * (alo[1] + ahi[1]));
      std::array<int, ncx>    sorder;
      std::array<double, ncx> key;
      for (int bx = 0; bx < ncx; ++bx)
      {
        double        xc[dx];
        Point<dx>     x;
        Tensor<2, dx> J;
        for (int d = 0; d < dx; ++d)
          xc[d] = 0.5;
        map(geo(K.child(bx | (a << dx))), xc, x, J);
        key[bx]    = s * x;
        sorder[bx] = bx;
      }
      std::stable_sort(sorder.begin(), sorder.end(), [&](const int x1, const int x2) { return key[x1] < key[x2]; });
      for (int bx = 0; bx < ncx; ++bx)
      {
        const int k = bx | (a << dx);
        Ac[k].resize(size_t(n) * n);
        pc[k].resize(n);
        uc[k].assign(n, 0.0);
        if (Z)
          zc[k].assign(n, 0.0);
      }
      for (int pass = 0; pass < 20; ++pass)
      {
        bool moved = false;
        for (const int bx : sorder)
        {
          const int k = bx | (a << dx);
          prev        = uc[k];
          local_problem(i, K.child(k), E, false, &U, sib_u, pass == 0 ? Ac[k].data() : nullptr, uc[k].data());
          if (pass == 0)
            lu_factor(Ac[k].data(), pc[k].data(), n);
          lu_solve(Ac[k].data(), pc[k].data(), n, uc[k].data());
          moved = moved || change(prev, uc[k]);
        }
        if (affine || !moved)
          break;
      }
      if (Z)
        for (int pass = 0; pass < 20; ++pass)
        {
          bool moved = false;
          for (int m = ncx - 1; m >= 0; --m)
          {
            const int k = sorder[m] | (a << dx);
            prev        = zc[k];
            local_problem(i, K.child(k), E, true, Z, sib_z, nullptr, zc[k].data());
            lu_solve_T(Ac[k].data(), pc[k].data(), n, zc[k].data());
            moved = moved || change(prev, zc[k]);
          }
          if (affine || !moved)
            break;
        }
      for (int bx = 0; bx < ncx; ++bx)
      {
        const int k = bx | (a << dx);
        du[2] += diff2(K.child(k), E, uc[k].data(), u0.data());
        if (Z)
          dz[2] += diff2(K.child(k), E, zc[k].data(), z0.data());
      }
    }
  }


  // eta^2 = sum over all faces (spatial and angular) of h/2 \int [u]^2
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::estimate()
  {
    TimerOutput::Scope t(timer, "estimate");
    solution.update_ghost_values();
    const int32_t                    N = forest->n_local();
    const double *                   u = solution.begin();
    eta2.assign(N, 0.0);
    eta2_space.assign(N, 0.0);
    modal.assign(N, ModalSplit());
    std::vector<QGauss<1>> gauss; // by number of points
    for (unsigned int k = 0; k <= hf::TensorLagrange<dx>::max_p + 1; ++k)
      gauss.emplace_back(std::max(1u, k));
    const QGauss<1> qn(prm.pn + 1); // the rule of the frequency factor
    std::vector<hf::FaceNeighbor<D>> nbs;
    for (int32_t i = 0; i < N; ++i)
    {
      const CellD &      c  = forest->local_cell(i);
      const Geo          g  = geo(c);
      const AngularData &AD = ang[ang_of[i]];
      const ElementFE &  E  = efe(i);
      const double       hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
      // the width of the frequency box of the element (the measure of the
      // frequency factor)
      const double       dnu = ps.nu_width(c);
      double             e  = 0;
      modal[i]              = modal_split(i, ldofs(solution, i));
      // the frequency faces (dn >= 1) do not enter the jump indicator: the
      // solution is continuous in the frequency (this stage)
      for (int f = 0; f < 2 * dx + 2 * ds; ++f)
      {
        forest->face_neighbors(i, f, nbs);
        const int nrm = f / 2;
        for (const auto &nb : nbs)
        {
          const ElementFE &En = nb.ghost ? *fes[gcode[nb.index]] : efe(nb.index);
          const double *   ug = nb.ghost ? u + layout.n_owned() + layout.ghost_start[nb.index] :
                                           u + layout.local_start[nb.index];
          const QGauss<1> &  q2 = gauss[std::max({E.px, E.ps, En.px, En.ps}) + 1];
          const unsigned int m1 = q2.size();
          unsigned int       nq = 1;
          for (int d = 0; d < D - 1; ++d)
            nq *= m1;
          if constexpr (dn >= 1) // the frequency axis has its own rule
            {
              nq /= m1;
              nq *= qn.size();
            }
          double jump = 0, hsize = 0;
          for (unsigned int q = 0; q < nq; ++q)
          {
            std::array<double, D> xi;
            double                w = 1;
            unsigned int          r = q;
            for (int d = 0; d < D; ++d)
              if (d == nrm)
                xi[d] = f & 1;
              else if (d >= dx + ds) // the frequency axis (dn >= 1)
              {
                xi[d] = nb.lo[d] + (nb.hi[d] - nb.lo[d]) * qn.point(r % qn.size())[0];
                w *= qn.weight(r % qn.size()) * dnu;
                r /= qn.size();
              }
              else
              {
                xi[d] = nb.lo[d] + (nb.hi[d] - nb.lo[d]) * q2.point(r % m1)[0];
                w *= q2.weight(r % m1) * (nb.hi[d] - nb.lo[d]);
                r /= m1;
              }
            Point<dx>     x;
            Tensor<2, dx> J;
            map(g, xi.data(), x, J);
            double meas;
            if (nrm < dx) // spatial face: area element x dphi dmu
            {
              const Tensor<2, dx> cof = cofactor(J);
              Tensor<1, dx>       Nv;
              for (int a = 0; a < dx; ++a)
                Nv[a] = cof[a][nrm];
              meas  = Nv.norm() * hphi * hmu;
              hsize = std::pow(std::abs(determinant(J)), 1.0 / dx);
            }
            else // angular face: dx x the angular length along the face
            {
              meas  = std::abs(determinant(J)) * (nrm == dx ? hmu : hphi);
              hsize = std::sqrt(hphi * hphi + hmu * hmu);
            }
            const auto   xn = nb.map(xi);
            const double d  = E.fe.value(ldofs(solution, i), xi.data()) - En.fe.value(ug, xn.data());
            jump += w * meas * d * d;
          }
          e += 0.5 * hsize * jump;
          if (nrm < dx)
            eta2_space[i] += 0.5 * hsize * jump;
        }
      }
      // The indicator must not depend on the frequency: the copies of an
      // element in the frequency boxes carry the same error and must be
      // refined identically. The measure of the faces carries the width of
      // the frequency box: it is divided out here. The frequency faces
      // themselves do not enter the indicator (the solution is continuous in
      // the frequency in this stage).
      eta2[i] = e / dnu;
      eta2_space[i] /= dnu;
    }
    solution.zero_out_ghost_values();
  }


  // Legendre coefficients of u on element i (tensor product: the 1D
  // transforms axis by axis), their energies by the highest index in the
  // spatial and in the angular axes, scaled by the measure of K x S
  template <int dx, int ds, int dn>
  typename Problem<dx, ds, dn>::ModalSplit Problem<dx, ds, dn>::modal_split(const int32_t i, const double *u) const
  {
    const ElementFE &   E = efe(i);
    const unsigned int  mx = E.px + 1, ms = E.ps + 1;
    std::vector<double> a(u, u + E.n), b(E.n);
    unsigned int        stride = E.nS; // spatial axis 0
    for (int d = 0; d < D; ++d)
    {
      if (d == dx)
        stride = 1; // angular axis 0
      const unsigned int m = d < dx ? mx : ms;
      const double *     T = d < dx ? E.TX.data() : E.TS.data();
      for (unsigned int j = 0; j < E.n; ++j)
      {
        const unsigned int k = (j / stride) % m, base = j - k * stride;
        double             v = 0;
        for (unsigned int l = 0; l < m; ++l)
          v += T[k * m + l] * a[base + l * stride];
        b[j] = v;
      }
      std::swap(a, b);
      stride *= m;
    }
    std::vector<double> ex(mx, 0.0), es(ms, 0.0);
    ModalSplit          r;
    for (unsigned int j = 0; j < E.n; ++j)
    {
      const unsigned int ix = j / E.nS, is = j % E.nS;
      unsigned int       kx = 0, ks = 0;
      for (int d = 0; d < dx; ++d)
        kx = std::max(kx, E.fe.X.index_1d(ix, d));
      for (int d = 0; d < ds; ++d)
        ks = std::max(ks, E.fe.S.index_1d(is, d));
      ex[kx] += a[j] * a[j];
      es[ks] += a[j] * a[j];
      r.total += a[j] * a[j];
    }
    const Geo          g  = geo(forest->local_cell(i));
    const AngularData &AD = ang[ang_of[i]];
    double             xc[dx];
    for (int d = 0; d < dx; ++d)
      xc[d] = 0.5;
    Point<dx>     x;
    Tensor<2, dx> J;
    map(g, xc, x, J);
    const double meas = std::abs(determinant(J)) * (AD.hi[0] - AD.lo[0]) * (AD.hi[1] - AD.lo[1]);
    r.total *= meas;
    r.top_x   = ex[E.px] * meas;
    r.top_s   = E.ps > 0 ? es[E.ps] * meas : 0.0;
    r.decay_x = E.px >= 2 && ex[E.px - 1] > 0 ? ex[E.px] / ex[E.px - 1] : -1.0;
    r.decay_s = E.ps >= 2 && es[E.ps - 1] > 0 ? es[E.ps] / es[E.ps - 1] : -1.0;
    return r;
  }


  // h refinement by eta^2 (about growth x N / (2^D - 1) elements); with
  // hp=1 each marked element is refined in h or in p (see below), and the
  // degrees are lowered where their top modes are negligible
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::refine(const unsigned int cycle)
  {
    TimerOutput::Scope   t(timer, "refine: mark");
    refined                     = true;
    const int32_t        N = forest->n_local();
    std::vector<int8_t>  flags(N, 0);
    std::vector<uint8_t> target(dcode); // degree codes after the p changes
    const bool exact_case = data.test_case == ProblemData<dx>::Case::equilibrium ||
                            data.test_case == ProblemData<dx>::Case::linear || optics.discrete;
    if (prm.uniform)
      std::fill(flags.begin(), flags.end(), 1);
    else if (exact_case)
    {
      // the solution is in the discrete space and the indicator vanishes:
      // refine 15% of the elements and coarsen 30% of the families at random to test
      // hanging faces, tree faces and the transfer
      const auto hash = [&](const CellD &c, const uint64_t salt = 0) {
        uint64_t h = (1469598103934665603ull + salt) ^ (cycle * 7919);
        for (int d = 0; d < D; ++d)
          h = (h ^ uint32_t(c.x[d])) * 1099511628211ull;
        h = ((h ^ c.tree) * 1099511628211ull ^ c.level) * 1099511628211ull;
        return (h >> 17) % 100;
      };
      for (int32_t i = 0; i < N; ++i)
      {
        const CellD &c = forest->local_cell(i);
        if (c.level > int(prm.level) && hash(c.parent()) < 30) // whole families
          flags[i] = -1;
        else if (hash(c) < 15 && c.level < int(prm.max_level))
          flags[i] = 1;
        // degrees=random: new degrees for about 30% of the elements (p transfer)
        if (prm.degrees == "random" && hash(c, 101) < 30)
          target[i] = degree_code(prm.px + hash(c, 202) % (prm.px_max - prm.px + 1),
                                  prm.ps_min + hash(c, 303) % (prm.ps_max - prm.ps_min + 1));
      }
    }
    else
    {
      // threshold: about growth x N / (2^D - 1) elements are refined
      const double target_n = std::max(1.0, prm.growth * forest->n_global() / ((1 << D) - 1.0));
      const auto   find_threshold = [&](const std::vector<double> &v) {
        double lo = std::numeric_limits<double>::max(), hi = 0;
        for (const double e : v)
          if (e > 0)
          {
            lo = std::min(lo, e);
            hi = std::max(hi, e);
          }
        lo = Utilities::MPI::min(lo, comm);
        hi = Utilities::MPI::max(hi, comm);
        const bool any_positive = hi > 0;
        if (hi <= 0)
          lo = hi = 1; // nothing to refine
        double a = std::log(lo), b = std::log(hi) + 1e-12;
        for (int it = 0; it < 60; ++it)
        {
          const double m     = 0.5 * (a + b);
          double       count = 0;
          for (const double e : v)
            count += e > 0 && std::log(e) >= m;
          count = Utilities::MPI::sum(count, comm);
          (count > target_n ? a : b) = m;
        }
        double threshold = std::exp(b);
        // more than target elements tie at the maximum up to round-off (symmetric problems),
        // which the bisection on log(eta2) cannot resolve: it then ends above all of them and
        // would refine nothing, so refine all ties instead (same 1e-12 margin as for b)
        double n_marked = 0;
        for (const double e : v)
          n_marked += e > 0 && e >= threshold;
        if (Utilities::MPI::sum(n_marked, comm) == 0 && any_positive)
          threshold = std::exp(a - 1e-12);
        return threshold;
      };
      // marking indicator: eta^2 of the jumps, or the residual / DWR indicator
      const std::vector<double> &mark      = prm.estimator == "jump" ? eta2 : ind;
      const double               threshold = find_threshold(mark);
      for (int32_t i = 0; i < N; ++i)
      {
        const int level = forest->local_cell(i).level;
        if (mark[i] >= threshold && mark[i] > 0 && level < int(prm.max_level))
          flags[i] = 1;
        else if (mark[i] < prm.coarsen * threshold && level > int(prm.level))
          flags[i] = -1;
      }
      // hp_rule=modal: a marked element is refined in the direction d (x or s) whose
      // estimated error dominates (hp_split=jump: the spatial / angular face
      // parts of eta^2; modal: the energies of the top Legendre modes, with
      // ps = 0 the face parts). The degree in that direction is raised if the
      // solution is smooth in d: sigma_d = (face part of eta^2 in d) / (top
      // modes in d) < hp_smooth (for a smooth solution the jumps are of the
      // size of the truncation error, well below the top modes; at kinks and
      // discontinuities they are not) and, for p_d >= 2, the mode energies
      // decay, E_p / E_(p-1) < hp_smooth. ps = 0 is raised to 1 without a
      // test. Otherwise (not smooth, or the highest degree) the element is
      // split in h. Unmarked elements lower a degree whose top modes are
      // negligible, gamma = hp_coarsen: below gamma x the element's own eta^2
      // and below gamma x threshold, or below gamma^2 x threshold (no solution
      // there); the removed energy is about the error added. Example: the
      // angular modes near the box source, where isotropic refinement driven
      // by the spatial error over-resolves the angle (split_out: the angular
      // approximation error there is a few % of the spatial one). Marked by
      // another indicator, the eta^2 threshold is the one of jump marking.
      if (prm.hp && prm.hp_rule == "modal")
      {
        const double ethr     = &mark == &eta2 ? threshold : find_threshold(eta2);
        int64_t      count[5] = {0, 0, 0, 0, 0}; // h, px+, ps+, px-, ps-
        for (int32_t i = 0; i < N; ++i)
        {
          const ElementFE & E    = efe(i);
          const ModalSplit &m    = modal[i];
          const bool        jump = prm.hp_split == "jump" || E.ps == 0;
          const double      ex   = jump ? eta2_space[i] : m.top_x;
          const double      es   = jump ? eta2[i] - eta2_space[i] : m.top_s;
          unsigned int      px = E.px, ps = E.ps;
          const bool        marked = mark[i] >= threshold && mark[i] > 0;
          if (marked)
          {
            const double jx = eta2_space[i], js = eta2[i] - eta2_space[i];
            const bool   smooth_x = jx < prm.hp_smooth * m.top_x && (px < 2 || m.decay_x < prm.hp_smooth);
            const bool   smooth_s = ps == 0 || (js < prm.hp_smooth * m.top_s && (ps < 2 || m.decay_s < prm.hp_smooth));
            const bool   can_px   = px < prm.px_max && smooth_x;
            const bool   can_ps   = ps < prm.ps_max && smooth_s;
            const bool at_max = forest->local_cell(i).level >= int(prm.max_level);
            if (ex >= es && (can_px || (at_max && px < prm.px_max)))
              ++px;
            else if (es > ex && (can_ps || (at_max && ps < prm.ps_max)))
              ++ps;
            else if (at_max && px < prm.px_max)
              ++px;
            else if (at_max && ps < prm.ps_max)
              ++ps;
            if (px != E.px || ps != E.ps)
            {
              flags[i] = 0;
              ++count[px != E.px ? 1 : 2];
            }
            else
              count[0] += flags[i] > 0;
          }
          else if (flags[i] == 0)
          {
            // not right after raising it (that would oscillate)
            const double g = prm.hp_coarsen;
            const auto   negligible = [&](const double top) {
              return (top < g * eta2[i] && top < g * ethr) || top < g * g * ethr;
            };
            if (ps > prm.ps_min && ps > 0 && !(raised[i] & 2) && negligible(m.top_s))
            {
              --ps;
              ++count[4];
            }
            else if (px > 1 && !(raised[i] & 1) && negligible(m.top_x))
            {
              --px;
              ++count[3];
            }
          }
          target[i] = degree_code(px, ps);
          raised[i] = (px > E.px ? 1 : 0) | (ps > E.ps ? 2 : 0);
        }
        MPI_Allreduce(MPI_IN_PLACE, count, 5, MPI_INT64_T, MPI_SUM, comm);
        pcout << "      hp: " << count[0] << " h-refined, " << count[1] << " px+1, " << count[2] << " ps+1, "
              << count[3] << " px-1, " << count[4] << " ps-1" << std::endl;
      }
      // hp_rule=enrich: a marked element takes the option o (px + 1, ps + 1,
      // h) of the largest predicted error reduction per added dof (predict():
      // element problems with the upwind data of u_h fixed), gain_o =
      // ||u_o - u_0||^2 / dn_o; enrich-goal: sqrt(||u_o - u_0||^2 ||z_o -
      // z_0||^2) / dn_o with the adjoint z of the quantity of interest. An
      // unmarked element lowers a degree d whose top modes cost less per
      // removed dof than hp_coarsen x the 20% quantile of the gains chosen:
      // top_d(u_h) / dn_d, enrich-goal sqrt(top_d(u_h) top_d(z_h)) / dn_d.
      else if (prm.hp)
      {
        AssertThrow(local_problems_ok(), ExcMessage("hp_rule=enrich needs non-graded media, sigma_s = 0, "
                                                    "no reflecting walls / interfaces"));
        const bool goal = prm.hp_rule == "enrich-goal";
        AssertThrow(!goal || qoi.type > 0, ExcMessage("hp_rule=enrich-goal needs qoi=..."));
        for (const uint8_t c : dcode)
        {
          if (c / 16u < prm.px_max)
            ensure_fe(c + 16);
          if (c % 16u < prm.ps_max)
            ensure_fe(c + 1);
        }
        TimerOutput::Scope tp(timer, "refine: enrichment prediction");
        solution.update_ghost_values();
        if (goal)
          adjoint.update_ghost_values();
        const Field U = field(solution), Z = field(adjoint);
        const auto  ndofs = [](const unsigned int px, const unsigned int ps) {
          return double(Utilities::pow(px + 1, dx) * (ps + 1) * (ps + 1));
        };
        std::vector<int8_t> choice(N, -1);
        std::vector<double> gain(N, 0.0);
        double              gmin = std::numeric_limits<double>::max();
        int64_t             count[5] = {0, 0, 0, 0, 0}; // h, px+, ps+, px-, ps-
        for (int32_t i = 0; i < N; ++i)
          if (mark[i] >= threshold && mark[i] > 0)
          {
            std::array<double, 3> du, dz;
            predict(i, U, goal ? &Z : nullptr, du, dz);
            const ElementFE &E  = efe(i);
            const double     n0 = E.n;
            const double     ddeg[3] = {ndofs(E.px + 1, E.ps) - n0, ndofs(E.px, E.ps + 1) - n0, ((1 << D) - 1) * n0};
            for (int o = 0; o < 3; ++o)
              if (du[o] >= 0)
              {
                const double g = (goal ? std::sqrt(du[o] * std::max(0.0, dz[o])) : du[o]) / ddeg[o];
                if (choice[i] < 0 || g > gain[i])
                {
                  choice[i] = o;
                  gain[i]   = g;
                }
              }
          }
        // the bar for lowering: the 20% quantile of the positive gains chosen
        // (zero gains: elements marked for angular jumps without transport
        // between angular cells, u_h = 0 there)
        {
          std::vector<double> mine;
          for (int32_t i = 0; i < N; ++i)
            if (choice[i] >= 0 && gain[i] > 0)
              mine.push_back(gain[i]);
          const std::vector<std::vector<double>> all = Utilities::MPI::all_gather(comm, mine);
          std::vector<double>                    g;
          for (const auto &v : all)
            g.insert(g.end(), v.begin(), v.end());
          if (!g.empty())
          {
            std::nth_element(g.begin(), g.begin() + g.size() / 5, g.end());
            gmin = g[g.size() / 5];
          }
        }
        for (int32_t i = 0; i < N; ++i)
        {
          const ElementFE &E  = efe(i);
          unsigned int     px = E.px, ps = E.ps;
          if (choice[i] == 0 || choice[i] == 1)
          {
            (choice[i] == 0 ? px : ps) += 1;
            flags[i] = 0;
            ++count[choice[i] + 1];
          }
          else if (choice[i] == 2)
            ++count[0];
          else if (flags[i] == 0 && !(mark[i] >= threshold && mark[i] > 0) &&
                   gmin < std::numeric_limits<double>::max())
          {
            const ModalSplit &m  = modal[i];
            const ModalSplit  mz = goal ? modal_split(i, Z.coefs(false, i)) : ModalSplit();
            const auto        cost = [&](const double tu, const double tz, const double removed) {
              return (goal ? std::sqrt(tu * tz) : tu) / removed;
            };
            if (ps > prm.ps_min && ps > 0 && !(raised[i] & 2) &&
                cost(m.top_s, mz.top_s, E.n - ndofs(px, ps - 1)) < prm.hp_coarsen * gmin)
            {
              --ps;
              ++count[4];
            }
            else if (px > 1 && !(raised[i] & 1) &&
                     cost(m.top_x, mz.top_x, E.n - ndofs(px - 1, ps)) < prm.hp_coarsen * gmin)
            {
              --px;
              ++count[3];
            }
          }
          target[i] = degree_code(px, ps);
          raised[i] = (px > E.px ? 1 : 0) | (ps > E.ps ? 2 : 0);
        }
        solution.zero_out_ghost_values();
        if (goal)
          adjoint.zero_out_ghost_values();
        MPI_Allreduce(MPI_IN_PLACE, count, 5, MPI_INT64_T, MPI_SUM, comm);
        pcout << "      hp (" << prm.hp_rule << "): " << count[0] << " h-refined, " << count[1] << " px+1, "
              << count[2] << " ps+1, " << count[3] << " px-1, " << count[4] << " ps-1; lowering bar "
              << std::setprecision(3) << prm.hp_coarsen * gmin << std::endl;
      }
    }
    t.stop();
    // adapt + balance on the same partition, transfer the solution
    const std::vector<CellD>                      old_cells = forest->local_cells();
    const std::vector<int64_t>                    old_start = layout.local_start;
    std::vector<double>                           old_data(solution.begin(), solution.begin() + layout.n_owned());
    std::vector<const TensorDGT<dx, ds, dn> *>     old_fe(N);
    for (int32_t i = 0; i < N; ++i)
      old_fe[i] = &efe(i).fe;
    {
      TimerOutput::Scope t2(timer, "refine: adapt + balance");
      forest->adapt(flags, prm.max_level);
      forest->balance();
    }
    TimerOutput::Scope t3(timer, "refine: transfer + partition");
    const auto         rel = hf::Forest<D>::relation(old_cells, forest->local_cells());
    // degrees of the new leaves: children inherit, a parent takes the
    // highest degrees of its children
    const int32_t        NN = forest->n_local();
    std::vector<uint8_t> new_code(NN), new_raised(NN, 0);
    std::vector<int>     n_new(NN);
    std::vector<int64_t> new_start(NN + 1, 0);
    raised.resize(N, 0);
    for (int32_t j = 0; j < NN; ++j)
    {
      unsigned int px = 0, ps = 0;
      for (int k = 0; k < rel[j].n_old; ++k)
      {
        px = std::max(px, target[rel[j].old_first + k] / 16u);
        ps = std::max(ps, target[rel[j].old_first + k] % 16u);
        new_raised[j] |= raised[rel[j].old_first + k];
      }
      new_code[j] = degree_code(px, ps);
      ensure_fe(new_code[j]);
      n_new[j]         = fes[new_code[j]]->n;
      new_start[j + 1] = new_start[j] + n_new[j];
    }
    std::vector<double> new_data(new_start[NN]);
    for (int32_t j = 0; j < NN; ++j)
      TensorDGT<dx, ds, dn>::transfer_hp(forest->local_cell(j), fes[new_code[j]]->fe, rel[j], old_cells, old_fe,
                                      old_start,
                      old_data.data(), &new_data[new_start[j]]);
    // repartition (weights ~ (dofs per element)^2, the cost of the element
    // solves, with variable degrees) and move the data along
    std::vector<double> weights;
    if (prm.hp || prm.degrees != "uniform")
      for (int32_t j = 0; j < NN; ++j)
        weights.push_back(double(n_new[j]) * n_new[j]);
    const auto          old_gfc = forest->partition(weights.empty() ? nullptr : &weights);
    std::vector<double> moved;
    std::vector<int>    n_moved;
    hf::transfer_variable(comm, old_gfc, forest->global_first_cell(), n_new, new_data.data(), n_moved, moved);
    dcode.resize(forest->n_local());
    hf::transfer_fixed(comm, old_gfc, forest->global_first_cell(), new_code.data(), dcode.data(), 1);
    raised.resize(forest->n_local());
    hf::transfer_fixed(comm, old_gfc, forest->global_first_cell(), new_raised.data(), raised.data(), 1);
    t3.stop();
    solution.reinit(0);
    setup();
    AssertThrow(int64_t(moved.size()) == layout.n_owned(), ExcInternalError());
    std::copy(moved.begin(), moved.end(), solution.begin());
    // the exactly representable cases: the transfer (h and p) must be exact
    if (exact_case && prm.degrees == "random")
    {
      double pe, pn, ie, in, me;
      errors(pe, pn, ie, in, me);
      pcout << "      transfer: max nodal error " << std::scientific << std::setprecision(2) << me
            << std::defaultfloat << std::endl;
      AssertThrow(me < 1e-9, ExcMessage("hp transfer not exact"));
    }
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::errors(double &phi_err, double &phi_norm, double &I_err, double &I_norm,
                               double &max_err)
  {
    phi_err = phi_norm = I_err = I_norm = max_err = phi_err_fine = 0;
    if constexpr (dn >= 1)
      {
        nu_I_err.assign(prm.nnu, 0.0);
        nu_I_norm.assign(prm.nnu, 0.0);
      }
    if (optics.exact)
    {
      if (optics.discrete) // nodal error (round-off if the exact solution is discrete)
      {
        for (int32_t i = 0; i < forest->n_local(); ++i)
        {
          const Geo          g  = geo(forest->local_cell(i));
          const AngularData &AD = ang[ang_of[i]];
          const ElementFE &  E  = efe(i);
          for (unsigned int ix = 0; ix < E.nX; ++ix)
            for (unsigned int is = 0; is < E.nS; ++is)
              for (unsigned int in = 0; in < E.nN; ++in)
              {
                double xi[D];
                E.fe.X.node(ix, xi);
                E.fe.S.node(is, xi + dx);
                if constexpr (dn >= 1)
                  E.fe.N.node(in, xi + dx + ds);
                // the exact solution may jump across element faces (interfaces):
                // evaluate it just inside the element
                for (int d = 0; d < D; ++d)
                  xi[d] = 0.5 + (xi[d] - 0.5) * (1.0 - 1e-11);
                Point<dx>     x;
                Tensor<2, dx> J;
                map(g, xi, x, J);
                const double phi = AD.lo[0] + xi[dx] * (AD.hi[0] - AD.lo[0]);
                const double mu  = AD.lo[1] + xi[dx + 1] * (AD.hi[1] - AD.lo[1]);
                max_err          = std::max(max_err, std::abs(E.fe.value(ldofs(solution, i), xi) -
                                                     optics.exact(x, phi, mu)));
              }
        }
        max_err = Utilities::MPI::max(max_err, comm);
        return;
      }
      // L2 error of the intensity in phase space
      for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const Geo          g  = geo(forest->local_cell(i));
        const AngularData &AD = ang[ang_of[i]];
        const ElementFE &  E  = efe(i);
        const double       hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
        const QGauss<1>    g2(std::max(E.px, E.ps) + 1);
        const unsigned int m1 = g2.size();
        const QGauss<1>    qn(prm.pn + 1);
        const unsigned int mn = qn.size();
        unsigned int       nqk = 1;
        for (int d = 0; d < D; ++d)
          nqk *= d < dx + ds ? m1 : mn;
        for (unsigned int k = 0; k < nqk; ++k)
        {
          double       xi[D], w = 1;
          unsigned int r = k;
          for (int d = 0; d < D; ++d)
          {
            // the frequency axis has its own rule and the measure of the
            // frequency box
            const bool     fnu = d >= dx + ds;
            const unsigned mm  = fnu ? (r % mn) : (r % m1);
            r /= fnu ? mn : m1;
            xi[d] = fnu ? qn.point(mm)[0] : g2.point(mm)[0];
            w *= fnu ? qn.weight(mm) * ps.nu_width(forest->local_cell(i)) : g2.weight(mm);
          }
          Point<dx>     x;
          Tensor<2, dx> J;
          map(g, xi, x, J);
          const double ex = optics.exact(x, AD.lo[0] + xi[dx] * hphi, AD.lo[1] + xi[dx + 1] * hmu);
          const double uh = E.fe.value(ldofs(solution, i), xi);
          const double ww = w * determinant(J) * rad(x) * hphi * hmu;
          I_err += ww * (uh - ex) * (uh - ex);
          I_norm += ww * ex * ex;
          if constexpr (dn >= 1)
            {
              const int tn = ps.tree_n(forest->local_cell(i).tree);
              nu_I_err[tn] += ww * (uh - ex) * (uh - ex);
              nu_I_norm[tn] += ww * ex * ex;
            }
        }
      }
      I_err  = std::sqrt(Utilities::MPI::sum(I_err, comm));
      I_norm = std::sqrt(Utilities::MPI::sum(I_norm, comm));
      return;
    }
    if ((optics.inflow || optics.source || !optics.walls.empty() || optics.graded) && !data.axisym)
      return; // no reference built in (the axisymmetric cases carry their own)
    // nodal error for the exactly representable cases
    if (data.test_case == ProblemData<dx>::Case::equilibrium || data.test_case == ProblemData<dx>::Case::linear)
    {
      for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const Geo          g  = geo(forest->local_cell(i));
        const AngularData &AD = ang[ang_of[i]];
        const ElementFE &  E  = efe(i);
        for (unsigned int ix = 0; ix < E.nX; ++ix)
          for (unsigned int is = 0; is < E.nS; ++is)
          {
            double xi[D];
            E.fe.X.node(ix, xi);
            E.fe.S.node(is, xi + dx);
            Point<dx>     x;
            Tensor<2, dx> J;
            map(g, xi, x, J);
            const double phi   = AD.lo[0] + xi[dx] * (AD.hi[0] - AD.lo[0]);
            const double mu    = AD.lo[1] + xi[dx + 1] * (AD.hi[1] - AD.lo[1]);
            const double exact = data.test_case == ProblemData<dx>::Case::linear ?
                                   ProblemData<dx>::linear_solution(x, phi, mu) :
                                   1.0;
              for (unsigned int in = 0; in < E.nN; ++in)
                max_err = std::max(max_err, std::abs(ldofs(solution, i)[E.dof(ix, is, in)] - exact));
          }
      }
      max_err = Utilities::MPI::max(max_err, comm);
      return;
    }
    if (!data.has_exact_solution())
      return;
    if constexpr (dn == 0)
    {
    // scalar flux on the moment mesh leaves (distributed round robin); also
    // with a 4^dx times finer rule (phi_err_fine; coarse leaves where the
    // exact flux has kinks, e.g. at the edges of the box source)
    std::vector<double> coef;
    compute_moment_coefficients(solution, coef);
    const unsigned int P = Utilities::MPI::n_mpi_processes(comm);
    const QGauss<dx>   q(3);
    const QIterated<dx> qf(QGauss<1>(3), 4);
    const unsigned int nX = nXm;
    std::vector<double> v(nX);
    double              fine[2] = {0, 0};
    for (size_t l = rank; l < mleaves.size(); l += P)
    {
      CellD c;
      c.tree  = ps.tree(mnodes[mleaves[l]].tree, 0, 0);
      c.level = mnodes[mleaves[l]].level;
      for (int d = 0; d < dx; ++d)
        c.x[d] = mnodes[mleaves[l]].x[d];
      const Geo     g = geo(c);
      const double *m = &coef[size_t(mleaves[l]) * nX * n_mom];
      for (unsigned int k = 0; k < q.size(); ++k)
      {
        double xi[dx];
        for (int d = 0; d < dx; ++d)
          xi[d] = q.point(k)[d];
        Point<dx>     x;
        Tensor<2, dx> J;
        map(g, xi, x, J);
        mX->values(xi, v.data());
        double phi_h = 0;
        for (unsigned int i = 0; i < nX; ++i)
          phi_h += std::sqrt(4 * numbers::PI) * m[i * n_mom] * v[i];
        const double ex  = data.exact_scalar_flux(x);
        const double JxW = determinant(J) * q.weight(k) * rad(x);
        phi_err += JxW * (phi_h - ex) * (phi_h - ex);
        phi_norm += JxW * ex * ex;
      }
      for (unsigned int k = 0; k < qf.size(); ++k)
      {
        double xi[dx];
        for (int d = 0; d < dx; ++d)
          xi[d] = qf.point(k)[d];
        Point<dx>     x;
        Tensor<2, dx> J;
        map(g, xi, x, J);
        mX->values(xi, v.data());
        double phi_h = 0;
        for (unsigned int i = 0; i < nX; ++i)
          phi_h += std::sqrt(4 * numbers::PI) * m[i * n_mom] * v[i];
        const double ex  = data.exact_scalar_flux(x);
        const double JxW = determinant(J) * qf.weight(k);
        fine[0] += JxW * (phi_h - ex) * (phi_h - ex);
        fine[1] += JxW * ex * ex;
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, fine, 2, MPI_DOUBLE, MPI_SUM, comm);
    phi_err_fine = fine[1] > 0 ? std::sqrt(fine[0] / fine[1]) : 0.0;
    } // dn == 0: with a frequency axis the moments (and the scalar flux) are
      // across the frequency and are not available
    // intensity in phase space (searchlight / box source without scattering)
    if (data.test_case == ProblemData<dx>::Case::searchlight ||
        data.test_case == ProblemData<dx>::Case::source)
    {
      const QGauss<1> g3(3);
      const QGauss<1> qn(prm.pn + 1);
      for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const Geo          g  = geo(forest->local_cell(i));
        const AngularData &AD = ang[ang_of[i]];
        const double       hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
        unsigned int       nq   = 1;
        for (int d = 0; d < D; ++d)
          nq *= d < dx + ds ? 3 : qn.size();
        for (unsigned int k = 0; k < nq; ++k)
        {
          double       xi[D], w = 1;
          unsigned int r = k;
          for (int d = 0; d < D; ++d)
          {
            // the frequency axis: its own rule and the measure of the box
            const bool     fnu = d >= dx + ds;
            const unsigned mm  = fnu ? (r % qn.size()) : (r % 3);
            r /= fnu ? qn.size() : 3;
            xi[d] = fnu ? qn.point(mm)[0] : g3.point(mm)[0];
            w *= fnu ? qn.weight(mm) * ps.nu_width(forest->local_cell(i)) : g3.weight(mm);
          }
          Point<dx>     x;
          Tensor<2, dx> J;
          map(g, xi, x, J);
          const double phi = AD.lo[0] + xi[dx] * hphi, mu = AD.lo[1] + xi[dx + 1] * hmu;
          const double ex  = data.exact_intensity(x, phi, mu);
          const double uh  = efe(i).fe.value(ldofs(solution, i), xi);
          const double ww  = w * determinant(J) * hphi * hmu;
          I_err += ww * (uh - ex) * (uh - ex);
          I_norm += ww * ex * ex;
          if constexpr (dn >= 1)
            {
              const int tn = ps.tree_n(forest->local_cell(i).tree);
              nu_I_err[tn] += ww * (uh - ex) * (uh - ex);
              nu_I_norm[tn] += ww * ex * ex;
            }
        }
      }
    }
    phi_err  = std::sqrt(Utilities::MPI::sum(phi_err, comm));
    phi_norm = std::sqrt(Utilities::MPI::sum(phi_norm, comm));
    I_err    = std::sqrt(Utilities::MPI::sum(I_err, comm));
    I_norm   = std::sqrt(Utilities::MPI::sum(I_norm, comm));
  }


  // VTK (legacy) files written by rank 0:
  //   flux-*.vtk        scalar flux on the moment mesh (= the union of the
  //                     spatial factors), cell data: level
  //   dirslice-*.vtk    the spatial factors K of the elements whose angular
  //                     factor contains the beam direction, with I(x, s_beam)
  //   ptslice-*.vtk     the angular factors S (in the (phi, mu) plane) of the
  //                     elements whose spatial factor contains a point x0 on
  //                     the beam axis, with I(x0, s)
  // The diagnostics per frequency box (dn >= 1): the relative L2 error of
  // the intensity, the number of dofs and the maximal level of every box.
  // The coefficients do not depend on the frequency yet: every box must
  // give the same error (the consistency of the frequency axis).
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::nu_diagnostics()
  {
    if constexpr (dn == 0)
      return;
    const unsigned int nb = prm.nnu;
    nu_dofs.assign(nb, 0);
    nu_level.assign(nb, 0);
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const CellD &c  = forest->local_cell(i);
      const int    tn = ps.tree_n(c.tree);
      nu_dofs[tn] += efe(i).n;
      nu_level[tn] = std::max(nu_level[tn], int(c.level));
    }
    MPI_Allreduce(MPI_IN_PLACE, nu_dofs.data(), nb, MPI_INT64_T, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, nu_level.data(), nb, MPI_INT, MPI_MAX, comm);
    for (unsigned int k = 0; k < nb; ++k)
    {
      nu_I_err[k]  = std::sqrt(Utilities::MPI::sum(nu_I_err[k], comm));
      nu_I_norm[k] = std::sqrt(Utilities::MPI::sum(nu_I_norm[k], comm));
    }
    pcout << "frequency boxes (dn = " << dn << ", pn = " << prm.pn << ", nnu = " << nb << "):" << std::endl;
    pcout << "   nu box        dofs  maxlev      I_L2_rel" << std::endl;
    double ref = -1;
    for (unsigned int k = 0; k < nb; ++k)
    {
      const double rel = nu_I_norm[k] > 0 ? nu_I_err[k] / nu_I_norm[k] : 0.0;
      pcout << std::setw(9) << k << std::setw(12) << nu_dofs[k] << std::setw(8) << nu_level[k]
            << std::setw(14) << std::scientific << std::setprecision(6) << rel << std::defaultfloat
            << std::endl;
      if (ref < 0)
        ref = rel;
      else if (!nu_aware()) // the coefficients depend on the frequency: the
        // boxes then solve different problems and their errors differ
        AssertThrow(std::abs(rel - ref) <= 1e-10 * std::max(1.0, ref),
                    ExcMessage("the frequency boxes disagree: the error is not the same in every box"));
    }
    if (rank == 0)
    {
      std::ofstream out(prm.output + "/nu-" + tag + ".csv");
      out << "nu_box,dofs,max_level,I_err_rel" << std::endl;
      for (unsigned int k = 0; k < nb; ++k)
        out << k << ',' << nu_dofs[k] << ',' << nu_level[k] << ','
            << (nu_I_norm[k] > 0 ? nu_I_err[k] / nu_I_norm[k] : 0.0) << std::endl;
    }
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::output(const unsigned int cycle) const
  {
    TimerOutput::Scope t(timer, "output");
    std::vector<double> coef;
    compute_moment_coefficients(solution, coef);
    const std::string dir = prm.output;
    const std::string suffix = tag + "-cycle" + std::to_string(cycle) + ".vtk";
    constexpr int     nv     = 1 << dx;
    const int         vtk_order[8] = {0, 1, 3, 2, 4, 5, 7, 6};

    // gather (points, value, level) of polygons from all ranks to rank 0
    struct Poly
    {
      double pts[8][3];
      double val[8];
      int    level;
    };
    const auto write = [&](const std::string &name, const std::vector<Poly> &mine, const int npts,
                           const int vtk_type) {
      const unsigned int P     = Utilities::MPI::n_mpi_processes(comm);
      int                bytes = mine.size() * sizeof(Poly);
      std::vector<int>   counts(P), displs(P, 0);
      MPI_Gather(&bytes, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
      for (unsigned int r = 1; r < P; ++r)
        displs[r] = displs[r - 1] + counts[r - 1];
      std::vector<std::vector<Poly>> all(1);
      if (rank == 0)
        all[0].resize((displs.back() + counts.back()) / sizeof(Poly));
      MPI_Gatherv(mine.data(), bytes, MPI_BYTE, all[0].data(), counts.data(), displs.data(), MPI_BYTE, 0,
                  comm);
      if (rank != 0)
        return;
      size_t total = 0;
      for (const auto &v : all)
        total += v.size();
      std::ofstream out(dir + "/" + name + "-" + suffix);
      out << "# vtk DataFile Version 3.0\n" << name << "\nASCII\nDATASET UNSTRUCTURED_GRID\n";
      out << "POINTS " << total * npts << " double\n" << std::setprecision(10);
      for (const auto &v : all)
        for (const auto &p : v)
          for (int k = 0; k < npts; ++k)
            out << p.pts[vtk_order[k]][0] << ' ' << p.pts[vtk_order[k]][1] << ' ' << p.pts[vtk_order[k]][2] << '\n';
      out << "CELLS " << total << ' ' << total * (npts + 1) << '\n';
      for (size_t c = 0; c < total; ++c)
      {
        out << npts;
        for (int k = 0; k < npts; ++k)
          out << ' ' << c * npts + k;
        out << '\n';
      }
      out << "CELL_TYPES " << total << '\n';
      for (size_t c = 0; c < total; ++c)
        out << vtk_type << '\n';
      out << "CELL_DATA " << total << "\nSCALARS level int 1\nLOOKUP_TABLE default\n";
      for (const auto &v : all)
        for (const auto &p : v)
          out << p.level << '\n';
      out << "POINT_DATA " << total * npts << "\nSCALARS value double 1\nLOOKUP_TABLE default\n";
      for (const auto &v : all)
        for (const auto &p : v)
          for (int k = 0; k < npts; ++k)
            out << p.val[vtk_order[k]] << '\n';
    };
    const auto spatial_corners = [&](const Geo &g, Poly &p) {
      for (int k = 0; k < nv; ++k)
      {
        double xi[dx];
        for (int d = 0; d < dx; ++d)
          xi[d] = (k >> d) & 1;
        Point<dx>     x;
        Tensor<2, dx> J;
        map(g, xi, x, J);
        for (int d = 0; d < 3; ++d)
          p.pts[k][d] = d < dx ? x[d] : 0.0;
      }
    };

    // scalar flux on the moment mesh leaves (rank 0 owns the replicated mesh)
    {
      std::vector<Poly> polys;
      if (rank == 0)
        for (const int32_t leaf : mleaves)
        {
          CellD c;
          c.tree  = ps.tree(mnodes[leaf].tree, 0, 0);
          c.level = mnodes[leaf].level;
          for (int d = 0; d < dx; ++d)
            c.x[d] = mnodes[leaf].x[d];
          Poly p{};
          spatial_corners(geo(c), p);
          p.level = c.level;
          const unsigned int  nX = nXm;
          std::vector<double> v(nX);
          for (int k = 0; k < nv; ++k) // the moment field at the corners
          {
            double xi[dx];
            for (int d = 0; d < dx; ++d)
              xi[d] = (k >> d) & 1;
            mX->values(xi, v.data());
            p.val[k] = 0;
            for (unsigned int i = 0; i < nX; ++i)
              p.val[k] += std::sqrt(4 * numbers::PI) * coef[(size_t(leaf) * nX + i) * n_mom] * v[i];
          }
          polys.push_back(p);
        }
      write("flux", polys, nv, dx == 2 ? 9 : 12);
    }

    // direction slice through the beam direction
    {
      const double      phi0 = data.phi0, mu0 = dx == 3 ? data.mu0 : 0.5 * data.wmu;
      std::vector<Poly> polys;
      for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const AngularData &AD = ang[ang_of[i]];
        if (phi0 < AD.lo[0] || phi0 >= AD.hi[0] || mu0 < AD.lo[1] || mu0 >= AD.hi[1])
          continue;
        Poly p{};
        spatial_corners(geo(forest->local_cell(i)), p);
        p.level = forest->local_cell(i).level;
        for (int k = 0; k < nv; ++k)
        {
          double xi[D];
          for (int d = 0; d < dx; ++d)
            xi[d] = (k >> d) & 1;
          xi[dx]     = (phi0 - AD.lo[0]) / (AD.hi[0] - AD.lo[0]);
          xi[dx + 1] = (mu0 - AD.lo[1]) / (AD.hi[1] - AD.lo[1]);
          p.val[k]   = efe(i).fe.value(ldofs(solution, i), xi);
        }
        polys.push_back(p);
      }
      write("dirslice", polys, nv, dx == 2 ? 9 : 12);
    }

    // point slice: x0 on the beam axis at x = 0.5 (unit square / cube only)
    if (prm.mesh == "square")
    {
      Point<dx> x0;
      x0[0]    = 0.5;
      x0[1]    = data.y0 + 0.5 * std::tan(data.phi0);
      if (dx == 3)
        x0[dx - 1] = data.z0 + 0.5 * data.mu0 / (std::sqrt(1 - data.mu0 * data.mu0) * std::cos(data.phi0));
      std::vector<Poly> polys;
      for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const Geo g = geo(forest->local_cell(i));
        bool      inside = true;
        double    xi[D];
        for (int d = 0; d < dx; ++d)
        {
          xi[d] = (x0[d] - g.lo[d]) / g.h;
          inside = inside && xi[d] >= 0 && xi[d] < 1;
        }
        if (!inside)
          continue;
        const AngularData &AD = ang[ang_of[i]];
        Poly               p{};
        p.level = forest->local_cell(i).level;
        for (int k = 0; k < 4; ++k)
        {
          xi[dx]      = k & 1;
          xi[dx + 1]  = (k >> 1) & 1;
          p.pts[k][0] = AD.lo[0] + xi[dx] * (AD.hi[0] - AD.lo[0]);
          p.pts[k][1] = AD.lo[1] + xi[dx + 1] * (AD.hi[1] - AD.lo[1]);
          p.pts[k][2] = 0;
          p.val[k]    = efe(i).fe.value(ldofs(solution, i), xi);
        }
        polys.push_back(p);
      }
      write("ptslice", polys, 4, 9);
    }
  }


  // CSV files written by rank 0:
  //   wallflux-*.csv  q(x) = \int_{s.n > 0} (s.n) I ds, the radiation incident
  //                   on wall optics.flux_wall of the unit square / cube (along
  //                   its first tangential axis; in 3D at the other one = 1/2)
  //   temperature-*.csv  G and T = (G / (4 sigma n^2))^(1/4) along y (= z) = 1/2
  // (axis-parallel coarse cells assumed)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::probes(const unsigned int cycle) const
  {
    const std::string suffix = tag + "-cycle" + std::to_string(cycle) + ".csv";
    const unsigned    np     = 201;
    const auto        box    = [&](const CellD &c, Point<dx> &lo, Point<dx> &hi) {
      double        z[dx] = {}, o[dx];
      Tensor<2, dx> J;
      for (int d = 0; d < dx; ++d)
        o[d] = 1.0;
      map(geo(c), z, lo, J);
      map(geo(c), o, hi, J);
    };
    if (optics.flux_wall >= 0)
    {
      const int           fw = optics.flux_wall, nrm = fw / 2, ta = nrm == 0 ? 1 : 0;
      std::vector<double> q(np, 0.0);
      const double        factor = moment_factor();
      const QIterated<2>  qa(QGauss<1>(3), 4);
      Tensor<1, 3>        nn;
      nn[nrm] = (fw & 1) ? 1.0 : -1.0;
      for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const CellD &c = forest->local_cell(i);
        if (!c.touches_root_face(fw) || ps.connectivity->neighbor(c.tree, fw).tree >= 0 ||
            ps.connectivity->boundary_id(c.tree, fw) != fw)
          continue;
        Point<dx> lo, hi;
        box(c, lo, hi);
        const AngularData &AD = ang[ang_of[i]];
        const double       hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
        for (unsigned int k = 0; k < np; ++k)
        {
          const double xt = double(k) / (np - 1);
          if (xt < lo[ta] || xt >= hi[ta] + (k + 1 == np ? 1e-12 : 0.0))
            continue;
          double xi[D] = {};
          xi[nrm]        = fw & 1;
          xi[ta]  = (xt - lo[ta]) / (hi[ta] - lo[ta]);
          bool ok = true;
          for (int d = 0; d < dx; ++d)
            if (d != nrm && d != ta)
            {
              ok    = ok && 0.5 >= lo[d] && 0.5 < hi[d];
              xi[d] = (0.5 - lo[d]) / (hi[d] - lo[d]);
            }
          if (!ok)
            continue;
          for (unsigned int a = 0; a < qa.size(); ++a)
          {
            xi[dx]          = qa.point(a)[0];
            xi[dx + 1]      = qa.point(a)[1];
            const double sn = dir3(AD.lo[0] + hphi * xi[dx], AD.lo[1] + hmu * xi[dx + 1]) * nn;
            if (sn <= 0)
              continue;
            q[k] += factor * qa.weight(a) * hphi * hmu * sn * efe(i).fe.value(ldofs(solution, i), xi);
          }
        }
      }
      MPI_Allreduce(MPI_IN_PLACE, q.data(), np, MPI_DOUBLE, MPI_SUM, comm);
      if (rank == 0)
      {
        std::ofstream out(prm.output + "/wallflux-" + suffix);
        out << "x,q" << std::setprecision(10) << std::endl;
        for (unsigned int k = 0; k < np; ++k)
          out << double(k) / (np - 1) << ',' << q[k] << std::endl;
      }
    }
    // case=ec-slab (2D, uniform in y): net loss density P(x) = \int (q - beta I) ds
    // averaged over y in nb bins of x, its total, and the energy check against
    // the walls x = 0, 1: \int P dx = (1 - rho_0) F_0 + (1 - rho_1) F_1 with the
    // incident fluxes F_w = \int\int_{s.n > 0} (s.n) I ds dy (unit square).
    // Each cell is split at the bin edges, so with bins on the jumps of the
    // coefficients the bin integrals are exact in x (Gauss rule per piece)
    if (optics.ec_diagnostics && dx == 2)
    {
      const unsigned int  nb     = optics.ec_bins;
      const double        factor = moment_factor();
      // the groups: the frequency boxes (dn >= 1) or the whole phase space
      const unsigned int  ngrp   = (dn >= 1) ? prm.nnu : 1;
      std::vector<double> P(size_t(ngrp) * (nb + 2), 0.0); // bins, then F_0, F_1
      std::vector<double> M(ngrp, 0.0);                    // the measure of the group
      const QGauss<dx>    qx(3);
      const QGauss<1>     qf(3);
      const QIterated<2>  qa(QGauss<1>(3), 4);
      for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const CellD &      c   = forest->local_cell(i);
        const Geo          g   = geo(c);
        const unsigned int mat = tree_material[g.tree];
        const AngularData &AD  = ang[ang_of[i]];
        const double       hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
        double             xi[D] = {};
        // the group of the element (its frequency box) and the pieces of its
        // frequency interval
        const unsigned int     grp = ps.tree_n(c.tree);
        const size_t           off = size_t(grp) * (nb + 2);
        std::vector<NuSegment> segs;
        if constexpr (dn >= 1)
          nu_segments(c, segs);
        // x range of the (axis-parallel) cell and the bins it overlaps
        double             xe[2];
        for (int e = 0; e < 2; ++e)
        {
          double        xs[dx] = {double(e), 0.5};
          Point<dx>     x;
          Tensor<2, dx> J;
          map(g, xs, x, J);
          xe[e] = x[0];
        }
        const auto b_lo = static_cast<unsigned int>(std::max(0.0, std::floor(xe[0] * nb + 1e-9)));
        const auto b_hi = std::min(nb, static_cast<unsigned int>(std::ceil(xe[1] * nb - 1e-9)));
        for (unsigned int b = b_lo; b < b_hi; ++b)
        {
          const double t0 = (std::max(xe[0], double(b) / nb) - xe[0]) / (xe[1] - xe[0]);
          const double t1 = (std::min(xe[1], double(b + 1) / nb) - xe[0]) / (xe[1] - xe[0]);
          if (t1 <= t0)
            continue;
          for (unsigned int k = 0; k < qx.size(); ++k)
          {
            double xs[dx];
            xs[0] = xi[0] = t0 + (t1 - t0) * qx.point(k)[0];
            xs[1] = xi[1] = qx.point(k)[1];
            Point<dx>     x;
            Tensor<2, dx> J;
            map(g, xs, x, J);
            const double JxW = determinant(J) * qx.weight(k) * (t1 - t0);
            double       sum = 0.0;
            for (unsigned int a = 0; a < AD.w.size(); ++a)
            {
              const double phi = AD.phi[a], mu = AD.mu[a];
              xi[dx]           = (phi - AD.lo[0]) / hphi;
              xi[dx + 1]       = (mu - AD.lo[1]) / hmu;
              if constexpr (dn >= 1)
                {
                  // the pieces of the frequency interval: the net loss of a
                  // frequency box is the integral over the frequency
                  for (const NuSegment &sg : segs)
                  {
                    const double mu_sg = sg.width / (sg.hi - sg.lo);
                    for (size_t m = 0; m < sg.pt.size(); ++m)
                    {
                      xi[dx + ds] = sg.pt[m];
                      const double u  = efe(i).fe.value(ldofs(solution, i), xi);
                      const double bq = extinction_value(x, phi, mu, sg.nu[m], mat);
                      const double sq = source_nu_value(x, phi, mu, sg.nu[m], mat);
                      sum += AD.w[a] * (sq - bq * u) * (sg.wt[m] * mu_sg);
                    }
                  }
                }
              else
                {
                  const double u   = efe(i).fe.value(ldofs(solution, i), xi);
                  const double bq  = optics.extinction ? optics.extinction(x, phi, mu, mat) : data.beta;
                  sum += AD.w[a] * (source_value(x, phi, mu, mat) - bq * u);
                }
            }
            P[off + b] += factor * JxW * sum;
          }
        }
        // incident flux on the walls x = 0 (F_0) and x = 1 (F_1)
        for (int fw = 0; fw < 2; ++fw)
        {
          if (!c.touches_root_face(fw) || ps.connectivity->neighbor(c.tree, fw).tree >= 0 ||
              ps.connectivity->boundary_id(c.tree, fw) != fw)
            continue;
          Tensor<1, 3> nn;
          nn[0] = (fw & 1) ? 1.0 : -1.0;
          for (unsigned int k = 0; k < qf.size(); ++k)
          {
            double xs[dx];
            xs[0] = xi[0] = fw & 1;
            xs[1] = xi[1] = qf.point(k)[0];
            Point<dx>     x;
            Tensor<2, dx> J;
            map(g, xs, x, J);
            const double dl = std::abs(J[1][1]) * qf.weight(k); // axis-parallel coarse cells
            for (unsigned int a = 0; a < qa.size(); ++a)
            {
              xi[dx]          = qa.point(a)[0];
              xi[dx + 1]      = qa.point(a)[1];
              const double sn = dir3(AD.lo[0] + hphi * xi[dx], AD.lo[1] + hmu * xi[dx + 1]) * nn;
              if (sn <= 0)
                continue;
              if constexpr (dn >= 1)
                {
                  for (const NuSegment &sg : segs)
                  {
                    const double mu_sg = sg.width / (sg.hi - sg.lo);
                    for (size_t m = 0; m < sg.pt.size(); ++m)
                    {
                      xi[dx + ds] = sg.pt[m];
                      P[off + nb + fw] += factor * dl * qa.weight(a) * hphi * hmu * sn *
                                          (sg.wt[m] * mu_sg) * efe(i).fe.value(ldofs(solution, i), xi);
                    }
                  }
                }
              else
                P[nb + fw] += factor * dl * qa.weight(a) * hphi * hmu * sn * efe(i).fe.value(ldofs(solution, i), xi);
            }
          }
        }
      }
      MPI_Allreduce(MPI_IN_PLACE, P.data(), int(ngrp * (nb + 2)), MPI_DOUBLE, MPI_SUM, comm);
      // the measure of the groups: the physical width of the frequency box
      // (the net loss of a box is the integral over the frequency)
      for (unsigned int grp = 0; grp < ngrp; ++grp)
      {
        if constexpr (dn >= 1)
          {
            const double w  = (std::log(prm.nu_hi) - std::log(prm.nu_lo)) / prm.nnu;
            const double lo = std::exp(std::log(prm.nu_lo) + grp * w);
            const double hi = std::exp(std::log(prm.nu_lo) + (grp + 1) * w);
            M[grp] = hi - lo;
          }
        else
          M[grp] = 1.0;
      }
      // the totals over the frequency boxes
      std::vector<double> Pt(nb + 2, 0.0);
      for (unsigned int grp = 0; grp < ngrp; ++grp)
        for (unsigned int k = 0; k < nb + 2; ++k)
          Pt[k] += P[size_t(grp) * (nb + 2) + k];
      const auto rho = [&](const int w) {
        const auto it = optics.walls.find(w);
        return it == optics.walls.end() ? 0.0 : it->second.rho_s + it->second.rho_d;
      };
      // the diagnostics per frequency box (dn >= 1)
      nu_net_loss.assign(ngrp, 0.0);
      nu_wall_out.assign(ngrp, 0.0);
      nu_f0.assign(ngrp, 0.0);
      nu_f1.assign(ngrp, 0.0);
      nu_measure.assign(ngrp, 0.0);
      for (unsigned int grp = 0; grp < ngrp; ++grp)
      {
        const double *p = &P[size_t(grp) * (nb + 2)];
        double       tot = 0.0;
        for (unsigned int k = 0; k < nb; ++k)
          tot += p[k];
        nu_net_loss[grp] = tot;
        nu_wall_out[grp] = (1.0 - rho(0)) * p[nb] + (1.0 - rho(1)) * p[nb + 1];
        nu_f0[grp]       = p[nb];
        nu_f1[grp]       = p[nb + 1];
        nu_measure[grp]  = M[grp];
      }
      double total = 0.0;
      for (unsigned int k = 0; k < nb; ++k)
        total += Pt[k];
      const double out_flux = (1.0 - rho(0)) * Pt[nb] + (1.0 - rho(1)) * Pt[nb + 1];
      ec_net_loss = total;
      ec_wall_out = out_flux;
      if (rank == 0)
      {
        std::ofstream out(prm.output + "/ecloss-" + suffix);
        out << "# total_net_loss," << std::setprecision(12) << total << ",wall_outflow," << out_flux
            << ",F0," << Pt[nb] << ",F1," << Pt[nb + 1] << std::endl;
        out << "x,P" << std::endl;
        for (unsigned int k = 0; k < nb; ++k)
          out << (k + 0.5) / nb << ',' << Pt[k] * nb << std::endl;
        pcout << "      ec-slab: net loss " << std::setprecision(8) << total << ", wall outflow " << out_flux
              << " (ratio " << (total != 0 ? out_flux / total : 0.0) << ")" << std::endl;
        // the net loss of every frequency box (the integral over the
        // frequency and the normalized value per unit of frequency)
        if (ngrp > 1)
        {
          const double w  = (std::log(prm.nu_hi) - std::log(prm.nu_lo)) / prm.nnu;
          std::ofstream on(prm.output + "/ecloss-nu-" + suffix);
          on << std::setprecision(12);
          on << "nu_box,nu_lo,nu_hi,net_loss,net_loss_norm,wall_outflow,wall_outflow_norm,F0,F1,ratio,dofs"
             << std::endl;
          for (unsigned int grp = 0; grp < ngrp; ++grp)
          {
            const double lo = std::exp(std::log(prm.nu_lo) + grp * w);
            const double hi = std::exp(std::log(prm.nu_lo) + (grp + 1) * w);
            const double m  = M[grp] != 0 ? M[grp] : 1.0;
            on << grp << ',' << lo << ',' << hi << ',' << nu_net_loss[grp] << ',' << nu_net_loss[grp] / m << ','
               << nu_wall_out[grp] << ',' << nu_wall_out[grp] / m << ',' << nu_f0[grp] << ',' << nu_f1[grp] << ','
               << (nu_net_loss[grp] != 0 ? nu_wall_out[grp] / nu_net_loss[grp] : 0.0) << ','
               << (grp < nu_dofs.size() ? nu_dofs[grp] : 0) << std::endl;
          }
          // the profile in x of every frequency box
          std::ofstream op(prm.output + "/ecloss-nuprof-" + suffix);
          op << "nu_box,x,P" << std::endl;
          for (unsigned int grp = 0; grp < ngrp; ++grp)
          {
            const double *p = &P[size_t(grp) * (nb + 2)];
            for (unsigned int k = 0; k < nb; ++k)
              op << grp << ',' << (k + 0.5) / nb << ',' << p[k] * nb << std::endl;
          }
        }
      }
    }
    if (optics.temperature)
    {
      std::vector<double> coef;
      compute_moment_coefficients(solution, coef);
      if (rank != 0)
        return;
      std::vector<double> xs;
      for (unsigned int k = 0; k < np; ++k)
        xs.push_back(double(k) / (np - 1));
      for (unsigned int l = 1; l < coarse_space.n_cells(0); ++l) // both sides of the layer interfaces
      {
        const double xl = double(l) / coarse_space.n_cells(0);
        xs.push_back(xl - 1e-12);
        xs.push_back(xl + 1e-12);
      }
      std::sort(xs.begin(), xs.end());
      std::ofstream out(prm.output + "/temperature-" + suffix);
      out << "x,G,T,n" << std::setprecision(16) << std::endl;
      const unsigned int  nX = nXm;
      std::vector<double> v(nX);
      for (const double x0 : xs)
        for (const int32_t leaf : mleaves)
        {
          CellD c;
          c.tree  = ps.tree(mnodes[leaf].tree, 0, 0);
          c.level = mnodes[leaf].level;
          for (int d = 0; d < dx; ++d)
            c.x[d] = mnodes[leaf].x[d];
          Point<dx> lo, hi;
          box(c, lo, hi);
          Point<dx> p;
          p[0] = x0;
          for (int d = 1; d < dx; ++d)
            p[d] = 0.5;
          bool   inside = true;
          double xi[dx];
          for (int d = 0; d < dx; ++d)
          {
            inside = inside && p[d] >= lo[d] - 1e-14 && p[d] <= hi[d] + 1e-14;
            xi[d]  = std::min(1.0, std::max(0.0, (p[d] - lo[d]) / (hi[d] - lo[d])));
          }
          if (!inside)
            continue;
          mX->values(xi, v.data());
          double G = 0;
          for (unsigned int i = 0; i < nX; ++i)
            G += std::sqrt(4 * numbers::PI) * coef[(size_t(leaf) * nX + i) * n_mom] * v[i];
          const double nr = optics.index(p, tree_material[mnodes[leaf].tree]);
          out << x0 << ',' << G << ',' << std::pow(std::max(0.0, G) / (4 * optics.stefan * nr * nr), 0.25)
              << ',' << nr << std::endl;
          break;
        }
    }
  }


  // case=source: ray-effect metrics on circles around the source and phi_h
  // on a 256^2 grid (rte_space_angle_common.h), written by rank 0 to
  // <output>/ray_effect_<tag>.csv and <output>/flux_grid-<tag>-cycle<k>.csv.
  // phi_h(x): descent in the moment mesh (axis-parallel coarse cells assumed)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::ray_effect_output(const unsigned int cycle) const
  {
    std::vector<double> coef;
    compute_moment_coefficients(solution, coef);
    if (rank != 0)
      return;
    const auto box = [&](const hf::Cell<dx> &node, Point<dx> &lo, Point<dx> &hi) {
      CellD c;
      c.tree  = ps.tree(node.tree, 0, 0);
      c.level = node.level;
      for (int d = 0; d < dx; ++d)
        c.x[d] = node.x[d];
      double        z[dx] = {}, o[dx];
      Tensor<2, dx> J;
      for (int d = 0; d < dx; ++d)
        o[d] = 1.0;
      map(geo(c), z, lo, J);
      map(geo(c), o, hi, J);
    };
    std::vector<int32_t> roots;
    for (size_t p = 0; p < mnodes.size(); ++p)
      if (mnodes[p].level == 0)
        roots.push_back(p);
    const unsigned int  nX = nXm;
    std::vector<double> v(nX);
    const auto          phi_h = [&](const Point<dx> &x) {
      double     xi[dx];
      const auto inside = [&](const int32_t node) {
        Point<dx> lo, hi;
        box(mnodes[node], lo, hi);
        bool in = true;
        for (int d = 0; d < dx; ++d)
        {
          xi[d] = (x[d] - lo[d]) / (hi[d] - lo[d]);
          in    = in && xi[d] >= -1e-12 && xi[d] <= 1.0 + 1e-12;
        }
        return in;
      };
      int32_t node = -1;
      for (const int32_t r : roots)
        if (inside(r))
        {
          node = r;
          break;
        }
      if (node < 0)
        return std::numeric_limits<double>::quiet_NaN();
      while (mchildren[node][0] >= 0)
      {
        int ch = 0;
        for (int d = 0; d < dx; ++d)
          if (xi[d] >= 0.5)
            ch |= 1 << d;
        node = mchildren[node][ch];
        inside(node);
      }
      for (int d = 0; d < dx; ++d)
        xi[d] = std::min(1.0, std::max(0.0, xi[d]));
      mX->values(xi, v.data());
      double phi = 0;
      for (unsigned int i = 0; i < nX; ++i)
        phi += std::sqrt(4 * numbers::PI) * coef[(size_t(node) * nX + i) * n_mom] * v[i];
      return phi;
    };
    SpaceAngle::write_ray_effect_output(data, phi_h, prm.output, tag, cycle,
                                        static_cast<unsigned long>(layout.n_global), std::cout);
  }


  // case=source diagnostics (4D, axis-parallel coarse cells): densities (per
  // unit area) of the jump indicator on a 256^2 grid, split into the spatial
  // and the angular faces of the phase-space elements, the number of angular
  // cells at x and the finest spatial size at x;
  // <output>/indicator_grid-<tag>-cycle<k>.csv (rank 0)
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::indicator_grid(const unsigned int cycle) const
  {
    // with goal_estimate(): also the residual eta^2 and |DWR eta| densities
    const bool             extra = eta_res2.size() == size_t(forest->n_local());
    SpaceAngle::GridRaster grid(256, extra ? std::vector<std::string>{"eta_x", "eta_ang_jump", "n_ang", "h", "eta_res", "eta_dwr"} :
                                             std::vector<std::string>{"eta_x", "eta_ang_jump", "n_ang", "h"});
    const unsigned int     ng = grid.n;
    std::fill(grid.fields[3].begin(), grid.fields[3].end(), 1.0);
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const Geo     g     = geo(forest->local_cell(i));
      double        z[dx] = {}, o[dx];
      Point<dx>     a, b;
      Tensor<2, dx> J;
      for (int d = 0; d < dx; ++d)
        o[d] = 1.0;
      map(g, z, a, J);
      map(g, o, b, J);
      const double lo[2] = {a[0], a[1]}, hi[2] = {b[0], b[1]};
      grid.add_density(0, lo, hi, eta2_space[i]);
      grid.add_density(1, lo, hi, eta2[i] - eta2_space[i]);
      if (extra)
      {
        grid.add_density(4, lo, hi, eta_res2[i]);
        grid.add_density(5, lo, hi, std::abs(eta_dwr[i]));
      }
      grid.for_points_in_box(lo, hi, [&](const int p, const int q, double, double) {
        grid.fields[2][q * ng + p] += 1.0;
        grid.fields[3][q * ng + p] = std::min(grid.fields[3][q * ng + p], hi[0] - lo[0]);
      });
    }
    for (unsigned int f = 0; f < grid.fields.size(); ++f)
      MPI_Allreduce(MPI_IN_PLACE, grid.fields[f].data(), ng * ng, MPI_DOUBLE, f == 3 ? MPI_MIN : MPI_SUM, comm);
    if (rank == 0)
      grid.write(prm.output + "/indicator_grid-" + tag + "-cycle" + std::to_string(cycle) + ".csv");
  }


  // split_out=1 (searchlight / source, sigma_s = 0): per element the
  // estimated direction split (modal top-mode energies of u_h, spatial /
  // angular face parts of eta^2) next to the true one, from the exact
  // intensity I sampled at m^D Gauss points (m = max(px, ps) + 3) and
  // transformed to the tensor Legendre basis (discrete, exact for the
  // sampled interpolant): best_x = energy of the modes of I above degree px
  // in some spatial axis (= ||I - P_x I||^2, P_x the projection to Q_px in
  // x), best_s the same in angle, err = ||I - u_h||^2, err_in = the part of
  // the error inside the element's space (not local approximation error:
  // transported / pollution error). All in physical L2^2 of K x S.
  // <output>/split-<tag>-cycle<k>.csv, one row per element (gathered to rank 0).
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::split_output(const unsigned int cycle) const
  {
    if (!(data.test_case == ProblemData<dx>::Case::searchlight || data.test_case == ProblemData<dx>::Case::source) ||
        data.sigma_s != 0 || !optics.walls.empty() || optics.graded)
      return;
    constexpr int       nf = 18;
    std::vector<double> rows;
    rows.reserve(size_t(forest->n_local()) * nf);
    std::vector<double> f, a, b, e;
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const CellD &      c  = forest->local_cell(i);
      const Geo          g  = geo(c);
      const AngularData &AD = ang[ang_of[i]];
      const ElementFE &  E  = efe(i);
      const double       hphi = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
      const unsigned int m    = std::max(E.px, E.ps) + 3;
      const QGauss<1>    gq(m);
      // sqrt(w_q) L_k(t_q): an orthogonal matrix, applied to sqrt(w_q) f(t_q)
      std::vector<double> T(m * m);
      for (unsigned int q = 0; q < m; ++q)
      {
        const double x = 2 * gq.point(q)[0] - 1;
        double       P0 = 1, P1 = x;
        for (unsigned int k = 0; k < m; ++k)
        {
          double v = k == 0 ? 1.0 : x;
          if (k >= 2)
          {
            v  = ((2 * k - 1) * x * P1 - (k - 1) * P0) / k;
            P0 = P1;
            P1 = v;
          }
          T[k * m + q] = std::sqrt((2.0 * k + 1) * gq.weight(q)) * v;
        }
      }
      unsigned int np = 1;
      for (int d = 0; d < D; ++d)
        np *= m;
      f.resize(np);
      e.resize(np);
      double        xc[dx];
      Point<dx>     x;
      Tensor<2, dx> J;
      for (int d = 0; d < dx; ++d)
        xc[d] = 0.5;
      map(g, xc, x, J);
      const double meas = std::abs(determinant(J)) * hphi * hmu;
      const Point<dx> centre = x;
      for (unsigned int q = 0; q < np; ++q)
      {
        double       xi[D], sw = 1;
        unsigned int r = q;
        for (int d = 0; d < D; ++d)
        {
          xi[d] = gq.point(r % m)[0];
          sw *= std::sqrt(gq.weight(r % m));
          r /= m;
        }
        map(g, xi, x, J);
        const double ex = data.exact_intensity(x, AD.lo[0] + xi[dx] * hphi, AD.lo[1] + xi[dx + 1] * hmu);
        f[q]            = sw * ex;
        e[q]            = sw * (ex - E.fe.value(ldofs(solution, i), xi));
      }
      // transform both, axis by axis (axis d has stride m^d)
      const auto transform = [&](std::vector<double> &v) {
        b.resize(np);
        unsigned int stride = 1;
        for (int d = 0; d < D; ++d)
        {
          for (unsigned int j = 0; j < np; ++j)
          {
            const unsigned int k = (j / stride) % m, base = j - k * stride;
            double             s = 0;
            for (unsigned int l = 0; l < m; ++l)
              s += T[k * m + l] * v[base + l * stride];
            b[j] = s;
          }
          std::swap(v, b);
          stride *= m;
        }
      };
      transform(f);
      transform(e);
      double best_x = 0, best_s = 0, best = 0, err = 0, err_in = 0, norm = 0;
      for (unsigned int j = 0; j < np; ++j)
      {
        unsigned int kx = 0, ks = 0, r = j;
        for (int d = 0; d < D; ++d)
        {
          (d < dx ? kx : ks) = std::max(d < dx ? kx : ks, r % m);
          r /= m;
        }
        const double f2 = f[j] * f[j];
        norm += f2;
        best_x += kx > E.px ? f2 : 0.0;
        best_s += ks > E.ps ? f2 : 0.0;
        best += kx > E.px || ks > E.ps ? f2 : 0.0;
        err += e[j] * e[j];
        err_in += kx <= E.px && ks <= E.ps ? e[j] * e[j] : 0.0;
      }
      const double v[nf] = {double(c.level),
                            double(E.px),
                            double(E.ps),
                            centre[0],
                            centre[1],
                            0.5 * (AD.lo[0] + AD.hi[0]),
                            0.5 * (AD.lo[1] + AD.hi[1]),
                            hphi,
                            modal[i].top_x,
                            modal[i].top_s,
                            eta2_space[i],
                            eta2[i] - eta2_space[i],
                            best_x * meas,
                            best_s * meas,
                            best * meas,
                            err * meas,
                            err_in * meas,
                            norm * meas};
      rows.insert(rows.end(), v, v + nf);
    }
    const unsigned int P   = Utilities::MPI::n_mpi_processes(comm);
    int                cnt = rows.size();
    std::vector<int>   counts(P), displs(P, 0);
    MPI_Gather(&cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
    std::vector<double> all;
    if (rank == 0)
    {
      for (unsigned int r = 1; r < P; ++r)
        displs[r] = displs[r - 1] + counts[r - 1];
      all.resize(size_t(displs.back()) + counts.back());
    }
    MPI_Gatherv(rows.data(), cnt, MPI_DOUBLE, all.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, comm);
    if (rank != 0)
      return;
    std::ofstream out(prm.output + "/split-" + tag + "-cycle" + std::to_string(cycle) + ".csv");
    out << "level,px,ps,x,y,phi,mu,hphi,est_x,est_s,jump_x,jump_s,best_x,best_s,best,err,err_in,norm\n"
        << std::setprecision(6);
    for (size_t k = 0; k < all.size(); k += nf)
    {
      for (int j = 0; j < nf; ++j)
        out << (j ? "," : "") << all[k + j];
      out << '\n';
    }
  }


  // per cycle: elements and dofs by degree class, and in the near field
  // (spatial centre within r < 0.1 of the centre of the box source /
  // of the unit square); <output>/hp_stats_<tag>.csv
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::hp_stats(const unsigned int cycle) const
  {
    std::map<unsigned int, std::array<double, 4>> by; // code -> elements, dofs, near elements, near dofs
    for (int32_t i = 0; i < forest->n_local(); ++i)
    {
      const Geo     g = geo(forest->local_cell(i));
      double        xc[dx];
      Point<dx>     x;
      Tensor<2, dx> J;
      for (int d = 0; d < dx; ++d)
        xc[d] = 0.5;
      map(g, xc, x, J);
      double r2 = 0;
      for (int d = 0; d < dx; ++d)
        r2 += (x[d] - data.source_centre(d)) * (x[d] - data.source_centre(d));
      auto &v = by[dcode[i]];
      v[0] += 1;
      v[1] += efe(i).n;
      v[2] += r2 < 0.01;
      v[3] += r2 < 0.01 ? efe(i).n : 0;
    }
    std::vector<double> flat(16 * 16 * 4, 0.0);
    for (const auto &kv : by)
      for (int k = 0; k < 4; ++k)
        flat[kv.first * 4 + k] = kv.second[k];
    MPI_Allreduce(MPI_IN_PLACE, flat.data(), flat.size(), MPI_DOUBLE, MPI_SUM, comm);
    if (rank != 0)
      return;
    std::ofstream out(prm.output + "/hp_stats_" + tag + ".csv", cycle == 0 ? std::ios::out : std::ios::app);
    if (cycle == 0)
      out << "cycle,px,ps,elements,dofs,near_elements,near_dofs\n";
    double tot[4] = {0, 0, 0, 0};
    for (unsigned int code = 0; code < 256; ++code)
      if (flat[code * 4] > 0)
      {
        out << cycle << ',' << code / 16 << ',' << code % 16;
        for (int k = 0; k < 4; ++k)
        {
          out << ',' << std::setprecision(12) << flat[code * 4 + k];
          tot[k] += flat[code * 4 + k];
        }
        out << '\n';
      }
    if (prm.hp || prm.degrees != "uniform")
    {
      pcout << "      degrees (px,ps: elements):";
      for (unsigned int code = 0; code < 256; ++code)
        if (flat[code * 4] > 0)
          pcout << "  " << code / 16 << code % 16 << ": " << std::setprecision(4) << flat[code * 4] / tot[0] * 100
                << "%";
      pcout << ";  near field r < 0.1: " << tot[3] / tot[1] * 100 << "% of the dofs" << std::endl;
    }
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::run()
  {
    tag = std::string(dx == 2 ? "4d" : "5d") + "-" + prm.mode;
    if (prm.mode == "solve")
      tag += "-" + prm.test_case + (prm.sigma > 0 ? "-sigma" + std::to_string(prm.sigma).substr(0, 4) : "");
    if (data.test_case == ProblemData<dx>::Case::source)
    {
      std::ostringstream b;
      b << "-beta" << data.beta;
      if (!data.source_boxes.empty())
      {
        std::string spec = prm.src;
        std::replace(spec.begin(), spec.end(), ':', '_');
        std::replace(spec.begin(), spec.end(), '/', '-');
        b << "-src" << spec;
      }
      else if (data.source_lo != 0.4375 || data.source_hi != 0.5625)
        b << "-src" << data.source_lo << "_" << data.source_hi;
      tag += b.str();
    }
    if (prm.phase != "iso")
    {
      std::string p = prm.phase;
      std::replace(p.begin(), p.end(), ':', '_');
      tag += "-" + p;
    }
    if (prm.mesh != "square")
    {
      std::string m = prm.mesh.substr(prm.mesh.find_last_of('/') + 1);
      std::replace(m.begin(), m.end(), ':', '_');
      if (m.size() > 4 && m.substr(m.size() - 4) == ".msh")
        m = m.substr(0, m.size() - 4);
      tag += "-" + m;
    }
    if (prm.dn > 0)
      tag += "-nu" + std::to_string(prm.nnu) + "-pn" + std::to_string(prm.pn);
    if (prm.uniform)
      tag += "-uniform";
    if (prm.px != 1 || prm.ps != 1)
      tag += "-p" + std::to_string(prm.px) + std::to_string(prm.ps);
    if (prm.hp)
      tag += "-hp" + std::to_string(prm.px_max) + std::to_string(prm.ps_min) + std::to_string(prm.ps_max) +
             (prm.hp_split == "modal" ? "-modal" : "");
    if (prm.degrees == "random")
      tag += "-random";
    if (prm.hp && prm.hp_rule != "modal")
      tag += "-" + prm.hp_rule;
    if (prm.estimator != "jump")
      tag += "-" + prm.estimator;
    if (!prm.qoi.empty())
    {
      std::string q = prm.qoi;
      std::replace(q.begin(), q.end(), ':', '_');
      tag += "-q" + q;
    }
    if (prm.dwr_adjoint != "local")
      tag += "-z" + prm.dwr_adjoint;
    if (!prm.walls.empty())
    {
      std::string w = prm.walls;
      std::replace(w.begin(), w.end(), ':', '_');
      std::replace(w.begin(), w.end(), ',', '_');
      tag += "-walls_" + w;
    }
    if (prm.omega > 0)
      tag += "-omega" + std::to_string(prm.omega).substr(0, 4);
    if (!prm.fresnel)
      tag += "-nofresnel";
    if (optics.brdf_literal)
      tag += "-literal";
    if (optics.brdf_level != 3)
      tag += "-bl" + std::to_string(optics.brdf_level);
    if (rank == 0)
      mkdir(prm.output.c_str(), 0755);

    pcout << dx << "D space x 2D angle on hyperforest<" << D << ">: " << ps.connectivity->n_trees()
          << " trees (" << coarse_space.n_cells(0) << " spatial x " << ps.n_trees_ang()
          << " angular" << (dn > 0 ? " x " + std::to_string(prm.nnu) + " frequency" : "")
          << "), " << Utilities::MPI::n_mpi_processes(comm) << " MPI ranks, case "
          << prm.mode << "/" << prm.test_case << ", sigma_s = " << data.sigma_s << ", "
          << n_mom << " moments" << std::endl;
    pcout << "cycle   elements        dofs  maxlev  balance  GMRES  lagged  moment-nodes"
             "   phi_L2_rel     I_L2_rel  max_nodal_err   time[s]"
          << std::endl;
    std::ofstream table;
    if (rank == 0)
      table.open(prm.output + "/convergence-" + tag + ".csv");
    if (rank == 0)
      table << "cycle,elements,dofs,max_level,gmres,phi_err_rel,I_err_rel,max_err,time,phi_err_fine" << std::endl;

    setup();
    setup_qoi();
    Timer clock;
    double prev_dofs = 0; // dofs of the previous cycle (max_dofs)
    for (unsigned int cycle = 0; cycle < prm.cycles; ++cycle)
    {
      // max_dofs: stop before a refinement that would exceed it at the growth of the last one
      if (cycle > 0 && prm.max_dofs > 0 &&
          std::max<double>(layout.n_global, double(layout.n_global) * layout.n_global / prev_dofs) > prm.max_dofs)
      {
        pcout << "      stop: the next cycle would exceed max_dofs = " << prm.max_dofs << std::endl;
        break;
      }
      prev_dofs = std::max<double>(1.0, layout.n_global);
      if (cycle > 0)
        refine(cycle);
      assemble();
      const unsigned int its = solve();
      double             pe, pn, ie, in, me;
      errors(pe, pn, ie, in, me);
      phi_rel      = pn > 0 ? pe / pn : 0.0;
      I_rel        = in > 0 ? ie / in : 0.0;
      max_nodal_err = me;
      if constexpr (dn >= 1)
        nu_diagnostics();
      const int   ml   = forest->global_max_level();
      const auto  dofs = layout.n_global;
      pcout << std::setw(5) << cycle << std::setw(11) << forest->n_global() << std::setw(12) << dofs
            << std::setw(8) << ml << std::setw(9) << "-" << std::setw(7) << its << std::setw(8)
            << n_lagged << std::setw(14) << mnodes.size() << std::setw(13) << std::scientific
            << std::setprecision(3) << (pn > 0 ? pe / pn : 0.0) << std::setw(13)
            << (in > 0 ? ie / in : 0.0) << std::setw(15) << me << std::defaultfloat
            << std::setw(10) << std::setprecision(4) << clock.wall_time() << std::endl;
      if constexpr (dn == 0)
        if (mirror)
          pcout << "      coarse space: " << mirror->boxes.size() << " boxes, " << mirror->size
                << " dofs, setup " << std::setprecision(3) << mirror->setup_time << " s, " << mirror->n_solves
                << " solves, " << mirror->n_inner << " inner iterations" << std::endl;
      if (brdf_K > 0)
        brdf_balance();
      if (rank == 0)
        table << cycle << ',' << forest->n_global() << ',' << dofs << ',' << ml << ',' << its << ','
              << (pn > 0 ? pe / pn : 0.0) << ',' << (in > 0 ? ie / in : 0.0) << ',' << me << ','
              << clock.wall_time() << ',' << phi_err_fine << std::endl;
      if (prm.vtk && dn == 0)
      {
        output(cycle);
        probes(cycle);
      }
      else if (optics.ec_diagnostics) // the ec-slab loss profile without field output
        probes(cycle);
      if (data.test_case == ProblemData<dx>::Case::source)
        ray_effect_output(cycle);
      if (data.test_case == ProblemData<dx>::Case::source || prm.hp || prm.degrees != "uniform")
        hp_stats(cycle);
      const bool goal_mode = prm.estimator != "jump" || qoi.type > 0 || prm.est_out || prm.ai_out;
      if (cycle + 1 < prm.cycles || prm.split_out || goal_mode)
        estimate();
      if (goal_mode)
        goal_estimate(cycle, ie, in);
      if (prm.split_out)
        split_output(cycle);
      if (cycle + 1 < prm.cycles && dx == 2 && data.test_case == ProblemData<dx>::Case::source && prm.vtk)
        indicator_grid(cycle);
    }
    timer.print_wall_time_statistics(comm);
    const auto ts = Utilities::MPI::min_max_avg(sweep_time, comm);
    const auto tw = Utilities::MPI::min_max_avg(sweep_wait, comm);
    pcout << "transport sweeps (" << n_sweeps << "): " << std::setprecision(3) << ts.avg << " s avg, "
          << ts.max << " s max per rank, of which waiting for upstream ranks " << tw.avg << " s avg, "
          << tw.max << " s max" << std::endl;
  }


  // ---------------------------------------------------------------------
  // The coupling to the fluid solver (radhydro): the model is described in
  // kernel/include/rte/rte_material_grid.h, the contract with the fluid
  // solver in coupling/include/coupling/exchange.h.
  //
  // Every transport leaf lies inside one coupling cell (checked here), so
  // the coefficients of a leaf are those of its cell: the extinction and
  // the volume source are read pointwise from the material field (optics.
  // extinction / optics.source of the coupling), the scattering
  // coefficient is constant on the leaf (leaf_sigma).
  // ---------------------------------------------------------------------
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::set_material_field(std::shared_ptr<rte_coupling::MaterialField> field)
  {
    mat_field = std::move(field);
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::coupling_setup()
  {
    AssertThrow(dx == 2 && dn == 0,
                ExcMessage("the coupling is implemented for dim=2 without a frequency axis"));
    AssertThrow(data.axisym, ExcMessage("the coupling needs the axisymmetric geometry (axisym=1)"));
    AssertThrow(mat_field, ExcMessage("set_material_field() before coupling_setup()"));
    setup();
    leaf_sigma.assign(forest->n_local(), data.sigma_s);
    leaf_cell.assign(forest->n_local(), 0);
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::set_material_grid(const coupling::Grid &                     grid,
                                              const std::vector<coupling::MaterialCell> &cells)
  {
    AssertThrow(mat_field, ExcMessage("set_material_field() before set_material_grid()"));
    AssertThrow(grid.get_brick().axisymmetric,
                ExcMessage("the coupling grid must be axisymmetric (direction 0 is the radius)"));
    mat_field->set(grid, cells);
    // the brick of the coupling grid must be the brick of the transport mesh
    {
      Point<dx> lo, hi;
      bool      first = true;
      for (const auto &cell : coarse_space.active_cell_iterators())
        for (unsigned int v = 0; v < cell->n_vertices(); ++v)
          {
            const Point<dx> &pv = cell->vertex(v);
            for (int d = 0; d < dx; ++d)
              {
                lo[d] = first ? pv[d] : std::min(lo[d], pv[d]);
                hi[d] = first ? pv[d] : std::max(hi[d], pv[d]);
              }
            first = false;
          }
      const coupling::Brick &b = grid.get_brick();
      for (int d = 0; d < 2; ++d)
        AssertThrow(std::abs(b.lo[d] - lo[d]) <= 1e-12 * (hi[d] - lo[d]) &&
                      std::abs(b.hi[d] - hi[d]) <= 1e-12 * (hi[d] - lo[d]),
                    ExcMessage("the coupling grid does not cover the brick of the transport mesh"));
    }
    // every leaf must lie inside one coupling cell
    const int32_t N = forest->n_local();
    leaf_sigma.assign(N, 0.0);
    leaf_cell.assign(N, 0);
    for (int32_t i = 0; i < N; ++i)
      {
        const Geo g = geo(forest->local_cell(i));
        Point<dx>  xlo, xhi;
        bool       first = true;
        for (int v = 0; v < (1 << dx); ++v)
          {
            double xi[dx];
            for (int d = 0; d < dx; ++d)
              xi[d] = (v >> d) & 1;
            Point<dx>     x;
            Tensor<2, dx> J;
            map(g, xi, x, J);
            for (int d = 0; d < dx; ++d)
              {
                xlo[d] = first ? x[d] : std::min(xlo[d], x[d]);
                xhi[d] = first ? x[d] : std::max(xhi[d], x[d]);
              }
            first = false;
          }
        const std::array<double, 2> lo{{xlo[0], xlo[1]}}, hi{{xhi[0], xhi[1]}};
        const std::array<double, 2> xc{{0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])}};
        const std::size_t           c = mat_field->locate(xc);
        AssertThrow(mat_field->contains(c, lo, hi),
                    ExcMessage("the transport mesh is not aligned with the coupling grid: a leaf "
                               "of the transport mesh is larger than a coupling cell (the level of "
                               "the transport mesh is too small, or the meshes are not aligned)"));
        leaf_cell[i] = c;
      }
    refresh_material_coefficients();
  }


  // The scattering coefficient of every leaf is read from the material
  // field again: sigma_s + kappa_a (1 - f) of the coupling cell of the leaf,
  // with the coefficients of the current group (the field rebuilds them in
  // set_group() / set_time_step()).
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::refresh_material_coefficients()
  {
    AssertThrow(mat_field && mat_field->active(),
                ExcMessage("set_material_grid() before the coefficients are refreshed"));
    const int32_t N = forest->n_local();
    AssertThrow(int32_t(leaf_cell.size()) == N,
                ExcMessage("set_material_grid() before the coefficients are refreshed"));
    int any = 0;
    for (int32_t i = 0; i < N; ++i)
      {
        leaf_sigma[i] = mat_field->sigma_eff(leaf_cell[i]);
        any           = any || leaf_sigma[i] != 0.0;
      }
    any_scattering = Utilities::MPI::max(any, comm) > 0 || optics.kappa_reemit != 0.0;
  }


  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::reset_solution()
  {
    solution = 0;
  }


  template <int dx, int ds, int dn>
  unsigned int Problem<dx, ds, dn>::solve_transport()
  {
    AssertThrow(mat_field && mat_field->active(),
                ExcMessage("set_material_grid() before solve_transport()"));
    assemble();
    return solve();
  }


  // One record per coupling cell: the volume average of the radiation
  // energy density u = int I dOmega and of the flux F = int I s dOmega over
  // the leaves of the cell (r-weighted measures, the mirror symmetry
  // phi -> -phi of the axisymmetric geometry is the factor 2), and the net
  // power density q = kappa_a (u - 4 pi B) added to the fluid.
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::radiation_cells(std::vector<coupling::RadiationCell> &out) const
  {
    AssertThrow(mat_field && mat_field->active(), ExcMessage("set_material_grid() first"));
    const std::size_t   nc = mat_field->grid().size();
    // the phase-space measure M = int r int dOmega dx of the leaves of a cell
    // (= 4 pi x the r-weighted volume of the cell), int r u, int r F_r, int r F_z
    std::vector<double> acc(nc * 4, 0.0);
    const double        factor = moment_factor();
    for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const ElementFE &  E  = efe(i);
        const AngularData &AD = ang[ang_of[i]];
        const Geo          g  = geo(forest->local_cell(i));
        const double *     u  = ldofs(solution, i);
        const QGauss<dx>   qvol(E.nqx);
        std::vector<double> vx(E.nX);
        double              meas = 0, sI = 0, sFr = 0, sFz = 0;
        for (unsigned int q = 0; q < qvol.size(); ++q)
          {
            double xi[dx];
            for (int d = 0; d < dx; ++d)
              xi[d] = qvol.point(q)[d];
            Point<dx>     x;
            Tensor<2, dx> J;
            map(g, xi, x, J);
            E.fe.X.values(xi, vx.data());
            const double w = determinant(J) * qvol.weight(q) * rad(x);
            for (unsigned int a = 0; a < AD.w.size(); ++a)
              {
                const double *psi = &AD.psi[a * E.nS];
                double        I   = 0;
                for (unsigned int ix = 0; ix < E.nX; ++ix)
                  for (unsigned int is = 0; is < E.nS; ++is)
                    I += u[E.dof(ix, is, 0)] * vx[ix] * psi[is];
                // the measure of the angular box of the leaf: the leaves of
                // a spatial cell tile the angular box, so the sum over them
                // is the full solid angle 4 pi
                const double wa = factor * AD.w[a] * w;
                meas += wa;
                sI += wa * I;
                sFr += wa * I * AD.s[a][0]; // xi: the radial component
                sFz += wa * I * AD.s[a][1]; // mu: the axial component
              }
          }
        const std::size_t c = leaf_cell[i];
        acc[c * 4 + 0] += meas;
        acc[c * 4 + 1] += sI;
        acc[c * 4 + 2] += sFr;
        acc[c * 4 + 3] += sFz;
      }
    MPI_Allreduce(MPI_IN_PLACE, acc.data(), int(acc.size()), MPI_DOUBLE, MPI_SUM, comm);
    out.assign(nc, coupling::RadiationCell());
    for (std::size_t c = 0; c < nc; ++c)
      {
        const double meas = acc[c * 4 + 0];
        AssertThrow(meas > 0.0,
                    ExcMessage("a coupling cell is not covered by the transport mesh"));
        // the leaves of a cell must cover it exactly: the phase-space measure
        // of its leaves is 4 pi times the r-weighted volume of the cell
        const int    ci = int(c % std::size_t(mat_field->grid().n0()));
        const int    cj = int(c / std::size_t(mat_field->grid().n0()));
        const double vc = mat_field->grid().volume(ci, cj);
        AssertThrow(std::abs(meas - 4.0 * numbers::PI * vc) <= 1e-10 * 4.0 * numbers::PI * vc,
                    ExcMessage("the leaves of a coupling cell do not cover it: the transport "
                               "mesh is not aligned with the coupling grid"));
        // u = int I dOmega, F = int I s dOmega (the cell averages)
        const double u = 4.0 * numbers::PI * acc[c * 4 + 1] / meas;
        out[c].energy_density = u;
        out[c].flux[0]         = 4.0 * numbers::PI * acc[c * 4 + 2] / meas;
        out[c].flux[1]         = 4.0 * numbers::PI * acc[c * 4 + 3] / meas;
        out[c].q               = mat_field->net(c, u);
        // the radiation force density: kappa_ext F / c_light (kappa_ext is
        // the extinction of the cell, F the flux above)
        const auto f           = mat_field->force(c, out[c].flux);
        out[c].force[0]        = f[0];
        out[c].force[1]        = f[1];
      }
  }


  // The power that leaves the domain through every boundary id:
  //   P(b) = int_F r int_{s.n > 0} I (s.n) dOmega dA,
  // with the r-weighted measure and without the factor 2 pi (the fluid
  // solver multiplies by 2 pi for the physical totals). The histogram is
  // the same integral split into nphi x nmu bins of (phi, mu).
  template <int dx, int ds, int dn>
  void Problem<dx, ds, dn>::escape_power(std::vector<double> &per_boundary,
                                         std::vector<double> &hist,
                                         const int            nphi,
                                         const int            nmu) const
  {
    const int           nb = 2 * dx;
    const double        factor = moment_factor();
    per_boundary.assign(nb, 0.0);
    hist.assign(std::size_t(nb) * nphi * nmu, 0.0);
    for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const CellD &      c  = forest->local_cell(i);
        const Geo          g  = geo(c);
        const ElementFE &  E  = efe(i);
        const AngularData &AD = ang[ang_of[i]];
        const double *     u  = ldofs(solution, i);
        std::vector<double> vx(E.nX);
        for (int f = 0; f < 2 * dx; ++f)
          {
            if (!c.touches_root_face(f))
              continue;
            if (ps.connectivity->neighbor(c.tree, f).tree >= 0)
              continue; // an interior face of the brick
            const int bid = ps.connectivity->boundary_id(c.tree, f);
            if (bid < 0 || bid >= nb)
              continue;
            const int      nrm  = f / 2;
            const double   sign = (f & 1) ? 1.0 : -1.0;
            const QGauss<1> q1(E.nqx);
            unsigned int    nq = 1;
            for (int d = 0; d < dx; ++d)
              if (d != nrm)
                nq *= q1.size();
            for (unsigned int q = 0; q < nq; ++q)
              {
                double       xi[D];
                double       w = 1;
                unsigned int r = q;
                xi[nrm]        = f & 1;
                for (int d = 0; d < dx; ++d)
                  if (d != nrm)
                    {
                      const unsigned m = r % q1.size();
                      r /= q1.size();
                      xi[d] = q1.point(m)[0];
                      w *= q1.weight(m);
                    }
                Point<dx>     x;
                Tensor<2, dx> J;
                map(g, xi, x, J);
                const Tensor<2, dx> cof = cofactor(J);
                Tensor<1, dx>       N;
                for (int a = 0; a < dx; ++a)
                  N[a] = sign * cof[a][nrm];
                E.fe.X.values(xi, vx.data());
                // the angular integral of the outgoing flux: a composite rule
                // in phi and theta (mu = cos theta), where the direction
                // s(phi, mu) is smooth (the Gauss rule of the element is
                // exact for I, not for I (s.n))
                const double       hphi  = AD.hi[0] - AD.lo[0], hmu = AD.hi[1] - AD.lo[1];
                const double       th_lo = std::acos(std::min(1.0, AD.hi[1]));
                const double       th_hi = std::acos(std::max(-1.0, AD.lo[1]));
                const QIterated<1> g5(QGauss<1>(6), 4);
                std::vector<double> vs(E.nS);
                for (unsigned int a = 0; a < g5.size(); ++a)
                  {
                    const double phi = AD.lo[0] + hphi * g5.point(a)[0];
                    for (unsigned int b = 0; b < g5.size(); ++b)
                      {
                        const double th = th_lo + (th_hi - th_lo) * g5.point(b)[0];
                        const double mu = std::cos(th);
                        const double wa = factor * g5.weight(a) * hphi * g5.weight(b) *
                                          (th_hi - th_lo) * std::sin(th); // dphi dmu
                        const double sn = direction(phi, mu) * N; // (s.n) |N|
                        if (sn <= 0)
                          continue; // outgoing only
                        const double xs[2] = {(phi - AD.lo[0]) / hphi, (mu - AD.lo[1]) / hmu};
                        E.fe.S.values(xs, vs.data());
                        double I = 0;
                        for (unsigned int ix = 0; ix < E.nX; ++ix)
                          for (unsigned int is = 0; is < E.nS; ++is)
                            I += u[E.dof(ix, is, 0)] * vx[ix] * vs[is];
                        // |N| of (s.n) and of the face measure cancel
                        const double dP = wa * I * sn * w * rad(x);
                        per_boundary[bid] += dP;
                        int ip = int(phi / numbers::PI * nphi);
                        int im = int((mu + 1.0) * 0.5 * nmu);
                        ip     = std::min(nphi - 1, std::max(0, ip));
                        im     = std::min(nmu - 1, std::max(0, im));
                        hist[(std::size_t(bid) * nphi + ip) * nmu + im] += dP;
                      }
                  }
              }
          }
      }
    MPI_Allreduce(MPI_IN_PLACE, per_boundary.data(), int(per_boundary.size()), MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, hist.data(), int(hist.size()), MPI_DOUBLE, MPI_SUM, comm);
  }


  // The maximal error of the intensity at the nodes of the space-angle
  // basis (the dofs are the nodal values) against a reference I(x, phi, mu).
  template <int dx, int ds, int dn>
  double Problem<dx, ds, dn>::max_nodal_error(
    const std::function<double(const Point<dx> &, double, double)> &ref,
    const std::function<bool(const Point<dx> &, double, double)> &   mask) const
  {
    double m = 0.0;
    for (int32_t i = 0; i < forest->n_local(); ++i)
      {
        const ElementFE &  E  = efe(i);
        const AngularData &AD = ang[ang_of[i]];
        const Geo          g  = geo(forest->local_cell(i));
        const double *     u  = ldofs(solution, i);
        for (unsigned int ix = 0; ix < E.nX; ++ix)
          {
            double xi[dx];
            E.fe.X.node(ix, xi);
            Point<dx>     x;
            Tensor<2, dx> J;
            map(g, xi, x, J);
            for (unsigned int is = 0; is < E.nS; ++is)
              {
                double xs[ds];
                E.fe.S.node(is, xs);
                const double phi = AD.lo[0] + (AD.hi[0] - AD.lo[0]) * xs[0];
                const double mu  = AD.lo[1] + (AD.hi[1] - AD.lo[1]) * xs[1];
                if (mask && !mask(x, phi, mu))
                  continue;
                m = std::max(m, std::abs(u[E.dof(ix, is, 0)] - ref(x, phi, mu)));
              }
          }
      }
    return Utilities::MPI::max(m, comm);
  }


  // ---------------------------------------------------------------------
  // The transport problem of the coupling, ready for repeated solves in
  // one process: constructed once from the arguments of the driver (the
  // keys are those of main(), see the usage there), then per fluid step
  //   set_material_grid(grid, cells) -> solve() -> radiation() / escape()
  // The mesh, the angular data, the moment mesh and the sweep schedule are
  // built once; nothing is re-parsed or rebuilt between two solves.
  // ---------------------------------------------------------------------
  class CouplingTransport
  {
  public:
    CouplingTransport(std::map<std::string, std::string> &arg);

    // fluid -> transport
    void set_material_grid(const coupling::Grid &grid, const std::vector<coupling::MaterialCell> &cells)
    {
      problem->set_material_grid(grid, cells);
    }
    // the time step of the Fleck-Cummings factor (0: off, f = 1)
    void set_time_step(const double dt)
    {
      field->set_time_step(dt);
    }
    // any material model (a table, an NLTE model) instead of the gray model
    // of the constructor: the coefficients of the coupling are rebuilt
    void set_material_model(std::shared_ptr<rte_coupling::MaterialModel> m)
    {
      field->set_material_model(std::move(m));
      if (field->active())
        problem->refresh_material_coefficients();
    }
    // one quasi-static transport solve per group on the current material
    // grid; the results are accumulated over the groups
    void solve()
    {
      const int G  = field->n_groups();
      const int nb = 2 * 2; // the boundary ids of the brick
      rad.assign(field->grid().size(), coupling::RadiationCell());
      esc.assign(std::size_t(nb), 0.0);
      esc_group.assign(std::size_t(G) * std::size_t(nb), 0.0);
      hist.assign(std::size_t(nb) * std::size_t(nphi) * std::size_t(nmu), 0.0);
      hist_group.assign(std::size_t(G) * hist.size(), 0.0);
      hist_inband.assign(hist.size(), 0.0);
      its = 0;
      // the solution of the previous solve is not an initial guess: the
      // groups are independent problems, and the Fleck-Cummings factor
      // changes the operator (with the effective scattering close to the
      // extinction, an initial guess of the order of the old solution spoils
      // the convergence). The gray path without a time step keeps the
      // behaviour of the first version.
      const bool                              reset = field->time_step() > 0.0 || G > 1;
      std::vector<coupling::RadiationCell>    rg;
      std::vector<double>                     eg, hg;
      for (int g = 0; g < G; ++g)
        {
          // the coefficients of the group, then the solve of the group
          field->set_group(g);
          problem->refresh_material_coefficients();
          if (reset)
            problem->reset_solution();
          its += problem->solve_transport();
          problem->radiation_cells(rg);
          problem->escape_power(eg, hg, nphi, nmu);
          for (std::size_t c = 0; c < rad.size(); ++c)
            {
              rad[c].q               += rg[c].q;
              rad[c].energy_density  += rg[c].energy_density;
              rad[c].flux[0]         += rg[c].flux[0];
              rad[c].flux[1]         += rg[c].flux[1];
              rad[c].force[0]        += rg[c].force[0];
              rad[c].force[1]        += rg[c].force[1];
            }
          for (int b = 0; b < nb && b < int(eg.size()); ++b)
            {
              esc[std::size_t(b)]                              += eg[std::size_t(b)];
              esc_group[std::size_t(g) * std::size_t(nb) + std::size_t(b)] = eg[std::size_t(b)];
            }
          for (std::size_t k = 0; k < hist.size() && k < hg.size(); ++k)
            hist[k] += hg[k];
          // the same histogram, per group: [g][bid][iphi][imu]
          for (std::size_t k = 0; k < hist.size() && k < hg.size(); ++k)
            hist_group[std::size_t(g) * hist.size() + k] = hg[k];
        }
      // the in-band histogram: the angular distribution of the escaping
      // power inside the in-band window (the same weights as
      // inband_escape(), so that its sum over the bins and the boundary ids
      // is the in-band escaping power up to round-off)
      for (int g = 0; g < G; ++g)
        {
          const double f = field->inband_fraction_group(g);
          if (f == 0.0)
            continue;
          for (std::size_t k = 0; k < hist.size(); ++k)
            hist_inband[k] += f * hist_group[std::size_t(g) * hist.size() + k];
        }
    }
    // transport -> fluid: one record per coupling cell (flat index order),
    // summed over the groups; q = kappa_a f (u - 4 pi B), force = kappa F / c
    const std::vector<coupling::RadiationCell> & radiation() const
    {
      return rad;
    }
    // the escaping power through every boundary id (2 dx values; no 2 pi),
    // summed over the groups
    const std::vector<double> & escape() const
    {
      return esc;
    }
    // the escaping power of every group: [g * n_bid + bid]
    const std::vector<double> & escape_group() const
    {
      return esc_group;
    }
    // the number of photon energy groups (1: the gray model)
    int n_groups() const
    {
      return field->n_groups();
    }
    // the escaping power inside the in-band window (eV, see
    // MaterialField::inband_fraction_group) and its fraction of the total
    double inband_escape() const
    {
      if (esc_group.empty())
        return 0.0; // no solve yet
      const int nb = 2 * 2;
      double    s  = 0.0;
      for (int g = 0; g < field->n_groups(); ++g)
        {
          double e = 0.0;
          for (int b = 0; b < nb; ++b)
            e += esc_group[std::size_t(g) * std::size_t(nb) + std::size_t(b)];
          s += field->inband_fraction_group(g) * e;
        }
      return s;
    }
    double inband_fraction() const
    {
      double t = 0.0;
      for (const double v : esc)
        t += v;
      return t > 0.0 ? inband_escape() / t : 0.0;
    }
    // its histogram over the (phi, mu) bins: [bid][iphi][imu]
    const std::vector<double> & escape_histogram() const
    {
      return hist;
    }
    // The same histogram, per group: [g][bid][iphi][imu], i.e. the layout
    // of escape_histogram() preceded by the group index. escape_histogram()
    // keeps its meaning (the sum over the groups).
    const std::vector<double> & escape_histogram_group() const
    {
      return hist_group;
    }
    // The in-band histogram [bid][iphi][imu]: the angular distribution of
    // the escaping power inside the in-band window, sum_g
    // inband_fraction_group(g) x histogram(g). Empty before the first solve.
    const std::vector<double> & inband_histogram() const
    {
      return hist_inband;
    }
    int hist_nphi() const
    {
      return nphi;
    }
    int hist_nmu() const
    {
      return nmu;
    }
    unsigned int iterations() const
    {
      return its;
    }
    const coupling::Grid & grid() const
    {
      return field->grid();
    }
    rte_coupling::MaterialField & material()
    {
      return *field;
    }
    double max_nodal_error(const std::function<double(const Point<2> &, double, double)> &ref,
                           const std::function<bool(const Point<2> &, double, double)> &   mask = {}) const
    {
      return problem->max_nodal_error(ref, mask);
    }

  private:
    ProblemData<2>                              data;
    Optics<2>                                   optics;
    Parameters                                  prm;
    std::shared_ptr<rte_coupling::MaterialField> field;
    std::unique_ptr<Problem<2, 2, 0>>           problem;
    std::vector<coupling::RadiationCell>        rad;
    std::vector<double>                         esc, esc_group, hist, hist_group, hist_inband;
    int                                         nphi = 8, nmu = 8;
    unsigned int                                its = 0;
  };


  CouplingTransport::CouplingTransport(std::map<std::string, std::string> &arg)
  {
    const auto get = [&](const char *key, const std::string &def) -> std::string {
      const auto it = arg.find(key);
      return it == arg.end() ? def : it->second;
    };
    // the mesh: uniform at `level`, no adaptivity, no field output
    prm.mode      = "solve";
    prm.test_case = "coupling";
    prm.mesh      = get("mesh", "square");
    prm.level     = std::stoi(get("level", "2"));
    prm.max_level = prm.level;
    prm.cycles    = 1;
    prm.px        = std::stoi(get("px", "1"));
    prm.ps        = std::stoi(get("ps", "1"));
    prm.tol       = std::stod(get("tol", "1e-10"));
    prm.max_its   = std::stoi(get("max_its", "500"));
    prm.coarse    = "none";
    prm.vtk       = false;
    prm.output    = get("output", "runs");
    // The box of the mesh, in code units: domain_r / domain_z (default 1,
    // the unit box of the first version, built exactly as before). The
    // coupling grid of the driver must cover the same box.
    prm.box_hi[0] = std::stod(get("domain_r", "1"));
    prm.box_hi[1] = std::stod(get("domain_z", "1"));
    AssertThrow(prm.box_hi[0] > 0.0 && prm.box_hi[1] > 0.0,
                ExcMessage("domain_r and domain_z must be positive"));
    // the axisymmetric geometry; every coefficient comes from the material
    // grid, the case carries no data of its own
    data.axisym    = true;
    data.test_case = ProblemData<2>::Case::source;
    data.beta      = 0.0;
    data.sigma_s   = 0.0;
    data.phase_A   = {1.0}; // isotropic scattering
    data.harmonics = std::make_shared<SphericalHarmonics>(0, false, true);
    // the gray model of the material grid
    rte_coupling::GrayModel model;
    model.kappa0 = std::stod(get("kappa0", "1"));
    model.a      = std::stod(get("kappa_a", "1"));
    model.b      = std::stod(get("kappa_b", "0"));
    model.sigma0 = std::stod(get("sigma0", "0"));
    model.stefan = std::stod(get("stefan", "1"));
    // the synthetic multi-group model (groups=0 or 1: the gray model)
    model.groups          = std::stoi(get("groups", "0"));
    model.group_emin      = std::stod(get("group_emin", "1"));
    model.group_emax      = std::stod(get("group_emax", "1e4"));
    model.shape_exp       = std::stod(get("shape_exp", "3"));
    model.sigma_shape_exp = std::stod(get("sigma_shape_exp", "0"));
    model.group_kb        = std::stod(get("group_kb", "8.617333262e-5"));
    // the in-band window (eV): parsed before the groups, because
    // inband_group=1 builds the group edges from it
    double ib_lo = 90.9, ib_hi = 92.8;
    {
      const std::string ib = get("inband", "90.9:92.8");
      const auto        c  = ib.find(':');
      AssertThrow(c != std::string::npos, ExcMessage("inband=<lo>:<hi> (eV)"));
      ib_lo = std::stod(ib.substr(0, c));
      ib_hi = std::stod(ib.substr(c + 1));
    }
    // Fixed group edges. group_edges=<e_0>:<e_1>:...:<e_G> (eV, strictly
    // ascending) replaces the log-uniform grid of `groups`;
    // inband_group=1 builds that list from the log-uniform grid with the
    // in-band window as exactly one group (see rte_material_grid.h). A table
    // brings its own edges, so neither is allowed with material_table.
    const std::string group_edges_arg = get("group_edges", "");
    const bool        inband_group    = get("inband_group", "0") != "0";
    if (!group_edges_arg.empty() || inband_group)
      {
        AssertThrow(
          get("material_table", "").empty(),
          ExcMessage("group_edges / inband_group are for the gray model: a table brings its "
                     "own group edges (the edges record of the file)"));
        if (!group_edges_arg.empty())
          {
            std::vector<double> edges;
            std::size_t         pos = 0;
            for (;;)
              {
                const auto        c   = group_edges_arg.find(':', pos);
                const std::string tok = group_edges_arg.substr(
                  pos, c == std::string::npos ? std::string::npos : c - pos);
                AssertThrow(!tok.empty(),
                            ExcMessage("group_edges=<e_0>:<e_1>:...:<e_G> (eV)"));
                edges.push_back(std::stod(tok));
                if (c == std::string::npos)
                  break;
                pos = c + 1;
              }
            model.set_group_edges(edges);
          }
        else
          {
            AssertThrow(
              model.groups > 1,
              ExcMessage("inband_group=1 needs groups > 1: the log-uniform grid it refines"));
            model.set_group_edges(rte_coupling::group_edges_with_inband(
              model.groups, model.group_emin, model.group_emax, ib_lo, ib_hi));
          }
      }
    field        = std::make_shared<rte_coupling::MaterialField>(model);
    // a table driven model (material_table=<file>) replaces the gray model:
    // the groups, their edges and the coefficients come from the file, the
    // gray model above is only the spectral shape (Planck function of the
    // groups, in-band fractions) of the table
    const std::string table = get("material_table", "");
    if (!table.empty())
      {
        auto tm = std::make_shared<rte_coupling::TableMaterialModel>();
        tm->load(table);
        tm->set_spectral_shape(model);
        field->set_material_model(tm);
      }
    // the in-band window (eV) and the speed of light of the radiation force
    field->set_inband(ib_lo, ib_hi);
    field->set_light_speed(std::stod(get("c_light", "1")));
    // the time step of the Fleck-Cummings factor (0: off)
    field->set_time_step(std::stod(get("dt", "0")));
    if (get("bc", "vacuum") == "blackbody")
      field->set_boundary(rte_coupling::MaterialField::Boundary::blackbody);
    nphi = std::stoi(get("hist_phi", "8"));
    nmu  = std::stoi(get("hist_mu", "8"));
    // the coefficients of the solver are read from the material grid
    const auto f = field;
    optics.extinction = [f](const Point<2> &x, double, double, unsigned int) {
      return f->extinction_at({{x[0], x[1]}});
    };
    optics.source = [f](const Point<2> &x, double, double, unsigned int) {
      return f->emission_at({{x[0], x[1]}});
    };
    optics.inflow = [f](const Point<2> &x, const double phi, const double mu, const int bid) {
      return f->inflow_at({{x[0], x[1]}}, phi, mu, bid);
    };
    problem = std::make_unique<Problem<2, 2, 0>>(data, optics, prm);
    problem->set_material_field(field);
    problem->coupling_setup();
  }

  template <int dx, int ds, int dn>
  int run_problem(std::map<std::string, std::string> &arg)
  {
    Parameters prm;
    prm.mode      = arg["mode"];
    prm.test_case = arg["case"];
    prm.phase     = arg["phase"];
    prm.mesh      = arg["mesh"];
    prm.sigma     = std::stod(arg["sigma"]);
    prm.cycles    = std::stoi(arg["cycles"]);
    prm.level     = std::stoi(arg["level"]);
    prm.max_level = std::stoi(arg["max_level"]);
    prm.growth    = std::stod(arg["growth"]);
    prm.uniform   = arg["uniform"] == "1";
    prm.output    = arg["output"];
    prm.tol       = std::stod(arg["tol"]);
    prm.max_its   = std::stoi(arg["max_its"]);
    prm.walls     = arg["walls"];
    prm.fresnel   = arg["fresnel"] != "0";
    prm.omega     = std::stod(arg["omega"]);
    prm.coarse    = arg["coarse"];
    prm.coarse_tol = std::stod(arg["coarse_tol"]);
    prm.px         = std::stoi(arg["px"]);
    prm.ps         = std::stoi(arg["ps"]);
    prm.dn         = std::stoi(arg["dn"]);
    prm.pn         = std::stoi(arg["pn"]);
    prm.nnu        = std::stoi(arg["nnu"]);
    if (!arg["nu"].empty())
    {
      const std::string nu = arg["nu"];
      const auto        c  = nu.find(':');
      AssertThrow(c != std::string::npos, ExcMessage("nu=<lo>:<hi> (the frequency range)"));
      prm.nu_lo        = std::stod(nu.substr(0, c));
      prm.nu_hi        = std::stod(nu.substr(c + 1));
    }
    prm.nu_beta   = arg["nu_beta"];
    prm.nu_breaks = arg["nu_breaks"];
    prm.ec_dir    = arg["ec_dir"];
    prm.ec_meta   = arg["ec_meta"];
    prm.nu_tol    = std::stod(arg["nu_tol"]);
    prm.hp         = arg["hp"] == "1";
    prm.degrees    = arg["degrees"];
    prm.px_max     = arg["px_max"].empty() ? std::max(2u, prm.px) : std::stoi(arg["px_max"]);
    prm.ps_min     = std::stoi(arg["ps_min"]);
    prm.ps_max     = arg["ps_max"].empty() ? std::max(2u, prm.ps) : std::stoi(arg["ps_max"]);
    prm.hp_split   = arg["hp_split"];
    prm.hp_smooth  = std::stod(arg["hp_smooth"]);
    prm.hp_coarsen = std::stod(arg["hp_coarsen"]);
    prm.split_out  = arg["split_out"] == "1";
    prm.estimator   = arg["estimator"];
    prm.qoi         = arg["qoi"];
    prm.src         = arg["src"];
    prm.dwr_adjoint = arg["dwr_adjoint"];
    prm.hp_rule     = arg["hp_rule"];
    prm.est_out     = arg["est_out"] == "1";
    prm.ai_out      = arg["ai_out"] == "1";
    prm.vtk         = arg["vtk"] != "0";
    prm.ai_cmd      = arg["ai_cmd"];
    if (prm.estimator == "external")
      prm.ai_out = true;
    prm.max_dofs    = std::stod(arg["max_dofs"]);
    AssertThrow(prm.estimator == "jump" || prm.estimator == "residual" || prm.estimator == "dwr" ||
                  prm.estimator == "external",
                ExcMessage("estimator=jump|residual|dwr|external"));
    AssertThrow(prm.estimator != "external" || !prm.ai_cmd.empty(), ExcMessage("estimator=external needs ai_cmd=..."));
    AssertThrow(prm.estimator != "dwr" || !prm.qoi.empty(), ExcMessage("estimator=dwr needs qoi=..."));
    AssertThrow(prm.dwr_adjoint == "local" || prm.dwr_adjoint == "global", ExcMessage("dwr_adjoint=local|global"));
    AssertThrow(prm.hp_rule == "modal" || prm.hp_rule == "enrich" || prm.hp_rule == "enrich-goal",
                ExcMessage("hp_rule=modal|enrich|enrich-goal"));
    AssertThrow(prm.coarse == "none" || prm.coarse == "mirror", ExcMessage("unknown coarse space " + prm.coarse));
    AssertThrow(prm.px >= 1 && prm.px <= 8 && prm.ps <= 7, ExcMessage("degrees: 1 <= px <= 8, 0 <= ps <= 7"));
    AssertThrow(prm.degrees == "uniform" || prm.degrees == "random", ExcMessage("degrees=uniform|random"));
    AssertThrow(prm.hp_split == "modal" || prm.hp_split == "jump", ExcMessage("hp_split=modal|jump"));
    AssertThrow(prm.px_max >= prm.px && prm.px_max <= 8 && prm.ps_min <= prm.ps && prm.ps <= prm.ps_max &&
                  prm.ps_max <= 7,
                ExcMessage("degree bounds: px <= px_max <= 8, ps_min <= ps <= ps_max <= 7"));

    ProblemData<dx> data;
    data.sigma_s = prm.sigma;
    data.beta    = std::stod(arg["beta"]);
    // the axisymmetric geometry (r, z): axisym=1, or case=axisym-*
    const bool axisym = arg["axisym"] == "1" || prm.test_case.rfind("axisym", 0) == 0;
    AssertThrow(!axisym || dx == 2, ExcMessage("the axisymmetric geometry needs dim=2"));
    AssertThrow(!axisym || dn == 0, ExcMessage("axisym: the frequency axis (dn=1) is not implemented yet"));
    if (axisym)
      {
        AssertThrow(prm.qoi.empty(), ExcMessage("axisym: qoi=... (estimator=dwr) is not implemented yet"));
        AssertThrow(!prm.hp, ExcMessage("axisym: hp=1 is not implemented yet"));
        AssertThrow(prm.walls.empty(), ExcMessage("axisym: walls are not implemented yet"));
      }
    data.axisym = axisym;
    if (axisym)
      std::cout << "axisymmetric geometry (r, z): phi in [0, pi], mu in [-1, 1], r-weighted measures"
                << std::endl;
    if (prm.phase == "iso")
      data.phase_A = {1.0};
    else if (prm.phase == "lin") // 1 + s.s'
      data.phase_A = {1.0, 1.0};
    else if (prm.phase == "rayleigh") // 3/4 (1 + cos^2) = P_0 + P_2 / 2
      data.phase_A = {1.0, 0.0, 0.5};
    else if (prm.phase == "f2")
      data.phase_A = {1.0, 1.98398, 1.50823, 0.70075, 0.23489, 0.05133, 0.00760, 0.00048};
    else if (prm.phase.rfind("hg:", 0) == 0)
    {
      const auto         p2 = prm.phase.find(':', 3);
      const double       g  = std::stod(prm.phase.substr(3, p2 - 3));
      const unsigned int L  = std::stoi(prm.phase.substr(p2 + 1));
      data.phase_A.clear();
      for (unsigned int l = 0; l <= L; ++l)
        data.phase_A.push_back((2.0 * l + 1.0) * std::pow(g, l));
    }
    else
      AssertThrow(false, ExcMessage("unknown phase function " + prm.phase));
    // axisymmetric: mu in [-1, 1] (every l) and the mirror symmetry
    // phi -> -phi (only m >= 0)
    data.harmonics = std::make_shared<SphericalHarmonics>(data.phase_A.size() - 1,
                                                          axisym ? false : ProblemData<dx>::mu_symmetric, axisym);
    if (prm.mode == "equilibrium")
    {
      data.test_case = ProblemData<dx>::Case::equilibrium;
      data.beta      = 1.0;
      data.sigma_s   = 0.5;
      data.q_source  = 0.5;
    }
    else if (prm.mode == "linear")
    {
      data.test_case = ProblemData<dx>::Case::linear;
      data.sigma_s   = 0.0;
    }
    else if (prm.test_case == "slab")
    {
      data.test_case      = ProblemData<dx>::Case::slab;
      data.slab_reference = std::make_shared<PlaneParallelReference>(data.beta, data.sigma_s, data.phase_A);
    }
    else if (prm.test_case == "source")
    {
      // ray-effect benchmark: isotropic box source [lo, hi]^dx (src=lo:hi),
      // or several boxes with their emission densities
      // (src=x0:x1:y0:y1[:z0:z1]:Q/...), vacuum walls, exact uncollided flux
      // (rte_space_angle_common.h)
      data.test_case = ProblemData<dx>::Case::source;
      std::vector<std::vector<double>> boxes;
      {
        std::stringstream bs(arg["src"]);
        std::string       box, item;
        while (std::getline(bs, box, '/'))
        {
          boxes.emplace_back();
          std::stringstream is(box);
          while (std::getline(is, item, ':'))
            boxes.back().push_back(std::stod(item));
        }
      }
      if (boxes.size() == 1 && boxes[0].size() == 2)
      {
        data.source_lo = boxes[0][0];
        data.source_hi = boxes[0][1];
      }
      else
      {
        data.source_Q = 1.0;
        for (const auto &v : boxes)
        {
          AssertThrow(v.size() == 2 * dx + 1, ExcMessage("src=<lo>:<hi> or src=x0:x1:y0:y1" +
                                                         std::string(dx == 3 ? ":z0:z1" : "") + ":Q/..."));
          typename ProblemData<dx>::SourceBox b;
          for (int d = 0; d < dx; ++d)
          {
            b.lo[d] = v[2 * d];
            b.hi[d] = v[2 * d + 1];
            AssertThrow(0 <= b.lo[d] && b.lo[d] < b.hi[d] && b.hi[d] <= 1, ExcMessage("src: boxes in the unit square"));
          }
          b.Q = v[2 * dx];
          data.source_boxes.push_back(b);
        }
      }
    }
    Optics<dx> optics;
    AssertThrow(arg["brdf"] == "norm" || arg["brdf"] == "literal", ExcMessage("brdf=norm|literal"));
    optics.brdf_literal = arg["brdf"] == "literal";
    optics.brdf_level   = std::stoi(arg["brdf_level"]);
    // walls: "id:<s|f|d|b><value>,..." specular reflectance, Fresnel wall
    // (value = exterior index), diffuse reflectance, directionally diffuse
    // (Phong BRDF) with roughness a_b ("id:b<a_b>[:<rho_b>]", reflectance
    // rho_b = 1 by default); an id may appear more than once
    const auto parse_walls = [&](const std::string &spec) {
      std::stringstream ss(spec);
      std::string       item;
      while (std::getline(ss, item, ','))
      {
        if (item.empty())
          continue;
        const auto c = item.find(':');
        AssertThrow(c != std::string::npos && c + 2 <= item.size(), ExcMessage("bad wall " + item));
        auto &       W = optics.walls[std::stoi(item.substr(0, c))];
        const char   t = item[c + 1];
        const double v = std::stod(item.substr(c + 2));
        if (t == 's')
          W.rho_s = v;
        else if (t == 'f')
        {
          W.fresnel = true;
          W.n_ext   = v;
        }
        else if (t == 'd')
          W.rho_d = v;
        else if (t == 'b')
        {
          W.a_b         = v;
          const auto c2 = item.find(':', c + 2);
          if (c2 != std::string::npos)
            W.rho_b = std::stod(item.substr(c2 + 1));
        }
        else
          AssertThrow(false, ExcMessage("bad wall type in " + item));
      }
    };
    const std::string cs = prm.test_case;
    // the pieces of the frequency axis (the verification of the frequency
    // dependent coefficients): the bounds, the extinction and the source of
    // every piece, and the frequency boxes to verify
    struct NuPiece
    {
      double lo = 0.0, hi = 0.0;
      std::function<double(const Point<dx> &, double, double, unsigned int)> extinction;
      std::function<double(const Point<dx> &, double, double, unsigned int)> source;
    };
    std::vector<NuPiece>    nu_pieces;
    std::vector<unsigned int> nu_check;
    if (prm.mode != "solve" || cs == "searchlight" || cs == "slab" || cs == "source")
      parse_walls(prm.walls);
    else if (cs == "ec-slab")
    {
      // electron-cyclotron (synchrotron) emission in a slab between two
      // partially reflecting specular walls x = 0, 1 (ids 0, 1); mirrors on
      // y = 0, 1 make it infinite in y; B along z, so mu = cos(angle to B).
      // Table ec=<file> (lengths scaled by the slab width):
      //   nx nmu / x nodes (cell centres) / mu nodes (in [0, 1], increasing) /
      //   nx rows of beta(x_i, mu_k) / nx rows of q(x_i, mu_k)
      // beta and q are piecewise constant in x (cells of width 1/nx) and
      // piecewise linear in |mu| (constant beyond the end nodes).
      AssertThrow(dx == 2, ExcMessage("case=ec-slab needs dim=2"));
      AssertThrow(prm.estimator == "jump" && !prm.hp, ExcMessage("case=ec-slab: estimator=jump, hp=0"));
      parse_walls(prm.walls.empty() ? "0:s0.8,1:s0.8,2:s1,3:s1" : prm.walls);
      struct EcTable
      {
        unsigned int        nx = 0, nmu = 0;
        std::vector<double> mu, beta, q;
        double eval(const std::vector<double> &f, const double x, const double m) const
        {
          const unsigned int i = std::min(nx - 1, static_cast<unsigned int>(std::max(0.0, x) * nx));
          const double       a = std::abs(m);
          if (a <= mu.front())
            return f[i * nmu];
          if (a >= mu.back())
            return f[i * nmu + nmu - 1];
          const unsigned int k = std::upper_bound(mu.begin(), mu.end(), a) - mu.begin() - 1;
          const double       t = (a - mu[k]) / (mu[k + 1] - mu[k]);
          return (1 - t) * f[i * nmu + k] + t * f[i * nmu + k + 1];
        }
      };
      // the reader of a table
      const auto read_table = [](const std::string &file) {
        auto          tab = std::make_shared<EcTable>();
        std::ifstream in(file);
        AssertThrow(in, ExcMessage("case=ec-slab: cannot read the table " + file));
        in >> tab->nx >> tab->nmu;
        std::vector<double> xs(tab->nx);
        for (auto &v : xs)
          in >> v;
        tab->mu.resize(tab->nmu);
        for (auto &v : tab->mu)
          in >> v;
        tab->beta.resize(size_t(tab->nx) * tab->nmu);
        tab->q.resize(size_t(tab->nx) * tab->nmu);
        for (auto &v : tab->beta)
          in >> v;
        for (auto &v : tab->q)
          in >> v;
        AssertThrow(in, ExcMessage("case=ec-slab: incomplete table " + file));
        return tab;
      };
      // the reader of a list of numbers of the meta file (the frequencies XW
      // and the scales of the tables)
      const auto read_meta = [](const std::string &file, const std::string &key, std::vector<double> &v) {
        std::ifstream in(file);
        AssertThrow(in, ExcMessage("case=ec-slab: cannot read the meta file " + file));
        const std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string k("\"" + key + "\"");
        const size_t      p = all.find(k);
        AssertThrow(p != std::string::npos, ExcMessage("case=ec-slab: the meta file has no key " + key));
        const size_t b = all.find('[', p);
        const size_t e = all.find(']', b);
        AssertThrow(b != std::string::npos && e != std::string::npos,
                    ExcMessage("case=ec-slab: the key " + key + " is not an array"));
        std::stringstream ss(all.substr(b + 1, e - b - 1));
        std::string       item;
        v.clear();
        while (std::getline(ss, item, ','))
        {
          const size_t b0 = item.find_first_not_of(" \t\n\r");
          if (b0 == std::string::npos)
            continue;
          v.push_back(std::stod(item.substr(b0)));
        }
      };
      // the multi-frequency mode: one table per frequency box (the tables of
      // the directory), the frequencies XW of the meta file are the centres
      // of the boxes (the edges of the boxes are the geometric midpoints of
      // the neighbouring frequencies)
      {
        std::ifstream test_meta(prm.ec_meta);
        if (arg["ec"].empty() && test_meta)
        {
          std::vector<double> XW, scale;
          read_meta(prm.ec_meta, "XW", XW);
          read_meta(prm.ec_meta, "scale", scale);
          AssertThrow(XW.size() >= 2, ExcMessage("case=ec-slab: the meta file needs at least two frequencies"));
          const unsigned int nfreq = XW.size();
          const double       r     = XW[1] / XW[0];
          // the frequency axis: the boxes are log-uniform, their centres are
          // the frequencies XW (the edges are the geometric midpoints)
          prm.nnu   = nfreq;
          prm.nu_lo = XW[0] / std::sqrt(r);
          prm.nu_hi = XW[nfreq - 1] * std::sqrt(r);
          // the kinks of the coefficients: the edges of the boxes
          for (unsigned int k = 0; k + 1 < nfreq; ++k)
            optics.nu_breaks.push_back(std::sqrt(XW[k] * XW[k + 1]));
          // the tables of the directory
          std::vector<std::shared_ptr<EcTable>> tabs(nfreq);
          for (unsigned int k = 0; k < nfreq; ++k)
          {
            char name[32];
            std::snprintf(name, sizeof(name), "w%02u.txt", k);
            tabs[k] = read_table(prm.ec_dir + "/" + name);
          }
          // the table of a frequency: the interval of the kinks that
          // contains it
          const std::vector<double> nbreaks = optics.nu_breaks;
          const auto table_of = [nbreaks](const double nu) {
            // the number of the kinks below nu: the table of the frequency
            // box that contains nu (the last box has no kink above it)
            size_t k = 0;
            while (k < nbreaks.size() && nu > nbreaks[k])
              ++k;
            return k;
          };
          optics.extinction_nu = [tabs, table_of](const Point<dx> &x, double, const double mu, const double nu,
                                                   unsigned int) {
            const EcTable &t = *tabs[table_of(nu)];
            return t.eval(t.beta, x[0], mu);
          };
          optics.source_nu = [tabs, table_of](const Point<dx> &x, double, const double mu, const double nu,
                                              unsigned int) {
            const EcTable &t = *tabs[table_of(nu)];
            return t.eval(t.q, x[0], mu);
          };
          optics.inflow         = [](const Point<dx> &, double, double, int) { return 0.0; };
          optics.ec_diagnostics = true;
          optics.ec_bins        = tabs[0]->nx;
          optics.mu_breaks      = tabs[0]->mu;
          // the pieces (the boxes) for the verification against the
          // two-factor phase space (the first and the last box)
          {
            const double w = (std::log(prm.nu_hi) - std::log(prm.nu_lo)) / nfreq;
            for (unsigned int k = 0; k < nfreq; ++k)
            {
              NuPiece    pc;
              pc.lo        = std::exp(std::log(prm.nu_lo) + k * w);
              pc.hi        = std::exp(std::log(prm.nu_lo) + (k + 1) * w);
              const auto tt = tabs[k];
              pc.extinction = [tt](const Point<dx> &x, double, const double mu, unsigned int) {
                return tt->eval(tt->beta, x[0], mu);
              };
              pc.source = [tt](const Point<dx> &x, double, const double mu, unsigned int) {
                return tt->eval(tt->q, x[0], mu);
              };
              nu_pieces.push_back(pc);
            }
            nu_check.push_back(0);
            nu_check.push_back(nfreq - 1);
          }
        }
        else
        {
          AssertThrow(!arg["ec"].empty(), ExcMessage("case=ec-slab needs ec=<table file>"));
          std::ifstream test_table(arg["ec"]);
          AssertThrow(test_table, ExcMessage("case=ec-slab: cannot read the table " + arg["ec"]));
          auto tab = read_table(arg["ec"]);
          optics.extinction = [tab](const Point<dx> &x, double, const double mu, unsigned int) {
            return tab->eval(tab->beta, x[0], mu);
          };
          optics.source = [tab](const Point<dx> &x, double, const double mu, unsigned int) {
            return tab->eval(tab->q, x[0], mu);
          };
          optics.inflow         = [](const Point<dx> &, double, double, int) { return 0.0; };
          optics.ec_diagnostics = true;
          optics.ec_bins        = tab->nx;
          optics.mu_breaks      = tab->mu;
        }
      }
    }
    else if (cs == "nu-slab")
    {
      // the synthetic test of the frequency axis: the extinction depends on
      // the frequency (the values of nu_beta, one per piece of the frequency
      // axis), the source is uniform. The pieces are the frequency boxes, or
      // the intervals between the kinks of nu_breaks. The solver compares
      // the net loss of every frequency box with the two-factor phase space
      // (the same coefficients).
      AssertThrow(dx == 2, ExcMessage("case=nu-slab needs dim=2"));
      AssertThrow(prm.estimator == "jump" && !prm.hp, ExcMessage("case=nu-slab: estimator=jump, hp=0"));
      parse_walls(prm.walls.empty() ? "0:s0.8,1:s0.8,2:s1,3:s1" : prm.walls);
      // the upper bounds of the pieces: the kinks (nu_breaks) or the edges of
      // the frequency boxes
      std::vector<double> bounds;
      if (!prm.nu_breaks.empty())
      {
        std::stringstream bs(prm.nu_breaks);
        std::string       item;
        while (std::getline(bs, item, ':'))
          if (!item.empty())
            bounds.push_back(std::stod(item));
        std::sort(bounds.begin(), bounds.end());
        // the pieces are the intervals between the kinks: the last one ends
        // at the upper bound of the frequency axis
        bounds.push_back(prm.nu_hi);
      }
      else
      {
        const double w = (std::log(prm.nu_hi) - std::log(prm.nu_lo)) / prm.nnu;
        for (unsigned int k = 0; k < prm.nnu; ++k)
          bounds.push_back(std::exp(std::log(prm.nu_lo) + (k + 1) * w));
      }
      // the extinction of every piece
      std::vector<double> betas;
      {
        std::stringstream bs(prm.nu_beta);
        std::string       item;
        while (std::getline(bs, item, ':'))
          if (!item.empty())
            betas.push_back(std::stod(item));
      }
      AssertThrow(betas.size() == bounds.size(),
                  ExcMessage("case=nu-slab: nu_beta needs one value per piece of the frequency axis"));
      // the kinks of the coefficients: the interior bounds of the pieces
      for (size_t k = 0; k + 1 < bounds.size(); ++k)
        optics.nu_breaks.push_back(bounds[k]);
      // the pieces (their bounds and their extinction)
      {
        double lo = prm.nu_lo;
        for (size_t k = 0; k < bounds.size(); ++k)
        {
          NuPiece pc;
          pc.lo        = lo;
          pc.hi        = bounds[k];
          const double b = betas[k];
          pc.extinction = [b](const Point<dx> &, double, double, unsigned int) { return b; };
          pc.source     = [](const Point<dx> &, double, double, unsigned int) { return 1.0; };
          nu_pieces.push_back(pc);
          lo = bounds[k];
        }
      }
      // every frequency box is verified
      for (unsigned int k = 0; k < prm.nnu; ++k)
        nu_check.push_back(k);
      const std::vector<double> br = bounds;
      const std::vector<double> bv = betas;
      optics.extinction_nu = [br, bv](const Point<dx> &, double, double, const double nu, unsigned int) {
        size_t k = 0;
        while (k + 1 < br.size() && nu > br[k])
          ++k;
        return bv[k];
      };
      optics.source_nu     = [](const Point<dx> &, double, double, double, unsigned int) { return 1.0; };
      optics.inflow         = [](const Point<dx> &, double, double, int) { return 0.0; };
      optics.ec_diagnostics = true;
      optics.ec_bins        = 16;
    }
    else if (cs == "mirror-box")
    {
      // searchlight in a box with specular / Fresnel walls (exact solution)
      parse_walls(prm.walls.empty() ? "2:s1" : prm.walls);
      const auto walls = optics.walls;
      const auto rho   = [walls](const int w, const double c) {
        const auto it = walls.find(w);
        if (it == walls.end())
          return 0.0;
        return it->second.fresnel ? fresnel_reflectance(c, 1.0, it->second.n_ext) : it->second.rho_s;
      };
      optics.exact = [&data, rho](const Point<dx> &x, const double phi, const double mu) {
        return mirror_box_intensity<dx>(data, rho, x, dir3(phi, mu));
      };
    }
    else if (cs == "grin-searchlight" || cs == "grin-searchlight-x")
    {
      // searchlight bent by n = 1 + 0.5 y, or by n = 2 / (1 + 2 x) (index falling
      // along the beam, rays turn back): exact solution along curved rays
      parse_walls(prm.walls);
      optics.graded = true;
      if (cs == "grin-searchlight")
      {
        optics.n         = [](const Point<dx> &x, unsigned int) { return 1.0 + 0.5 * x[1]; };
        optics.grad_ln_n = [](const Point<dx> &x, unsigned int) {
          Tensor<1, dx> g;
          g[1] = 0.5 / (1.0 + 0.5 * x[1]);
          return g;
        };
      }
      else
      {
        optics.n         = [](const Point<dx> &x, unsigned int) { return 2.0 / (1.0 + 2.0 * x[0]); };
        optics.grad_ln_n = [](const Point<dx> &x, unsigned int) {
          Tensor<1, dx> g;
          g[0] = -2.0 / (1.0 + 2.0 * x[0]);
          return g;
        };
      }
      const Optics<dx> o = optics;
      optics.exact       = [&data, o](const Point<dx> &x, const double phi, const double mu) {
        return grin_searchlight_intensity<dx>(data, o, x, dir3(phi, mu), 0.02);
      };
    }
    else if (cs == "grin-layered" || cs == "grin-radial")
    {
      // square enclosures of Haque et al. (sigma T^4 = 1): layered index,
      // medium at T, cold black walls, tau_H = 1; radial index, hot black
      // left wall, cold medium, tau_H = 2. Albedo omega.
      parse_walls(prm.walls);
      const bool layered = cs == "grin-layered";
      optics.graded      = true;
      if (layered)
      {
        optics.n         = [](const Point<dx> &x, unsigned int) { return 5.0 * std::sqrt(1.0 - 0.9025 * x[0] * x[0]); };
        optics.grad_ln_n = [](const Point<dx> &x, unsigned int) {
          Tensor<1, dx> g;
          g[0] = -0.9025 * x[0] / (1.0 - 0.9025 * x[0] * x[0]);
          return g;
        };
      }
      else
      {
        optics.n = [](const Point<dx> &x, unsigned int) {
          return 5.0 * std::sqrt(1.0 - 0.4356 * (x[0] * x[0] + x[1] * x[1]));
        };
        optics.grad_ln_n = [](const Point<dx> &x, unsigned int) {
          Tensor<1, dx> g;
          const double  r2 = x[0] * x[0] + x[1] * x[1];
          g[0]             = -0.4356 * x[0] / (1.0 - 0.4356 * r2);
          g[1]             = -0.4356 * x[1] / (1.0 - 0.4356 * r2);
          return g;
        };
      }
      data.beta          = layered ? 1.0 : 2.0;
      data.sigma_s       = prm.omega * data.beta;
      const double kappa = data.beta - data.sigma_s;
      const auto   nf    = optics.n;
      optics.source      = [nf, kappa, layered](const Point<dx> &x, double, double, unsigned int m) {
        return layered ? nf(x, m) * nf(x, m) * kappa / numbers::PI : 0.0;
      };
      optics.inflow = [nf, layered](const Point<dx> &x, double, double, const int id) {
        return !layered && id == 0 ? nf(x, 0) * nf(x, 0) / numbers::PI : 0.0;
      };
      optics.flux_wall = 2;
    }
    else if (cs == "grin-slab" || cs == "grin-slab2")
    {
      // radiative equilibrium in a slab 0 < x < 1 (tau = 0.01), black walls at
      // 1000 K / 1500 K, specular walls in the other directions (plane-parallel
      // problem); slab2: two layers with their own continuous profiles
      parse_walls(prm.walls);
      for (int w = 2; w < 2 * dx; ++w)
        optics.walls[w].rho_s = 1.0;
      optics.graded = true;
      const bool two = cs == "grin-slab2";
      AssertThrow(!two || prm.mesh == "layers:2", ExcMessage("grin-slab2 needs mesh=layers:2"));
      optics.n = [two](const Point<dx> &x, const unsigned int m) {
        return two && m == 1 ? 1.8 - 0.6 * std::sin(numbers::PI * x[0]) : 1.2 + 0.6 * x[0];
      };
      optics.grad_ln_n = [two](const Point<dx> &x, const unsigned int m) {
        Tensor<1, dx> g;
        g[0] = two && m == 1 ? -0.6 * numbers::PI * std::cos(numbers::PI * x[0]) /
                                 (1.8 - 0.6 * std::sin(numbers::PI * x[0])) :
                               0.6 / (1.2 + 0.6 * x[0]);
        return g;
      };
      optics.fresnel_interfaces = prm.fresnel;
      const double kappa        = 0.01;
      data.beta                 = kappa;
      data.sigma_s              = 0.0;
      optics.kappa_reemit       = kappa;
      const auto   nf           = optics.n;
      const double sigma        = optics.stefan;
      optics.source             = [](const Point<dx> &, double, double, unsigned int) { return 0.0; };
      optics.inflow             = [nf, sigma](const Point<dx> &x, double, double, const int id) {
        const double T = id == 0 ? 1000.0 : (id == 1 ? 1500.0 : 0.0);
        return std::pow(nf(x, id == 0 ? 0 : 1), 2) * sigma * std::pow(T, 4) / numbers::PI;
      };
      optics.temperature = true;
    }
    else if (cs == "axisym-mms")
    {
      // manufactured solution of the axisymmetric equation
      //   r xi dI/dr + r mu dI/dz - eta dI/dphi + r kappa I = r q
      // I = 1 + a r + b z + c r phi + d mu lies in the discrete space
      // Q1(r) x Q1(z) x Q1(phi) x Q1(mu), and
      //   q = xi (a + c phi) + mu b - eta c + kappa I
      // is smooth (the r of dI/dphi = c r cancels the 1/r). The source and the
      // inflow are evaluated at the quadrature points of the matrix, so the
      // nodal error is round-off on any mesh.
      AssertThrow(prm.walls.empty(), ExcMessage("axisym-mms: no walls"));
      const double a = std::stod(arg["ax_a"]), b = std::stod(arg["ax_b"]), c = std::stod(arg["ax_c"]),
                   d = std::stod(arg["ax_d"]);
      const double beta = data.beta;
      data.sigma_s     = 0.0;
      optics.mms       = true;
      optics.discrete  = true;
      const auto exact = [a, b, c, d](const Point<dx> &x, const double phi, const double mu) {
        return 1.0 + a * x[0] + b * x[1] + c * x[0] * phi + d * mu;
      };
      optics.exact      = exact;
      data.exact_axisym = exact;
      optics.source     = [a, b, c, d, beta](const Point<dx> &x, const double phi, const double mu,
                                             const unsigned int) {
        const double st  = std::sqrt(std::max(0.0, 1.0 - mu * mu));
        const double xi  = st * std::cos(phi), eta = st * std::sin(phi);
        const double I   = 1.0 + a * x[0] + b * x[1] + c * x[0] * phi + d * mu;
        return xi * (a + c * phi) + mu * b - eta * c + beta * I;
      };
    }
    else if (cs == "axisym-slab")
    {
      // plane-parallel slab along the axis z in the axisymmetric geometry:
      // I = I(z, mu) is independent of r and of phi, the r-weighted equation
      // reduces to mu dI/dz + kappa I = q, the reference of the slab case
      // with mu the cosine to the axis. A check of the r-weighting and of the
      // angular term (eta dI/dphi = 0): the solution must not depend on r.
      AssertThrow(prm.walls.empty(), ExcMessage("axisym-slab: no walls"));
      data.test_case      = ProblemData<dx>::Case::slab;
      data.slab_reference = std::make_shared<PlaneParallelReference>(data.beta, data.sigma_s, data.phase_A);
      const auto ref      = data.slab_reference;
      // the reference of the error output (data.exact_intensity /
      // exact_scalar_flux are axisym-aware); optics.exact stays unset, so that
      // the scalar flux error is reported as well
      data.exact_axisym = [ref](const Point<dx> &x, double, const double mu) { return ref->intensity(x[1], mu); };
      // z = 0 (id 2): isotropic incidence; z = 1 (id 3): vacuum; the lateral
      // boundary r = 1 (id 1): the slab solution; the axis r = 0 (id 0): the
      // weight r makes the flux vanish
      optics.inflow = [ref](const Point<dx> &x, double, const double mu, const int id) {
        if (id == 2)
          return mu > 0.0 ? 1.0 : 0.0;
        if (id == 3)
          return 0.0;
        if (id == 1)
          return ref->intensity(x[1], mu);
        return 0.0;
      };
    }
    else if (cs == "mms")
    {
      // manufactured: I = (1 + a.x)(1 + 0.1 |phi| + 0.2 mu) in the discrete
      // space (cells are cut at phi = 0), graded index per material, walls
      // and Fresnel interfaces with data derived from I. With ps >= 2 the
      // angular factor gets + 0.05 phi^2 + 0.1 mu^2 + 0.03 |phi| mu (even in
      // phi: continuous across the periodic face phi = +-pi), with
      // px >= 2 the spatial one + 0.1 x^2 + 0.05 y^2 (still in the discrete
      // space on affine meshes), so that the higher-degree terms are tested.
      parse_walls(prm.walls.empty() ? (dx == 2 ? "1:s0.7,2:f1.0,3:s1" : "1:s0.7,2:f1.0,3:s1,5:s0.5") :
                                      prm.walls);
      optics.graded   = true;
      optics.mms      = true;
      optics.discrete = true;
      optics.fresnel_interfaces = prm.fresnel;
      optics.n      = [](const Point<dx> &x, const unsigned int m) {
        return m == 0 ? 1.5 + 0.3 * x[0] - 0.2 * x[1] + (dx == 3 ? 0.1 * x[dx - 1] : 0.0) :
                        2.1 + 0.2 * x[1] - (dx == 3 ? 0.1 * x[dx - 1] : 0.0);
      };
      const auto nf    = optics.n;
      optics.grad_ln_n = [nf](const Point<dx> &x, const unsigned int m) {
        Tensor<1, dx> g;
        if (m == 0)
        {
          g[0] = 0.3;
          g[1] = -0.2;
          if (dx == 3)
            g[dx - 1] = 0.1;
        }
        else
        {
          g[1] = 0.2;
          if (dx == 3)
            g[dx - 1] = -0.1;
        }
        return g / nf(x, m);
      };
      static constexpr double a[3] = {0.3, 0.2, 0.1};
      // quadratic terms only if every element has the degree for them
      const bool q_s = prm.ps >= 2 && (prm.degrees == "uniform" ? !prm.hp : prm.ps_min >= 2);
      const bool q_x = prm.px >= 2 && !prm.hp;
      optics.exact = [q_s, q_x](const Point<dx> &x, const double phi, const double mu) {
        double ax = 1.0;
        for (int d = 0; d < dx; ++d)
          ax += a[d] * x[d];
        if (q_x)
          ax += 0.1 * x[0] * x[0] + 0.05 * x[1] * x[1];
        double ang = 1.0 + 0.1 * std::abs(phi) + 0.2 * mu;
        if (q_s)
          ang += 0.05 * phi * phi + 0.1 * mu * mu + 0.03 * std::abs(phi) * mu;
        return ax * ang;
      };
      data.sigma_s     = 0.0;
      const auto gl    = optics.grad_ln_n;
      const double beta = data.beta;
      optics.source    = [gl, beta, q_s, q_x](const Point<dx> &x, const double phi, const double mu,
                                                const unsigned int m) {
        double ax = 1.0, sgrad = 0.0;
        const Tensor<1, dx> s = ProblemData<dx>::direction(phi, mu);
        for (int d = 0; d < dx; ++d)
        {
          ax += a[d] * x[d];
          sgrad += a[d] * s[d];
        }
        if (q_x)
        {
          ax += 0.1 * x[0] * x[0] + 0.05 * x[1] * x[1];
          sgrad += 0.2 * x[0] * s[0] + 0.1 * x[1] * s[1];
        }
        double ang = 1.0 + 0.1 * std::abs(phi) + 0.2 * mu;
        double dphi = 0.1 * (phi > 0 ? 1.0 : -1.0), dmu = 0.2;
        if (q_s)
        {
          ang += 0.05 * phi * phi + 0.1 * mu * mu + 0.03 * std::abs(phi) * mu;
          dphi += 0.1 * phi + 0.03 * (phi > 0 ? 1.0 : -1.0) * mu;
          dmu += 0.2 * mu + 0.03 * std::abs(phi);
        }
        const Tensor<1, dx> g = gl(x, m);
        double        vphi, vmu;
        angular_velocity(g, phi, mu, vphi, vmu);
        return sgrad * ang + ax * (vphi * dphi + vmu * dmu) + (beta - 2.0 * (g * s)) * ax * ang;
      };
    }
    else if (cs == "diffuse-box")
    {
      // beam through the left wall at phi = -pi/4 onto a diffusely reflecting
      // bottom (Wang et al. JQSRT 2023, Fig. 15)
      parse_walls(prm.walls.empty() ? "2:d1" : prm.walls);
      data.y0   = 0.5;
      data.wy   = 0.1;
      data.phi0 = -numbers::PI / 4;
      data.wphi = numbers::PI / 16;
      optics.flux_wall = 2;
    }
    else if (cs == "brdf-box")
    {
      // the beam of diffuse-box onto a directionally diffuse floor (Phong
      // BRDF, Wang et al. JQSRT 2023, Fig. 16: a_b = 0.1, 0.2, 0.3); a_b = 1 is
      // the uniformly diffuse wall of diffuse-box
      parse_walls(prm.walls.empty() ? "2:b0.2" : prm.walls);
      data.y0          = 0.5;
      data.wy          = 0.1;
      data.phi0        = -numbers::PI / 4;
      data.wphi        = numbers::PI / 16;
      optics.flux_wall = 2;
    }
    else if (cs == "brdf-eq")
    {
      // I = 1 with directionally diffuse walls (combined with specular and
      // diffuse reflection on some): emission 1 - rho_s - rho_d - albedo(s),
      // the albedo of the discrete hemisphere rule (beta = 1, sigma_s = 0.5,
      // q = 0.5)
      AssertThrow(prm.mesh == "square", ExcMessage("brdf-eq needs mesh=square"));
      parse_walls(prm.walls.empty() ?
                    (dx == 2 ? "0:b0.1,1:b0.3:0.6,1:s0.3,2:b1:0.8,3:b0.5,3:d0.2" :
                               "0:b0.1,1:b0.3:0.6,1:s0.3,2:b1:0.8,3:b0.5,3:d0.2,4:b0.2,5:b0.7:0.5") :
                    prm.walls);
      data.beta    = 1.0;
      data.sigma_s = 0.5;
      std::map<int, std::shared_ptr<const BrdfFrame>> frames;
      for (const auto &w : optics.walls)
        if (w.second.a_b > 0)
        {
          Tensor<1, 3> nn;
          nn[w.first / 2]  = (w.first & 1) ? 1.0 : -1.0;
          frames[w.first] = std::make_shared<const BrdfFrame>(make_brdf_frame(
            nn, dx == 2, optics.brdf_level, w.second.a_b, w.second.rho_b, optics.brdf_literal));
        }
      const auto walls  = optics.walls;
      const auto albedo = std::make_shared<std::map<std::tuple<int, double, double>, double>>(); // cache
      optics.source     = [](const Point<dx> &, double, double, unsigned int) { return 0.5; };
      optics.inflow     = [walls, frames, albedo](const Point<dx> &, const double phi, const double mu, const int id) {
        const auto it = walls.find(id);
        if (it == walls.end())
          return 1.0;
        double     r = it->second.rho_s + it->second.rho_d;
        const auto f = frames.find(id);
        if (f != frames.end())
        {
          const auto key = std::make_tuple(id, phi, mu);
          auto       a   = albedo->find(key);
          if (a == albedo->end())
            a = albedo->emplace(key, f->second->albedo(dir3(phi, mu))).first;
          r += a->second;
        }
        return 1.0 - r;
      };
      optics.exact    = [](const Point<dx> &, double, double) { return 1.0; };
      optics.discrete = true;
    }
    else if (cs == "parabola")
    {
      // parabolic reflector (Wang et al. JQSRT 2023, Sec. 4.2): the mirror
      // y = 1/4 + 3/4 x^2, |x| <= 1 (focal distance 1/3, focus (0, 7/12)),
      // rho_s = 1, below the top y = 1, through which a beam enters straight
      // down (phi = -pi/2, all mu; half width pi/8 in phi, about the one
      // angular cell of 36 degrees of the paper); beta = 1. The straight-sided
      // coarse cells (gmsh) make the mirror a polygon; the exact solution
      // traces rays back through the reflections on it.
      AssertThrow(dx == 2 && prm.mesh.size() > 4 && prm.mesh.substr(prm.mesh.size() - 4) == ".msh",
                  ExcMessage("case parabola: dim=2, mesh=<reflector>.msh"));
      parse_walls(prm.walls.empty() ? "4:s1" : prm.walls);
      data.phi0          = -numbers::PI / 2;
      data.wphi          = numbers::PI / 8;
      optics.inflow_dphi = data.wphi / 4;
      const double phi0 = data.phi0, wphi = data.wphi, beta = data.beta;
      const auto   g    = [phi0, wphi](const Point<dx> &, const double phi, double, const int id) {
        return id == 3 ? ProblemData<dx>::bump(phi - phi0, wphi) : 0.0;
      };
      optics.inflow = g;
      // the mirror polygon: boundary faces of the coarse mesh below y = 1
      std::vector<std::array<Point<2>, 2>> mirror;
      {
        Triangulation<dx> tria;
        std::ifstream     in(prm.mesh);
        AssertThrow(in, ExcMessage("cannot open mesh file " + prm.mesh));
        GridIn<dx> grid_in;
        grid_in.attach_triangulation(tria);
        grid_in.read_msh(in);
        for (const auto &cell : tria.active_cell_iterators())
          for (const unsigned int f : cell->face_indices())
            if (cell->at_boundary(f) && cell->face(f)->center()[1] < 1.0 - 1e-10)
            {
              std::array<Point<2>, 2> seg;
              for (unsigned int v = 0; v < 2; ++v)
                for (int d = 0; d < 2; ++d)
                  seg[v][d] = cell->face(f)->vertex(v)[d];
              mirror.push_back(seg);
            }
      }
      const double rho = optics.walls.at(4).rho_s;
      optics.exact     = [mirror, rho, beta, g](const Point<dx> &x, const double phi, const double mu) {
        Point<2> x2;
        for (int d = 0; d < 2; ++d)
          x2[d] = x[d];
        return polygon_mirror_intensity(mirror, rho, beta, x2, dir3(phi, mu),
                                        [&g](const Point<2> &xb, const double pb, const double mb) {
                                          Point<dx> y;
                                          for (int d = 0; d < 2; ++d)
                                            y[d] = xb[d];
                                          return g(y, pb, mb, 3);
                                        });
      };
      // exact G = \int I ds along y = 7/12 (through the focus; the mirror
      // is at |x| = 2/3) and x = 0
      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      {
        mkdir(prm.output.c_str(), 0755);
        std::ofstream      out(prm.output + "/parabola-exact-G.csv");
        const QGauss<1>    gm(16);
        const unsigned int np = 2048;
        out << "line,x,y,G" << std::setprecision(10) << std::endl;
        for (int line = 0; line < 2; ++line)
          for (unsigned int k = 0; k <= 200; ++k)
          {
            Point<2> x;
            x[0] = line == 0 ? -0.65 + 1.3 * k / 200.0 : 0.0;
            x[1] = line == 0 ? 7.0 / 12.0 : 0.26 + 0.74 * k / 200.0;
            double G = 0;
            for (unsigned int a = 0; a < np; ++a)
            {
              const double phi = -numbers::PI + (a + 0.5) * 2.0 * numbers::PI / np;
              for (unsigned int b = 0; b < gm.size(); ++b)
              {
                const double mu = gm.point(b)[0];
                G += 2.0 * gm.weight(b) * 2.0 * numbers::PI / np *
                     polygon_mirror_intensity(mirror, rho, beta, x, dir3(phi, mu),
                                              [&g](const Point<2> &xb, const double pb, const double mb) {
                                                Point<dx> y;
                                                for (int d = 0; d < 2; ++d)
                                                  y[d] = xb[d];
                                                return g(y, pb, mb, 3);
                                              });
              }
            }
            out << line << ',' << x[0] << ',' << x[1] << ',' << G << std::endl;
          }
      }
    }
    else if (cs == "diffuse-eq")
    {
      // I = 1 with gray diffuse (and specular) walls: emission
      // (1 - rho_d - rho_s) + rho_d / pi q + rho_s I_r, q = pi (beta = 1,
      // sigma_s = 0.5, q = 0.5)
      parse_walls(prm.walls.empty() ? (dx == 2 ? "0:d0.5,1:d0.3,2:d0.7,3:d1" : "0:d0.5,1:d0.3,2:d0.7,3:d1,4:d0.2,5:d0.9") :
                                      prm.walls);
      data.beta     = 1.0;
      data.sigma_s  = 0.5;
      const auto walls = optics.walls;
      optics.source = [](const Point<dx> &, double, double, unsigned int) { return 0.5; };
      optics.inflow = [walls](const Point<dx> &, double, double, const int id) {
        const auto it = walls.find(id);
        return it == walls.end() ? 1.0 : 1.0 - it->second.rho_d - it->second.rho_s;
      };
      optics.exact    = [](const Point<dx> &, double, double) { return 1.0; };
      optics.discrete = true;
    }
    else if (cs == "fresnel-eq")
    {
      // thermal equilibrium across Fresnel interfaces and walls: two layers of
      // constant index (mesh layers:2), kappa = beta = 1, I_b = 1/pi; Fresnel
      // walls towards an exterior blackbody (n_ext^2 I_b): I = n^2 I_b in
      // every medium exactly iff rho_k + tau_j = 1 and the radiance scales
      // with (n_k / n_j)^2
      AssertThrow(prm.mesh == "layers:2", ExcMessage("fresnel-eq needs mesh=layers:2"));
      parse_walls(prm.walls.empty() ? (dx == 2 ? "0:f1,1:f1.2,2:f1.7,3:s1" : "0:f1,1:f1.2,2:f1.7,3:s1,4:f2.5,5:s0.8") :
                                      prm.walls);
      for (auto &w : optics.walls)
        w.second.I_ext = w.second.n_ext * w.second.n_ext / numbers::PI;
      optics.fresnel_interfaces = prm.fresnel;
      optics.n = [](const Point<dx> &, const unsigned int m) { return m == 0 ? 1.5 : 2.0; };
      data.beta    = 1.0;
      data.sigma_s = 0.0;
      const auto nf = optics.n;
      optics.source = [nf](const Point<dx> &x, double, double, const unsigned int m) {
        return nf(x, m) * nf(x, m) / numbers::PI;
      };
      // gray specular walls emit (1 - rho_s) n^2 I_b; Fresnel walls get the
      // transmitted exterior radiation through their coupling
      const auto walls = optics.walls;
      optics.inflow    = [walls](const Point<dx> &x, double, double, const int id) {
        const auto   it = walls.find(id);
        const double e  = it == walls.end() ? 1.0 : (it->second.fresnel ? 0.0 : 1.0 - it->second.rho_s);
        return e * std::pow(x[0] < 0.5 ? 1.5 : 2.0, 2) / numbers::PI;
      };
      optics.exact = [](const Point<dx> &x, double, double) {
        return std::pow(x[0] < 0.5 ? 1.5 : 2.0, 2) / numbers::PI;
      };
      optics.discrete = true;
    }
    else
      AssertThrow(false, ExcMessage("unknown case " + cs));
    // the frequency axis (dn = 1): the structure of the three-factor phase
    // space; the coefficients do not depend on the frequency yet, so the
    // features that couple the frequency are disabled
    AssertThrow(prm.dn == 0 || prm.dn == 1, ExcMessage("dn=0|1"));
    if (prm.dn >= 1)
    {
      AssertThrow(data.sigma_s == 0.0, ExcMessage("dn=1: sigma=0 (no scattering yet)"));
      AssertThrow(!optics.graded, ExcMessage("dn=1: no graded index"));
      AssertThrow(!optics.n, ExcMessage("dn=1: no index (no Fresnel interface)"));
      for (const auto &w : optics.walls)
        AssertThrow(w.second.rho_d == 0.0 && w.second.a_b == 0.0,
                    ExcMessage("dn=1: no diffuse and no BRDF walls"));
      AssertThrow(prm.estimator == "jump", ExcMessage("dn=1: estimator=jump"));
      AssertThrow(!prm.hp, ExcMessage("dn=1: hp=0"));
      AssertThrow(prm.degrees == "uniform", ExcMessage("dn=1: degrees=uniform"));
      AssertThrow(prm.nnu >= 1 && prm.pn <= 8, ExcMessage("dn=1: nnu >= 1 and pn <= 8"));
      AssertThrow(prm.nu_lo > 0.0 && prm.nu_hi > prm.nu_lo, ExcMessage("dn=1: 0 < nu_lo < nu_hi"));
      AssertThrow((dx + ds + dn) * prm.level <= 62 && (dx + ds + dn) * prm.max_level <= 62,
                  ExcMessage("dn=1: D * level <= 62"));
    }
    Problem<dx, ds, dn> problem(data, optics, prm);
    problem.run();
    if constexpr (dn >= 1)
    {
      if (!nu_check.empty())
      {
        // the verification of the frequency dependent coefficients: the net
        // loss of every frequency box against the two-factor phase space
        // with the same coefficients (the pieces of the frequency axis are
        // integrated one by one)
        const double w = (std::log(prm.nu_hi) - std::log(prm.nu_lo)) / prm.nnu;
        for (const unsigned int k : nu_check)
        {
          const double lo = std::exp(std::log(prm.nu_lo) + k * w);
          const double hi = std::exp(std::log(prm.nu_lo) + (k + 1) * w);
          double       expected = 0.0;
          for (const auto &pc : nu_pieces)
          {
            if (pc.hi <= lo * (1.0 + 1e-12) || pc.lo >= hi * (1.0 - 1e-12))
              continue;
            Optics<dx> o = optics;
            o.extinction_nu = nullptr;
            o.source_nu     = nullptr;
            o.extinction    = pc.extinction;
            o.source        = pc.source;
            Parameters p = prm;
            p.dn  = 0;
            p.vtk = false;
            Problem<dx, ds, 0> r(data, o, p);
            r.run();
            expected += (pc.hi - pc.lo) * r.net_loss();
          }
          const double got = problem.nu_net_losses()[k];
          const double rel = expected != 0.0 ? std::abs(got - expected) / std::abs(expected) : std::abs(got);
          AssertThrow(rel <= prm.nu_tol,
                      ExcMessage("the net loss of the frequency box " + std::to_string(k) +
                                 " differs from the two-factor phase space: " + std::to_string(got) +
                                 " against " + std::to_string(expected)));
          if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
            std::cout << "      the frequency box " << k << ": net loss " << std::setprecision(12) << got
                      << " (the two-factor phase space: " << expected << ", the relative difference " << rel << ")"
                      << std::endl;
        }
        return 0;
      }
      // the two-factor reference: every frequency box must reproduce it (the
      // coefficients do not depend on the frequency yet)
      Parameters ref_prm    = prm;
      ref_prm.dn           = 0;
      Problem<dx, ds, 0>   ref(data, optics, ref_prm);
      ref.run();
      // after a refinement the meshes differ (the hyperforest refines the
      // frequency axis together with the space and the angle): the comparison
      // with the two-factor phase space is then only made between the
      // frequency boxes
      // the coefficients that depend on the frequency: the boxes then solve
      // different problems and are not compared with the two-factor phase
      // space
      const bool nu_dep = optics.extinction_nu || optics.source_nu || optics.inflow_nu || optics.exact_nu;
      if (!problem.refined && !nu_dep)
        for (unsigned int k = 0; k < prm.nnu; ++k)
        {
          const double r = problem.nu_rel(k);
          AssertThrow(std::abs(r - ref.I_rel) <= 1e-8 * std::max(1.0, ref.I_rel),
                      ExcMessage("the frequency box " + std::to_string(k) +
                                 " does not reproduce the two-factor phase space: " + std::to_string(r) +
                                 " against " + std::to_string(ref.I_rel)));
          AssertThrow(std::abs(problem.max_nodal_err - ref.max_nodal_err) <=
                        1e-8 * std::max(1.0, ref.max_nodal_err),
                      ExcMessage("the frequency boxes do not reproduce the two-factor nodal error"));
        }
      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
        std::cout << (problem.refined
                        ? "the frequency boxes agree with each other (the two-factor comparison needs a "
                          "uniform mesh)"
                        : "the frequency boxes reproduce the two-factor phase space (I_L2_rel " +
                              std::to_string(ref.I_rel) + ", max nodal error " +
                              std::to_string(ref.max_nodal_err) + ")")
                  << std::endl;
    }
    return 0;
  }
} // namespace PhaseSpaceRTE


int main(int argc, char **argv)
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  try
  {
    std::map<std::string, std::string> arg = {
      {"mode", "solve"},  {"case", "searchlight"}, {"phase", "iso"},   {"mesh", "square"},
      {"sigma", "0"},     {"cycles", "6"},         {"level", "2"},     {"max_level", "8"},
      {"growth", "1.0"},  {"uniform", "0"},        {"dim", "2"},       {"output", "runs"},
      {"tol", "1e-10"},   {"walls", ""},           {"fresnel", "1"},   {"omega", "0"},
      {"max_its", "500"},  {"brdf", "norm"},        {"brdf_level", "3"},  {"coarse", "none"},
      {"coarse_tol", "1e-12"}, {"beta", "1"},       {"src", "0.4375:0.5625"},
      {"px", "1"},        {"ps", "1"},             {"hp", "0"},        {"degrees", "uniform"},
      {"px_max", ""},     {"ps_min", "0"},         {"ps_max", ""},     {"hp_split", "jump"},
      {"hp_smooth", "0.5"}, {"hp_coarsen", "0.05"}, {"split_out", "0"},
      {"estimator", "jump"}, {"qoi", ""},           {"dwr_adjoint", "local"}, {"hp_rule", "modal"},
      {"est_out", "0"},   {"ai_out", "0"},     {"vtk", "1"},       {"ai_cmd", ""},
      {"max_dofs", "0"},  {"ec", ""},           {"dn", "0"},          {"pn", "0"},
      {"nnu", "1"},        {"nu", ""},            {"nu_beta", ""},      {"nu_breaks", ""},
      {"nu_tol", "1e-10"}, {"axisym", "0"},
      {"ax_a", "0.3"}, {"ax_b", "0.2"}, {"ax_c", "0.1"}, {"ax_d", "0.15"},
      {"ec_dir", "hyperforest/runs/ec_slab/tables"},
      {"ec_meta", "hyperforest/runs/ec_slab/meta.json"}};
    for (int i = 1; i < argc; ++i)
    {
      const std::string a   = argv[i];
      const auto        pos = a.find('=');
      AssertThrow(pos != std::string::npos && arg.count(a.substr(0, pos)),
                  dealii::ExcMessage("unknown argument " + a +
                                     "; usage: rte_phase_space [mode=solve|equilibrium|linear]"
                                     " [case=searchlight|slab|source|mirror-box|grin-searchlight|grin-layered|grin-radial|grin-slab|grin-slab2|mms|fresnel-eq|diffuse-box|diffuse-eq|brdf-box|brdf-eq|parabola|ec-slab]"
                                     " [sigma=0] [omega=0] [phase=iso|lin|rayleigh|f2|hg:<g>:<L>] [walls=id:<s|f|d|b>v,...] [fresnel=1]"
                                     " [brdf=norm|literal] [brdf_level=3]"
                                     " [mesh=square|layers:<N>|distorted:<f>|<file>.msh] [dim=2|3] [cycles=6]"
                                     " [level=2] [max_level=8] [growth=1] [uniform=0|1] [tol=1e-10] [max_its=500] [coarse=none|mirror]"
                                     " [coarse_tol=1e-12] [output=runs] [beta=1] [src=0.4375:0.5625]"
                                     " [px=1] [ps=1] (polynomial degrees in space / angle)"
                                     " [hp=0|1] [degrees=uniform|random] [px_max=2] [ps_min=0] [ps_max=2]"
                                     " [hp_split=jump|modal] [hp_smooth=0.5] [hp_coarsen=0.05] [split_out=0|1]"
                                     " [estimator=jump|residual|dwr] [qoi=disk:<x0>:<y0>:<r>|ring:<r0>:<w>|far|efar:<r0>:<w>]"
                                     " [dwr_adjoint=local|global] [hp_rule=modal|enrich|enrich-goal] [est_out=0|1] [ai_out=0|1] [vtk=1|0] [ai_cmd=<command>]"
                                     " [max_dofs=0] (no refinement that would exceed this many dofs)"
                                     " [ec=<file>] (case=ec-slab: emission / absorption table)"
                                     " [ec_dir=<dir>] [ec_meta=<file>] (case=ec-slab: the tables of the"
                                     " frequencies and their meta file: the multi-frequency mode)"
                                     " [dn=0|1] [pn=0] [nnu=1] [nu=<lo>:<hi>] (the frequency axis: the boxes"
                                     " are log-uniform in nu)"
                                     " [nu_beta=<v0>:<v1>:...] [nu_breaks=<b0>:<b1>:...] (case=nu-slab: the"
                                     " extinction of the frequency axis and its kinks)"
                                     " [axisym=0|1] (the axisymmetric geometry (r, z): the r-weighted equation"
                                     " r xi dI/dr + r mu dI/dz - eta dI/dphi + r kappa I = r q; case=axisym-mms"
                                     " (manufactured solution), case=axisym-slab (plane-parallel slab along z))"
                                     " [nu_tol=1e-10] (the relative tolerance of the verification of the"
                                     " frequency boxes: the net loss of the slab is a cancelling quantity)"));
      arg[a.substr(0, pos)] = a.substr(pos + 1);
    }
    const int dn = std::stoi(arg["dn"]);
    if (arg["dim"] == "3")
      {
        if (dn >= 1)
          return PhaseSpaceRTE::run_problem<3, 2, 1>(arg);
        return PhaseSpaceRTE::run_problem<3, 2, 0>(arg);
      }
    if (dn >= 1)
      return PhaseSpaceRTE::run_problem<2, 2, 1>(arg);
    return PhaseSpaceRTE::run_problem<2, 2, 0>(arg);
  }
  catch (std::exception &exc)
  {
    std::cerr << std::endl
              << "----------------------------------------------------" << std::endl
              << "Exception: " << exc.what() << std::endl
              << "----------------------------------------------------" << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  return 0;
}
