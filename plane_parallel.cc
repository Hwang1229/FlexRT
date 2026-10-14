/* ---------------------------------------------------------------------
 *
 * Copyright (C) 2009 - 2022 by the deal.II authors
 *
 * This file is part of the deal.II library.
 *
 * The deal.II library is free software; you can use it, redistribute
 * it, and/or modify it under the terms of the GNU Lesser General
 * Public License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 * The full text of the license can be found in the file LICENSE.md at
 * the top level directory of deal.II.
 *
 * ---------------------------------------------------------------------

 *
 * Author: Guido Kanschat, Texas A&M University, 2009
 *         Timo Heister, Clemson University, 2019
 */


#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/function.h>
#include <deal.II/lac/vector.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/lac/solver_richardson.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/precondition_block.h>
#include <deal.II/numerics/derivative_approximation.h>
#include <deal.II/meshworker/mesh_loop.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/numerics/fe_field_function.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/parallel.h>
#include <deal.II/base/array_view.h>

#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <limits>
#include <vector>
#include <string>
#include <boost/math/special_functions/legendre.hpp>

#include "rte_parallel_tools.h"
constexpr double PI = 3.14159265358979323846;


namespace Step12
{
  using namespace dealii;


  template <int dim>
  class InternalSource : public Function<dim>
  {
  public:
    int compflag;
    InternalSource() : compflag(1) {}
    virtual void value_list(const std::vector<Point<dim>> &points,
                            std::vector<double> &          values,
                            const unsigned int component = 0) const override;
    void set_compflag(int compute_flag){compflag = compute_flag;}
  };


  template <int dim>
  void InternalSource<dim>::value_list(const std::vector<Point<dim>> &points,
                                       std::vector<double> &          values,
                                       const unsigned int component) const
  {
    (void)component;
    AssertIndexRange(component, 1);
    AssertDimension(values.size(), points.size());
    
    double z0 = 0.4, mu0 = 0.5;
    switch (compflag)
    {
      case 1: 
      for (unsigned int i = 0; i < values.size(); ++i)
      {
        double z = points[i](0);
        double dz = points[i](0)- z0;
        double z2 = dz * dz;
        double mu = points[i](1);
        double dmu = points[i](1)- mu0;
        double mu2 = dmu * dmu;
        values[i] = 10*exp(-100.0 * (z2 + mu2));
      }
      break;

      case 2:
      for (unsigned int i = 0; i < values.size(); ++i)
      {
        double z = points[i](0);
        double mu = points[i](1);
        values[i] = (-(mu - 0.5) * (mu - 0.5) + 0.0576) * 100.0;
        double factor = -(z - 0.40625)*(z - 0.40625)*1024.0 + 1.0;
        if (values[i] < 0.0 || factor < 0.0)
          values[i] = 0.0;
      }
      break;

      case 3:
      for (unsigned int i = 0; i < values.size(); ++i)
      {
        values[i] = 1.0;
      }
      break;

      case 4:
      for (unsigned int i = 0; i < values.size(); ++i)
      {
        double z = points[i](0);
        double mu = points[i](1);
        double I = 4.0 + 4.2 * z  - 10.3 * mu;
        double sigma = 0.0, beta = 1.0;            
        double dIdz = 4.2;
        double Ib = 1.0;
        double Int = 0.0;
        values[i] = mu * dIdz + beta * I - (beta - sigma) * Ib - 0.5 * sigma * Int;
      }
      break;

    default:
      for (unsigned int i = 0; i < values.size(); ++i)
        values[i] = 0.0;
      break;
    }
  }

  template <int dim>
  class BoundaryValues : public Function<dim>
  {
  public:
    BoundaryValues() = default;
    virtual void value_list(const std::vector<Point<dim>> &points,
                            std::vector<double> &          values,
                            const unsigned int component = 0) const override;
  };

  template <int dim>
  void BoundaryValues<dim>::value_list(const std::vector<Point<dim>> &points,
                                       std::vector<double> &          values,
                                       const unsigned int component) const
  {
    (void)component;
    AssertIndexRange(component, 1);
    AssertDimension(values.size(), points.size());

    InternalSource<dim> s;
    s.set_compflag(2);
    s.value_list(points, values, component);
  }

  // Exact solution of  mu dI/dz + I = S  (beta = 1, no scattering, i.e.
  // has_phase == false) for the source of InternalSource case 2 and the
  // boundary data of BoundaryValues (which vanish at z = 0 and z = 1):
  //   S(z, mu) = s(mu) for z in [a, b], 0 otherwise,
  //   s(mu) = 100 (0.0576 - (mu - 0.5)^2)_+,  a = 0.40625 - 1/32, b = 0.40625 + 1/32.
  // Since s(mu) = 0 for mu <= 0.26, I = 0 for mu <= 0; for mu > 0
  //   I = s(mu) (1 - exp(-(z - a)/mu))                  for a <= z <= b,
  //   I = s(mu) (exp(-(z - b)/mu) - exp(-(z - a)/mu))   for z > b.
  // This allows true discretization errors without any reference solve.
  template <int dim>
  class ExactSolution : public Function<dim>
  {
  public:
    virtual double value(const Point<dim> & p,
                         const unsigned int component = 0) const override
    {
      (void)component;
      const double z  = p[0];
      const double mu = p[1];
      const double s  = 100.0 * (0.0576 - (mu - 0.5) * (mu - 0.5));
      const double a  = 0.40625 - 1.0 / 32.0;
      const double b  = 0.40625 + 1.0 / 32.0;
      if (s <= 0.0 || mu <= 0.0 || z <= a)
        return 0.0;
      if (z <= b)
        return s * (1.0 - std::exp(-(z - a) / mu));
      return s * (std::exp(-(z - b) / mu) - std::exp(-(z - a) / mu));
    }
  };

  // Expansion coefficients A_l of the F2 phase function (Kim & Lee),
  //   p(mu, mu') = sum_{l=0}^{7} A_l P_l(mu) P_l(mu'),
  // normalised such that 1/2 \int_{-1}^{1} p(mu, mu') dmu' = 1.
  const std::vector<double> &phase_coefficients()
  {
    static const std::vector<double> A = {
      1.0, 1.98398, 1.50823, 0.70075, 0.23489, 0.05133, 0.00760, 0.00048};
    return A;
  }

  // P_0(x), ..., P_{n-1}(x) by the three-term recurrence.
  void legendre_values(const double x, std::vector<double> &P)
  {
    if (P.empty())
      return;
    P[0] = 1.0;
    if (P.size() > 1)
      P[1] = x;
    for (unsigned int l = 2; l < P.size(); ++l)
      P[l] = ((2.0 * l - 1.0) * x * P[l - 1] - (l - 1.0) * P[l - 2]) / l;
  }

  // Scattering coefficient sigma_s(z) (here sigma_s = z).
  inline double scattering_coefficient(const double z)
  {
    return z;
  }

  template <int dim>
  double phase(const Point<dim> &q, const Point<dim> &qp)
  {
    Assert(dim >= 2, ExcNotImplemented());

    const std::vector<double> &factors = phase_coefficients();
    double ret = 0.0;
    for (unsigned int i = 0; i < factors.size(); ++i)
      ret += boost::math::legendre_p(i, q[1]) *
             boost::math::legendre_p(i, qp[1]) * factors[i];
    return ret;
  }

  template <int dim>
  struct ScratchData
  {
    ScratchData(const Mapping<dim> &       mapping,
                const FiniteElement<dim> & fe,
                const Quadrature<dim> &    quadrature,
                const Quadrature<dim - 1> &quadrature_face,
                const UpdateFlags          update_flags = update_values |
                                                 update_gradients |
                                                 update_quadrature_points |
                                                 update_JxW_values,
                const UpdateFlags interface_update_flags =
                  update_values | update_gradients | update_quadrature_points |
                  update_JxW_values | update_normal_vectors)
      : fe_values(mapping, fe, quadrature, update_flags)
      , fe_interface_values(mapping,
                            fe,
                            quadrature_face,
                            interface_update_flags)
    {}

    ScratchData(const ScratchData<dim> &scratch_data)
      : fe_values(scratch_data.fe_values.get_mapping(),
                  scratch_data.fe_values.get_fe(),
                  scratch_data.fe_values.get_quadrature(),
                  scratch_data.fe_values.get_update_flags())
      , fe_interface_values(scratch_data.fe_interface_values.get_mapping(),
                            scratch_data.fe_interface_values.get_fe(),
                            scratch_data.fe_interface_values.get_quadrature(),
                            scratch_data.fe_interface_values.get_update_flags())
    {}

    FEValues<dim>          fe_values;
    FEInterfaceValues<dim> fe_interface_values;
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

    template <class Iterator>
    void reinit(const Iterator &cell, unsigned int dofs_per_cell)
    {
      cell_matrix.reinit(dofs_per_cell, dofs_per_cell);
      cell_rhs.reinit(dofs_per_cell);
      local_dof_indices.resize(dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);
    }
  };

  template <int dim>
  class RTE_FAKE
  {
  public:
    RTE_FAKE();

    // M2/M3: run() now drives either the adaptive (AMR) or a uniform
    // global-refinement sequence -- selected via `use_amr` -- for the
    // same number of cycles, tagging console/CSV output with `tag` so
    // the two sequences (AMR vs. uniform, M7) can be told apart and
    // compared directly.
    void run(bool use_amr = true, const std::string &tag = "amr");

    // M4: generate a fine, uniformly refined reference solution. Intended
    // to be called on a *separate* RTE_FAKE instance, well before the
    // main adaptive run, with `n_global_refinements` chosen well beyond
    // the finest resolution reached by any AMR cycle (see main()).
    void run_uniform(const unsigned int n_global_refinements);

    // M4: register the fine-mesh reference solution (built from a second
    // RTE_FAKE instance's DoFHandler/solution via Functions::FEFieldFunction)
    // so that run() can compute a genuine L2 error at every cycle.
    void set_reference_solution(const Function<dim> *ref_function);

    // Optional: the reference solution as a DG field on a uniformly refined
    // mesh of the same coarse mesh. If set, compute_L2_error() integrates
    // exactly on nested cells (in parallel) instead of evaluating
    // reference_function point by point.
    void set_reference_solution_nested(const DoFHandler<dim> *dof_handler_ref,
                                       const Vector<double>  *solution_ref);

    // Guard against a test-cycle mesh coinciding with, or becoming as
    // fine as or finer than, the reference mesh -- in that case the
    // "error" is floating-point round-off (or worse, comparing against
    // an under-resolved "truth"), not real discretization error. Pass
    // the reference solver's h_min (via get_h_min()) here so run() can
    // flag any cycle that gets within `safety_factor` of it.
    void set_reference_h_min(double h_min_reference, double safety_factor = 2.0);

    double get_h_min() const;

    const DoFHandler<dim> &get_dof_handler() const;
    const Vector<double>  &get_solution() const;
    const Mapping<dim>    &get_mapping() const;

  private:
    void get_top_bottom_cells(const typename DoFHandler<dim>::active_cell_iterator & base_cell, 
                              std::vector< typename DoFHandler<dim>::cell_iterator > & leaf_cells);
    // All active cells whose z-interval overlaps that of cell_A (i.e. the
    // cells the scattering integral couples cell_A to).
    void get_column_cells(
      const typename DoFHandler<dim>::active_cell_iterator &cell_A,
      std::vector<typename DoFHandler<dim>::active_cell_iterator> &cells);
    void setup_column_cell_data(const bool with_column_lists);
    // block of the scattering operator coupling test cell A to trial cell B
    void scattering_block(const unsigned int  index_A,
                          const unsigned int  index_B,
                          FullMatrix<double> &cell_matrix) const;
    void phase_int(const typename DoFHandler<dim>::active_cell_iterator & cell_A);
    void setup_lowrank_scattering();
    // dst += S src, with S the scattering operator (matrix-free)
    void apply_scattering(Vector<double> &dst, const Vector<double> &src) const;
    void setup_system();
    void assemble_system();
    void solve();
    void refine_grid();
    void output_results(const unsigned int cycle) const;
    void output_csv(const unsigned int cycle) const;

    // M2: L2 error of the current `solution` against `reference_function`
    // (NaN if no reference has been registered).
    double compute_L2_error() const;

    // L2 error against ExactSolution (only meaningful for has_phase == false).
    double compute_L2_error_exact() const;

    // M2/M3: write the per-cycle (cycle, N_active, DoFs, h_min, L2 error,
    // observed rate) history to console and to
    // "convergence_table_<tag>.csv" -- this is the data that should
    // populate Table 1 of the manuscript, replacing the previous
    // formula-generated entries.
    void write_convergence_table(const std::string &tag) const;

    double tol;
    bool has_phase;
    std::string run_tag; // prefixes output file names ("amr", "uniform", ...)

    Triangulation<dim>   triangulation;
    const MappingQ1<dim> mapping;
    const FE_DGQ<dim> fe;
    const FE_DGQ<1>   fe_1d; // 1D factor of fe (FE_DGQ is a tensor product)
    DoFHandler<dim>   dof_handler;

    // Per active cell (indexed by active_cell_index()): the z-interval
    // [z0, z0 + hz] and the angular moments
    //   d(b, l) = \int_{mu-range of the cell} l_b(eta(mu)) P_l(mu) dmu
    // of the 1D Lagrange basis l_b, stored contiguously for all cells in
    // column_d (one small heap allocation per cell from many threads costs
    // several KB each with the macOS allocator).
    struct ColumnCellData
    {
      double z0, hz;
    };
    std::vector<ColumnCellData> column_cell_data;
    std::vector<double>         column_d;
    // d(b, l) of cell k is cell_d(k)[b * n_legendre + l]
    const double *cell_d(const unsigned int k) const
    {
      return &column_d[k * (fe.tensor_degree() + 1) * phase_coefficients().size()];
    }
    // active cells by active_cell_index(), and for each of them the
    // active_cell_index()es of the cells its scattering integral couples to
    std::vector<typename DoFHandler<dim>::active_cell_iterator> active_cells;
    std::vector<std::vector<unsigned int>>                    column_cells;

    // true:  the scattering operator S is applied matrix-free through the
    //        Legendre moments of the solution (apply_scattering()); only the
    //        transport operator is stored. O(N) work and memory per product.
    // false: the dense column blocks of S are assembled into system_matrix
    //        (phase_int()); O(N * N_mu) work and memory.
    // Both give the same discrete operator up to round-off.
    bool matrix_free_scattering;

    // Data for apply_scattering(): the "elementary" z-intervals between all
    // z-faces of the mesh, E_k = [z_breaks[k], z_breaks[k+1]], with p+1 Gauss
    // points each; for every cell the range of intervals it covers and its
    // 1D basis l_c evaluated at their Gauss points; for every interval the
    // cells covering it.
    std::vector<double>                    z_breaks;
    std::vector<double>                    interval_weights; // -1/2 sigma_s w
    std::vector<std::vector<unsigned int>> interval_cells;
    std::vector<unsigned int>              cell_first_interval;
    std::vector<unsigned int>              cell_lz_offset;
    std::vector<double>                    cell_lz;
    std::vector<types::global_dof_index>   cell_dofs;
    mutable std::vector<double>            cell_moments, interval_moments;

    // transport + diagonal scattering blocks (preconditioner in the
    // matrix-free case)
    SparseMatrix<double> preconditioner_matrix;

    // transport (system_matrix) + scattering (matrix-free) for the solver
    class SystemOperator
    {
    public:
      SystemOperator(const RTE_FAKE<dim> &problem)
        : problem(problem)
      {}
      void vmult(Vector<double> &dst, const Vector<double> &src) const
      {
        problem.system_matrix.vmult(dst, src);
        problem.apply_scattering(dst, src);
      }

    private:
      const RTE_FAKE<dim> &problem;
    };

    const QGauss<dim>     quadrature;
    const QGauss<dim - 1> quadrature_face;

    SparsityPattern      sparsity_pattern;
    SparseMatrix<double> system_matrix;
    Vector<double> solution;
    Vector<double> right_hand_side;

    // --- M2/M3/M4: reference-solution based error tracking ---
    const Function<dim> *reference_function; // non-owning pointer, may be null
    const DoFHandler<dim> *reference_dof_handler = nullptr; // non-owning, may be null
    const Vector<double>  *reference_solution    = nullptr;
    double reference_h_min;   // h_min of the reference mesh; <0 if unset
    double safety_factor;     // required ratio test_h_min / reference_h_min

    std::vector<unsigned int> hist_cycle;
    std::vector<unsigned int> hist_cells;
    std::vector<unsigned int> hist_dofs;
    std::vector<double>       hist_hmin;
    std::vector<double>       hist_L2;
    std::vector<double>       hist_L2_exact; // empty if has_phase
    std::vector<bool>         hist_reliable; // false => flagged, see set_reference_h_min()

    // wall-clock time per phase, printed at the end of each run
    mutable TimerOutput computing_timer;
  };

  template <int dim>
  void RTE_FAKE<dim>::get_column_cells(
    const typename DoFHandler<dim>::active_cell_iterator &cell_A,
    std::vector<typename DoFHandler<dim>::active_cell_iterator> &cells)
  {
    cells.clear();
    std::vector<typename DoFHandler<dim>::cell_iterator> leaf_cells;
    get_top_bottom_cells(cell_A, leaf_cells);

    // The walk over face neighbours in mu-direction can pass through cells
    // that are coarser than cell_A in z; their active descendants then
    // also include cells that lie outside cell_A's z-interval. Keep only
    // cells whose z-interval overlaps cell_A's with positive length.
    const double zA0 = cell_A->vertex(0)[0];
    const double zA1 = zA0 + cell_A->extent_in_direction(0);
    const double eps = 1e-10 * cell_A->extent_in_direction(0);
    const auto   overlaps = [&](const auto &cell) {
      const double z0 = cell->vertex(0)[0];
      const double z1 = z0 + cell->extent_in_direction(0);
      return std::min(zA1, z1) - std::max(zA0, z0) > eps;
    };

    for (const auto &it_leaf : leaf_cells)
    {
      if (it_leaf->has_children())
      {
        for (const auto &child :
             GridTools::get_active_child_cells<DoFHandler<dim, dim>>(it_leaf))
          if (overlaps(child))
            cells.push_back(child);
      }
      else if (overlaps(it_leaf))
        cells.push_back(it_leaf);
    }
  }

  template <int dim>
  RTE_FAKE<dim>::RTE_FAKE()
    : tol(1e-12)
    , mapping()
    , fe(2)
    , fe_1d(fe.tensor_degree())
    , dof_handler(triangulation)
    , quadrature(fe.tensor_degree() + 1)
    , quadrature_face(fe.tensor_degree() + 1)
    , reference_function(nullptr)
    , reference_h_min(-1.0)
    , safety_factor(2.0)
    , computing_timer(std::cout, TimerOutput::never, TimerOutput::wall_times)
  {
    has_phase              = false;
    matrix_free_scattering = true; // only relevant if has_phase

    // phase_int() relies on FE_DGQ<2> being the tensor product of
    // FE_DGQ<1> with lexicographic numbering: phi_{a+(p+1)b} = l_a(xi) l_b(eta).
    const unsigned int n1 = fe.tensor_degree() + 1;
    const Point<dim>   p(0.3141, 0.7182);
    for (unsigned int b = 0; b < n1; ++b)
      for (unsigned int a = 0; a < n1; ++a)
        AssertThrow(std::abs(fe.shape_value(a + n1 * b, p) -
                             fe_1d.shape_value(a, Point<1>(p[0])) *
                               fe_1d.shape_value(b, Point<1>(p[1]))) < 1e-12,
                    ExcInternalError());
  }

  template <int dim>
  void RTE_FAKE<dim>::setup_system()
  {
    TimerOutput::Scope t(computing_timer, "setup (dofs + sparsity)");
    dof_handler.distribute_dofs(fe);

    active_cells.resize(triangulation.n_active_cells());
    for (const auto &cell : dof_handler.active_cell_iterators())
      active_cells[cell->active_cell_index()] = cell;

    column_cells.clear();
    if (has_phase)
      setup_column_cell_data(/* with_column_lists = */ !matrix_free_scattering);

    // flux couplings + (assembled case only) the scattering columns
    RTETools::make_cell_block_sparsity(dof_handler, active_cells, column_cells, sparsity_pattern);

    if (has_phase && matrix_free_scattering)
    {
      setup_lowrank_scattering();
      preconditioner_matrix.reinit(sparsity_pattern);
    }

    system_matrix.reinit(sparsity_pattern);
    solution.reinit(dof_handler.n_dofs());
    right_hand_side.reinit(dof_handler.n_dofs());
  }

  template <int dim>
  void RTE_FAKE<dim>::assemble_system()
  {
    using Iterator = typename DoFHandler<dim>::active_cell_iterator;
    BoundaryValues<dim> boundary_function;
    InternalSource<dim> source_function;
    // (set here, not inside cell_worker, which runs on several threads)
    source_function.set_compflag(2);

    const auto cell_worker = [&](const Iterator &  cell,
                                 ScratchData<dim> &scratch_data,
                                 CopyData &        copy_data) {
      const unsigned int n_dofs = scratch_data.fe_values.get_fe().n_dofs_per_cell();
      copy_data.reinit(cell, n_dofs);
      scratch_data.fe_values.reinit(cell);

      const auto &q_points = scratch_data.fe_values.get_quadrature_points();
      const FEValues<dim> &fe_v = scratch_data.fe_values;
      const std::vector<double> &JxW = fe_v.get_JxW_values();

      std::vector<double> s(q_points.size());
      source_function.value_list(q_points, s);

      for (unsigned int point = 0; point < fe_v.n_quadrature_points; ++point)
      {
        const double beta = 1.0;
        const double sigma_s = q_points[point][0];
        double mu = q_points[point][1];
        
        for (unsigned int i = 0; i < n_dofs; ++i)
        {
          copy_data.cell_rhs(i) += fe_v.shape_value(i, point) * s[point] * JxW[point];
          
          for (unsigned int j = 0; j < n_dofs; ++j)
          {
            copy_data.cell_matrix(i, j) +=
              (mu * fe_v.shape_value(i, point) * fe_v.shape_grad(j, point)[0]
               + beta * fe_v.shape_value(i, point) * fe_v.shape_value(j, point))
              * JxW[point];
          }
        }
      }
    };

    const auto boundary_worker = [&](const Iterator &    cell,
                                     const unsigned int &face_no,
                                     ScratchData<dim> &  scratch_data,
                                     CopyData &          copy_data) {
      scratch_data.fe_interface_values.reinit(cell, face_no);
      if (face_no > 2)
        return;
        
      const FEFaceValuesBase<dim> &fe_face =
        scratch_data.fe_interface_values.get_fe_face_values(0);

      const auto &q_points = fe_face.get_quadrature_points();
      const unsigned int n_facet_dofs = fe_face.get_fe().n_dofs_per_cell();
      const std::vector<double> &JxW = fe_face.get_JxW_values();
      const std::vector<Tensor<1, dim>> &normals = fe_face.get_normal_vectors();

      std::vector<double> g(q_points.size());
      boundary_function.value_list(q_points, g);

      for (unsigned int point = 0; point < q_points.size(); ++point)
      {
        double s = q_points[point][1];
        double n = normals[point][0];
        const double s_dot_n = s * n;

        if (s_dot_n < -tol)
        {
          for (unsigned int i = 0; i < n_facet_dofs; ++i)
          {
            copy_data.cell_rhs(i) += -fe_face.shape_value(i, point) * g[point] 
                                     * s_dot_n * JxW[point];
            for (unsigned int j = 0; j < n_facet_dofs; ++j)
              copy_data.cell_matrix(i, j) += -fe_face.shape_value(i, point)
                                             * fe_face.shape_value(j, point)
                                             * s_dot_n * JxW[point];
          }
        }
      }
    };

    const auto face_worker = [&](const Iterator &    cell,
                                 const unsigned int &f,
                                 const unsigned int &sf,
                                 const Iterator &    ncell,
                                 const unsigned int &nf,
                                 const unsigned int &nsf,
                                 ScratchData<dim> &  scratch_data,
                                 CopyData &          copy_data) {
      if (f > 2)
        return;
        
      FEInterfaceValues<dim> &fe_iv = scratch_data.fe_interface_values;
      fe_iv.reinit(cell, f, sf, ncell, nf, nsf);
      const auto &q_points = fe_iv.get_quadrature_points();

      copy_data.face_data.emplace_back();
      CopyDataFace &copy_data_face = copy_data.face_data.back();

      const unsigned int n_dofs = fe_iv.n_current_interface_dofs();
      copy_data_face.joint_dof_indices = fe_iv.get_interface_dof_indices();
      copy_data_face.cell_matrix.reinit(n_dofs, n_dofs);

      const std::vector<double> &JxW = fe_iv.get_JxW_values();
      const std::vector<Tensor<1, dim>> &normals = fe_iv.get_normal_vectors();

      for (unsigned int qpoint = 0; qpoint < q_points.size(); ++qpoint)
      {
        double s = q_points[qpoint][1];
        double n = normals[qpoint][0];
        const double s_dot_n = s * n;
        
        for (unsigned int i = 0; i < n_dofs; ++i)
        {
          for (unsigned int j = 0; j < n_dofs; ++j)
          {
            copy_data_face.cell_matrix(i, j) +=
              -fe_iv.shape_value(s_dot_n < -tol, i, qpoint)
              * fe_iv.jump_in_shape_values(j, qpoint)
              * s_dot_n * JxW[qpoint];
          }
        }
      }
    };

    const AffineConstraints<double> constraints;

    const auto copier = [&](const CopyData &c) {
      constraints.distribute_local_to_global(c.cell_matrix,
                                             c.cell_rhs,
                                             c.local_dof_indices,
                                             system_matrix,
                                             right_hand_side);

      for (auto &cdf : c.face_data)
      {
        constraints.distribute_local_to_global(cdf.cell_matrix,
                                               cdf.joint_dof_indices,
                                               system_matrix);
      }
    };

    ScratchData<dim> scratch_data(mapping, fe, quadrature, quadrature_face);
    CopyData         copy_data;

    {
    TimerOutput::Scope t(computing_timer, "assemble transport");
    MeshWorker::mesh_loop(dof_handler.begin_active(),
                          dof_handler.end(),
                          cell_worker,
                          copier,
                          scratch_data,
                          copy_data,
                          MeshWorker::assemble_own_cells |
                            MeshWorker::assemble_boundary_faces |
                            MeshWorker::assemble_own_interior_faces_once,
                          boundary_worker,
                          face_worker);
    }

    if (has_phase)
    {
      TimerOutput::Scope t(computing_timer, "assemble scattering");
      if (matrix_free_scattering)
      {
        // S is applied matrix-free; only its diagonal (cell-local) blocks
        // go into the preconditioner matrix.
        preconditioner_matrix.copy_from(system_matrix);
        parallel::apply_to_subranges(
          0u,
          static_cast<unsigned int>(active_cells.size()),
          [this](const unsigned int begin, const unsigned int end) {
            const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
            FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
            std::vector<types::global_dof_index> dofs(dofs_per_cell);
            for (unsigned int k = begin; k < end; ++k)
            {
              scattering_block(k, k, cell_matrix);
              active_cells[k]->get_dof_indices(dofs);
              preconditioner_matrix.add(dofs, dofs, cell_matrix);
            }
          },
          64);
      }
      else
        // Each call only adds to the rows of cell_A, so different cells can
        // be processed concurrently without locking.
        parallel::apply_to_subranges(
          0u,
          static_cast<unsigned int>(active_cells.size()),
          [this](const unsigned int begin, const unsigned int end) {
            for (unsigned int k = begin; k < end; ++k)
              this->phase_int(active_cells[k]);
          },
          16);
    }
  }
  
  template <int dim>
  void RTE_FAKE<dim>::setup_column_cell_data(const bool with_column_lists)
  {
    Assert(dim == 2, ExcNotImplemented());
    const unsigned int          n1  = fe.tensor_degree() + 1;
    const std::vector<double> &A_l = phase_coefficients();
    // l_b(eta) P_l(mu) is a polynomial of degree p + (L-1) in mu, so this
    // Gauss rule integrates the angular moments exactly.
    const QGauss<1> quad_mu((fe.tensor_degree() + A_l.size()) / 2 + 1);

    const unsigned int n_cells = triangulation.n_active_cells();
    column_cell_data.resize(n_cells);
    column_d.assign(n_cells * n1 * A_l.size(), 0.0);
    column_cells.clear();
    if (with_column_lists)
      column_cells.resize(n_cells);

    parallel::apply_to_subranges(
      0u,
      n_cells,
      [&](const unsigned int begin, const unsigned int end) {
    std::vector<double> P(A_l.size());
    std::vector<typename DoFHandler<dim>::active_cell_iterator> cells;
    for (unsigned int k = begin; k < end; ++k)
    {
      const auto &cell = active_cells[k];
      if (with_column_lists)
      {
        get_column_cells(cell, cells);
        for (const auto &c : cells)
          column_cells[k].push_back(c->active_cell_index());
      }

      ColumnCellData &data = column_cell_data[k];
      data.z0              = cell->vertex(0)[0];
      data.hz              = cell->extent_in_direction(0);
      const double m0      = cell->vertex(0)[1];
      const double hm      = cell->extent_in_direction(1);
      Assert(std::abs(cell->vertex(3)[0] - (data.z0 + data.hz)) < 1e-12 &&
               std::abs(cell->vertex(3)[1] - (m0 + hm)) < 1e-12,
             ExcMessage("phase_int() requires axis-parallel rectangular cells"));

      double *d = &column_d[k * n1 * A_l.size()];
      for (unsigned int q = 0; q < quad_mu.size(); ++q)
      {
        const double eta = quad_mu.point(q)[0];
        legendre_values(m0 + hm * eta, P);
        for (unsigned int b = 0; b < n1; ++b)
        {
          const double lb = fe_1d.shape_value(b, Point<1>(eta)) * hm * quad_mu.weight(q);
          for (unsigned int l = 0; l < A_l.size(); ++l)
            d[b * A_l.size() + l] += lb * P[l];
        }
      }
    }
      },
      32);
  }

  // Assembles the in-scattering contribution for one test cell (cell_A):
  //   -1/2 \int sigma_s(z) \int\int p(mu, mu') I(z, mu') phi_i(z, mu) dmu' dmu dz
  // (moved to the left-hand side, hence the minus sign). It couples cell_A
  // to every cell_B whose z-interval overlaps cell_A's.
  //
  // In plane-parallel geometry the 2D mesh encodes:
  //   x-coordinate: spatial position z (also used as sigma_s(z) = z)
  //   y-coordinate: direction cosine mu in [-1, 1]
  //
  // Bugs fixed compared to the previous version:
  //  * the local matrix was added to system_matrix inside the loop over the
  //    quadrature points of cell_A, i.e. the k-th quadrature point's
  //    contribution was added (n_q - k) times;
  //  * the z-integral used cell_A's quadrature points with an indicator of
  //    cell_B's z-range, which is wrong under adaptive refinement when
  //    cell_B is finer in z than cell_A (cell_B may contain zero or one
  //    quadrature point of cell_A). It is now taken over the overlap
  //    [max(zA0,zB0), min(zA1,zB1)] of the two z-intervals;
  //  * the 2-point Gauss rule in mu/mu' under-integrated the degree-7
  //    phase function; the angular integrals are now exact;
  //  * (plane_parallel.cc only) the angular line through cell_B was
  //    projected from eta = -1 to eta = 1, but the deal.II reference cell
  //    is [0,1]^2: half of the points lay outside the cell (polynomial
  //    extrapolation) and the weights summed to 2 instead of 1.
  //
  // Since all cells are axis-parallel rectangles, FE_DGQ is a tensor
  // product (phi_{a+(p+1)b}(z, mu) = l_a(z) l_b(mu)) and the phase function
  // is degenerate, p(mu, mu') = sum_l A_l P_l(mu) P_l(mu'), the block
  // factorises:  M_{(a,b),(c,e)} = Z(a,c) K(b,e)  with
  //   Z(a,c) = -1/2 \int_{overlap} sigma_s(z) l_a^A(z) l_c^B(z) dz,
  //   K(b,e) = sum_l A_l d_A(b,l) d_B(e,l).
  template <int dim>
  void RTE_FAKE<dim>::scattering_block(const unsigned int  index_A,
                                       const unsigned int  index_B,
                                       FullMatrix<double> &cell_matrix) const
  {
    const unsigned int          n1  = fe.tensor_degree() + 1;
    const std::vector<double> &A_l = phase_coefficients();
    // sigma_s(z) l_a(z) l_c(z) has degree 2p+1: p+1 Gauss points are exact.
    const QGauss<1> quad_z(n1);

    const ColumnCellData &data_A = column_cell_data[index_A];
    const ColumnCellData &data_B = column_cell_data[index_B];
    const double z_lo = std::max(data_A.z0, data_B.z0);
    const double z_hi = std::min(data_A.z0 + data_A.hz, data_B.z0 + data_B.hz);

    FullMatrix<double> Z(n1, n1), K(n1, n1);
    for (unsigned int q = 0; q < quad_z.size(); ++q)
    {
      const double z = z_lo + (z_hi - z_lo) * quad_z.point(q)[0];
      const double w = -0.5 * scattering_coefficient(z) * (z_hi - z_lo) * quad_z.weight(q);
      const Point<1> xi_A((z - data_A.z0) / data_A.hz);
      const Point<1> xi_B((z - data_B.z0) / data_B.hz);
      for (unsigned int a = 0; a < n1; ++a)
      {
        const double la = w * fe_1d.shape_value(a, xi_A);
        for (unsigned int c = 0; c < n1; ++c)
          Z(a, c) += la * fe_1d.shape_value(c, xi_B);
      }
    }

    const double *d_A = cell_d(index_A), *d_B = cell_d(index_B);
    const unsigned int L = A_l.size();
    for (unsigned int b = 0; b < n1; ++b)
      for (unsigned int e = 0; e < n1; ++e)
        for (unsigned int l = 0; l < L; ++l)
          K(b, e) += A_l[l] * d_A[b * L + l] * d_B[e * L + l];

    // Row = cell_A's dofs (test functions), column = cell_B's dofs (trial).
    for (unsigned int b = 0; b < n1; ++b)
      for (unsigned int a = 0; a < n1; ++a)
        for (unsigned int e = 0; e < n1; ++e)
          for (unsigned int c = 0; c < n1; ++c)
            cell_matrix(a + n1 * b, c + n1 * e) = Z(a, c) * K(b, e);
  }

  template <int dim>
  void RTE_FAKE<dim>::phase_int(const typename DoFHandler<dim>::active_cell_iterator & cell_A)
  {
    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
    std::vector<types::global_dof_index> local_dof_indices_A(dofs_per_cell);
    std::vector<types::global_dof_index> local_dof_indices_B(dofs_per_cell);
    cell_A->get_dof_indices(local_dof_indices_A);

    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    for (const unsigned int index_B : column_cells[cell_A->active_cell_index()])
    {
      scattering_block(cell_A->active_cell_index(), index_B, cell_matrix);
      active_cells[index_B]->get_dof_indices(local_dof_indices_B);
      system_matrix.add(local_dof_indices_A, local_dof_indices_B, cell_matrix);
    }
  }

  // Matrix-free scattering operator. With m_B(c, l) = sum_e d_B(e, l) u_B(c + n1 e)
  // (the Legendre moments of u on cell B, still as a polynomial in z),
  //   (S u)_{A,(a,b)} = sum_l A_l d_A(b, l) y_A(a, l),
  //   y_A(a, l)       = -1/2 \int_{A_z} sigma_s(z) l_a^A(z) Phi_l(z) dz,
  //   Phi_l(z)        = \int P_l(mu) u(z, mu) dmu = sum_{B covering z} sum_c l_c^B(z) m_B(c, l).
  // Phi_l is a polynomial on every elementary interval E_k, so p+1 Gauss
  // points per interval integrate exactly -- the result equals the product
  // with the assembled blocks of phase_int() up to round-off.
  template <int dim>
  void RTE_FAKE<dim>::setup_lowrank_scattering()
  {
    const unsigned int n1            = fe.tensor_degree() + 1;
    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
    const unsigned int n_cells       = active_cells.size();
    const QGauss<1>    quad_z(n1);
    const unsigned int nq = quad_z.size();

    z_breaks.clear();
    for (const auto &data : column_cell_data)
    {
      z_breaks.push_back(data.z0);
      z_breaks.push_back(data.z0 + data.hz);
    }
    std::sort(z_breaks.begin(), z_breaks.end());
    const double eps = 1e-12 * (z_breaks.back() - z_breaks.front());
    z_breaks.erase(std::unique(z_breaks.begin(),
                               z_breaks.end(),
                               [eps](const double a, const double b) { return b - a < eps; }),
                   z_breaks.end());
    const unsigned int n_intervals = z_breaks.size() - 1;
    const auto find_break = [&](const double z) -> unsigned int {
      return std::lower_bound(z_breaks.begin(), z_breaks.end(), z - eps) - z_breaks.begin();
    };

    interval_weights.resize(n_intervals * nq);
    std::vector<double> interval_points(n_intervals * nq);
    for (unsigned int i = 0; i < n_intervals; ++i)
      for (unsigned int q = 0; q < nq; ++q)
      {
        const double h = z_breaks[i + 1] - z_breaks[i];
        const double z = z_breaks[i] + h * quad_z.point(q)[0];
        interval_points[i * nq + q]  = z;
        interval_weights[i * nq + q] = -0.5 * scattering_coefficient(z) * h * quad_z.weight(q);
      }

    interval_cells.assign(n_intervals, {});
    cell_first_interval.resize(n_cells);
    cell_lz_offset.assign(n_cells + 1, 0);
    for (unsigned int k = 0; k < n_cells; ++k)
    {
      const unsigned int first = find_break(column_cell_data[k].z0);
      const unsigned int last  = find_break(column_cell_data[k].z0 + column_cell_data[k].hz);
      cell_first_interval[k]   = first;
      cell_lz_offset[k + 1]    = cell_lz_offset[k] + (last - first) * nq * n1;
      for (unsigned int i = first; i < last; ++i)
        interval_cells[i].push_back(k);
    }

    cell_lz.resize(cell_lz_offset[n_cells]);
    cell_dofs.resize(n_cells * dofs_per_cell);
    parallel::apply_to_subranges(
      0u,
      n_cells,
      [&](const unsigned int begin, const unsigned int end) {
        std::vector<types::global_dof_index> dofs(dofs_per_cell);
        for (unsigned int k = begin; k < end; ++k)
        {
          const ColumnCellData &data = column_cell_data[k];
          const unsigned int    n_i  = (cell_lz_offset[k + 1] - cell_lz_offset[k]) / (nq * n1);
          for (unsigned int i = 0; i < n_i; ++i)
            for (unsigned int q = 0; q < nq; ++q)
            {
              const double z = interval_points[(cell_first_interval[k] + i) * nq + q];
              for (unsigned int c = 0; c < n1; ++c)
                cell_lz[cell_lz_offset[k] + (i * nq + q) * n1 + c] =
                  fe_1d.shape_value(c, Point<1>((z - data.z0) / data.hz));
            }
          active_cells[k]->get_dof_indices(dofs);
          std::copy(dofs.begin(), dofs.end(), cell_dofs.begin() + k * dofs_per_cell);
        }
      },
      64);
  }

  template <int dim>
  void RTE_FAKE<dim>::apply_scattering(Vector<double> &dst, const Vector<double> &src) const
  {
    const unsigned int          n1            = fe.tensor_degree() + 1;
    const unsigned int          dofs_per_cell = fe.n_dofs_per_cell();
    const std::vector<double> &A_l           = phase_coefficients();
    const unsigned int          L             = A_l.size();
    const unsigned int          nq            = n1;
    const unsigned int          n_cells       = active_cells.size();
    const unsigned int          n_intervals   = interval_cells.size();

    // 1. angular moments per cell: m_B(c, l)
    cell_moments.resize(n_cells * n1 * L);
    parallel::apply_to_subranges(
      0u,
      n_cells,
      [&](const unsigned int begin, const unsigned int end) {
        for (unsigned int k = begin; k < end; ++k)
        {
          const double                  *d    = cell_d(k);
          const types::global_dof_index *dofs = &cell_dofs[k * dofs_per_cell];
          for (unsigned int c = 0; c < n1; ++c)
            for (unsigned int l = 0; l < L; ++l)
            {
              double m = 0;
              for (unsigned int e = 0; e < n1; ++e)
                m += d[e * L + l] * src(dofs[c + n1 * e]);
              cell_moments[(k * n1 + c) * L + l] = m;
            }
        }
      },
      256);

    // 2. Phi_l at the Gauss points of each elementary interval
    interval_moments.assign(n_intervals * nq * L, 0.0);
    parallel::apply_to_subranges(
      0u,
      n_intervals,
      [&](const unsigned int begin, const unsigned int end) {
        for (unsigned int i = begin; i < end; ++i)
          for (const unsigned int k : interval_cells[i])
          {
            const double *lz =
              &cell_lz[cell_lz_offset[k] + (i - cell_first_interval[k]) * nq * n1];
            for (unsigned int q = 0; q < nq; ++q)
              for (unsigned int c = 0; c < n1; ++c)
              {
                const double  v   = lz[q * n1 + c];
                const double *m   = &cell_moments[(k * n1 + c) * L];
                double       *phi = &interval_moments[(i * nq + q) * L];
                for (unsigned int l = 0; l < L; ++l)
                  phi[l] += v * m[l];
              }
          }
      },
      1);

    // 3. test with every cell's basis functions; each cell only writes its
    //    own entries of dst
    parallel::apply_to_subranges(
      0u,
      n_cells,
      [&](const unsigned int begin, const unsigned int end) {
        std::vector<double> y(n1 * L);
        for (unsigned int k = begin; k < end; ++k)
        {
          std::fill(y.begin(), y.end(), 0.0);
          const unsigned int n_i = (cell_lz_offset[k + 1] - cell_lz_offset[k]) / (nq * n1);
          for (unsigned int ii = 0; ii < n_i; ++ii)
          {
            const unsigned int i  = cell_first_interval[k] + ii;
            const double      *lz = &cell_lz[cell_lz_offset[k] + ii * nq * n1];
            for (unsigned int q = 0; q < nq; ++q)
            {
              const double *phi = &interval_moments[(i * nq + q) * L];
              for (unsigned int a = 0; a < n1; ++a)
              {
                const double la = interval_weights[i * nq + q] * lz[q * n1 + a];
                for (unsigned int l = 0; l < L; ++l)
                  y[a * L + l] += la * phi[l];
              }
            }
          }
          const double                  *d    = cell_d(k);
          const types::global_dof_index *dofs = &cell_dofs[k * dofs_per_cell];
          for (unsigned int b = 0; b < n1; ++b)
            for (unsigned int a = 0; a < n1; ++a)
            {
              double v = 0;
              for (unsigned int l = 0; l < L; ++l)
                v += A_l[l] * d[b * L + l] * y[a * L + l];
              dst(dofs[a + n1 * b]) += v;
            }
        }
      },
      256);
  }

  template <int dim>
  void RTE_FAKE<dim>::get_top_bottom_cells(
    const typename DoFHandler<dim>::active_cell_iterator & base_cell, 
    std::vector< typename DoFHandler<dim>::cell_iterator > & leaf_cells)
  {
    leaf_cells.clear();
    leaf_cells.push_back(base_cell);
  
    // Collect cells in direction 2 (e.g., top)
    bool found_cell = true;
    while (found_cell)
    {
      if (!leaf_cells.back()->at_boundary(2))
        leaf_cells.push_back(leaf_cells.back()->neighbor(2));
      else
        found_cell = false;
    }
  
    // Collect cells in direction 3 (e.g., bottom)
    if (!base_cell->at_boundary(3))
    {
      // Start a temporary vector from base_cell going in direction 3
      std::vector< typename DoFHandler<dim>::cell_iterator > bottom_cells;
      bottom_cells.push_back(base_cell->neighbor(3));
    
      found_cell = true;
      while (found_cell)
      {
        if (!bottom_cells.back()->at_boundary(3))
          bottom_cells.push_back(bottom_cells.back()->neighbor(3));
        else
          found_cell = false;
      }
    
      // Append bottom cells to leaf_cells (in reverse order to maintain proper ordering)
      leaf_cells.insert(leaf_cells.end(), bottom_cells.begin(), bottom_cells.end());
    }
  }

  template <int dim>
  void RTE_FAKE<dim>::solve()
  {
    TimerOutput::Scope t(computing_timer, "solve");
    SolverControl solver_control(1000, 1e-12);
    SolverGMRES<Vector<double>> solver(solver_control);

    // Preconditioner: the matrix holding transport + cell-local scattering
    // (all of the operator except the off-diagonal scattering blocks).
    // Upwind DG transport is block-triangular in flow order, so it is
    // inverted exactly by a transport sweep, processed in parallel
    // wavefronts. If dense scattering blocks were assembled into the matrix
    // (matrix_free_scattering == false) it is not sweepable; fall back to
    // block SSOR.
    const bool use_mf = has_phase && matrix_free_scattering;
    const SparseMatrix<double> &P = use_mf ? preconditioner_matrix : system_matrix;
    RTETools::TransportSweepPreconditioner sweep;
    std::string                             preconditioner_name;
    if (sweep.initialize(P, fe.n_dofs_per_cell()))
    {
      preconditioner_name = "transport sweep, " + std::to_string(sweep.n_levels()) + " wavefronts";
      if (use_mf)
        solver.solve(SystemOperator(*this), solution, right_hand_side, sweep);
      else
        solver.solve(system_matrix, solution, right_hand_side, sweep);
    }
    else
    {
      preconditioner_name = "block SSOR";
      PreconditionBlockSSOR<SparseMatrix<double>> preconditioner;
      preconditioner.initialize(P, fe.n_dofs_per_cell());
      if (use_mf)
        solver.solve(SystemOperator(*this), solution, right_hand_side, preconditioner);
      else
        solver.solve(system_matrix, solution, right_hand_side, preconditioner);
    }

    std::cout << "  Solver converged in " << solver_control.last_step()
              << " iterations (" << preconditioner_name << ")." << std::endl;
  }

  template <int dim>
  void RTE_FAKE<dim>::refine_grid()
  {
    TimerOutput::Scope t(computing_timer, "refine");
    // Gradient-recovery error indicator eta_K (Section 4.2.2 of the
    // manuscript): the DerivativeApproximation gradient is scaled by
    // h_K^(1 + d/2) so the indicator is dimensionally consistent and
    // does not artificially favor large cells.
    Vector<float> gradient_indicator(triangulation.n_active_cells());

    DerivativeApproximation::approximate_gradient(mapping,
                                                  dof_handler,
                                                  solution,
                                                  gradient_indicator);

    unsigned int cell_no = 0;
    for (const auto &cell : dof_handler.active_cell_iterators())
      gradient_indicator(cell_no++) *= std::pow(cell->diameter(), 1 + 1.0 * dim / 2);

    // M9: despite the deal.II function name "fixed_number", the 0.3/0.1
    // arguments below are *fractions* of the current active-cell count,
    // so this implements the fixed-fraction (bulk) marking strategy
    // described in Section 4.2.3 of the manuscript: the top alpha_r=30%
    // of cells (by eta_K) are flagged for refinement, and the bottom
    // alpha_c=10% are flagged as coarsening candidates, at every cycle
    // regardless of N_act. The manuscript text should say
    // "fixed-fraction (bulk) marking strategy", not "fixed-number".
    GridRefinement::refine_and_coarsen_fixed_number(triangulation,
                                                    gradient_indicator,
                                                    0.3,
                                                    0.1);

    triangulation.execute_coarsening_and_refinement();
  }

  // ---------------------------------------------------------------------
  // M2/M4: fine-mesh reference solution and per-cycle L2 error tracking
  // ---------------------------------------------------------------------

  template <int dim>
  void RTE_FAKE<dim>::set_reference_solution(const Function<dim> *ref_function)
  {
    reference_function = ref_function;
  }

  template <int dim>
  void RTE_FAKE<dim>::set_reference_solution_nested(const DoFHandler<dim> *dof_handler_ref,
                                                    const Vector<double>  *solution_ref)
  {
    reference_dof_handler = dof_handler_ref;
    reference_solution    = solution_ref;
  }

  template <int dim>
  void RTE_FAKE<dim>::set_reference_h_min(double h_min_reference,
                                          double safety_factor_in)
  {
    reference_h_min = h_min_reference;
    safety_factor   = safety_factor_in;
  }

  template <int dim>
  double RTE_FAKE<dim>::get_h_min() const
  {
    return GridTools::minimal_cell_diameter(triangulation);
  }

  template <int dim>
  const DoFHandler<dim> &RTE_FAKE<dim>::get_dof_handler() const
  {
    return dof_handler;
  }

  template <int dim>
  const Vector<double> &RTE_FAKE<dim>::get_solution() const
  {
    return solution;
  }

  template <int dim>
  const Mapping<dim> &RTE_FAKE<dim>::get_mapping() const
  {
    return mapping;
  }

  // M4: builds a fine, globally (uniformly) refined mesh and solves the
  // same governing equation and boundary conditions on it via the
  // identical DG discretization, exactly as described in the reference-
  // solution paragraph added to Section 5.1 of the manuscript. Intended
  // to be called once, on a dedicated RTE_FAKE instance, with
  // n_global_refinements chosen well beyond the resolution reached by
  // any adaptive cycle in the main run (see main()).
  template <int dim>
  void RTE_FAKE<dim>::run_uniform(const unsigned int n_global_refinements)
  {
    Point<dim> p1(0, -1), p2(1, 1);
    GridGenerator::hyper_rectangle(triangulation, p1, p2);
    triangulation.refine_global(n_global_refinements);

    std::cout << "[reference] Number of active cells: "
              << triangulation.n_active_cells() << std::endl;

    setup_system();

    std::cout << "[reference] Number of degrees of freedom: "
              << dof_handler.n_dofs() << std::endl;

    assemble_system();
    solve();

    computing_timer.print_summary();
    computing_timer.reset();
    std::cout << "[reference] h_min = "
              << GridTools::minimal_cell_diameter(triangulation)
              << "  (reference-solution generation complete)" << std::endl;
  }

  // M2: L2 error of the current adaptive/uniform `solution` against the
  // registered fine-mesh reference solution. Uses Functions::FEFieldFunction
  // (set up by the caller, see main()) to evaluate the reference solution
  // at quadrature points on the current, generally non-matching mesh.
  // Returns NaN if no reference solution has been registered.
  template <int dim>
  double RTE_FAKE<dim>::compute_L2_error() const
  {
    TimerOutput::Scope t(computing_timer, "L2 error vs. reference");
    if (reference_function == nullptr)
      return std::numeric_limits<double>::quiet_NaN();

    if (reference_dof_handler != nullptr)
      return RTETools::l2_difference_nested(dof_handler,
                                            solution,
                                            *reference_dof_handler,
                                            *reference_solution,
                                            fe.tensor_degree() + 3);

    Vector<float> difference_per_cell(triangulation.n_active_cells());

    // Over-integrate relative to the assembly quadrature so the error
    // estimate is not itself limited by an under-resolved quadrature rule.
    const QGauss<dim> error_quadrature(fe.tensor_degree() + 3);

    VectorTools::integrate_difference(mapping,
                                      dof_handler,
                                      solution,
                                      *reference_function,
                                      difference_per_cell,
                                      error_quadrature,
                                      VectorTools::L2_norm);

    return VectorTools::compute_global_error(triangulation,
                                             difference_per_cell,
                                             VectorTools::L2_norm);
  }

  template <int dim>
  double RTE_FAKE<dim>::compute_L2_error_exact() const
  {
    Vector<float> difference_per_cell(triangulation.n_active_cells());
    VectorTools::integrate_difference(mapping,
                                      dof_handler,
                                      solution,
                                      ExactSolution<dim>(),
                                      difference_per_cell,
                                      QGauss<dim>(fe.tensor_degree() + 3),
                                      VectorTools::L2_norm);
    return VectorTools::compute_global_error(triangulation,
                                             difference_per_cell,
                                             VectorTools::L2_norm);
  }

  // M2/M3: writes the collected per-cycle history to
  // "convergence_table_<tag>.csv" and to the console, including the
  // *observed* convergence rate between consecutive cycles,
  //   rate_i = -log(e_i / e_{i-1}) / log(N_i / N_{i-1}),
  // rather than asserting the theoretical O(N^-3/2) rate. This is the
  // data that should populate Table 1 (and, for the "uniform" tag,
  // the M7 AMR-vs-uniform comparison) of the manuscript.
  template <int dim>
  void RTE_FAKE<dim>::write_convergence_table(const std::string &tag) const
  {
    const std::string csv_name = "convergence_table_" + tag + ".csv";
    std::ofstream     csv(csv_name);
    csv << "cycle,N_active_cells,N_dofs,h_min,L2_error,observed_rate,reliable,"
           "L2_error_exact,observed_rate_exact\n";
    csv << std::setprecision(8) << std::scientific;

    for (std::size_t i = 0; i < hist_cycle.size(); ++i)
    {
      csv << hist_cycle[i] << ',' << hist_cells[i] << ',' << hist_dofs[i]
          << ',' << hist_hmin[i] << ',';

      if (reference_function != nullptr)
        csv << hist_L2[i];
      csv << ',';

      // Only compute a rate between two *consecutive, both-reliable*
      // cycles; a rate computed against or from an unreliable (mesh-
      // coincident / under-resolved-reference) row is meaningless.
      if (reference_function != nullptr && i > 0 && hist_reliable[i] &&
          hist_reliable[i - 1] && hist_L2[i] > 0.0 && hist_L2[i - 1] > 0.0)
      {
        const double rate =
          -std::log(hist_L2[i] / hist_L2[i - 1]) /
          std::log(static_cast<double>(hist_dofs[i]) / hist_dofs[i - 1]);
        csv << rate;
      }
      csv << ',' << (hist_reliable[i] ? 1 : 0);
      csv << ',';
      if (i < hist_L2_exact.size())
      {
        csv << hist_L2_exact[i];
        csv << ',';
        if (i > 0)
          csv << -std::log(hist_L2_exact[i] / hist_L2_exact[i - 1]) /
                   std::log(static_cast<double>(hist_dofs[i]) / hist_dofs[i - 1]);
      }
      else
        csv << ',';
      csv << '\n';
    }
    csv.close();

    std::cout << std::endl
              << "=== Convergence summary [" << tag << "] (written to "
              << csv_name << ") ===" << std::endl;
    std::cout << std::setw(7) << "Cycle" << std::setw(14) << "N_active"
              << std::setw(12) << "DoFs" << std::setw(14) << "h_min";
    if (reference_function != nullptr)
      std::cout << std::setw(16) << "L2_error" << std::setw(12) << "Rate";
    if (!hist_L2_exact.empty())
      std::cout << std::setw(16) << "L2_err_exact" << std::setw(12) << "Rate";
    std::cout << std::endl;

    for (std::size_t i = 0; i < hist_cycle.size(); ++i)
    {
      std::cout << std::setw(7) << hist_cycle[i] << std::setw(14)
                << hist_cells[i] << std::setw(12) << hist_dofs[i]
                << std::scientific << std::setprecision(4) << std::setw(14)
                << hist_hmin[i];

      if (reference_function != nullptr)
      {
        std::cout << std::setw(16) << hist_L2[i];
        if (!hist_reliable[i])
          std::cout << std::setw(12) << "unreliable";
        else if (i > 0 && hist_reliable[i - 1] && hist_L2[i] > 0.0 &&
                 hist_L2[i - 1] > 0.0)
        {
          const double rate =
            -std::log(hist_L2[i] / hist_L2[i - 1]) /
            std::log(static_cast<double>(hist_dofs[i]) / hist_dofs[i - 1]);
          std::cout << std::fixed << std::setprecision(3) << std::setw(12)
                    << rate;
        }
        else
          std::cout << std::setw(12) << "--";
      }
      if (i < hist_L2_exact.size())
      {
        std::cout << std::scientific << std::setprecision(4) << std::setw(16)
                  << hist_L2_exact[i];
        if (i > 0)
          std::cout << std::fixed << std::setprecision(3) << std::setw(12)
                    << -std::log(hist_L2_exact[i] / hist_L2_exact[i - 1]) /
                         std::log(static_cast<double>(hist_dofs[i]) /
                                  hist_dofs[i - 1]);
        else
          std::cout << std::setw(12) << "--";
      }
      std::cout << std::endl;
    }
    std::cout << std::defaultfloat << std::setprecision(6);
    std::cout << "(Rows/rates marked 'unreliable' mean this cycle's mesh "
              << "was within a factor of " << safety_factor
              << " of the reference mesh's resolution -- regenerate the "
              << "reference at a finer level, or drop these cycles, "
              << "before using this data for Table 1.)" << std::endl;
    std::cout << "(For any usable rows, compare the 'Rate' column to the "
              << "theoretical O(N^-3/2) rate of Eq. (22); do not assume "
              << "they match.)" << std::endl;
  }

  template <int dim>
  void RTE_FAKE<dim>::output_results(const unsigned int cycle) const
  {
    TimerOutput::Scope t(computing_timer, "output");
    // Write grid in eps format
    {
      const std::string filename = "grid-" + run_tag + "-cycle" +
                                   std::to_string(cycle) + ".eps";
      std::ofstream eps_output(filename);
      GridOut grid_out;
      grid_out.write_eps(triangulation, eps_output);
    }
    
    const std::string filename =
      "solution-" + run_tag + "-cycle" + std::to_string(cycle) + ".vtk";
    std::cout << "  Writing solution to <" << filename << '>' << std::endl;
    std::ofstream output(filename);

    DataOut<dim> data_out;
    data_out.attach_dof_handler(dof_handler);
    data_out.add_data_vector(solution, "Intensity", DataOut<dim>::type_dof_data);
    data_out.build_patches(mapping);
    data_out.write_vtk(output);

    {
      Vector<float> values(triangulation.n_active_cells());
      VectorTools::integrate_difference(mapping,
                                        dof_handler,
                                        solution,
                                        Functions::ZeroFunction<dim>(),
                                        values,
                                        quadrature,
                                        VectorTools::Linfty_norm);
      const double l_infty =
        VectorTools::compute_global_error(triangulation,
                                          values,
                                          VectorTools::Linfty_norm);
      std::cout << "  L-infinity norm: " << l_infty << std::endl;
    }
    
    output_csv(cycle);
  }

  template <int dim>
  void RTE_FAKE<dim>::output_csv(const unsigned int cycle) const
  {
    const std::string filename =
      "solution-" + run_tag + "-cycle" + std::to_string(cycle) + ".csv";
    std::ofstream output(filename);
    
    output << std::setprecision(10) << std::scientific;
    output << "x,mu,intensity,cell_level" << std::endl;
    
    QGauss<dim> quad_output(2);
    FEValues<dim> fe_values(mapping, fe, quad_output,
                            update_values | update_quadrature_points);
    
    std::vector<double> solution_values(quad_output.size());
    
    for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fe_values.reinit(cell);
      fe_values.get_function_values(solution, solution_values);
      
      for (unsigned int q = 0; q < quad_output.size(); ++q)
      {
        const auto &point = fe_values.quadrature_point(q);
        output << point[0] << "," << point[1] << "," 
               << solution_values[q] << "," << cell->level() << std::endl;
      }
    }
    
    std::cout << "  CSV output written to <" << filename << '>' << std::endl;
  }

  // M2/M3/M7: `use_amr` selects between the adaptive (fixed-fraction, per
  // refine_grid()) and a uniform global-refinement sequence over the same
  // number of cycles; `tag` labels the console output and the resulting
  // "convergence_table_<tag>.csv" so an AMR run and a uniform run can be
  // produced independently and compared head-to-head (addressing M7 --
  // the paper's unsubstantiated computational-savings claim).
  template <int dim>
  void RTE_FAKE<dim>::run(bool use_amr, const std::string &tag)
  {
    hist_cycle.clear();
    hist_cells.clear();
    hist_dofs.clear();
    hist_hmin.clear();
    hist_L2.clear();
    hist_L2_exact.clear();
    hist_reliable.clear();
    run_tag = tag;

    const unsigned int n_cycles = 6;
    for (unsigned int cycle = 0; cycle < n_cycles; ++cycle)
    {
      std::cout << "[" << tag << "] Cycle " << cycle << std::endl;

      if (cycle == 0)
      {
        Point<dim> p1(0,-1), p2(1,1);
        GridGenerator::hyper_rectangle(triangulation, p1, p2);
        triangulation.refine_global(3);
      }
      else if (use_amr)
        refine_grid();
      else
        triangulation.refine_global(1); // uniform comparison sequence (M7)

      std::cout << "  Number of active cells:       "
                << triangulation.n_active_cells() << std::endl;

      setup_system();

      std::cout << "  Number of degrees of freedom: " << dof_handler.n_dofs()
                << std::endl;

      assemble_system();
      solve();
      output_results(cycle);

      const double h_min = GridTools::minimal_cell_diameter(triangulation);
      std::cout << "  h_min:                        " << h_min << std::endl;

      hist_cycle.push_back(cycle);
      hist_cells.push_back(triangulation.n_active_cells());
      hist_dofs.push_back(dof_handler.n_dofs());
      hist_hmin.push_back(h_min);

      // Guard: if this cycle's mesh is within `safety_factor` of the
      // reference mesh's resolution (or finer), the L2 "error" below is
      // either floating-point round-off (mesh coincidence) or a
      // comparison against an under-resolved "truth" -- either way it is
      // not a trustworthy discretization-error measurement and must not
      // be used to compute an observed convergence rate.
      bool reliable = true;
      if (reference_h_min > 0.0 && h_min <= safety_factor * reference_h_min)
      {
        reliable = false;
        std::cout << "  WARNING: h_min (" << h_min
                  << ") is within a factor of " << safety_factor
                  << " of the reference mesh's h_min (" << reference_h_min
                  << "). The L2 error at this cycle is UNRELIABLE "
                  << "(likely mesh coincidence or an under-resolved "
                  << "reference) and will be flagged in the convergence "
                  << "table rather than used for a rate computation."
                  << std::endl;
      }
      hist_reliable.push_back(reliable);

      // M2/M4: genuine L2 error against the fine-mesh reference solution,
      // replacing the previous absence of any error metric here.
      if (reference_function != nullptr)
      {
        const double L2_error = compute_L2_error();
        hist_L2.push_back(L2_error);
        std::cout << "  L2 error (vs. reference):     " << L2_error
                  << (reliable ? "" : "  [UNRELIABLE]") << std::endl;
      }
      if (!has_phase)
      {
        const double L2_error_exact = compute_L2_error_exact();
        hist_L2_exact.push_back(L2_error_exact);
        std::cout << "  L2 error (vs. exact):         " << L2_error_exact
                  << std::endl;
      }
    }

    // M2/M3: write the real per-cycle data (not a formula-generated
    // sequence) that should populate Table 1 of the manuscript.
    write_convergence_table(tag);
    computing_timer.print_summary();
    computing_timer.reset();
  }
} // namespace Step12


int main()
{
  // Use all cores; set DEAL_II_NUM_THREADS=1 in the environment for a
  // serial run.
  std::cout << "Running with " << dealii::MultithreadInfo::n_threads()
            << " threads" << std::endl;
  try
  {
    using namespace Step12;
    using namespace dealii;

    // --- M4: build a fine-mesh reference solution ------------------------
    // Solved with the identical DG discretization on a uniformly refined
    // mesh, chosen well beyond the resolution reached by any AMR *or*
    // uniform-comparison cycle below.
    //
    // IMPORTANT: both the AMR sequence (h_min ~ h/256, i.e. level 8 per
    // Table 1) and the uniform comparison sequence (level 3 + 5 = level 8
    // at cycle 5, since both start from the same hyper_rectangle() call)
    // can reach exactly level 8. If the reference is *also* built at
    // level 8, it becomes cell-for-cell identical to that mesh, and the
    // resulting "L2 error" is floating-point round-off (~1e-16), not a
    // real discretization error -- producing a meaningless, artificially
    // huge "convergence rate" at that cycle. The reference level below
    // is therefore set comfortably (2+ levels) above the finest level
    // either sequence reaches.
    const unsigned int reference_global_refinements = 10; // 10 for 1024 x 1024 mesh

    std::cout << "Generating fine-mesh reference solution ("
              << reference_global_refinements << " global refinements)..."
              << std::endl;

    RTE_FAKE<2> reference_solver;
    reference_solver.run_uniform(reference_global_refinements);
    const double reference_h_min = reference_solver.get_h_min();

    const Functions::FEFieldFunction<2> reference_function(
      reference_solver.get_dof_handler(),
      reference_solver.get_solution(),
      reference_solver.get_mapping());

    // --- M2/M3: adaptive (AMR) run, tracking L2 error every cycle --------
    RTE_FAKE<2> dgmethod;
    dgmethod.set_reference_solution(&reference_function);
    dgmethod.set_reference_solution_nested(&reference_solver.get_dof_handler(),
                                           &reference_solver.get_solution());
    dgmethod.set_reference_h_min(reference_h_min);
    dgmethod.run(/* use_amr = */ true, "amr");

    // --- M7: uniform-refinement comparison sequence, same cycle count ----
    // Produces convergence_table_uniform.csv alongside
    // convergence_table_amr.csv, so DoFs-vs-accuracy can be compared
    // directly between the two strategies.
    RTE_FAKE<2> uniform_solver;
    uniform_solver.set_reference_solution(&reference_function);
    uniform_solver.set_reference_solution_nested(&reference_solver.get_dof_handler(),
                                                 &reference_solver.get_solution());
    uniform_solver.set_reference_h_min(reference_h_min);
    uniform_solver.run(/* use_amr = */ false, "uniform");
  }
  catch (std::exception &exc)
  {
    std::cerr << std::endl << std::endl
              << "----------------------------------------------------"
              << std::endl;
    std::cerr << "Exception on processing: " << std::endl
              << exc.what() << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------"
              << std::endl;
    return 1;
  }
  catch (...)
  {
    std::cerr << std::endl << std::endl
              << "----------------------------------------------------"
              << std::endl;
    std::cerr << "Unknown exception!" << std::endl
              << "Aborting!" << std::endl
              << "----------------------------------------------------"
              << std::endl;
    return 1;
  }

  return 0;
}