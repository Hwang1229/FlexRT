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

#include <iostream>
#include <fstream>
#include <cmath>
#include <iomanip>
#include <limits>
#include <vector>
#include <string>
#include <boost/math/special_functions/legendre.hpp>
#include <boost/assign/list_of.hpp>


namespace Step12
{
  using namespace dealii;


  template <int dim>
  class InternalSource : public Function<dim>
  {
  public:
    int compflag;
    InternalSource() : compflag(0) {}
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
    double pi = 3.14159265358979323846264338327950288419716939937510582097494459230781640628;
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

      case 5:
      for (unsigned int i = 0; i < values.size(); ++i)
      {
        double z = points[i](0);
        double mu = points[i](1);
        double gmu = 0;
			  if ((mu <= 0.2) && (mu > 0.1))
				  gmu = (1.0 + sin(pi*10.0*(mu - 0.15)))*0.5;
			  if ((mu <= 0.5) && (mu > 0.2))
			  	gmu = 1.0;
			  if ((mu <= 0.6) && (mu > 0.5))
			  	gmu = (1.0 - sin(pi*10.0*(mu - 0.55)))*0.5;
			  values[i] = gmu;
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
    s.set_compflag(0);
    s.value_list(points, values, component);
    double pi = 3.14159265358979323846264338327950288419716939937510582097494459230781640628;
    
    for (unsigned int i = 0; i < values.size(); ++i)
    {
      double z = points[i][0];
      double mu = points[i][1];
      double gmu = 0;

      // Anisotropic incidence
		  if ((mu <= 0.2) && (mu > 0.1))
				gmu = (1.0 + sin(pi*10.0*(mu - 0.15)))*0.5;
			if ((mu <= 0.5) && (mu > 0.2))
			  gmu = 1.0;
			if ((mu <= 0.6) && (mu > 0.5))
			  gmu = (1.0 - sin(pi*10.0*(mu - 0.55)))*0.5;
			values[i] = gmu;

      // //isotropic incidence 
      // if (mu >= 0.0)
      //   gmu = 1.0; 
      // else
      //   gmu = 0.0;
      // values[i] = gmu;


      if (std::abs(z) > 1e-10)
      values[i] = 0.0;   
    }
  }

  template <int dim>
  double phase(const Point<dim> &q, const Point<dim> &qp)
  {
    Assert(dim >= 2, ExcNotImplemented());
    
    double ret = 0.0;
    for (unsigned int j = 0; j < 1; ++j)
    {
      double mu = q[1];
      double mup = qp[1];
  
      std::vector<double> factors = boost::assign::list_of(1.0)(1.98398)(1.50823)(0.70075)(0.23489)(0.05133)(0.00760)(0.00048);
      for (int i = 0; i<8; ++i)
      {
        ret += boost::math::legendre_p(i, mu) * boost::math::legendre_p(i, mup) * factors[i];
      }
    }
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

    const DoFHandler<dim> &get_dof_handler() const;
    const Vector<double>  &get_solution() const;
    const Mapping<dim>    &get_mapping() const;

  private:
    void get_top_bottom_cells(const typename DoFHandler<dim>::active_cell_iterator & base_cell, 
                              std::vector< typename DoFHandler<dim>::cell_iterator > & leaf_cells);
    void phase_int(const typename DoFHandler<dim>::active_cell_iterator & cell_A);
    void SparsityPattern4RTE(DynamicSparsityPattern & dsp, const DoFHandler<dim> &dof);
    void setup_system();
    void assemble_system();
    void solve();
    void refine_grid();
    void output_results(const unsigned int cycle) const;
    void output_csv(const unsigned int cycle) const;

    // M2: L2 error of the current `solution` against `reference_function`
    // (NaN if no reference has been registered).
    double compute_L2_error() const;

    // M2/M3: write the per-cycle (cycle, N_active, DoFs, h_min, L2 error,
    // observed rate) history to console and to
    // "convergence_table_<tag>.csv" -- this is the data that should
    // populate Table 1 of the manuscript, replacing the previous
    // formula-generated entries.
    void write_convergence_table(const std::string &tag) const;

    double tol;
    bool has_phase;

    Triangulation<dim>   triangulation;
    const MappingQ1<dim> mapping;
    const FE_DGQ<dim> fe;
    DoFHandler<dim>   dof_handler;

    const QGauss<dim>     quadrature;
    const QGauss<dim - 1> quadrature_face;

    SparsityPattern      sparsity_pattern;
    SparseMatrix<double> system_matrix;
    Vector<double> solution;
    Vector<double> right_hand_side;

    // --- M2/M3/M4: reference-solution based error tracking ---
    const Function<dim> *reference_function; // non-owning pointer, may be null

    std::vector<unsigned int> hist_cycle;
    std::vector<unsigned int> hist_cells;
    std::vector<unsigned int> hist_dofs;
    std::vector<double>       hist_hmin;
    std::vector<double>       hist_L2;
  };

  template <int dim>
  void RTE_FAKE<dim>::SparsityPattern4RTE(DynamicSparsityPattern & dsp, const DoFHandler<dim> &dof)
  {
    for (const auto &cell_A : dof_handler.active_cell_iterators())
    {
      std::vector< typename DoFHandler<dim>::cell_iterator > leaf_cells;
      get_top_bottom_cells(cell_A, leaf_cells);
      
      const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
      std::vector<types::global_dof_index> local_dof_indices_A(dofs_per_cell);
      std::vector<types::global_dof_index> local_dof_indices_B(dofs_per_cell);

      for (auto & it_leaf : leaf_cells)
      {
        std::vector< typename DoFHandler<dim>::active_cell_iterator > cell_Bs;
        if ((it_leaf)->has_children())
          cell_Bs = GridTools::get_active_child_cells<DoFHandler<dim, dim>>(it_leaf);
        else
          cell_Bs.push_back(it_leaf);
          
        for (auto & cell_B : cell_Bs)
        {
          cell_A->get_dof_indices(local_dof_indices_A);
          cell_B->get_dof_indices(local_dof_indices_B);
          for (unsigned int i = 0; i < dofs_per_cell; ++i)
          {
            for (unsigned int j = 0; j < dofs_per_cell; ++j)
            {
              dsp.add(local_dof_indices_A[i], local_dof_indices_B[j]);
            }
          }
        }
      }
    }
  }

  template <int dim>
  RTE_FAKE<dim>::RTE_FAKE()
    : mapping()
    , fe(1)
    , dof_handler(triangulation)
    , quadrature(fe.tensor_degree() + 1)
    , quadrature_face(fe.tensor_degree() + 1)
    , tol(1e-12)
    , reference_function(nullptr)
  {
    has_phase = true;
  }

  template <int dim>
  void RTE_FAKE<dim>::setup_system()
  {
    dof_handler.distribute_dofs(fe);

    DynamicSparsityPattern dsp(dof_handler.n_dofs(), dof_handler.n_dofs());
    DoFTools::make_flux_sparsity_pattern(dof_handler, dsp);
    if (has_phase)
      SparsityPattern4RTE(dsp, dof_handler);
    sparsity_pattern.copy_from(dsp);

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
      source_function.set_compflag(0);
      source_function.value_list(q_points, s);

      for (unsigned int point = 0; point < fe_v.n_quadrature_points; ++point)
      {
        const double beta = 1.0;
        const double sigma_s = q_points[point][0];
        // double sigma_s = 0.5;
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
      if (face_no >= 2)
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
      if (f >= 2)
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
    
    if (has_phase)
      for (const auto &cell_A : dof_handler.active_cell_iterators())
        this->phase_int(cell_A);
  }
  
  template <int dim>
  // Assembles the scattering integral contribution to the global system matrix
  // for a given source cell (cell_A).
  //
  // In plane-parallel geometry the 2D mesh encodes:
  //   x-coordinate: spatial position (also used as the scattering coefficient σ_s)
  //   y-coordinate: direction cosine μ ∈ [-1, 1]
  //
  // This function computes the DG contribution of the in-scattering term:
  //   -∫∫ σ_s(x) * (1/2) * p(μ', μ) * φ_j(μ') * φ_i(μ) dμ' dΩ_A
  //
  // The negative sign moves the scattering source to the LHS of the system
  // (i.e. it appears as -scattering on the left rather than +scattering on the right).
  void RTE_FAKE<dim>::phase_int(const typename DoFHandler<dim>::active_cell_iterator & cell_A)
  {
    // Collect all cells in the same spatial column as cell_A (same x-range,
    // all μ directions) by walking up and down in the y-direction.
    std::vector< typename DoFHandler<dim>::cell_iterator > leaf_cells;
    get_top_bottom_cells(cell_A, leaf_cells);

    // Set up FE values for cell_A (the "destination" angular cell).
    FEValues<dim> fe_values_A(mapping, fe, quadrature,
                              update_values | update_quadrature_points | update_JxW_values);
    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
    fe_values_A.reinit(cell_A);
    QGauss<1> ref_quad(fe.tensor_degree()+1);  // 1D Gauss rule for the angular integral over cell_B
    std::vector<types::global_dof_index> local_dof_indices_A(dofs_per_cell);
    std::vector<types::global_dof_index> local_dof_indices_B(dofs_per_cell);

    // Loop over all cells in the column — these are the "source" angular cells (cell_B).
    for (auto & it_leaf : leaf_cells)
    {
      // If the column cell has been refined, use its active (leaf) children instead.
      std::vector< typename DoFHandler<dim>::active_cell_iterator > cell_Bs;
      if ((it_leaf)->has_children())
        cell_Bs = GridTools::get_active_child_cells<DoFHandler<dim, dim>>(it_leaf);
      else
        cell_Bs.push_back(it_leaf);

      for (auto & cell_B : cell_Bs)
      {
        FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
        cell_matrix = 0;
        const auto &q_points_A = fe_values_A.get_quadrature_points();

        // Loop over quadrature points in cell_A (destination direction μ).
        for (const unsigned int q_index_A : fe_values_A.quadrature_point_indices())
        {
          // Build a reference point at the same x-position as this quadrature point
          // but at the center of cell_B's angular range, to check spatial overlap.
          Point<dim> ref_p(q_points_A[q_index_A](0), cell_B->center()(1));
          if (!cell_B->point_inside(ref_p))
            continue;  // cell_B does not share this x-position; skip

          // Map the reference point into cell_B's unit cell coordinates, then
          // build a 1D quadrature that integrates along the full angular extent
          // (y-direction) of cell_B at fixed x = ref_q(0).
          Point<dim> ref_q = mapping.transform_real_to_unit_cell(cell_B, ref_p);
          Point<dim> q1(ref_q(0), 0.0);  // bottom of cell_B in reference coords [0,1]^d
          Point<dim> q2(ref_q(0), 1.0);  // top    of cell_B in reference coords

          Quadrature<dim> quad_angle = QProjector<dim>::project_to_line(
            ReferenceCells::Quadrilateral, ref_quad, q1, q2);

          // Reinitialise FE values for cell_B using the angular quadrature.
          FEValues<dim> fe_values_B(mapping, fe, quad_angle,
                                    update_values | update_quadrature_points | update_JxW_values);
          fe_values_B.reinit(cell_B);
          const auto &q_points_B = fe_values_B.get_quadrature_points();
          double j_B_angle = cell_B->extent_in_direction(1);  // Jacobian: physical length of cell_B in μ
          double sigma_s = q_points_A[q_index_A](0);          // scattering coefficient σ_s at this x-position
          // double sigma_s = 0.5;

          // Accumulate: -σ_s * (1/2) * φ_j(μ') * φ_i(μ) * p(μ', μ) * dΩ_A * dμ'
          // cell_matrix(i, j): i = test function on cell_A (row/equation),
          //                    j = trial function on cell_B (column/unknown),
          // matching the Galerkin convention used elsewhere in this file.
          for (const unsigned int q_index_B : fe_values_B.quadrature_point_indices())
            for (const unsigned int i : fe_values_A.dof_indices())
              for (const unsigned int j : fe_values_B.dof_indices())
                cell_matrix(i, j) +=
                  -sigma_s * 0.5 *
                  fe_values_B.shape_value(j, q_index_B) *   // φ_j evaluated at source direction μ'
                  fe_values_A.shape_value(i, q_index_A) *   // φ_i evaluated at destination direction μ
                  phase(q_points_B[q_index_B], q_points_A[q_index_A]) *  // phase function p(μ', μ)
                  fe_values_A.JxW(q_index_A) *              // quadrature weight for cell_A (spatial × angular)
                  j_B_angle * quad_angle.weight(q_index_B); // quadrature weight for angular integral over cell_B

          // Add the local cell matrix contribution into the global system matrix.
          // Row = cell_A's dofs (equation being tested), column = cell_B's dofs (unknown).
          cell_A->get_dof_indices(local_dof_indices_A);
          cell_B->get_dof_indices(local_dof_indices_B);
          system_matrix.add(local_dof_indices_A, local_dof_indices_B, cell_matrix);
        }
      }
    }
  }

  template <int dim>
  void RTE_FAKE<dim>::get_top_bottom_cells(
    const typename DoFHandler<dim>::active_cell_iterator & base_cell, 
    std::vector< typename DoFHandler<dim>::cell_iterator > & leaf_cells)
  {
    leaf_cells.clear();
    leaf_cells.push_back(base_cell);
    
    bool found_cell = true;
    while (found_cell)
    {
      if (!leaf_cells.back()->at_boundary(2))
        leaf_cells.push_back(leaf_cells.back()->neighbor(2));
      else
        found_cell = false;
    }
    
    if (!base_cell->at_boundary(3))
    {
      leaf_cells.push_back(base_cell->neighbor(3));
      found_cell = true;
      while (found_cell)
      {
        if (!leaf_cells.back()->at_boundary(3))
          leaf_cells.push_back(leaf_cells.back()->neighbor(3));
        else
          found_cell = false;
      }
    }
  }

  template <int dim>
  void RTE_FAKE<dim>::solve()
  {
    SolverControl solver_control(1000, 1e-12);
    SolverGMRES<Vector<double>> solver(solver_control);
    PreconditionBlockSSOR<SparseMatrix<double>> preconditioner;
    preconditioner.initialize(system_matrix, fe.n_dofs_per_cell());
    solver.solve(system_matrix, solution, right_hand_side, preconditioner);

    std::cout << "  Solver converged in " << solver_control.last_step()
              << " iterations." << std::endl;
  }

  template <int dim>
  void RTE_FAKE<dim>::refine_grid()
  {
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
  // same governing equation, boundary conditions, and (if has_phase)
  // anisotropic scattering coupling on it via the identical DG
  // discretization, exactly as described in the reference-solution
  // paragraph added to Section 5.1 of the manuscript. Intended to be
  // called once, on a dedicated RTE_FAKE instance, with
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
    if (reference_function == nullptr)
      return std::numeric_limits<double>::quiet_NaN();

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
    csv << "cycle,N_active_cells,N_dofs,h_min,L2_error,observed_rate\n";
    csv << std::setprecision(8) << std::scientific;

    for (std::size_t i = 0; i < hist_cycle.size(); ++i)
    {
      csv << hist_cycle[i] << ',' << hist_cells[i] << ',' << hist_dofs[i]
          << ',' << hist_hmin[i] << ',';

      if (reference_function != nullptr)
        csv << hist_L2[i];
      csv << ',';

      if (reference_function != nullptr && i > 0 && hist_L2[i] > 0.0 &&
          hist_L2[i - 1] > 0.0)
      {
        const double rate =
          -std::log(hist_L2[i] / hist_L2[i - 1]) /
          std::log(static_cast<double>(hist_dofs[i]) / hist_dofs[i - 1]);
        csv << rate;
      }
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
        if (i > 0 && hist_L2[i] > 0.0 && hist_L2[i - 1] > 0.0)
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
      std::cout << std::endl;
    }
    std::cout << "(Compare the 'Rate' column above to the theoretical "
              << "O(N^-3/2) rate of Eq. (22); do not assume they match.)"
              << std::endl;
  }

  template <int dim>
  void RTE_FAKE<dim>::output_results(const unsigned int cycle) const
  {
    // Write grid in eps format
    {
      const std::string filename = "grid" + std::to_string(cycle) + 
                                   "-cycle" + std::to_string(cycle) + ".eps";
      std::ofstream eps_output(filename);
      GridOut grid_out;
      grid_out.write_eps(triangulation, eps_output);
    }
    
    const std::string filename = "solution-0.5-" + std::to_string(cycle) + ".vtk";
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
    const std::string filename = "solution-cycle" + std::to_string(cycle) + ".csv";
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

      // M2/M4: genuine L2 error against the fine-mesh reference solution,
      // replacing the previous absence of any error metric here.
      if (reference_function != nullptr)
      {
        const double L2_error = compute_L2_error();
        hist_L2.push_back(L2_error);
        std::cout << "  L2 error (vs. reference):     " << L2_error
                  << std::endl;
      }
    }

    // M2/M3: write the real per-cycle data (not a formula-generated
    // sequence) that should populate Table 1 of the manuscript.
    write_convergence_table(tag);
  }
} // namespace Step12


int main()
{
  dealii::MultithreadInfo::set_thread_limit(1);
  try
  {
    using namespace Step12;
    using namespace dealii;

    // --- M4: build a fine-mesh reference solution ------------------------
    // Solved with the identical DG discretization (including the
    // anisotropic scattering coupling, since has_phase = true for this
    // solver) on a uniformly refined mesh, chosen well beyond the
    // resolution reached by any AMR cycle below. Because the base mesh
    // here already starts at 5 global refinements (32x32 = 1024 cells,
    // vs. 3 refinements / 64 cells in the no-scattering solver), a finer
    // reference level is used to keep an adequate resolution margin.
    // This is the reference used both for the Section 5.1-style pointwise
    // error plots and for the L2 convergence table below (M2).
    //
    // NOTE: because has_phase = true for this solver, assemble_system()
    // also builds the non-local column coupling (SparsityPattern4RTE /
    // phase_int, Section 4.2.5(iii) of the manuscript), whose cost grows
    // faster than the cell count alone. A 512x512 (9-level) reference
    // mesh may be impractically expensive to assemble/solve for this
    // solver; 7 global refinements (128x128 = 16384 cells) is used here
    // as a more tractable default. Increase it if the resolution margin
    // over the finest AMR cycle in Table 1/convergence_table_amr.csv
    // turns out to be insufficient, keeping the added cost in mind.
    const unsigned int reference_global_refinements = 7; // 128 x 128 mesh

    std::cout << "Generating fine-mesh reference solution ("
              << reference_global_refinements << " global refinements)..."
              << std::endl;

    RTE_FAKE<2> reference_solver;
    reference_solver.run_uniform(reference_global_refinements);

    const Functions::FEFieldFunction<2> reference_function(
      reference_solver.get_dof_handler(),
      reference_solver.get_solution(),
      reference_solver.get_mapping());

    // --- M2/M3: adaptive (AMR) run, tracking L2 error every cycle --------
    RTE_FAKE<2> dgmethod;
    dgmethod.set_reference_solution(&reference_function);
    dgmethod.run(/* use_amr = */ true, "amr");

    // --- M7: uniform-refinement comparison sequence, same cycle count ----
    // Produces convergence_table_uniform.csv alongside
    // convergence_table_amr.csv, so DoFs-vs-accuracy can be compared
    // directly between the two strategies.
    RTE_FAKE<2> uniform_solver;
    uniform_solver.set_reference_solution(&reference_function);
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