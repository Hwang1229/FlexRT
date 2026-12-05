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


// The first few files have already been covered in previous examples and will
// thus not be further commented on:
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
#include <deal.II/grid/grid_tools_cache.h>

#include <iostream>
#include <fstream>

#include <rte/parallel_tools.h>
constexpr double PI = 3.14159265358979323846;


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
    void set_compflag(int compute_flag){compflag = compute_flag;};
  };

  
  template <int dim>
  void InternalSource<dim>::value_list(const std::vector<Point<dim>> &points,
                                       std::vector<double> &          values,
                                       const unsigned int component) const
  {
    (void)component;
    AssertIndexRange(component, 2);
    AssertDimension(values.size(), points.size());

    switch (compflag)
    {
      case 1: 
      for (unsigned int i = 0; i < values.size(); ++i)
      {
        double rx = points[i][0];
        double phi = points[i][1];
        double mu = points[i][2];
        double theta = acos(mu);
        double invrx = 1.0 / rx;
        double coeff = 1.0 / 4.0 / PI;
        double I = 1.0 + rx + phi + mu;
        double sigma_s = 1.0;
        double dIdr = 1.0, dIdphi = 1.0;
        values[i] = sin(theta)* cos(phi) * dIdr - sin(theta)* sin(phi) * invrx * dIdphi + 1.0 * I  - sigma_s * coeff * (1.0 + rx + phi);
      } 
      break;

      case 2: 
      for (unsigned int i = 0; i < values.size(); ++i)
      {
        double rx = points[i][0];
        values[i] = rx;
      } 
      break;

      case 3: 
      for (unsigned int i = 0; i < values.size(); ++i)
      {
        double rx = points[i][0];
        double phi = points[i][1];
        double mu = points[i][2];

        double rx2 = rx*rx;
        double phi2 = phi*phi;
        double mu2 = mu*mu;

        double invrx = 1.0 / rx;
        double coeff = 1.0 / 4.0 / PI;

        double I =  -rx * mu2 + rx2 * mu2 + 0.5 * mu2 - rx * phi2 + rx2 * phi2 + 0.5 * phi2 + mu * phi + mu2 * phi2;
			
        double sigma = 0.0, beta = 1.0, kappa = 1.0;
        double dIds = 1.0;
        double phiInt = 0.0;
        double Ib = 1.0;
        
        values[i] = dIds + beta * I - 0.25 * sigma * phiInt / PI - (kappa) * Ib;
      } 
      break;

    
    default:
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
    AssertIndexRange(component, 2);
    AssertDimension(values.size(), points.size());
    InternalSource<dim> s;
    s.set_compflag(2);
    s.value_list(points, values, component);
    double tol = 1e-10;
    for (unsigned int i = 0; i < values.size(); ++i)
    {
      double rx = points[i][0];
      double phi = points[i][1];
      double mu = points[i][2];
      mu = std::max(-1.0, std::min(1.0, mu));
      double theta = acos(mu);
      double I; 
      I = 1.0;
      values[i] = I;      
    }
  }

  template <int dim>
  double phase(const Point<dim> &q, const Point<dim> &qp)
  {
    Assert(dim > 3, ExcNotImplemented());
    return 1.0;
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
    void run();

  private:
    void get_top_bottom_cells(const typename DoFHandler<dim>::active_cell_iterator & base_cell, std::vector< typename DoFHandler<dim>::cell_iterator > & leaf_cells);
    void phase_int(const typename DoFHandler<dim>::active_cell_iterator & cell_A);
    void SparsityPattern4RTE(DynamicSparsityPattern & dsp, const DoFHandler<dim> &dof);
    void setup_system();
    void assemble_system();
    void solve();
    void refine_grid();
    void output_results(const unsigned int cycle) const;
    void output_slices(const unsigned int cycle) const;  // NEW: For slice output

    double tol = 1e-10;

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
  };


  template <int dim>
  void RTE_FAKE<dim>::SparsityPattern4RTE(DynamicSparsityPattern & dsp, const DoFHandler<dim> &dof)
  {
    for (const auto &cell_A : dof_handler.active_cell_iterators())
    {
      std::vector< typename DoFHandler<dim>::cell_iterator > leaf_cells;
      get_top_bottom_cells(cell_A, leaf_cells);
      FEValues<dim> fe_values_A( mapping, fe, quadrature,      update_values |
                                                 update_quadrature_points |
                                                 update_JxW_values);
      const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
      fe_values_A.reinit(cell_A);
      QGauss<1> ref_quad(fe.tensor_degree()+1);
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
          FEValues<dim> fe_values_B( mapping, fe, quadrature,     update_values |
                                                                  update_quadrature_points |
                                                                  update_JxW_values);
          fe_values_B.reinit(cell_B);
          cell_A->get_dof_indices(local_dof_indices_A);
          cell_B->get_dof_indices(local_dof_indices_B);
          for (const unsigned int i : fe_values_A.dof_indices())
          {
            for (const unsigned int j : fe_values_B.dof_indices())
            {
              dsp.add(local_dof_indices_A[i], local_dof_indices_B[j]);
            }
          }
        }

      }
    }
    
  }


  // CHANGE: Polynomial degree changed from 0 to 2
  template <int dim>
  RTE_FAKE<dim>::RTE_FAKE()
    : mapping()
    , fe(1)  // CHANGED: Was 0, now 2 for quadratic elements
    , dof_handler(triangulation)
    , quadrature(fe.tensor_degree() + 1)
    , quadrature_face(fe.tensor_degree() + 1)
  {
    has_phase = false;
  }


  template <int dim>
  void RTE_FAKE<dim>::setup_system()
  {
    // The scattering path is not implemented for the 3D (r, phi, mu) phase
    // space: get_top_bottom_cells() does not collect the full (phi, mu)
    // slab at fixed r (its walks in directions 3/4/5 restart from the wrong
    // cells), phase_int() is 2D-only (Quadrilateral line projection,
    // Point<dim>(x, y), angular range only in direction 2) and phase()
    // asserts. Fail loudly instead of silently assembling a wrong operator.
    AssertThrow(!has_phase,
                ExcMessage("Scattering (has_phase = true) is not implemented "
                           "for the 3D axisymmetric solver."));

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
                                 CopyData &        copy_data) 
    {
      const unsigned int n_dofs =
        scratch_data.fe_values.get_fe().n_dofs_per_cell();
      copy_data.reinit(cell, n_dofs);
      scratch_data.fe_values.reinit(cell);

      const auto &q_points = scratch_data.fe_values.get_quadrature_points();

      const FEValues<dim> &      fe_v = scratch_data.fe_values;
      const std::vector<double> &JxW  = fe_v.get_JxW_values();
      const double beta = 0.01, kappa = 0.01, sigma = 0.0;

      std::vector<double> s(q_points.size());

      for (unsigned int point = 0; point < fe_v.n_quadrature_points; ++point)
      {
        double rx = q_points[point][0];
        double phi = q_points[point][1];
        double mu = q_points[point][2];
        double invrx = 1.0 / rx;
        mu = std::max(-1.0, std::min(1.0, mu));
        double theta = acos(mu);
        for (unsigned int i = 0; i < n_dofs; ++i)
        {
          copy_data.cell_rhs(i) += fe_v.shape_value(i, point)
                                     * s[point]
                                     * JxW[point];
          for (unsigned int j = 0; j < n_dofs; ++j)
          {
            copy_data.cell_matrix(i, j) +=
              ((fe_v.shape_value(i, point) 
              * fe_v.shape_grad(j, point)[0]
              * sin(theta) * cos(phi)
              - fe_v.shape_value(i, point) 
              * fe_v.shape_grad(j, point)[1]
              * sin(theta) * sin(phi) * invrx
              + beta * fe_v.shape_value(i, point)* fe_v.shape_value(j, point))
              * JxW[point]);
          }
        }
      }
    };

    const auto boundary_worker = [&](const Iterator &    cell,
                                     const unsigned int &face_no,
                                     ScratchData<dim> &  scratch_data,
                                     CopyData &          copy_data) {
      scratch_data.fe_interface_values.reinit(cell, face_no);
      if (face_no >= 6)  // FIX: was > 6, should be >= 6 (faces are 0-5)
        return;
      const FEFaceValuesBase<dim> &fe_face =
        scratch_data.fe_interface_values.get_fe_face_values(0);

      const auto &q_points = fe_face.get_quadrature_points();

      const unsigned int n_facet_dofs = fe_face.get_fe().n_dofs_per_cell();
      const std::vector<double> &        JxW     = fe_face.get_JxW_values();
      const std::vector<Tensor<1, dim>> &normals = fe_face.get_normal_vectors();

      std::vector<double> g(q_points.size());
      boundary_function.value_list(q_points, g);

      for (unsigned int point = 0; point < q_points.size(); ++point)
      {
        double rx = q_points[point][0], phi = q_points[point][1], mu = q_points[point][2];
        double nr = normals[point][0], nphi = normals[point][1], nmu = normals[point][2];
        double invrx = 1.0 / rx;
        mu = std::max(-1.0, std::min(1.0, mu));
        double theta = acos(mu);

        const double s_dot_n = sin(theta) * cos(phi) * nr - sin(theta) * sin(phi) * invrx * nphi;

        if (s_dot_n < tol)
        {
          for (unsigned int i = 0; i < n_facet_dofs; ++i)
          {
            copy_data.cell_rhs(i) += -fe_face.shape_value(i, point)
                                       * g[point]
                                       * s_dot_n
                                       * JxW[point];
            for (unsigned int j = 0; j < n_facet_dofs; ++j)
            {
              copy_data.cell_matrix(i, j) +=
              -(fe_face.shape_value(i, point))
              * (fe_face.shape_value(j, point))
              * s_dot_n
              * JxW[point];
            }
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
      if (f >= 6)  // FIX: was > 6, should be >= 6 (faces are 0-5)
      return;
      FEInterfaceValues<dim> &fe_iv = scratch_data.fe_interface_values;
      fe_iv.reinit(cell, f, sf, ncell, nf, nsf);
      const auto &q_points = fe_iv.get_quadrature_points();

      copy_data.face_data.emplace_back();
      CopyDataFace &copy_data_face = copy_data.face_data.back();

      const unsigned int n_dofs        = fe_iv.n_current_interface_dofs();
      copy_data_face.joint_dof_indices = fe_iv.get_interface_dof_indices();

      copy_data_face.cell_matrix.reinit(n_dofs, n_dofs);

      const std::vector<double> &        JxW     = fe_iv.get_JxW_values();
      const std::vector<Tensor<1, dim>> &normals = fe_iv.get_normal_vectors();

      for (unsigned int qpoint = 0; qpoint < q_points.size(); ++qpoint)
      {
        double rx = q_points[qpoint][0], phi = q_points[qpoint][1], mu = q_points[qpoint][2];
        double nr = normals[qpoint][0], nphi = normals[qpoint][1], nmu = normals[qpoint][2];
        double invrx = 1.0 / rx;
        mu = std::max(-1.0, std::min(1.0, mu));
        double theta = acos(mu);
        const double s_dot_n = sin(theta) * cos(phi) * nr - sin(theta) * sin(phi) * invrx * nphi;
        for (unsigned int i = 0; i < n_dofs; ++i)
        {
          for (unsigned int j = 0; j < n_dofs; ++j)
          {
            copy_data_face.cell_matrix(i, j) +=
            -(fe_iv.shape_value(s_dot_n < tol, i, qpoint))
            *
            (fe_iv.jump_in_shape_values(j, qpoint))
            * s_dot_n
            * JxW[qpoint];         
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
  void RTE_FAKE<dim>::phase_int(const typename DoFHandler<dim>::active_cell_iterator & cell_A)
  {

    std::vector< typename DoFHandler<dim>::cell_iterator > leaf_cells;
    get_top_bottom_cells(cell_A, leaf_cells);
    FEValues<dim> fe_values_A( mapping, fe, quadrature,      update_values |
                                                update_quadrature_points |
                                                update_JxW_values);
    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
    fe_values_A.reinit(cell_A);
    QGauss<1> ref_quad((fe.tensor_degree()+3)*2);
    std::vector<types::global_dof_index> local_dof_indices_A(dofs_per_cell);
    std::vector<types::global_dof_index> local_dof_indices_B(dofs_per_cell);

    double sigma = 1.0;

    for (auto & it_leaf : leaf_cells)
    {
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
        for (const unsigned int q_index_A : fe_values_A.quadrature_point_indices())
        {
          Point<dim> ref_p(q_points_A[q_index_A](0), cell_B->center()(1));
          if (!cell_B->point_inside(ref_p))
            continue;
          Point<dim> ref_q = mapping.transform_real_to_unit_cell(cell_B,ref_p);
          Point<dim> q1(ref_q(0),0), q2(ref_q(0),1);
          Quadrature<dim> quad_angle = QProjector<dim>::project_to_line(ReferenceCells::Quadrilateral, ref_quad, q1, q2);
          FEValues<dim> fe_values_B( mapping, fe, quad_angle,     update_values |
                                                                  update_quadrature_points |
                                                                  update_JxW_values);
          fe_values_B.reinit(cell_B);
          const auto &q_points_B = fe_values_B.get_quadrature_points();
          double j_B_angle = cell_B->extent_in_direction(2);
          sigma = q_points_A[q_index_A](0);
          for (const unsigned int q_index_B : fe_values_B.quadrature_point_indices())
            for (const unsigned int i : fe_values_A.dof_indices())
              for (const unsigned int j : fe_values_B.dof_indices())
                cell_matrix(i, j) +=
                - sigma * 0.25 / PI * (fe_values_A.shape_value(i, q_index_A) *
                fe_values_B.shape_value(j, q_index_B) * 
                phase(q_points_A[q_index_A], q_points_B[q_index_B]) *
                fe_values_A.JxW(q_index_A) *
                j_B_angle * quad_angle.weight(q_index_B));

        }
          cell_A->get_dof_indices(local_dof_indices_A);
          cell_B->get_dof_indices(local_dof_indices_B);
          system_matrix.add(     local_dof_indices_A,local_dof_indices_B,
                                cell_matrix);
      }

    }
  }

  template <int dim>
  void RTE_FAKE<dim>::get_top_bottom_cells(const typename DoFHandler<dim>::active_cell_iterator & base_cell, std::vector< typename DoFHandler<dim>::cell_iterator > & leaf_cells)
  {
    leaf_cells.push_back(base_cell);
    bool found_cell = true;
    while (found_cell)
    {
      if (!leaf_cells.back()->at_boundary(2))
        leaf_cells.push_back(leaf_cells.back()->neighbor(2));
      else
        found_cell = false;
    }
    found_cell = true;
    if (!base_cell->at_boundary(3))
      leaf_cells.push_back(base_cell->neighbor(3));
    else
        found_cell = false;
    found_cell = true;
    if (!base_cell->at_boundary(4))
      leaf_cells.push_back(base_cell->neighbor(4));
    else
        found_cell = false;
    found_cell = true;
    if (!base_cell->at_boundary(5))
      leaf_cells.push_back(base_cell->neighbor(5));
    else
        found_cell = false;
    while (found_cell)
    {
      if (!leaf_cells.back()->at_boundary(3))
        leaf_cells.push_back(leaf_cells.back()->neighbor(3));
      else
        found_cell = false;
    }
    found_cell = true;
    if (!base_cell->at_boundary(4))
      leaf_cells.push_back(base_cell->neighbor(4));
    else
        found_cell = false;
    found_cell = true;
    if (!base_cell->at_boundary(5))
      leaf_cells.push_back(base_cell->neighbor(5));
    else
        found_cell = false;
    while (found_cell)
    {
      if (!leaf_cells.back()->at_boundary(4))
        leaf_cells.push_back(leaf_cells.back()->neighbor(4));
      else
        found_cell = false;
    }
    found_cell = true;
    if (!base_cell->at_boundary(5))
      leaf_cells.push_back(base_cell->neighbor(5));
    else
        found_cell = false;
    while (found_cell)
    {
      if (!leaf_cells.back()->at_boundary(5))
        leaf_cells.push_back(leaf_cells.back()->neighbor(5));  // FIX: was neighbor(3)
      else
        found_cell = false;
    }
    
    return;
  }

  template <int dim>
  void RTE_FAKE<dim>::solve()
  {
    SolverControl solver_control(1000, 1e-12);
    SolverGMRES<Vector<double>> solver(solver_control);

    // Without scattering the upwind DG matrix is block-triangular in flow
    // order (on these phi-aligned meshes phi decreases monotonically along
    // rays for phi in (0, pi) and increases for phi in (-pi, 0)), so a
    // transport sweep inverts it exactly; wavefronts run in parallel.
    // Fall back to block SSOR if the cell graph has a cycle.
    RTETools::TransportSweepPreconditioner sweep;
    if (sweep.initialize(system_matrix, fe.n_dofs_per_cell()))
    {
      solver.solve(system_matrix, solution, right_hand_side, sweep);
      std::cout << "  Solver converged in " << solver_control.last_step()
                << " iterations (transport sweep, " << sweep.n_levels()
                << " wavefronts)." << std::endl;
    }
    else
    {
      PreconditionBlockSSOR<SparseMatrix<double>> preconditioner;
      preconditioner.initialize(system_matrix, fe.n_dofs_per_cell());
      solver.solve(system_matrix, solution, right_hand_side, preconditioner);
      std::cout << "  Solver converged in " << solver_control.last_step()
                << " iterations (block SSOR)." << std::endl;
    }
  }

  template <int dim>
  void RTE_FAKE<dim>::refine_grid()
  {
    Vector<float> gradient_indicator(triangulation.n_active_cells());
    DerivativeApproximation::approximate_gradient(mapping,
                                                  dof_handler,
                                                  solution,
                                                  gradient_indicator);

    unsigned int cell_no = 0;
    for (const auto &cell : dof_handler.active_cell_iterators())
      gradient_indicator(cell_no++) *=
        std::pow(cell->diameter(), 1 + 1.0 * dim / 2);

    GridRefinement::refine_and_coarsen_fixed_number(triangulation,
                                                    gradient_indicator,
                                                    0.3,
                                                    0.1);

    triangulation.execute_coarsening_and_refinement();
  }

  template <int dim>
  void RTE_FAKE<dim>::output_results(const unsigned int cycle) const
  {
    const std::string filename = "solution-" + std::to_string(cycle) + ".vtk";
    std::cout << "  Writing solution to <" << filename << '>' << std::endl;
    std::ofstream output(filename);

    DataOut<dim> data_out;
    data_out.attach_dof_handler(dof_handler);
    data_out.add_data_vector(solution, "I", DataOut<dim>::type_dof_data);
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
  }

  // NEW: Output slices at mu = -0.5, 0, 0.5
  template <int dim>
  void RTE_FAKE<dim>::output_slices(const unsigned int cycle) const
  {
    std::vector<double> mu_values = {-0.5, 0.0, 0.5};

    // Point location through a cached R-tree (with the previous cell as a
    // hint) instead of GridTools::find_active_cell_around_point(mapping,
    // dof_handler, p), which searches all vertices for every point.
    const GridTools::Cache<dim> cache(triangulation, mapping);
    typename Triangulation<dim>::active_cell_iterator cell_hint;
    
    for (const double mu_slice : mu_values)
    {
      std::string slice_filename = "slice-mu" + std::to_string(mu_slice) + 
                                   "-cycle" + std::to_string(cycle) + ".vtk";
      std::cout << "  Writing slice at mu=" << mu_slice << " to <" << slice_filename << '>' << std::endl;
      
      std::ofstream slice_output(slice_filename);
      
      std::vector<Point<2>> slice_points;
      std::vector<double> slice_values;
      
      const unsigned int n_r_points = 50;
      const unsigned int n_phi_points = 50;
      
      for (unsigned int i = 0; i < n_r_points; ++i)
      {
        for (unsigned int j = 0; j < n_phi_points; ++j)
        {
          double r = 1.0 + (1.0 / (n_r_points - 1)) * i;
          double phi = -PI + (2.0 * PI / (n_phi_points - 1)) * j;
          
          Point<dim> eval_point(r, phi, mu_slice);
          
          try
          {
            const auto cell_point_pair =
              GridTools::find_active_cell_around_point(cache, eval_point, cell_hint);

            if (cell_point_pair.first.state() == IteratorState::valid)
            {
              cell_hint = cell_point_pair.first;
              const typename DoFHandler<dim>::active_cell_iterator dof_cell(
                &triangulation, cell_hint->level(), cell_hint->index(), &dof_handler);
              Vector<double> local_solution(fe.n_dofs_per_cell());
              dof_cell->get_dof_values(solution, local_solution);

              double value = 0.0;
              for (unsigned int k = 0; k < fe.n_dofs_per_cell(); ++k)
                value += local_solution(k) * fe.shape_value(k, cell_point_pair.second);
              
              slice_points.push_back(Point<2>(r, phi));
              slice_values.push_back(value);
            }
          }
          catch (...)
          {
            continue;
          }
        }
      }
      
      slice_output << "# vtk DataFile Version 3.0\n";
      slice_output << "Slice at mu = " << mu_slice << "\n";
      slice_output << "ASCII\n";
      slice_output << "DATASET UNSTRUCTURED_GRID\n";
      slice_output << "POINTS " << slice_points.size() << " double\n";
      
      for (const auto &p : slice_points)
        slice_output << p[0] << " " << p[1] << " 0.0\n";
      
      slice_output << "\nPOINT_DATA " << slice_points.size() << "\n";
      slice_output << "SCALARS intensity double 1\n";
      slice_output << "LOOKUP_TABLE default\n";
      
      for (const auto &val : slice_values)
        slice_output << val << "\n";
      
      slice_output.close();
    }
  }

  template <int dim>
  void RTE_FAKE<dim>::run()
  {
    for (unsigned int cycle = 0; cycle < 6; ++cycle)
      {
        std::cout << "Cycle " << cycle << std::endl;

        if (cycle == 0)
          {          
            Point<dim> p1(1.0, -PI, -1.0), p2(2.0, PI, 1.0);
            GridGenerator::hyper_rectangle(triangulation, p1, p2);
            triangulation.refine_global(2);
          }
        else
          refine_grid();

        std::cout << "  Number of active cells:       "
                  << triangulation.n_active_cells() << std::endl;

        setup_system();

        std::cout << "  Number of degrees of freedom: " << dof_handler.n_dofs()
                  << std::endl;

        assemble_system();
        solve();

        output_results(cycle);
        output_slices(cycle);  // NEW: Output slices
      }
  }
} // namespace Step12


int main()
{
  // Use all cores; set DEAL_II_NUM_THREADS=1 in the environment for a
  // serial run.
  try
    {
      Step12::RTE_FAKE<3> dgmethod;
      dgmethod.run();
    }
  catch (std::exception &exc)
    {
      std::cerr << std::endl
                << std::endl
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
      std::cerr << std::endl
                << std::endl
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