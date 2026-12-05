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
#include <deal.II/base/numbers.h>
#include <deal.II/lac/vector.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/fe/mapping_q1.h>
// Here the discontinuous finite elements are defined. They are used in the same
// way as all other finite elements, though -- as you have seen in previous
// tutorial programs -- there isn't much user interaction with finite element
// classes at all: they are passed to <code>DoFHandler</code> and
// <code>FEValues</code> objects, and that is about it.
#include <deal.II/fe/fe_dgq.h>
// This header is needed for FEInterfaceValues to compute integrals on
// interfaces:
#include <deal.II/fe/fe_interface_values.h>
// We are going to use the simplest possible solver, called Richardson
// iteration, that represents a simple defect correction. This, in combination
// with a block SSOR preconditioner (defined in precondition_block.h), that
// uses the special block matrix structure of system matrices arising from DG
// discretizations.
#include <deal.II/lac/solver_richardson.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/precondition_block.h>
// We are going to use gradients as refinement indicator.
#include <deal.II/numerics/derivative_approximation.h>

// Finally, the new include file for using the mesh_loop from the MeshWorker
// framework
#include <deal.II/meshworker/mesh_loop.h>

// Like in all programs, we finish this section by including the needed C++
// headers and declaring we want to use objects in the dealii namespace without
// prefix.
#include <iostream>
#include <fstream>

#include <rte/parallel_tools.h>
// for R-tree data structure to fast locate elements for a given point
// consider later if find_active_cell_around_point() is too slow.
// #include <boost/geometry.hpp>
// #include <boost/geometry/index/rtree.hpp>


namespace Step12
{
  using namespace dealii;


  double get_sintheta(double mu)
  {
    mu = std::max(-1.0, std::min(1.0, mu));
    return std::sin(std::acos(mu));
  }

  template <int dim>
  double getphase(const Point<dim> &q, const Point<dim> &qp)
  {
    Assert(dim >= 2, ExcNotImplemented());
    return 1.0;
  }

  template <int dimX, int dimS>
  class InternalSource : public Function<dimX>
  {
  public:
    int compflag;                            
    InternalSource() : compflag(0) {}
    virtual void value_list(const std::vector<Point<dimX>> &points_X,
                            const std::vector<Point<dimS>> &points_S,
                            std::vector<double> &          values,
                            const unsigned int component = 0) const;// override;
    void set_compflag(int compute_flag){compflag = compute_flag;};
  };


  template <int dimX, int dimS>
  void InternalSource<dimX, dimS>::value_list(const std::vector<Point<dimX>> &points_X,
                                       const std::vector<Point<dimS>> &points_S,
                                       std::vector<double> &          values,
                                       const unsigned int component) const
  {
    (void)component;
    AssertIndexRange(component, 1);
    double tol = 1e-10;  
    
    switch (compflag)
    {
    case 1:
      for (unsigned int i = 0; i < points_X.size(); ++i)
      {
        double x = points_X[i][0];
        double y = points_X[i][1];
        double I = 1+x+y;
        double dIds = 1;
        values[i] = I;
      } 
      break;
    
    case 2:
      for (unsigned int i = 0; i < points_X.size(); ++i)
      {
        double x = points_X[i][0];
        double y = points_X[i][1];
        double I = 1+x+y;
        double dIds = 1;
        // values[i] = I;
        if ((x - 0.5) * (x - 0.5)  < tol && (y - 0.5) * (y - 0.5)  < tol )
         values[i] = 5.670374419e-8 * pow(1000.0, 4.0) / M_PI;
      } 
      break;

      case 3:
      for (unsigned int i = 0; i < points_X.size(); ++i)
      {
        double x = points_X[i][0];
        double y = points_X[i][1];
        double I = 1+x+y;
        double dIds = 1;
        if (x == 0.0 && y == 0.0)
         values[i] = 5.670374419e-8 * pow(1000.0, 4.0) / M_PI;
      } 
      break;

      case 4:
      for (unsigned int i = 0; i < points_X.size(); ++i)
      {
        double x = points_X[i][0];
        double y = points_X[i][1];
        double beta = 1.0;
        double sigma = 1.0;
        double phiInt = 1.0;
        double I = 1.0 + x + y;
        double dIds = 2;
        values[i] = dIds + beta * I - 0.25 * sigma * phiInt / M_PI;
      } 
      break;

      case 5:
      for (unsigned int i = 0; i < points_X.size(); ++i)
      {
        double x0 = 0.5, y0 = 0.5;
        double x = points_X[i][0] - x0;
        double y = points_X[i][1] - y0;
        double x2 = x * x;
        double y2 = y * y;
        values[i] = 10*exp(-100*((x-x0)*(x-x0) + (y - y0)*(y - y0)));
      } 
      break;

      case 6:
      for (unsigned int i = 0; i < points_X.size(); ++i)
      {
        double x = points_X[i](0);
        double y = points_X[i](1);
		    values[i] = (-(y - 0.5) * (y - 0.5) + 0.0576) * 100.0;
		    double factor = -(x - 0.40625)*(x - 0.40625)*1024.0 + 1.0;
		    //S *= factor;
		    if (values[i] < 0.0 || factor < 0.0)
			  values[i] = 0.0;
      }
      break;

      case 7:
      for (unsigned int i = 0; i < points_X.size(); ++i)
      {
        double x = points_X[i](0) - 0.25;
        double y = points_X[i](1) - 0.25;
        double x2 = x*x;
        double y2 = y*y;
		    values[i] = 100 * exp(-100.0 * (x2 + y2));

      }
      break;

      

    
    default:
      break;
    }
  }

  // @sect3{Equation data}
  //
  // First, we define a class describing the inhomogeneous boundary data. Since
  // only its values are used, we implement value_list(), but leave all other
  // functions of Function undefined.
  template <int dimX, int dimS>
  class BoundaryValues : public Function<dimX>
  {
  public:
    BoundaryValues() = default;
    void value_list(const std::vector<Point<dimX>> &points_X,
                            const std::vector<Point<dimS>> &points_S,
                            std::vector<double> &          values,
                            const unsigned int component = 0) const;
  };

  // Given the flow direction, the inflow boundary of the unit square $[0,1]^2$
  // are the right and the lower boundaries. We prescribe discontinuous boundary
  // values 1 and 0 on the x-axis and value 0 on the right boundary. The values
  // of this function on the outflow boundaries will not be used within the DG
  // scheme.
  template <int dimX, int dimS>
  void BoundaryValues<dimX, dimS>::value_list(const std::vector<Point<dimX>> &points_X,
                                       const std::vector<Point<dimS>> &points_S,
                                       std::vector<double> &          values,
                                       const unsigned int component) const
  {
    (void)component;
    AssertIndexRange(component, 1);
    // AssertDimension(values.size(), points.size());
    InternalSource<dimX, dimS> source;
    // source.set_compflag(1);
    // source.value_list(points_X, points_S, values, component);
    // auto it = values.begin();
    double tol = 1e-10;
    AssertIndexRange(points_X.size(), values.size() + 1);
    // (was `i <= points_X.size()` / `j <= points_S.size()`: read past the end
    // of points_X/points_S and wrote one entry past the spatial values)
    for (unsigned int i = 0; i < points_X.size(); ++i)
    {
      for (unsigned int j = 0; j < points_S.size(); ++j)
      {
        double x = points_X[i](0);
        double x2 = x*x;
        double y = points_X[i](1);
        double y2 = y*y;

        double phi = points_S[j](0);
        double phi2 = phi*phi;
        double mu = points_S[j](1);
        double mu2 = mu*mu;
        // values[i] = 1.0;

        // top wall
        if (std::fabs(y - 1.0) < tol) 
        {
            values[i] = 0.0;//5.670374419e-8 * pow(1000.0, 4.0)/M_PI;
        }

        // bottom wall
        if (std::fabs(y - 0.0) < tol) 
        {
            values[i] = 5.670374419e-8 * pow(1000.0, 4.0)/M_PI;
        }

        // left wall
        if (std::fabs(x - 0.0) < tol) 
        {
            values[i] = 0.0;
        }

        // right wall
        if (std::fabs(x - 1.0) < tol) 
        {
            values[i] = 0.0;//5.670374419e-8 * pow(300.0, 4.0);
        }

    //     // // point source and all walls are balck and cold
    //     // if (std::fabs((x - 0.50)) < tol ) //&& std::fabs((y - 0.50)) < tol
    //     // {
    //     //     // Set the source term value at the specified point
    //     //   values[i] = 5.670374419e-8 * pow(1000.0, 4.0)/ M_PI;
    //     // }
    //     // else 
    //     // {
    //     //     values[i] = 1.0;
    //     // }


      }
    }
  }


  // Finally, a function that computes and returns the wind field
  // $\beta=\beta(\mathbf x)$. As explained in the introduction, we will use a
  // rotational field around the origin in 2d. In 3d, we simply leave the
  // $z$-component unset (i.e., at zero), whereas the function can not be used
  // in 1d in its current implementation:
  template <int dim>
  Tensor<1, dim> beta(const Point<dim> &p)
  {
    Assert(dim >= 2, ExcNotImplemented());

    Tensor<1, dim> wind_field;
    wind_field[0] = -p[1];
    wind_field[1] = p[0];

    if (wind_field.norm() > 1e-10)
      wind_field /= wind_field.norm();

    return wind_field;
  }
  
  void Local_dof_indices4Hypercells(std::vector<types::global_dof_index>& local_dof_indices_X, int numdof_S, std::vector<types::global_dof_index>& local_dof_indices4hyper)
  {
    int numdof_X = local_dof_indices_X.size();
    int numdof = numdof_X * numdof_S;
    local_dof_indices4hyper.resize(numdof);
    std::vector<types::global_dof_index>::iterator it = local_dof_indices4hyper.begin();
    for (int i=0; i<numdof_X; ++i)
    {
      for (int j=0; j<numdof_S; ++j)
      {
        *it = local_dof_indices_X[i] * numdof_S + j;
        ++it;
      }
    }
  }



// @sect3{The ScratchData and CopyData classes}
  //
  // The following objects are the scratch and copy objects we use in the call
  // to MeshWorker::mesh_loop(). The new object is the FEInterfaceValues object,
  // that works similar to FEValues or FEFaceValues, except that it acts on
  // an interface between two cells and allows us to assemble the interface
  // terms in our weak form.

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
    void reinit(const Iterator &cell, unsigned int dofs_per_cell, std::vector<types::global_dof_index>& local_dof_indices_X, int numdof_S)
    {
      cell_matrix.reinit(dofs_per_cell, dofs_per_cell);
      cell_rhs.reinit(dofs_per_cell);

      // local_dof_indices.resize(dofs_per_cell);
      // cell->get_dof_indices(local_dof_indices);
      Local_dof_indices4Hypercells(local_dof_indices_X, numdof_S, local_dof_indices);
    }
  };

  
  // template <int dimX, int dimS>
  // class HyperFEValues
  // {
  //   HyperFEValues();
  // };
 





  // this class is one slab RTE. It has whole space mesh and one element in angle. This is the main class for the FEM process
  template <int dimX, int dimS>
  class Slab
  {
    public:
    Slab();
    void init(Triangulation<dimX>&   triangulationXin, const typename Triangulation<dimS>::active_cell_iterator & cell);
    // void init(Triangulation<dimX>&   triangulationXin, const typename std::vector<Triangulation<dimX>::active_cell_iterator> & cell);
    // setup the dofs and K, a, and F
    void setup_system();
    // assemble the global matrix
    void assemble_system();
    // solutions for the current slab
    double solve_system();
    void refine_grid();
    void output_results(const unsigned int cycle);
    void do_int_solution(Vector<double> & solution_int);
    void update_scattering_rhs(std::vector<std::unique_ptr<Slab<dimX, dimS>>> & slabs);
    void update_scattering_source(std::vector<std::vector<double> > & scattering_source
                                , const typename Triangulation<dimX>::active_cell_iterator & cellX
                                , const std::vector<Point<dimX>> & q_points_X
                                , std::vector<std::unique_ptr<Slab<dimX, dimS>>> & slabs);
    void update_base2leaves_map(std::vector<std::unique_ptr<Slab<dimX, dimS>>> & slabs);
        

    // slab number
    int i_slab;
    double tol = 1e-10;
    // your space mesh
    Triangulation<dimX>   triangulationX;
    // your angle element for the current setup. later we may consider multiple angle elements.
    Triangulation<dimS>   triangulationS;
    const MappingQ1<dimX> mappingX;
    const MappingQ1<dimS> mappingS;

    const FE_DGQ<dimX> feX;
    const FE_DGQ<dimS> feS;
    DoFHandler<dimX>   dof_handlerX;
    DoFHandler<dimS>   dof_handlerS;

    const QGauss<dimX>     quadratureX;
    const QGauss<dimX - 1> quadrature_faceX;
    const QGauss<dimS>     quadratureS;
    const QGauss<dimS - 1> quadrature_faceS;

    SparsityPattern      sparsity_pattern;
    // K
    SparseMatrix<double> system_matrix;

    // a
    Vector<double> solution;
    Vector<double> res;
    // F
    Vector<double> right_hand_side;

    Vector<double> solution_center_S;
    // right-hand side from boundary data only (set by assemble_system());
    // the scattering source is added on top of it in update_scattering_rhs()
    Vector<double> rhs_boundary;
    // quadrature points, JxW and shape values (angular_values[i][q]) of the
    // slab's angular cell; constant, so computed once in setup_system()
    // instead of constructing FEValues objects inside the source iteration
    std::vector<Point<dimS>>         angular_points;
    std::vector<double>              angular_JxW;
    std::vector<std::vector<double>> angular_values;
    private:
    std::map<CellId, std::vector<typename DoFHandler<dimX>::active_cell_iterator> > base2leaves_map;
    static int slab_next;
  };

  template <int dimX, int dimS>
  Slab<dimX, dimS>::Slab()
    : mappingX(), mappingS()
    , feX(1), feS(1)
    , dof_handlerX(triangulationX), dof_handlerS(triangulationS)
    , quadratureX(feX.tensor_degree() + 1), quadratureS(feS.tensor_degree() + 1)
    // , quadratureX((feX.tensor_degree() + 3)*2), quadratureS((feS.tensor_degree() + 3)*2)
    , quadrature_faceX(feX.tensor_degree() + 1), quadrature_faceS(feS.tensor_degree() + 1)
  {
    i_slab = slab_next++;
  }

  template <int dimX, int dimS>
  int Slab<dimX, dimS>::slab_next = 0;// initialize the static member

  template <int dimX, int dimS>
  void Slab<dimX, dimS>::init(Triangulation<dimX>&   triangulationXin, const typename Triangulation<dimS>::active_cell_iterator & cell)
  {
    triangulationX.copy_triangulation(triangulationXin);
    GridGenerator::hyper_rectangle(triangulationS, cell->vertex(0), cell->vertex(3));
  }


  template <int dimX, int dimS>
  void Slab<dimX, dimS>::setup_system()
  {
      std::cout << "Slab:\t"
                << this->i_slab
                << "\t Number of active cells:       "
                << triangulationX.n_active_cells()
                << "\t in space \t" 
                << triangulationS.n_active_cells()
                << "\t in angle" << std::endl;

    // In the function that sets up the usual finite element data structures, we
    // first need to distribute the DoFs.
    dof_handlerX.distribute_dofs(feX);
    dof_handlerS.distribute_dofs(feS);

    // We start by generating the sparsity pattern. To this end, we first fill
    // an intermediate object of type DynamicSparsityPattern with the couplings
    // appearing in the system. After building the pattern, this object is
    // copied to <code>sparsity_pattern</code> and can be discarded.

    // To build the sparsity pattern for DG discretizations, we can call the
    // function analogue to DoFTools::make_sparsity_pattern, which is called
    // DoFTools::make_flux_sparsity_pattern:
    // In this case the total n_dofs = dof_handlerX.n_dofs() * dof_handlerS.n_dofs() to fake the code for hyper elements(RTE)
    DynamicSparsityPattern dsp(dof_handlerX.n_dofs() * dof_handlerS.n_dofs());

    // then we also need to specify the sparsity pattern for DG RTE. 
    // In order to do that, since deal.ii does not support multidimension element,
    // we need to fake, for example, the 4 dimension problem as 2dim.
    // to be more detail, for example p=1 for a 4d element, you have n_dofs(4d) = (p+1)^4 =16.
    // so what we can fake is to make the same n_dofs for a 2D element, then, it becomes n_dofs(2d) = n_dofs(4d)=(p?+1)^2=16
    // this is only suitable for non-scattering case. for scattering case AAAAA
    const FE_DGQ<dimX> feXS(3);
    DoFHandler<dimX>   dof_handlerXS(triangulationX);
    dof_handlerXS.distribute_dofs(feXS);
    DoFTools::make_flux_sparsity_pattern(dof_handlerXS, dsp);
    sparsity_pattern.copy_from(dsp);

    // Finally, we set up the structure of all components of the linear system.
    system_matrix.reinit(sparsity_pattern);
    solution.reinit(dof_handlerX.n_dofs()*dof_handlerS.n_dofs());
    res.reinit(dof_handlerX.n_dofs()*dof_handlerS.n_dofs());
    right_hand_side.reinit(dof_handlerX.n_dofs()*dof_handlerS.n_dofs());
    rhs_boundary.reinit(dof_handlerX.n_dofs()*dof_handlerS.n_dofs());
    solution_center_S.reinit(dof_handlerX.n_dofs());

    {
      FEValues<dimS> fe_S(mappingS, feS, quadratureS,
                          update_values | update_quadrature_points | update_JxW_values);
      fe_S.reinit(dof_handlerS.begin_active());
      angular_points = fe_S.get_quadrature_points();
      angular_JxW    = fe_S.get_JxW_values();
      angular_values.assign(feS.n_dofs_per_cell(), std::vector<double>(quadratureS.size()));
      for (unsigned int i = 0; i < feS.n_dofs_per_cell(); ++i)
        for (unsigned int q = 0; q < quadratureS.size(); ++q)
          angular_values[i][q] = fe_S.shape_value(i, q);
    }
    
  }


  template <int dimX, int dimS>
  void Slab<dimX, dimS>::update_scattering_rhs(std::vector<std::unique_ptr<Slab<dimX, dimS>>> & slabs)
  {
    // set up the angle FEValues, quadratures, dofs and jacobians outside the cell_worker, boundary_worker and face_worker
    FEValues<dimS> fe_S( mappingS, feS, quadratureS,      update_values |
                                                update_quadrature_points |
                                                update_JxW_values);
    auto cellS = dof_handlerS.begin_active();
    fe_S.reinit(cellS);
    const auto &q_points_S = fe_S.get_quadrature_points();
    const unsigned int n_dofs_S = fe_S.get_fe().n_dofs_per_cell();
    const std::vector<double> &JxW_S  = fe_S.get_JxW_values();
    // F = F_boundary + scattering source of the *current* solutions of all
    // slabs (Gauss-Seidel: slabs already solved in this sweep contribute
    // their new solution).
    right_hand_side = rhs_boundary;
    // Every spatial cell only writes its own entries of right_hand_side, so
    // the cells are processed in parallel.
    std::vector<typename DoFHandler<dimX>::active_cell_iterator> cellsX;
    for (const auto &cellX : dof_handlerX.active_cell_iterators())
      cellsX.push_back(cellX);
    parallel::apply_to_subranges(
      0u,
      static_cast<unsigned int>(cellsX.size()),
      [&](const unsigned int begin, const unsigned int end) {
    FEValues<dimX> fe_X( mappingX, feX, quadratureX,      update_values |
                                              update_quadrature_points |
                                              update_JxW_values);
    for (unsigned int c = begin; c < end; ++c)
    {
      const auto &cellX = cellsX[c];
      fe_X.reinit(cellX);  
      const unsigned int n_dofs_X = fe_X.get_fe().n_dofs_per_cell();
      const unsigned int n_dofs = n_dofs_X * n_dofs_S;
      std::vector<types::global_dof_index> local_dof_indices_X(n_dofs_X);
      cellX->get_dof_indices(local_dof_indices_X);
      CopyData copy_data;
      copy_data.reinit(cellX, n_dofs, local_dof_indices_X, n_dofs_S);

      const auto &q_points = fe_X.get_quadrature_points();

      const std::vector<double> &JxW_X  = fe_X.get_JxW_values();
      const double sigma = 1.0;
      std::vector<std::vector<double> > scattering_source;
      update_scattering_source(scattering_source, cellX, q_points, slabs);
      double inverse_pi = 1.0 / M_PI;

      for (unsigned int pointX = 0; pointX < fe_X.n_quadrature_points; ++pointX)
      {
        for (unsigned int pointS = 0; pointS < fe_S.n_quadrature_points; ++pointS)
        {
          int i = 0;
          for (unsigned int iX = 0; iX < n_dofs_X; ++iX)
          {
            for (unsigned int iS = 0; iS < n_dofs_S; ++iS)
            {
              i = iX * n_dofs_S + iS;
              copy_data.cell_rhs(i) += fe_X.shape_value(iX, pointX) * fe_S.shape_value(iS, pointS) // \phi_i
                                       * sigma * 0.25 * inverse_pi * scattering_source[pointX][pointS]                     // source
                                       * JxW_X[pointX] * JxW_S[pointS]; 
            }
          }
        }
      }

      for (unsigned int i = 0; i < copy_data.local_dof_indices.size(); ++i)
        right_hand_side(copy_data.local_dof_indices[i]) += copy_data.cell_rhs(i);
    }
      },
      16);
  }




  template <int dimX, int dimS>
  void Slab<dimX, dimS>::assemble_system()
  {
    using Iterator = typename DoFHandler<dimX>::active_cell_iterator;
    BoundaryValues<dimX, dimS> boundary_function;
    InternalSource<dimX, dimS> source_function;
    // set up the angle FEValues, quadratures, dofs and jacobians outside the cell_worker, boundary_worker and face_worker
    FEValues<dimS> fe_S( mappingS, feS, quadratureS,      update_values |
                                                update_gradients |
                                                update_quadrature_points |
                                                update_JxW_values);
    auto cellS = dof_handlerS.begin_active();
    fe_S.reinit(cellS);
    const auto &q_points_S = fe_S.get_quadrature_points();
    const unsigned int n_dofs_S = fe_S.get_fe().n_dofs_per_cell();
    const std::vector<double> &JxW_S  = fe_S.get_JxW_values();

    // This is the function that will be executed for each cell.
    const auto cell_worker = [&](const Iterator &  cell,
                                 ScratchData<dimX> &scratch_data,
                                 CopyData &        copy_data) { 
      const unsigned int n_dofs_X = scratch_data.fe_values.get_fe().n_dofs_per_cell();
      const unsigned int n_dofs = n_dofs_X * n_dofs_S;
      std::vector<types::global_dof_index> local_dof_indices_X(n_dofs_X);
      cell->get_dof_indices(local_dof_indices_X);
      copy_data.reinit(cell, n_dofs, local_dof_indices_X, n_dofs_S);

      scratch_data.fe_values.reinit(cell);

      const auto &q_points = scratch_data.fe_values.get_quadrature_points();

      const FEValues<dimX> &      fe_X = scratch_data.fe_values;
      const std::vector<double> &JxW_X  = fe_X.get_JxW_values();
      const double beta = 1.0, kappa = 1.0, sigma = 1.0;
      std::vector<std::vector<double> > scattering_source;
      double inverse_pi = 1.0 / M_PI;

      for (unsigned int pointX = 0; pointX < fe_X.n_quadrature_points; ++pointX)
      {
        for (unsigned int pointS = 0; pointS < fe_S.n_quadrature_points; ++pointS)
        {
          double mu = q_points_S[pointS][1];
          double phi = q_points_S[pointS][0];
          double sintheta = get_sintheta(mu);
          double cosphi = std::cos(phi);
          double sinphi = std::sin(phi);
          int i = 1, j = 1;
          for (unsigned int iX = 0; iX < n_dofs_X; ++iX)
          {
            for (unsigned int iS = 0; iS < n_dofs_S; ++iS)
            {
              i = iX * n_dofs_S + iS;
              for (unsigned int jX = 0; jX < n_dofs_X; ++jX)
              {
                for (unsigned int jS = 0; jS < n_dofs_S; ++jS)
                {
                  // transform iX, iS into i
                  // iS               0	1
                  // iX               0	1	2	3
                  // i = iX * 2 + iS  0	1	2	3	4	5	6	7 
                  j = jX * n_dofs_S + jS;
                  // for shape_value, since space and agnle are cross product, it simply just multiplies.
                  copy_data.cell_matrix(i, j) +=
                    (fe_X.shape_value(iX, pointX) * fe_S.shape_value(iS, pointS) // \phi_i
                    * ((fe_X.shape_grad(jX, pointX)[0] * fe_S.shape_value(jS, pointS) * sintheta * cosphi
                    + fe_X.shape_grad(jX, pointX)[1] * fe_S.shape_value(jS, pointS) * sintheta * sinphi))
                    + (beta * fe_X.shape_value(iX, pointX) * fe_S.shape_value(iS, pointS) 
                      * fe_X.shape_value(jX, pointX) * fe_S.shape_value(jS, pointS)))  // \nabla \phi_j
                    * JxW_X[pointX] * JxW_S[pointS];                   // dx
                }
              }
            }
          }
        }
      }
    };

    // This is the function called for boundary faces and consists of a normal
    // integration using FEFaceValues. New is the logic to decide if the term
    // goes into the system matrix (outflow) or the right-hand side (inflow).
    const auto boundary_worker = [&](const Iterator &    cell,
                                     const unsigned int &face_no,
                                     ScratchData<dimX> &  scratch_data,
                                     CopyData &          copy_data) {
      scratch_data.fe_interface_values.reinit(cell, face_no);
      const FEFaceValuesBase<dimX> &fe_face =
        scratch_data.fe_interface_values.get_fe_face_values(0);

      const auto &q_points = fe_face.get_quadrature_points();

      const unsigned int n_facet_dofs = fe_face.get_fe().n_dofs_per_cell();
      const std::vector<double> &        JxW_X     = fe_face.get_JxW_values();
      const std::vector<Tensor<1, dimX>> &normals = fe_face.get_normal_vectors();

      std::vector<double> g(q_points.size() * q_points_S.size());
      boundary_function.value_list(q_points, q_points_S, g);
      // source_function.set_compflag(7);
      // source_function.value_list(q_points, q_points_S, g);

      for (unsigned int pointX = 0; pointX < q_points.size(); ++pointX)
      {
        for (unsigned int pointS = 0; pointS < q_points_S.size(); ++pointS)  //fe_S.n_quadrature_points
        {
          double mu = q_points_S[pointS][1];
          double phi = q_points_S[pointS][0];
          double sintheta = get_sintheta(mu);
          double cosphi = std::cos(phi);
          double sinphi = std::sin(phi);
          // Tensor<1, dimS> s;
          // s[0] = cosphi * sintheta;
          // s[1] = sinphi * sintheta;
          double nx = normals[pointX][0];
          double ny = normals[pointX][1];
          // const double s_dot_n = s * normals[pointX];
          const double s_dot_n = cosphi * sintheta * nx + sinphi * sintheta * ny;

          if (s_dot_n < tol)
          {
            for (unsigned int iX = 0; iX < n_facet_dofs; ++iX)
            {
              for (unsigned int iS = 0; iS < n_dofs_S; ++iS)
              {
                int i = iX * n_dofs_S + iS;
                copy_data.cell_rhs(i) += -fe_face.shape_value(iX, pointX) * fe_S.shape_value(iS, pointS) // 
                                        * g[pointX]                     // 
                                        * s_dot_n  // 
                                        * JxW_X[pointX] * JxW_S[pointS]; // 
                for (unsigned int jX = 0; jX < n_facet_dofs; ++jX)
                {
                  for (unsigned int jS = 0; jS < n_dofs_S; ++jS)
                  {
                    int j = jX * n_dofs_S + jS;
                    copy_data.cell_matrix(i, j) +=
                                                    -fe_face.shape_value(iX, pointX) * fe_S.shape_value(iS, pointS)   // \phi_i
                                                    * fe_face.shape_value(jX, pointX) * fe_S.shape_value(jS, pointS) // \phi_j
                                                    * s_dot_n                    // \phase . n
                                                    * JxW_X[pointX] * JxW_S[pointS];                   // dx
                  }
                }
              }
            }
          }
        }
      }
    };

    // This is the function called on interior faces. The arguments specify
    // cells, face and subface indices (for adaptive refinement). We just pass
    // them along to the reinit() function of FEInterfaceValues.
    const auto face_worker = [&](const Iterator &    cell,
                                 const unsigned int &f,
                                 const unsigned int &sf,
                                 const Iterator &    ncell,
                                 const unsigned int &nf,
                                 const unsigned int &nsf,
                                 ScratchData<dimX> &  scratch_data,
                                 CopyData &          copy_data) {
      FEInterfaceValues<dimX> &fe_iv = scratch_data.fe_interface_values;
      fe_iv.reinit(cell, f, sf, ncell, nf, nsf);
      const auto &q_points = fe_iv.get_quadrature_points();

      copy_data.face_data.emplace_back();
      CopyDataFace &copy_data_face = copy_data.face_data.back();

      const unsigned int n_dofs_X        = fe_iv.n_current_interface_dofs();
      const unsigned int n_dofs = n_dofs_X * n_dofs_S;
      std::vector<types::global_dof_index> joint_dof_indices_X;
      joint_dof_indices_X = fe_iv.get_interface_dof_indices();
      Local_dof_indices4Hypercells(joint_dof_indices_X, n_dofs_S, copy_data_face.joint_dof_indices);

      copy_data_face.cell_matrix.reinit(n_dofs, n_dofs);

      const std::vector<double> &        JxW_X     = fe_iv.get_JxW_values();
      const std::vector<Tensor<1, dimX>> &normals = fe_iv.get_normal_vectors();

      for (unsigned int pointX = 0; pointX < q_points.size(); ++pointX)
      {
        for (unsigned int pointS = 0; pointS < fe_S.n_quadrature_points; ++pointS)
        {
          double mu = q_points_S[pointS][1];
          double phi = q_points_S[pointS][0];
          double sintheta = get_sintheta(mu);
          double cosphi = std::cos(phi);
          double sinphi = std::sin(phi);
          // Tensor<1, dimS> s;
          // s[0] = cosphi * sintheta;
          // s[1] = sinphi * sintheta;
          double nx = normals[pointX][0];
          double ny = normals[pointX][1];
          // const double s_dot_n = s * normals[pointX];
          const double s_dot_n = cosphi * sintheta * nx + sinphi * sintheta * ny;
          for (unsigned int iX = 0; iX < n_dofs_X; ++iX)
          {
            for (unsigned int iS = 0; iS < n_dofs_S; ++iS)
            {
              for (unsigned int jX = 0; jX < n_dofs_X; ++jX)
              {
                for (unsigned int jS = 0; jS < n_dofs_S; ++jS)
                {
                  int i = iX * n_dofs_S + iS;
                  int j = jX * n_dofs_S + jS;
                  copy_data_face.cell_matrix(i, j) +=
                          -fe_iv.shape_value(s_dot_n < tol, iX, pointX) *  fe_S.shape_value(iS, pointS)// [\phi_i]
                          * (fe_iv.jump_in_shape_values(jX, pointX) * fe_S.shape_value(jS, pointS)) // phi_j^{upwind}
                          * s_dot_n                                   // (\phase . n)
                          * JxW_X[pointX] * JxW_S[pointS];         
                }   
              }
            }
          }
        }
      }
    };

    // The following lambda function will handle copying the data from the
    // cell and face assembly into the global matrix and right-hand side.
    //
    // While we would not need an AffineConstraints object, because there are
    // no hanging node constraints in DG discretizations, we use an empty
    // object here as this allows us to use its `copy_local_to_global`
    // functionality.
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

    ScratchData<dimX> scratch_data(mappingX, feX, quadratureX, quadrature_faceX);
    CopyData         copy_data;

    // Here, we finally handle the assembly. We pass in ScratchData and
    // CopyData objects, the lambda functions from above, an specify that we
    // want to assemble interior faces once.
    MeshWorker::mesh_loop(dof_handlerX.begin_active(),
                          dof_handlerX.end(),
                          cell_worker,
                          copier,
                          scratch_data,
                          copy_data,
                          MeshWorker::assemble_own_cells |
                            MeshWorker::assemble_boundary_faces |
                            MeshWorker::assemble_own_interior_faces_once,
                          boundary_worker,
                          face_worker);
    rhs_boundary = right_hand_side;
  }


  template <int dimX, int dimS>
  double Slab<dimX, dimS>::solve_system()
  {
    // Relative tolerance: the boundary data here are O(1e4) (sigma T^4 / pi),
    // so an absolute 1e-12 is below round-off and GMRES cannot reach it.
    SolverControl solver_control(1000, 1e-12 * right_hand_side.l2_norm());

    SolverGMRES<Vector<double>> solver(solver_control);

    // The slab matrix only contains (upwind DG) transport -- scattering is
    // handled by the source iteration -- so it is block-triangular in flow
    // order and a transport sweep inverts it exactly (wavefronts in
    // parallel). Fall back to block SSOR if the cell graph has a cycle.
    RTETools::TransportSweepPreconditioner sweep;
    const bool use_sweep =
      sweep.initialize(system_matrix, feX.n_dofs_per_cell()*feS.n_dofs_per_cell());
    PreconditionBlockSSOR<SparseMatrix<double>> preconditioner;
    if (!use_sweep)
      preconditioner.initialize(system_matrix, feX.n_dofs_per_cell()*feS.n_dofs_per_cell());
    // const std::string filename = "solution-0.txt";
    // std::cout << "  Writing matrix to <" << filename << '>' << std::endl;
    // std::ofstream output(filename);
    // system_matrix.print(output,false,false);
    // right_hand_side.print(output);
    // After these preparations we are ready to start the linear solver.
    const Vector<double> solution_old = solution;
    if (use_sweep)
      solver.solve(system_matrix, solution, right_hand_side, sweep);
    else
      solver.solve(system_matrix, solution, right_hand_side, preconditioner);
    res = 0.0;
    res.add(1.0, solution, -1.0, solution_old);
    
    double res_norm = res.l2_norm();

    // std::cout << "  Solver converged in " << solver_control.last_step()
    //           << " iterations." << std::endl;
    return res_norm;
  }

  template <int dimX, int dimS>
  void Slab<dimX, dimS>::refine_grid()
  {
    // what we have here I(X,S), what we measure I(X,S(center))
    // In the later version we will evaluate I(X,S), for example the residual 
    // of (I), depend on what refinement stretagy we use.

    
    // The <code>DerivativeApproximation</code> class computes the gradients to
    // float precision. This is sufficient as they are approximate and serve as
    // refinement indicators only.
    Vector<float> gradient_indicator(triangulationX.n_active_cells());

    // Now the approximate gradients are computed
    DerivativeApproximation::approximate_gradient(mappingX,
                                                  dof_handlerX,
                                                  solution_center_S,
                                                  gradient_indicator);

    // and they are cell-wise scaled by the factor $h^{1+d/2}$
    unsigned int cell_no = 0;
    for (const auto &cell : dof_handlerX.active_cell_iterators())
      gradient_indicator(cell_no++) *=
        std::pow(cell->diameter(), 1 + 1.0 * dimX / 2);

    // Finally they serve as refinement indicator.
    GridRefinement::refine_and_coarsen_fixed_number(triangulationX,
                                                    gradient_indicator,
                                                    0.3,
                                                    0.1);

    triangulationX.execute_coarsening_and_refinement();
  }


  template <int dimX, int dimS>
  void Slab<dimX, dimS>::output_results(const unsigned int cycle)
  {
    

    const Point<dimS> p_S_center(0.5, 0.5);
    const Quadrature<dimS> center_quad(p_S_center);
    FEValues<dimS> feV_S(mappingS, feS, center_quad, update_values);
    feV_S.reinit(dof_handlerS.begin_active());
    const int n_dofs_X = feX.n_dofs_per_cell();
    const int n_dofs_S = feS.n_dofs_per_cell();
    std::vector<double> center_S_shape_values;
    for (unsigned int i = 0; i < n_dofs_S; ++i)
    {
      center_S_shape_values.push_back(feV_S.shape_value(i,0));
    }
    for (const auto& cellX : dof_handlerX.active_cell_iterators())
    {
      std::vector<types::global_dof_index> local_dof_indices_X(feX.n_dofs_per_cell());
      cellX->get_dof_indices(local_dof_indices_X);
      for (auto& i : local_dof_indices_X)
      {
        solution_center_S(i) = 0.0;
        for (int j = 0 ; j < center_S_shape_values.size(); ++j)
        {
          solution_center_S(i) += center_S_shape_values[j] * solution(i*n_dofs_S+j);
        }
      }
    }

    Point<dimS> S_center;
    S_center = dof_handlerS.begin_active()->center();

    const std::string filename = "solution-2x2s-"+ std::to_string(i_slab)  + "-"+ std::to_string(cycle)  + ".vtk";
    std::cout << "  Writing solution to <" << filename << '>     ' << std::to_string(S_center(0)/numbers::PI) << ",\t" << std::to_string(S_center(1)) << std::endl;
    std::ofstream output(filename);
    DataOut<dimX> data_out;
    data_out.attach_dof_handler(dof_handlerX);
    data_out.add_data_vector(solution_center_S, "I", DataOut<dimX>::type_dof_data);
    data_out.build_patches(mappingX);
    data_out.write_vtk(output);

    {
      Vector<float> values(triangulationX.n_active_cells());
      VectorTools::integrate_difference(mappingX,
                                        dof_handlerX,
                                        solution_center_S,
                                        Functions::ZeroFunction<dimX>(),
                                        values,
                                        quadratureX,
                                        VectorTools::Linfty_norm);
      const double l_infty =
        VectorTools::compute_global_error(triangulationX,
                                          values,
                                          VectorTools::Linfty_norm);
      // std::cout << "  L-infinity norm: " << l_infty << std::endl;
    }
  }


  template <int dimX, int dimS>
  void Slab<dimX, dimS>::do_int_solution(Vector<double> & solution_int)
  {
    FEValues<dimS> feV_S(mappingS, feS, quadratureS, update_values| update_quadrature_points | update_JxW_values);
    feV_S.reinit(dof_handlerS.begin_active());
    const auto &q_points_S = feV_S.get_quadrature_points();
    const std::vector<double> &JxW_S  = feV_S.get_JxW_values();

    const int n_dofs_X = feX.n_dofs_per_cell();
    const int n_dofs_S = feS.n_dofs_per_cell();
    for (const auto& cellX : dof_handlerX.active_cell_iterators())
    {
      std::vector<types::global_dof_index> local_dof_indices_X(feX.n_dofs_per_cell());
      cellX->get_dof_indices(local_dof_indices_X);
      for (unsigned int pointS = 0; pointS < feV_S.n_quadrature_points; ++pointS)
        for (auto& i : local_dof_indices_X)
          for (int j = 0 ; j < n_dofs_S; ++j)
            solution_int(i) += feV_S.shape_value(j,pointS) * solution(i*n_dofs_S+j) * JxW_S[pointS];
    }
  }

  template <int dimX, int dimS>
  void Slab<dimX, dimS>::update_base2leaves_map(std::vector<std::unique_ptr<Slab<dimX, dimS>>> & slabs)
  {
    auto cellS = dof_handlerS.begin_active();
    for (const auto& cellX : dof_handlerX.active_cell_iterators())
    {
      std::vector<typename DoFHandler<dimX>::active_cell_iterator> leafs;
      FEValues<dimX> feV_X(mappingX, feX, quadratureX, update_values| update_quadrature_points | update_JxW_values);
      feV_X.reinit(cellX);
      const std::vector<double> &JxW_X  = feV_X.get_JxW_values();
      const auto & q_points_X = feV_X.get_quadrature_points();

      FEValues<dimS> feV_S(mappingS, feS, quadratureS, update_values| update_quadrature_points | update_JxW_values);
      feV_S.reinit(dof_handlerS.begin_active());
      const auto & q_points_S = feV_S.get_quadrature_points();
      const std::vector<double> &JxW_S  = feV_S.get_JxW_values();
      for (unsigned int pointX = 0; pointX < q_points_X.size(); ++pointX)
      {
        for (auto& slab_ptr : slabs)
        {
          auto cellX_p = GridTools::find_active_cell_around_point(slab_ptr->mappingX, slab_ptr->dof_handlerX, q_points_X[pointX]);
          leafs.push_back(cellX_p.first);
        }
      }
      base2leaves_map[cellX->id()] = leafs;
    }
  }

  template <int dimX, int dimS>
  void Slab<dimX, dimS>::update_scattering_source(std::vector<std::vector<double> > & scattering_source
                                  , const typename Triangulation<dimX>::active_cell_iterator & cellX
                                  , const std::vector<Point<dimX>> & q_points_X
                                  , std::vector<std::unique_ptr<Slab<dimX, dimS>>> & slabs)
  {
    // scattering_source[pointX][pointS] = \int I(x_pointX, s') p(s_pointS, s') ds'
    // summed over the angular cells s' of all slabs (Gauss-Seidel: the
    // current solution of every slab).
    scattering_source.assign(q_points_X.size(), std::vector<double>(angular_points.size(), 0.0));
    const std::vector<typename DoFHandler<dimX>::active_cell_iterator> &leafs = base2leaves_map.at(cellX->id());
    auto it = leafs.begin();
    std::vector<types::global_dof_index> local_dof_indices_Xp;
    std::vector<double>                  phi_Xp, I_at_Sp;
    for (unsigned int pointX = 0; pointX < q_points_X.size(); ++pointX)
    {
      for (auto& slab_ptr : slabs)
      {
        auto cellX_p = *it;
        ++it;
        // Evaluate slab_ptr's solution at the physical point q_points_X[pointX].
        // The shape functions need that point in cellX_p's *unit-cell*
        // coordinates; previously the physical point itself was passed as
        // the reference point, which is only correct if cellX_p happens to
        // be [0,1]^2.
        const Point<dimX> unit_point_Xp =
          slab_ptr->mappingX.transform_real_to_unit_cell(cellX_p, q_points_X[pointX]);

        const unsigned int n_dofs_Xp = slab_ptr->feX.n_dofs_per_cell();
        const unsigned int n_dofs_Sp = slab_ptr->feS.n_dofs_per_cell();
        local_dof_indices_Xp.resize(n_dofs_Xp);
        cellX_p->get_dof_indices(local_dof_indices_Xp);
        phi_Xp.resize(n_dofs_Xp);
        for (unsigned int iXp = 0; iXp < n_dofs_Xp; ++iXp)
          phi_Xp[iXp] = slab_ptr->feX.shape_value(iXp, unit_point_Xp);

        // I(x, s') at the angular quadrature points s' of slab_ptr
        const unsigned int n_q_Sp = slab_ptr->angular_points.size();
        I_at_Sp.assign(n_q_Sp, 0.0);
        for (unsigned int iXp = 0; iXp < n_dofs_Xp; ++iXp)
          for (unsigned int iSp = 0; iSp < n_dofs_Sp; ++iSp)
          {
            const double u = phi_Xp[iXp] * slab_ptr->solution(local_dof_indices_Xp[iXp] * n_dofs_Sp + iSp);
            for (unsigned int pointSp = 0; pointSp < n_q_Sp; ++pointSp)
              I_at_Sp[pointSp] += u * slab_ptr->angular_values[iSp][pointSp];
          }

        for (unsigned int pointS = 0; pointS < angular_points.size(); ++pointS)
          for (unsigned int pointSp = 0; pointSp < n_q_Sp; ++pointSp)
            scattering_source[pointX][pointS] += I_at_Sp[pointSp]
                                                 * getphase(angular_points[pointS], slab_ptr->angular_points[pointSp])
                                                 * slab_ptr->angular_JxW[pointSp];
      }
    }
  }

  // @sect3{The RTEProblem class}
  //
  // After this preparations, we proceed with the main class of this program,
  // called RTEProblem.
  //
  // This should all be pretty familiar to you. Interesting details will only
  // come up in the implementation of the assemble function.
  template <int dimX, int dimS>
  class RTEProblem
  {
  public:
    RTEProblem();
    void run();

  private:
    void setup_system();
    void assemble_system();
    void solve();
    void refine_grid();
    void output_results(const unsigned int cycle) const;

    std::vector<std::unique_ptr<Slab<dimX, dimS>>> slabs;
    Triangulation<dimX>   triangulationX;
    Triangulation<dimS>   triangulationS;


  };


  // We start with the constructor. The 1 in the constructor call of
  // <code>fe</code> is the polynomial degree.
  template <int dimX, int dimS>
  RTEProblem<dimX, dimS>::RTEProblem()
  {}


  template <int dimX, int dimS>
  void RTEProblem<dimX, dimS>::setup_system()
  {

    for (auto& slab_ptr : slabs)
      slab_ptr->setup_system();
    for (auto& slab_ptr : slabs)
      slab_ptr->update_base2leaves_map(slabs);
    
  }



  template <int dimX, int dimS>
  void RTEProblem<dimX, dimS>::assemble_system()
  {
    for (auto& slab_ptr : slabs)
    {
      slab_ptr->assemble_system();
    }
    
  }

  // @sect3{All the rest}
  //
  // For this simple problem we use the simplest possible solver, called
  // Richardson iteration, that represents a simple defect correction. This, in
  // combination with a block SSOR preconditioner, that uses the special block
  // matrix structure of system matrices arising from DG discretizations. The
  // size of these blocks are the number of DoFs per cell. Here, we use a SSOR
  // preconditioning as we have not renumbered the DoFs according to the flow
  // field. If the DoFs are renumbered in the downstream direction of the flow,
  // then a block Gauss-Seidel preconditioner (see the PreconditionBlockSOR
  // class with relaxation=1) does a much better job.
  template <int dimX, int dimS>
  void RTEProblem<dimX, dimS>::solve()
  {
    int i = 0;
    while (true)
    {
      double res_norm = 0.0;
      for (auto& slab_ptr : slabs)
      {
        if (i > 0)
          slab_ptr->update_scattering_rhs(slabs);
        res_norm = std::max(res_norm, slab_ptr->solve_system());
      }
      std::cout << "iteration:\t" << i << "\tres norm:\t" << res_norm << std::endl;
      if (res_norm < 1e-5)
      {
        break;
      }
      ++i;
      AssertThrow(i < 1000,
                  ExcMessage("Source iteration did not converge in 1000 iterations."));
    }
  }


  template <int dimX, int dimS>
  void RTEProblem<dimX, dimS>::refine_grid()
  {
    for (auto& slab_ptr : slabs)
      slab_ptr->refine_grid();
  }


  template <int dimX, int dimS>
  void RTEProblem<dimX, dimS>::output_results(const unsigned int cycle) const
  {
    DoFHandler<dimX> dof_handlerX(triangulationX);
    const MappingQ1<dimX> mappingX;
    const FE_DGQ<dimX> feX(1);
    dof_handlerX.distribute_dofs(feX);
    int max_dofs = 0;
    std::vector<int> ndofs;
    for (auto& slab_ptr : slabs)
      ndofs.push_back(slab_ptr->dof_handlerX.n_dofs());
    auto max_dofs_iter = std::max_element(ndofs.begin(), ndofs.end());
    max_dofs = *max_dofs_iter;
    int index_max_dofs = static_cast<int>(std::distance(ndofs.begin(), max_dofs_iter));
    Vector<double> solution_int(max_dofs);
    for (auto& slab_ptr : slabs)
    {
      slab_ptr->output_results(cycle);
      if (slab_ptr->i_slab == index_max_dofs)
        slab_ptr->do_int_solution(solution_int);
    }

    // First write the grid in eps format.
    {
      const std::string filename = "grid-" + std::to_string(cycle) + ".eps";
      deallog << "Writing grid to <" << filename << '>' << std::endl;
      std::ofstream eps_output(filename);

      GridOut grid_out;
      grid_out.write_eps(triangulationX, eps_output);
    }


    // const std::string filename = "solution-int-" + std::to_string(cycle) + ".vtk";
    // std::cout << "  Writing solution to <" << filename << '>' << std::endl;
    // std::ofstream output(filename);

    // DataOut<dimX> data_out;
    // data_out.attach_dof_handler(dof_handlerX);
    // data_out.add_data_vector(solution_int, "J", DataOut<dimX>::type_dof_data);
    // data_out.build_patches(mappingX);
    // data_out.write_vtk(output);
    
  }

  template <int dimX>
  void print_mesh_info(const Triangulation<dimX> &triangulationX,
                       const std::string &       filename)
  {
    std::cout << "Mesh info:" << std::endl
              << " dimension: " << dimX << std::endl
              << " no. of cells: " << triangulationX.n_active_cells() << std::endl;
 
    {
      std::map<types::boundary_id, unsigned int> boundary_count;
      for (const auto &face : triangulationX.active_face_iterators())
        if (face->at_boundary())
          boundary_count[face->boundary_id()]++;
 
      std::cout << " boundary indicators: ";
      for (const std::pair<const types::boundary_id, unsigned int> &pair :
           boundary_count)
        {
        std::cout << pair.first << '(' << pair.second << " times) ";
        }
      std::cout << std::endl;
    }
 
    std::ofstream out(filename);
    GridOut       grid_out;
    grid_out.write_vtu(triangulationX, out);
    std::cout << " written to " << filename << std::endl << std::endl;
  }


  // The following <code>run</code> function is similar to previous examples.
  template <int dimX, int dimS>
  void RTEProblem<dimX, dimS>::run()
  {
    for (unsigned int cycle = 0; cycle < 6; ++cycle)
    {
      std::cout << "Cycle " << cycle << std::endl;

      if (cycle == 0)
      {
        // generate space mesh
        std::ifstream spatialMeshFile("square.msh");
        if (spatialMeshFile)
        {
          GridIn<dimX> gridin;
          gridin.attach_triangulation(triangulationX);
          gridin.read_msh(spatialMeshFile);
          triangulationX.refine_global(0);
        }
        else
        {
          std::cout << "  square.msh not found: using an 8x8 mesh of the unit square"
                    << std::endl;
          GridGenerator::hyper_cube(triangulationX, 0.0, 1.0);
          triangulationX.refine_global(3);
        }


        // generate angle mesh. first axis is phi, second is mu
        Point<dimS> p1(-numbers::PI,-1), p2(numbers::PI,1);
        GridGenerator::hyper_rectangle(triangulationS, p1, p2);
        triangulationS.refine_global(0);
        
        // Init slabs based on triangulationS->num_activeCells
        for (const auto &cellS : triangulationS.active_cell_iterators())
        {
          auto slab = std::make_unique<Slab<dimX, dimS>>();
          slab->init(triangulationX, cellS);
          slabs.push_back(std::move(slab));
        }
      }
      else
        refine_grid(); // AAAAA nothing done yet


      setup_system();

      // std::cout << "  Number of degrees of freedom: " << dof_handlerX.n_dofs()
      //           << std::endl;

      assemble_system();
      solve();

      output_results(cycle);
    }
  }
} // namespace Step12


// The following <code>main</code> function is similar to previous examples as
// well, and need not be commented on.
int main()
{
  // Use all cores; set DEAL_II_NUM_THREADS=1 in the environment for a
  // serial run.
  try
    {
      Step12::RTEProblem<2,2> dgmethod;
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
