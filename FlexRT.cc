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
// for R-tree data structure to fast locate elements for a given point
// consider later if find_active_cell_around_point() is too slow.
// #include <boost/geometry.hpp>
// #include <boost/geometry/index/rtree.hpp>

#define REFINELEVEL 2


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

  // Forward declaration of the AngleExtrusion class
  template <int dimS>
  class AngleExtrusion;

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
    auto it = values.begin();
    for (unsigned int i = 0; i < points_X.size(); ++i)
    {
      for (unsigned int j = 0; j < points_S.size(); ++j)
      {
        // if (points[i](0) < 0.5)
        //   values[i] = 1.;
        // else
        //   values[i] = 0.;
        if (std::fabs(points_X[i](0) - 0.0) < 1e-10)
          *it = 1.0;
        ++it;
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



  template <int dim>
  class InternalSource : public Function<dim>
  {
  public:
    int compflag;                            
    InternalSource() = default;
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
    AssertIndexRange(component, 1);
    AssertDimension(values.size(), points.size());
    // 10exp(-1000*(X-X0)^2)
    // double z0 = 0.3, mu0 = 0.7;
    // for (unsigned int i = 0; i < values.size(); ++i)
    //   {
    //     double dz, dmu, z2, mu2;
    //     dz = points[i](0)- z0;
    //     z2 = dz * dz;
    //     dmu = points[i](1)- mu0;
    //     mu2 = dmu * dmu;
    //     values[i] = 10 * exp(-100.0 * (z2 + mu2));
    //   }
    switch (compflag)
    {
    case 1:
      for (unsigned int i = 0; i < values.size(); ++i)
      {
        double z = points[i][0];
        double mu = points[i][1];
        double I = 1+mu+z;
        double dIds = 1;
        values[i] = mu * dIds + 1.0 * I  - 0.5*(1+z);
      } 
      break;
    
    case 2:
      for (unsigned int i = 0; i < values.size(); ++i)
      {
        double z = points[i][0];
        double mu = points[i][1];
        double I = 1+mu+z;
        values[i] = I;
      } 
      break;

    
    default:
      break;
    }
  }

  template<int dimS, class Iterator>
  void Collect_neighbor_cellS(const DoFHandler<dimS>& dofhandler1, const DoFHandler<dimS>& dofhandler2,
                              std::vector<std::pair<Iterator,Iterator> >& cellSInterfaces)
  {
    for (auto& cell1: dofhandler1.active_cell_iterators())
    {
      bool is_overlapped = false; 
      Point<dimS> center1 = cell1->center();
      for (auto& cell2: dofhandler2.active_cell_iterators())
      {
        Point<dimS> center2 = cell2->center();
        if ((cell1->point_inside(center2)) || (cell2->point_inside(center1)))
        {
          is_overlapped = true;
          std::pair<Iterator, Iterator> cellSinterface(cell1, cell2);
          cellSInterfaces.push_back(cellSinterface);
        }
      }
      if (!is_overlapped)
        AssertThrow(false, dealii::ExcMessage("!is_overlapped"));
    }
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


  template <class Iterator, int dimS>
  void Get_cellX_dof_indices(const Iterator &cell,
                           std::vector<types::global_dof_index> &dofs,
                           AngleExtrusion<dimS> *angle_extr) 
  {
    int n_dofsX = cell->get_fe().dofs_per_cell;
    int n_dofsS = angle_extr->dof_handlerS.n_dofs();
    int n_dofs = n_dofsX * n_dofsS;
    dofs.resize(n_dofs);

    for (int i = 0; i < n_dofs; ++i) 
    {
      dofs[i] = angle_extr->pos + i;
    }
  }



  template <class Iterator>
  void Get_cellXS_dof_indeces(const Iterator &cellX, const Iterator &cellS, std::vector<types::global_dof_index>& dofs)
  {
    int pos = cellS->user_index();
    int n_dofsX = cellX->get_fe().dofs_per_cell;
    int n_dofsS = cellS->get_fe().dofs_per_cell;
    int n_dofs = n_dofsX * n_dofsS;
    dofs.resize(n_dofs);
    for(int i = 0; i < n_dofs; ++i)
    {
      dofs[i] = pos + i;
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

    template <class Iterator, int dimS>
    void reinit(const Iterator &cell, unsigned int dofs_per_cell,
                      std::vector<types::global_dof_index> &local_dof_indices_X,
                      int numdof_S, AngleExtrusion<dimS> *angle_extr) 
    {
      cell_matrix.reinit(dofs_per_cell, dofs_per_cell);
      cell_rhs.reinit(dofs_per_cell);

      local_dof_indices.resize(dofs_per_cell);
      Get_cellX_dof_indices(cell, local_dof_indices, angle_extr);
    } 
  };

  
  // template <int dimX, int dimS>
  // class HyperFEValues
  // {
  //   HyperFEValues();
  // };
 
  template <int dimS>
  class AngleExtrusion
  {
    public:
    AngleExtrusion();
    Triangulation<dimS>   triangulationS;
    const MappingQ1<dimS> mappingS;
    const FE_DGQ<dimS> feS;
    DoFHandler<dimS>   dof_handlerS;
    int pos;
  };

  template <int dimS>
  AngleExtrusion<dimS>::AngleExtrusion()
    : mappingS()
    , feS(1)
    , dof_handlerS(triangulationS)
    {
      
    }
    // Helper function to get cell DoF indices
    template <int dimX, int dimS>
    void Get_cellX_dof_indices(const typename DoFHandler<dimX>::active_cell_iterator &cell,
                           std::vector<types::global_dof_index> &dofs,
                           AngleExtrusion<dimS> *angle_extr) 
                           {
                              int n_dofsX = cell->get_fe().dofs_per_cell;
                              int n_dofsS = angle_extr->dof_handlerS.n_dofs();
                              int n_dofs = n_dofsX * n_dofsS;
                              dofs.resize(n_dofs);
                              for (int i = 0; i < n_dofs; ++i) 
                              {
                                 dofs[i] = angle_extr->pos + i;
                              }
                            }


  template <int dim,
            int dimS,
            int spacedim,
            typename SparsityPatternType>
  void Make_RTE_slab_sparsity_parttern(
    const DoFHandler<dim, spacedim> &dof,
    SparsityPatternType &            sparsity)
  {
    AffineConstraints<double> constraints;

    std::vector<types::global_dof_index> dofs_on_this_cell;
    std::vector<types::global_dof_index> dofs_on_other_cell;

    // TODO: in an old implementation, we used user flags before to tag
    // faces that were already touched. this way, we could reduce the work
    // a little bit. now, we instead add only data from one side. this
    // should be OK, but we need to actually verify it.

    // In case we work with a distributed sparsity pattern of Trilinos
    // type, we only have to do the work if the current cell is owned by
    // the calling processor. Otherwise, just continue.
    for (const auto &cell : dof.active_cell_iterators())
        {
          AngleExtrusion<dimS> *angle_extr_this = static_cast<AngleExtrusion<dimS>*>(cell->user_pointer());

          const unsigned int n_dofs_on_this_cell =
            angle_extr_this->dof_handlerS.n_dofs() * cell->get_fe().n_dofs_per_cell();
          dofs_on_this_cell.resize(n_dofs_on_this_cell);
          Get_cellX_dof_indices<decltype(cell), dimS>(cell, dofs_on_this_cell, angle_extr_this);
          // make sparsity pattern for this cell. if no constraints pattern
          // was given, then the following call acts as if simply no
          // constraints existed
          constraints.add_entries_local_to_global(dofs_on_this_cell,
                                                  sparsity,
                                                  true);

          for (const unsigned int face : cell->face_indices())
            {
              typename DoFHandler<dim, spacedim>::face_iterator cell_face =
                cell->face(face);
              const bool periodic_neighbor = cell->has_periodic_neighbor(face);
              if (!cell->at_boundary(face) || periodic_neighbor)
                {
                  typename DoFHandler<dim, spacedim>::level_cell_iterator
                    neighbor = cell->neighbor_or_periodic_neighbor(face);

                  // in 1d, we do not need to worry whether the neighbor
                  // might have children and then loop over those children.
                  // rather, we may as well go straight to the cell behind
                  // this particular cell's most terminal child
                  if (dim == 1)
                    while (neighbor->has_children())
                      neighbor = neighbor->child(face == 0 ? 1 : 0);

                  if (neighbor->has_children())
                    {
                      for (unsigned int sub_nr = 0;
                           sub_nr != cell_face->n_active_descendants();
                           ++sub_nr)
                        {
                          const typename DoFHandler<dim, spacedim>::
                            level_cell_iterator sub_neighbor =
                              periodic_neighbor ?
                                cell->periodic_neighbor_child_on_subface(
                                  face, sub_nr) :
                                cell->neighbor_child_on_subface(face, sub_nr);

                          AngleExtrusion<dimS> *angle_extr_other = static_cast<AngleExtrusion<dimS>*>(sub_neighbor->user_pointer());
                          const unsigned int n_dofs_on_neighbor =
                          angle_extr_other->dof_handlerS.n_dofs() * sub_neighbor->get_fe().n_dofs_per_cell();
                          dofs_on_other_cell.resize(n_dofs_on_neighbor);
                          Get_cellX_dof_indices<decltype(sub_neighbor), dimS>(sub_neighbor, dofs_on_other_cell, angle_extr_other);

                          constraints.add_entries_local_to_global(
                            dofs_on_this_cell,
                            dofs_on_other_cell,
                            sparsity,
                            true);
                          constraints.add_entries_local_to_global(
                            dofs_on_other_cell,
                            dofs_on_this_cell,
                            sparsity,
                            true);
                          // only need to add this when the neighbor is not
                          // owned by the current processor, otherwise we add
                          // the entries for the neighbor there
                          if (sub_neighbor->subdomain_id() !=
                              cell->subdomain_id())
                            constraints.add_entries_local_to_global(
                              dofs_on_other_cell,
                              sparsity,
                              true);
                        }
                    }
                  else
                    {
                      // Refinement edges are taken care of by coarser
                      // cells
                      if ((!periodic_neighbor &&
                           cell->neighbor_is_coarser(face)) ||
                          (periodic_neighbor &&
                           cell->periodic_neighbor_is_coarser(face)))
                        if (neighbor->subdomain_id() == cell->subdomain_id())
                          continue;


                      AngleExtrusion<dimS> *angle_extr_other = static_cast<AngleExtrusion<dimS>*>(neighbor->user_pointer());
                      const unsigned int n_dofs_on_neighbor =
                        angle_extr_other->dof_handlerS.n_dofs() * neighbor->get_fe().n_dofs_per_cell();
                      dofs_on_other_cell.resize(n_dofs_on_neighbor);

                      Get_cellX_dof_indices<decltype(neighbor), dimS>(neighbor, dofs_on_other_cell, angle_extr_other);


                      constraints.add_entries_local_to_global(
                        dofs_on_this_cell,
                        dofs_on_other_cell,
                        sparsity,
                        true);

                      // only need to add these in case the neighbor cell
                      // is not locally owned - otherwise, we touch each
                      // face twice and hence put the indices the other way
                      // around
                      if (!cell->neighbor_or_periodic_neighbor(face)
                             ->is_active() ||
                          (neighbor->subdomain_id() != cell->subdomain_id()))
                        {
                          constraints.add_entries_local_to_global(
                            dofs_on_other_cell,
                            dofs_on_this_cell,
                            sparsity,
                            true);
                          if (neighbor->subdomain_id() != cell->subdomain_id())
                            constraints.add_entries_local_to_global(
                              dofs_on_other_cell,
                              sparsity,
                              true);
                        }
                    }
                }
            }
        }
  }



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
                                , const typename Triangulation<dimS>::active_cell_iterator & cellS
                                , std::vector<std::unique_ptr<Slab<dimX, dimS>>> & slabs);
    void update_base2leaves_map(std::vector<std::unique_ptr<Slab<dimX, dimS>>> & slabs);
        

    // slab number
    int i_slab;
    double tol = 1e-10;
    int n_dofs;     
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
    // std::map<typename DoFHandler<dimX>::active_cell_iterator, DoFHandler<dimS> > cellX2dof_handlerS_map;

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
    private:
    std::map<CellId, std::vector<typename DoFHandler<dimX>::active_cell_iterator> > base2leaves_map;
    static int slab_next;
    AngleExtrusion<dimS> *angle_extr;
  };

  template <int dimX, int dimS>
  int Slab<dimX, dimS>::slab_next = 0;// initialize the static member

  template <int dimX, int dimS>
  Slab<dimX, dimS>::Slab()
    : mappingX(), mappingS()
    , feX(1), feS(1)
    , dof_handlerX(triangulationX), dof_handlerS(triangulationS)
    , quadratureX(feX.tensor_degree() + 1), quadratureS(feS.tensor_degree() + 1)
    , quadrature_faceX(feX.tensor_degree() + 1), quadrature_faceS(feS.tensor_degree() + 1)
  {
    i_slab = slab_next++;
  }

  template <int dimX, int dimS>
  void Slab<dimX, dimS>::init(Triangulation<dimX>&   triangulationXin, const typename Triangulation<dimS>::active_cell_iterator & cell)
  {
    triangulationX.copy_triangulation(triangulationXin);
    GridGenerator::hyper_rectangle(triangulationS, cell->vertex(0), cell->vertex(3));
    for (auto & cellX : triangulationX.active_cell_iterators())
    {
      angle_extr = new AngleExtrusion<dimS>();
      angle_extr->triangulationS.copy_triangulation(triangulationS);
      cellX->set_user_pointer(static_cast<void*>(angle_extr));
    }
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
    dof_handlerS.distribute_dofs(feS); ///
    angle_extr->dof_handlerS.distribute_dofs(angle_extr->feS);
    n_dofs = dof_handlerX.n_dofs() * angle_extr->dof_handlerS.n_dofs();
    for (auto & cellX: dof_handlerX.active_cell_iterators())
    {
      AngleExtrusion<dimS> *angle_extr = static_cast<AngleExtrusion<dimS>*>(cellX->user_pointer());
      angle_extr->dof_handlerS.distribute_dofs(feS);
      angle_extr->pos = n_dofs;
      for (auto & cellS: angle_extr->dof_handlerS.active_cell_iterators())
      {
        cellS->set_user_index(n_dofs);
        n_dofs += cellX->get_fe().dofs_per_cell * cellS->get_fe().dofs_per_cell;
      }
    }

    // We start by generating the sparsity pattern. To this end, we first fill
    // an intermediate object of type DynamicSparsityPattern with the couplings
    // appearing in the system. After building the pattern, this object is
    // copied to <code>sparsity_pattern</code> and can be discarded.

    // To build the sparsity pattern for DG discretizations, we can call the
    // function analogue to DoFTools::make_sparsity_pattern, which is called
    // DoFTools::make_flux_sparsity_pattern:
    // In this case the total n_dofs = dof_handlerX.n_dofs() * dof_handlerS.n_dofs() to fake the code for hyper elements(RTE)
    DynamicSparsityPattern dsp(n_dofs);

    // then we also need to specify the sparsity pattern for DG RTE. 
    Make_RTE_slab_sparsity_parttern<dimX, dimS, dimX, DynamicSparsityPattern>(dof_handlerX, dsp);
    const FE_DGQ<dimX> feXS(3);
    DoFHandler<dimX>   dof_handlerXS(triangulationX);
    dof_handlerXS.distribute_dofs(feXS);
    DoFTools::make_flux_sparsity_pattern(dof_handlerXS, dsp);
    sparsity_pattern.copy_from(dsp);

    // Finally, we set up the structure of all components of the linear system.
    system_matrix.reinit(sparsity_pattern);
    solution.reinit(n_dofs);
    res.reinit(n_dofs);
    right_hand_side.reinit(n_dofs);
    solution_center_S.reinit(dof_handlerX.n_dofs());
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
    for(const auto& cellX : dof_handlerX.active_cell_iterators())
    {
      FEValues<dimX> fe_X( mappingX, feX, quadratureX,      update_values |
                                                update_quadrature_points |
                                                update_JxW_values);
      fe_X.reinit(cellX);  
      const unsigned int n_dofs_X = fe_X.get_fe().n_dofs_per_cell();
      const unsigned int n_dofs = n_dofs_X * n_dofs_S;
      std::vector<types::global_dof_index> local_dof_indices_X(n_dofs_X);
      cellX->get_dof_indices(local_dof_indices_X);
      CopyData copy_data;
      copy_data.reinit(cellX, n_dofs, local_dof_indices_X, n_dofs_S, angle_extr);

      const auto &q_points = fe_X.get_quadrature_points();

      const std::vector<double> &JxW_X  = fe_X.get_JxW_values();
      const double sigma = 0.5;
      std::vector<std::vector<double> > scattering_source;
      update_scattering_source(scattering_source, cellX, cellS, slabs);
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

      right_hand_side.add(copy_data.local_dof_indices, copy_data.cell_rhs);
    }
  }




  template <int dimX, int dimS>
  void Slab<dimX, dimS>::assemble_system()
  {
    using Iterator = typename DoFHandler<dimX>::active_cell_iterator;
    BoundaryValues<dimX, dimS> boundary_function;
    InternalSource<dimX> source_function;

    // Declare `angle_extr` once outside the lambda functions
    AngleExtrusion<dimS> *angle_extr = nullptr;


    // This is the function that will be executed for each cell.
    const auto cell_worker = [&](const Iterator &  cell,
                                 ScratchData<dimX> &scratch_data,
                                 CopyData &        copy_data) { 
      angle_extr = static_cast<AngleExtrusion<dimS>*>(cell->user_pointer());
      int n_dofs_X = cell->get_fe().dofs_per_cell;
      int n_dofs_S = angle_extr->dof_handlerS.n_dofs();
      int n_dofs = n_dofs_X * n_dofs_S;
      std::vector<types::global_dof_index> local_dof_indices_X(n_dofs_X);
      cell->get_dof_indices(local_dof_indices_X);
      copy_data.reinit(cell, n_dofs, local_dof_indices_X, n_dofs_S, angle_extr);

      scratch_data.fe_values.reinit(cell);

      const auto &q_points = scratch_data.fe_values.get_quadrature_points();

      const FEValues<dimX> &      fe_X = scratch_data.fe_values;
      const std::vector<double> &JxW_X  = fe_X.get_JxW_values();
      const double beta = 1.0, kappa = 1.0, sigma = 0.5;
      std::vector<std::vector<double> > scattering_source;
      double inverse_pi = 1.0 / M_PI;


      angle_extr = static_cast<AngleExtrusion<dimS>*>(cell->user_pointer());
      int local_pos = 0;
      for (auto & cellS: angle_extr->dof_handlerS.active_cell_iterators())
      {
      // set up the angle FEValues, quadratures, dofs and jacobians outside the cell_worker, boundary_worker and face_worker
        FEValues<dimS> fe_S( angle_extr->mappingS, angle_extr->feS, quadratureS,      update_values |
                                                    update_gradients |
                                                    update_quadrature_points |
                                                    update_JxW_values);
        fe_S.reinit(cellS);
        const auto &q_points_S = fe_S.get_quadrature_points();
        const unsigned int n_dofs_S_i = fe_S.get_fe().n_dofs_per_cell();
        const std::vector<double> &JxW_S  = fe_S.get_JxW_values();
        int n_dofs_i = n_dofs_X * n_dofs_S_i;


        for (unsigned int pointX = 0; pointX < fe_X.n_quadrature_points; ++pointX)
        {
          for (unsigned int pointS = 0; pointS < fe_S.n_quadrature_points; ++pointS)
          {
            double mu = q_points_S[pointS][1];
            double phi = q_points_S[pointS][0];
            double sintheta = get_sintheta(mu);
            double cosphi = std::cos(phi);
            double sinphi = std::sin(phi);
            int i = 0, j = 0;
            for (unsigned int iX = 0; iX < n_dofs_X; ++iX)
            {
              for (unsigned int iS = 0; iS < n_dofs_S_i; ++iS)
              {
                i = iX * n_dofs_S_i + iS + local_pos;
                for (unsigned int jX = 0; jX < n_dofs_X; ++jX)
                {
                  for (unsigned int jS = 0; jS < n_dofs_S_i; ++jS)
                  {
                    // transform iX, iS into i
                    // iS               0	1
                    // iX               0	1	2	3
                    // i = iX * 2 + iS  0	1	2	3	4	5	6	7 
                    j = jX * n_dofs_S_i + jS + local_pos;
                    // for shape_value, since space and agnle are cross product, it simply just multiplies.
                    copy_data.cell_matrix(i, j) +=
                      (fe_X.shape_value(iX, pointX) * fe_S.shape_value(iS, pointS) // \phi_i
                      * (fe_X.shape_grad(jX, pointX)[0] * fe_S.shape_value(jS, pointS) * sintheta * cosphi
                        +fe_X.shape_grad(jX, pointX)[1] * fe_S.shape_value(jS, pointS) * sintheta * sinphi)
                      + beta * fe_X.shape_value(iX, pointX) * fe_S.shape_value(iS, pointS) 
                        * fe_X.shape_value(jX, pointX) * fe_S.shape_value(jS, pointS))  // \nabla \phi_j
                      * JxW_X[pointX] * JxW_S[pointS];                   // dx
                  }
                }
              }
            }
          }
        }
        local_pos += n_dofs_i;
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

      std::vector<Point<dimS>> q_points_S;
      std::vector<double> g(q_points.size() * q_points_S.size());
      angle_extr = static_cast<AngleExtrusion<dimS>*>(cell->user_pointer());
      int local_pos = 0;
      for (auto & cellS: angle_extr->dof_handlerS.active_cell_iterators())
      {
      // set up the angle FEValues, quadratures, dofs and jacobians outside the cell_worker, boundary_worker and face_worker
        FEValues<dimS> fe_S( angle_extr->mappingS, angle_extr->feS, quadratureS,      update_values |
                                                    update_gradients |
                                                    update_quadrature_points |
                                                    update_JxW_values);
        fe_S.reinit(cellS);
        const auto &q_points_S = fe_S.get_quadrature_points();
        g.resize(q_points.size() * q_points_S.size());
        boundary_function.value_list(q_points, q_points_S, g);

        const unsigned int n_dofs_S_i = fe_S.get_fe().n_dofs_per_cell();
        const std::vector<double> &JxW_S  = fe_S.get_JxW_values();
        int n_dofs_i = n_facet_dofs * n_dofs_S_i;
        for (unsigned int pointX = 0; pointX < q_points.size(); ++pointX)
        {
          for (unsigned int pointS = 0; pointS < fe_S.n_quadrature_points; ++pointS)
          {
            double mu = q_points_S[pointS][1];
            double phi = q_points_S[pointS][0];
            double sintheta = get_sintheta(mu);
            double cosphi = std::cos(phi);
            double sinphi = std::sin(phi);
            Tensor<1, dimS> s;
            s[0] = cosphi * sintheta;
            s[1] = sinphi * sintheta;
            const double s_dot_n = s * normals[pointX];

            if (s_dot_n < tol)
            {
              for (unsigned int iX = 0; iX < n_facet_dofs; ++iX)
              {
                for (unsigned int iS = 0; iS < n_dofs_S_i; ++iS)
                {
                  int i = iX * n_dofs_S_i + iS + local_pos;
                  copy_data.cell_rhs(i) += -fe_face.shape_value(iX, pointX) * fe_S.shape_value(iS, pointS) // 
                                          * g[pointX]                     // 
                                          * s_dot_n  // 
                                          * JxW_X[pointX] * JxW_S[pointS]; // 
                  for (unsigned int jX = 0; jX < n_facet_dofs; ++jX)
                  {
                    for (unsigned int jS = 0; jS < n_dofs_S_i; ++jS)
                    {
                      int j = jX * n_dofs_S_i + jS + local_pos;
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
        local_pos += n_dofs_i;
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

      angle_extr = static_cast<AngleExtrusion<dimS>*>(cell->user_pointer());
      AngleExtrusion<dimS> *nei_angle_extr = static_cast<AngleExtrusion<dimS>*>(ncell->user_pointer());
      std::vector<std::pair<Iterator, Iterator> > cellSInterfaces;
      Collect_neighbor_cellS(angle_extr->dof_handlerS, nei_angle_extr->dof_handlerS, cellSInterfaces);

      copy_data.face_data.emplace_back();
      CopyDataFace &copy_data_face = copy_data.face_data.back();

      const unsigned int n_dofs_X        = fe_iv.n_current_interface_dofs();
      int n_dofs_S = angle_extr->dof_handlerS.n_dofs();
      const unsigned int n_dofs = n_dofs_X * n_dofs_S;
      std::vector<types::global_dof_index> joint_dof_indices_X;
      joint_dof_indices_X = fe_iv.get_interface_dof_indices();
      Local_dof_indices4Hypercells(joint_dof_indices_X, n_dofs_S, copy_data_face.joint_dof_indices);

      FEValues<dimS> fe_S( angle_extr->mappingS, angle_extr->feS, quadratureS,      update_values |
                                                    update_gradients |
                                                    update_quadrature_points |
                                                    update_JxW_values);

      copy_data_face.cell_matrix.reinit(n_dofs, n_dofs);
      const auto &q_points_S = fe_S.get_quadrature_points();

      const std::vector<double> &        JxW_X     = fe_iv.get_JxW_values();
      const std::vector<double> &        JxW_S     = fe_S.get_JxW_values();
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
          Tensor<1, dimS> s;
          s[0] = cosphi * sintheta;
          s[1] = sinphi * sintheta;
          const double s_dot_n = s * normals[pointX];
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
  }


  template <int dimX, int dimS>
  double Slab<dimX, dimS>::solve_system()
  {
    SolverControl                    solver_control(1000, 1e-12);

    SolverGMRES<Vector<double>> solver(solver_control);

    PreconditionBlockSSOR<SparseMatrix<double>> preconditioner;

    // then assign the matrix to it and set the right block size:
    preconditioner.initialize(system_matrix, feX.n_dofs_per_cell()*feS.n_dofs_per_cell());
    // const std::string filename = "solution-0.txt";
    // std::cout << "  Writing matrix to <" << filename << '>' << std::endl;
    // std::ofstream output(filename);
    // system_matrix.print(output,false,false);
    // right_hand_side.print(output);
    // After these preparations we are ready to start the linear solver.
    const Vector<double> solution_old = solution;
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
        solution_center_S(i) *= 1.0/(5.670374419e-8);
        solution_center_S(i) = pow(solution_center_S(i),0.25);
      }
    }

    Point<dimS> S_center;
    S_center = dof_handlerS.begin_active()->center();

    const std::string filename = "FlexRT-"+ std::to_string(i_slab)  + "-"+ std::to_string(cycle)  + ".vtk";
    std::cout << "  Writing solution to <" << filename << '>     ' << std::to_string(S_center(0)/numbers::PI) << ",\t" << std::to_string(S_center(1)) << std::endl;
    std::ofstream output(filename);
    DataOut<dimX> data_out;
    data_out.attach_dof_handler(dof_handlerX);
    data_out.add_data_vector(solution_center_S, "T", DataOut<dimX>::type_dof_data);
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
                                  , const typename Triangulation<dimS>::active_cell_iterator & cellS
                                  , std::vector<std::unique_ptr<Slab<dimX, dimS>>> & slabs)
  {
    FEValues<dimX> feV_X(mappingX, feX, quadratureX, update_values| update_quadrature_points | update_JxW_values);
    feV_X.reinit(cellX);
    const std::vector<double> &JxW_X  = feV_X.get_JxW_values();
    const auto & q_points_X = feV_X.get_quadrature_points();
    scattering_source.resize(q_points_X.size());

    FEValues<dimS> feV_S(mappingS, feS, quadratureS, update_values| update_quadrature_points | update_JxW_values);
    feV_S.reinit(cellS);
    const auto & q_points_S = feV_S.get_quadrature_points();
    const std::vector<double> &JxW_S  = feV_S.get_JxW_values();
    std::vector<typename DoFHandler<dimX>::active_cell_iterator> leafs = base2leaves_map[cellX->id()];
    auto it = leafs.begin();
    for (unsigned int pointX = 0; pointX < q_points_X.size(); ++pointX)
    {
      scattering_source[pointX].resize(q_points_S.size(), 0.0);
      for (auto& slab_ptr : slabs)
      {
        auto cellX_p = *it;
        ++it;
        // find cellX_p in slab_ptr
        const Quadrature<dimX> q_point_Xp(q_points_X[pointX]);
        FEValues<dimX> feV_Xp(slab_ptr->mappingX, slab_ptr->feX, q_points_X[pointX], update_values| update_quadrature_points | update_JxW_values);
        feV_Xp.reinit(cellX_p);

        FEValues<dimS> feV_Sp(slab_ptr->mappingS, slab_ptr->feS, slab_ptr->quadratureS, update_values| update_quadrature_points | update_JxW_values);
        auto cellS_p = slab_ptr->dof_handlerS.begin_active();
        feV_Sp.reinit(cellS_p);
        const auto & q_points_Sp = feV_Sp.get_quadrature_points();
        const std::vector<double> &JxW_Sp  = feV_Sp.get_JxW_values();

        const int n_dofs_Xp = slab_ptr->feX.n_dofs_per_cell();
        const int n_dofs_Sp = slab_ptr->feS.n_dofs_per_cell();
        std::vector<types::global_dof_index> local_dof_indices_Xp(n_dofs_Xp);
        std::vector<types::global_dof_index> local_dof_indices_p(n_dofs_Xp * n_dofs_Sp);
        cellX_p->get_dof_indices(local_dof_indices_Xp);
        Local_dof_indices4Hypercells(local_dof_indices_Xp, n_dofs_Sp, local_dof_indices_p);
        for (unsigned int pointS = 0; pointS < feV_S.n_quadrature_points; ++pointS)
        {
          for (unsigned int pointSp = 0; pointSp < feV_Sp.n_quadrature_points; ++pointSp)
          {
            int i = 0;
            for (unsigned int iXp = 0; iXp < n_dofs_Xp; ++iXp)
            {
              for (unsigned int iSp = 0; iSp < n_dofs_Sp; ++iSp)
              {
                i = local_dof_indices_Xp[iXp] * n_dofs_Sp + iSp;
                scattering_source[pointX][pointS] += feV_Xp.shape_value(iXp, 0) * feV_Sp.shape_value(iSp, pointSp) * slab_ptr->res(i)
                                                    * getphase(q_points_S[pointS], q_points_Sp[pointSp])
                                                    * JxW_Sp[pointSp];
              }
            }
          }
        }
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
    {
      slab_ptr->setup_system();
      slab_ptr->update_base2leaves_map(slabs);
    }
    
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
      if (res_norm < 1e-10)
      {
        break;
      }
      ++i;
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
      // if (slab_ptr->i_slab == index_max_dofs)
      //   slab_ptr->do_int_solution(solution_int);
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
    for (unsigned int cycle = 0; cycle < 5; ++cycle)
    {
      std::cout << "Cycle " << cycle << std::endl;

      if (cycle == 0)
      {
        // generate space mesh
        GridGenerator::hyper_cube(triangulationX);
        triangulationX.refine_global(REFINELEVEL);
        // generate angle mesh. first axis is phi, second is mu
        Point<dimS> p1(-numbers::PI,-1), p2(numbers::PI,1);
        GridGenerator::hyper_rectangle(triangulationS, p1, p2);
        triangulationS.refine_global(2);
        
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

      // // std::cout << "  Number of degrees of freedom: " << dof_handlerX.n_dofs()
      //           // << std::endl;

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
  dealii::MultithreadInfo::set_thread_limit(1);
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
