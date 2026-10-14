/* ---------------------------------------------------------------------
 *
 * Shared-memory parallel building blocks for the plane-parallel DG RTE
 * solvers (plane_parallel.cc, plane_parallel_phase.cc):
 *
 *  - TransportSweepPreconditioner: exact block-triangular solve ("transport
 *    sweep") for upwind DG matrices, processed in parallel wavefronts.
 *  - make_cell_block_sparsity(): sparsity pattern of a DG operator in which
 *    every cell couples to itself, its face neighbours and an optional list
 *    of further cells, built in parallel.
 *  - l2_difference_nested(): exact L2 distance between two DG solutions on
 *    nested refinements of the same coarse mesh, in parallel.
 *
 * ---------------------------------------------------------------------
 */
#ifndef rte_parallel_tools_h
#define rte_parallel_tools_h

#include <deal.II/base/array_view.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/parallel.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <vector>

namespace RTETools
{
  using namespace dealii;

  // Exact inverse of a block matrix A whose blocks (one per cell, the dofs
  // of each cell contiguous) can be ordered such that every block row only
  // couples to blocks earlier in the order. This holds for the upwind DG
  // discretization of the transport operator mu d/dz (plus any cell-local
  // terms): the test function of a face term always lives on the downwind
  // cell, so cell K only depends on its upwind neighbours.
  //
  // initialize() builds the dependency graph from the nonzero off-diagonal
  // blocks and groups the cells into wavefronts ("levels") of mutually
  // independent cells; vmult() solves A x = b level by level, all cells of
  // a level in parallel.
  //
  // If the graph has a cycle -- e.g. on general quadrilateral meshes, where
  // s.n changes sign on a face within the range of directions of one
  // angular cell, so that two neighbours are upwind of each other for
  // different directions -- and no `priority` is given, initialize()
  // returns false and the object must not be used. With a priority per
  // block (e.g. the projection of the cell centre on the mean direction),
  // cycles are broken by lagging couplings: whenever no block is ready,
  // the unprocessed block with the smallest priority is processed next and
  // its still unresolved couplings are dropped from the sweep. vmult() is
  // then an approximate inverse (a preconditioner for GMRES); is_exact()
  // tells whether anything was lagged. Without cycles nothing is lagged
  // and the result is the same as without priority.
  class TransportSweepPreconditioner
  {
  public:
    bool initialize(const SparseMatrix<double> &A,
                    const unsigned int          block_size,
                    const std::vector<double> * priority = nullptr)
    {
      bs              = block_size;
      const auto n    = A.m();
      AssertThrow(n % bs == 0, ExcMessage("matrix size is not a multiple of the block size"));
      n_blocks        = n / bs;

      inv_diag.assign(n_blocks * bs * bs, 0.0);
      off_row_start.assign(n + 1, 0);
      off_col.clear();
      off_val.clear();
      std::vector<std::vector<unsigned int>> deps(n_blocks);

      for (types::global_dof_index row = 0; row < n; ++row)
      {
        const unsigned int b = row / bs;
        for (auto it = A.begin(row); it != A.end(row); ++it)
        {
          const unsigned int col = it->column();
          const double       v   = it->value();
          if (col / bs == b)
            inv_diag[(b * bs + row % bs) * bs + col % bs] = v;
          else if (v != 0.0)
          {
            off_col.push_back(col);
            off_val.push_back(v);
            deps[b].push_back(col / bs);
          }
        }
        off_row_start[row + 1] = off_col.size();
      }

      // invert the diagonal blocks
      parallel::apply_to_subranges(
        0u,
        n_blocks,
        [&](const unsigned int begin, const unsigned int end) {
          FullMatrix<double> D(bs, bs);
          for (unsigned int b = begin; b < end; ++b)
          {
            for (unsigned int i = 0; i < bs; ++i)
              for (unsigned int j = 0; j < bs; ++j)
                D(i, j) = inv_diag[(b * bs + i) * bs + j];
            D.gauss_jordan();
            for (unsigned int i = 0; i < bs; ++i)
              for (unsigned int j = 0; j < bs; ++j)
                inv_diag[(b * bs + i) * bs + j] = D(i, j);
          }
        },
        256);

      // wavefront levels by Kahn's algorithm: level(b) = 1 + max level(deps)
      std::vector<std::vector<unsigned int>> dependents(n_blocks);
      std::vector<unsigned int>              n_open(n_blocks, 0);
      for (unsigned int b = 0; b < n_blocks; ++b)
      {
        std::sort(deps[b].begin(), deps[b].end());
        deps[b].erase(std::unique(deps[b].begin(), deps[b].end()), deps[b].end());
        n_open[b] = deps[b].size();
        for (const unsigned int d : deps[b])
          dependents[d].push_back(b);
      }
      std::vector<unsigned int> level(n_blocks, 0), order;
      std::vector<bool>         done(n_blocks, false);
      order.reserve(n_blocks);
      for (unsigned int b = 0; b < n_blocks; ++b)
        if (n_open[b] == 0)
          order.push_back(b);
      n_lagged = 0;
      std::vector<unsigned int> by_priority; // for breaking cycles
      std::size_t               next_candidate = 0;
      for (std::size_t k = 0;; ++k)
      {
        if (k == order.size())
        {
          if (order.size() == n_blocks)
            break;
          if (priority == nullptr)
            return false; // cyclic dependencies: not a sweepable matrix
          if (by_priority.empty())
          {
            by_priority.resize(n_blocks);
            for (unsigned int b = 0; b < n_blocks; ++b)
              by_priority[b] = b;
            std::sort(by_priority.begin(), by_priority.end(),
                      [&](const unsigned int a, const unsigned int b) {
                        return (*priority)[a] < (*priority)[b];
                      });
          }
          while (n_open[by_priority[next_candidate]] == 0 || done[by_priority[next_candidate]])
            ++next_candidate;
          // lag the unresolved couplings of the most upstream waiting block
          const unsigned int b = by_priority[next_candidate];
          std::vector<unsigned int> kept;
          for (const unsigned int d : deps[b])
            if (done[d])
              kept.push_back(d);
            else
              ++n_lagged;
          deps[b] = kept;
          n_open[b] = 0;
          level[b]  = 0;
          for (const unsigned int d : kept)
            level[b] = std::max(level[b], level[d] + 1);
          order.push_back(b);
        }
        const unsigned int b = order[k];
        done[b]              = true;
        for (const unsigned int c : dependents[b])
          if (!done[c] && n_open[c] > 0)
          {
            level[c] = std::max(level[c], level[b] + 1);
            if (--n_open[c] == 0)
              order.push_back(c);
          }
      }
      if (n_lagged > 0)
      {
        // drop the lagged couplings from the stored off-diagonal entries
        std::vector<unsigned int> new_start(off_row_start.size(), 0), new_col;
        std::vector<double>       new_val;
        for (types::global_dof_index row = 0; row < n; ++row)
        {
          const auto &kept = deps[row / bs];
          for (unsigned int e = off_row_start[row]; e < off_row_start[row + 1]; ++e)
            if (std::binary_search(kept.begin(), kept.end(), off_col[e] / bs))
            {
              new_col.push_back(off_col[e]);
              new_val.push_back(off_val[e]);
            }
          new_start[row + 1] = new_col.size();
        }
        off_row_start.swap(new_start);
        off_col.swap(new_col);
        off_val.swap(new_val);
      }

      const unsigned int n_lev = n_blocks == 0 ? 0 : *std::max_element(level.begin(), level.end()) + 1;
      level_start.assign(n_lev + 1, 0);
      for (unsigned int b = 0; b < n_blocks; ++b)
        ++level_start[level[b] + 1];
      for (unsigned int l = 0; l < n_lev; ++l)
        level_start[l + 1] += level_start[l];
      level_blocks.resize(n_blocks);
      std::vector<unsigned int> fill(level_start.begin(), level_start.end() - 1);
      for (unsigned int b = 0; b < n_blocks; ++b)
        level_blocks[fill[level[b]]++] = b;
      return true;
    }

    void vmult(Vector<double> &dst, const Vector<double> &src) const
    {
      for (unsigned int l = 0; l + 1 < level_start.size(); ++l)
      {
        const auto sweep = [&](const unsigned int begin, const unsigned int end) {
          std::vector<double> r(bs);
          for (unsigned int k = begin; k < end; ++k)
          {
            const unsigned int b = level_blocks[k];
            for (unsigned int i = 0; i < bs; ++i)
            {
              const unsigned int row = b * bs + i;
              double             v   = src(row);
              for (unsigned int e = off_row_start[row]; e < off_row_start[row + 1]; ++e)
                v -= off_val[e] * dst(off_col[e]);
              r[i] = v;
            }
            const double *Dinv = &inv_diag[b * bs * bs];
            for (unsigned int i = 0; i < bs; ++i)
            {
              double v = 0;
              for (unsigned int j = 0; j < bs; ++j)
                v += Dinv[i * bs + j] * r[j];
              dst(b * bs + i) = v;
            }
          }
        };
        const unsigned int begin = level_start[l], end = level_start[l + 1];
        if (end - begin < 2 * grain_size)
          sweep(begin, end);
        else
          parallel::apply_to_subranges(begin, end, sweep, grain_size);
      }
    }

    unsigned int n_levels() const
    {
      return level_start.empty() ? 0 : level_start.size() - 1;
    }

    // true if no coupling had to be lagged, i.e. vmult() is the exact inverse
    bool is_exact() const
    {
      return n_lagged == 0;
    }

    // number of lagged block couplings
    unsigned int n_lagged_couplings() const
    {
      return n_lagged;
    }

  private:
    static constexpr unsigned int grain_size = 128;

    unsigned int              bs       = 1;
    unsigned int              n_blocks = 0;
    unsigned int              n_lagged = 0;
    std::vector<double>       inv_diag;
    std::vector<unsigned int> off_row_start, off_col;
    std::vector<double>       off_val;
    std::vector<unsigned int> level_start, level_blocks;
  };


  // Sparsity pattern of a DG operator in which every active cell couples to
  // itself, to its face neighbours (flux terms) and to the cells listed in
  // extra_cells[cell->active_cell_index()] (may be empty, e.g. for the
  // scattering column). All rows of a cell share one column set, which is
  // computed once per cell, in parallel.
  template <int dim>
  void make_cell_block_sparsity(
    const DoFHandler<dim> &                                            dof_handler,
    const std::vector<typename DoFHandler<dim>::active_cell_iterator> &active_cells,
    const std::vector<std::vector<unsigned int>> &                     extra_cells,
    SparsityPattern &                                                  sparsity)
  {
    const unsigned int n_cells       = active_cells.size();
    const unsigned int dofs_per_cell = dof_handler.get_fe().n_dofs_per_cell();
    std::vector<std::vector<types::global_dof_index>> cell_columns(n_cells);

    parallel::apply_to_subranges(
      0u,
      n_cells,
      [&](const unsigned int begin, const unsigned int end) {
        std::vector<types::global_dof_index> dofs(dofs_per_cell);
        for (unsigned int k = begin; k < end; ++k)
        {
          std::vector<types::global_dof_index> &cols = cell_columns[k];
          const auto add_cell = [&](const auto &c) {
            c->get_dof_indices(dofs);
            cols.insert(cols.end(), dofs.begin(), dofs.end());
          };
          const auto &cell = active_cells[k];
          add_cell(cell);
          if (!extra_cells.empty())
            for (const unsigned int b : extra_cells[k])
              add_cell(active_cells[b]);
          for (const unsigned int f : cell->face_indices())
            if (!cell->at_boundary(f))
            {
              if (cell->neighbor(f)->has_children())
                for (unsigned int sf = 0; sf < cell->face(f)->n_children(); ++sf)
                  add_cell(cell->neighbor_child_on_subface(f, sf));
              else
                add_cell(cell->neighbor(f));
            }
          std::sort(cols.begin(), cols.end());
          cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        }
      },
      16);

    std::vector<ArrayView<const types::global_dof_index>> rows(dof_handler.n_dofs());
    std::vector<types::global_dof_index>                  dofs(dofs_per_cell);
    for (unsigned int k = 0; k < n_cells; ++k)
    {
      active_cells[k]->get_dof_indices(dofs);
      for (const auto i : dofs)
        rows[i] = make_array_view(cell_columns[k]);
    }
    sparsity.copy_from(dof_handler.n_dofs(), dof_handler.n_dofs(), rows.begin(), rows.end());
  }


  // Geometry of a cell with the d-linear (Q1) mapping through its vertices,
  // i.e. MappingQ1 for straight-sided cells: x(xi), and JxW at quadrature
  // point xi with weight w.
  template <int dim, class CellIterator>
  Point<dim> q1_map(const CellIterator &cell, const Point<dim> &xi)
  {
    Point<dim> x;
    for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
      x += GeometryInfo<dim>::d_linear_shape_function(xi, v) * cell->vertex(v);
    return x;
  }

  template <int dim, class CellIterator>
  double q1_JxW(const CellIterator &cell, const Point<dim> &xi, const double w)
  {
    Tensor<2, dim> J;
    for (const unsigned int v : GeometryInfo<dim>::vertex_indices())
      J += outer_product(cell->vertex(v),
                         GeometryInfo<dim>::d_linear_shape_function_gradient(xi, v));
    return w * determinant(J);
  }

  // Reference coordinates, in an ancestor cell, of the point with reference
  // coordinates xi in a descendant reached through `path` (child indices,
  // from the ancestor downwards). Exact for refinements of straight-sided
  // cells (no curved manifolds): the child's Q1 map is the parent's map
  // restricted to the child.
  template <int dim>
  Point<dim> to_ancestor_coordinates(Point<dim> xi, const ArrayView<const std::uint8_t> &path)
  {
    for (unsigned int k = path.size(); k-- > 0;)
      xi = GeometryInfo<dim>::child_to_cell_coordinates(xi, path[k]);
    return xi;
  }


  // ||u - v||_{L2} for DG solutions u (on dof_u) and v (on dof_v) whose
  // triangulations are (isotropic) refinements of the same coarse mesh of
  // straight-sided cells. Every active cell of one mesh is either contained
  // in an active cell of the other or is a union of them, so the integral
  // is computed exactly on the finer of each pair of overlapping cells; the
  // point's coordinates in the coarser cell follow from the refinement path
  // (no point location or Newton iteration, unlike Functions::FEFieldFunction).
  template <int dim>
  double l2_difference_nested(const DoFHandler<dim> &dof_u,
                              const Vector<double> & u,
                              const DoFHandler<dim> &dof_v,
                              const Vector<double> & v,
                              const unsigned int     n_q_points_1d)
  {
    const FiniteElement<dim> &fe_u = dof_u.get_fe();
    const FiniteElement<dim> &fe_v = dof_v.get_fe();
    const QGauss<dim>         quadrature(n_q_points_1d);

    std::vector<typename DoFHandler<dim>::active_cell_iterator> cells_v;
    cells_v.reserve(dof_v.get_triangulation().n_active_cells());
    for (const auto &cell : dof_v.active_cell_iterators())
      cells_v.push_back(cell);

    // Shape values at the quadrature points are precomputed: constructing
    // FEValues objects takes a process-wide lock in deal.II (Subscriptor)
    // and serialises concurrent callers.
    const unsigned int  nq = quadrature.size();
    std::vector<double> shape_u(fe_u.n_dofs_per_cell() * nq), shape_v(fe_v.n_dofs_per_cell() * nq);
    for (unsigned int q = 0; q < nq; ++q)
    {
      for (unsigned int i = 0; i < fe_u.n_dofs_per_cell(); ++i)
        shape_u[i * nq + q] = fe_u.shape_value(i, quadrature.point(q));
      for (unsigned int i = 0; i < fe_v.n_dofs_per_cell(); ++i)
        shape_v[i * nq + q] = fe_v.shape_value(i, quadrature.point(q));
    }
    const auto evaluate = [](const auto &cell, const FiniteElement<dim> &fe,
                             const Vector<double> &sol, const Point<dim> &xi,
                             std::vector<types::global_dof_index> &dofs) {
      cell->get_dof_indices(dofs);
      double val = 0;
      for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
        val += sol(dofs[i]) * fe.shape_value(i, xi);
      return val;
    };

    const auto integrate = [&](const unsigned int begin, const unsigned int end) -> double {
      std::vector<types::global_dof_index> dofs_u(fe_u.n_dofs_per_cell()), dofs_v(fe_v.n_dofs_per_cell());
      double sum = 0;
      for (unsigned int k = begin; k < end; ++k)
      {
        const auto &cell_v = cells_v[k];
        // descend in u's mesh along cell_v's path from the coarse cell
        const CellId id   = cell_v->id();
        const auto   path = id.get_child_indices();
        auto         cell_u = dof_u.get_triangulation().create_cell_iterator(
          CellId(id.get_coarse_cell_id(), std::vector<std::uint8_t>()));
        typename DoFHandler<dim>::cell_iterator cu(&dof_u.get_triangulation(),
                                                   cell_u->level(), cell_u->index(), &dof_u);
        for (const auto c : path)
        {
          if (!cu->has_children())
            break;
          cu = cu->child(c);
        }
        if (!cu->has_children())
        {
          // cell_v is contained in the active cell cu: integrate on cell_v
          const ArrayView<const std::uint8_t> down(path.data() + cu->level(),
                                                   path.size() - cu->level());
          cell_v->get_dof_indices(dofs_v);
          for (unsigned int q = 0; q < nq; ++q)
          {
            double val_v = 0;
            for (unsigned int i = 0; i < dofs_v.size(); ++i)
              val_v += v(dofs_v[i]) * shape_v[i * nq + q];
            const Point<dim> xi_u = to_ancestor_coordinates(quadrature.point(q), down);
            const double     d    = evaluate(cu, fe_u, u, xi_u, dofs_u) - val_v;
            sum += d * d * q1_JxW(cell_v, quadrature.point(q), quadrature.weight(q));
          }
        }
        else
        {
          // cell_v is a union of active cells of u's mesh: integrate on those
          for (const auto &child : GridTools::get_active_child_cells<DoFHandler<dim>>(cu))
          {
            const CellId child_id = child->id();
            const auto   cpath    = child_id.get_child_indices();
            const ArrayView<const std::uint8_t> down(cpath.data() + cell_v->level(),
                                                     cpath.size() - cell_v->level());
            child->get_dof_indices(dofs_u);
            for (unsigned int q = 0; q < nq; ++q)
            {
              double val_u = 0;
              for (unsigned int i = 0; i < dofs_u.size(); ++i)
                val_u += u(dofs_u[i]) * shape_u[i * nq + q];
              const Point<dim> xi_v = to_ancestor_coordinates(quadrature.point(q), down);
              const double     d    = val_u - evaluate(cell_v, fe_v, v, xi_v, dofs_v);
              sum += d * d * q1_JxW(child, quadrature.point(q), quadrature.weight(q));
            }
          }
        }
      }
      return sum;
    };

    const double sum = parallel::accumulate_from_subranges<double>(
      integrate, 0u, static_cast<unsigned int>(cells_v.size()), 1024);
    return std::sqrt(sum);
  }
} // namespace RTETools

#endif
