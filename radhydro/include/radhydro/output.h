/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: output.
 *
 *   write_vtk()            legacy VTK (ASCII, unstructured grid), one file
 *                          written by rank 0 with the leaves of all ranks
 *                          in global order
 *   write_state_csv()      the conserved state of every leaf in global
 *                          order (partition independent: used to compare
 *                          runs with different numbers of ranks)
 *   write_radial_profile() volume weighted averages of rho and p in
 *                          shells of the radius (axisymmetric and
 *                          Cartesian runs of the same spherical problem
 *                          are directly comparable)
 *   write_diagnostics_csv() one line per output step
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_output_h
#define radhydro_output_h

#include <radhydro/fluid_solver.h>
#include <radhydro/state.h>

#include <mpi.h>

#include <array>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace radhydro
{
  // concatenate the local arrays of all ranks on rank 0, in rank order
  // (= global leaf order)
  inline void gather_doubles(MPI_Comm comm, const std::vector<double> &local, std::vector<double> &global)
  {
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);
    int n = int(local.size());
    std::vector<int> counts(P, 0), displs(P, 0);
    MPI_Gather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
    int total = 0;
    if (rank == 0)
      for (int r = 0; r < P; ++r)
      {
        displs[r] = total;
        total += counts[r];
      }
    global.assign(rank == 0 ? size_t(total) : 0, 0.0);
    MPI_Gatherv(local.data(), n, MPI_DOUBLE, global.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, comm);
  }


  template <int D>
  std::array<int, 1 << D> vtk_vertex_order()
  {
    std::array<int, 1 << D> o{};
    if (D == 2)
    {
      const int t[4] = {0, 1, 3, 2};
      for (int i = 0; i < 4; ++i)
        o[i] = t[i];
    }
    else if (D == 3)
    {
      const int t[8] = {0, 1, 3, 2, 4, 5, 7, 6};
      for (int i = 0; i < 8; ++i)
        o[i] = t[i];
    }
    else
      for (int i = 0; i < (1 << D); ++i)
        o[i] = i;
    return o;
  }


  template <int D>
  void write_vtk(const FluidSolver<D> &s, const std::string &path)
  {
    constexpr int nv = 1 << D;
    const int     n_var = Layout<D>::n_var;
    const int32_t n     = s.n_local();

    std::vector<double> box(size_t(n) * 2 * D), data(size_t(n) * (n_var + D + 2));
    double              W[Layout<D>::n_prim];
    for (int32_t i = 0; i < n; ++i)
    {
      const auto &c  = s.forest().local_cell(i);
      const auto  lo = s.geometry().lo_corner(c), hi = s.geometry().hi_corner(c);
      for (int d = 0; d < D; ++d)
      {
        box[size_t(i) * 2 * D + d]         = lo[d];
        box[size_t(i) * 2 * D + D + d]     = hi[d];
      }
      s.primitives(i, W);
      double *p = &data[size_t(i) * (n_var + D + 2)];
      for (int v = 0; v < n_var; ++v)
        p[v] = s.state()[size_t(i) * n_var + v];
      for (int d = 0; d < D; ++d)
        p[n_var + d] = W[1 + d];
      p[n_var + D]     = W[D + 1];
      p[n_var + D + 1] = s.eos().has_temperature() ? s.eos().temperature(W[0], W[D + 1]) : 0.0;
    }
    std::vector<double> gbox, gdata;
    gather_doubles(s.mpi_comm(), box, gbox);
    gather_doubles(s.mpi_comm(), data, gdata);

    int rank;
    MPI_Comm_rank(s.mpi_comm(), &rank);
    if (rank != 0)
      return;

    const size_t nc = gdata.size() / (n_var + D + 2);
    const auto   order = vtk_vertex_order<D>();
    FILE *       f     = std::fopen(path.c_str(), "w");
    if (!f)
      return;
    std::fprintf(f, "# vtk DataFile Version 3.0\nradhydro fluid\nASCII\nDATASET UNSTRUCTURED_GRID\n");
    std::fprintf(f, "POINTS %zu double\n", nc * nv);
    for (size_t c = 0; c < nc; ++c)
      for (int k = 0; k < nv; ++k)
      {
        const int b = order[k];
        for (int d = 0; d < D; ++d)
          std::fprintf(f, "%.17g ", (b >> d) & 1 ? gbox[c * 2 * D + D + d] : gbox[c * 2 * D + d]);
        std::fprintf(f, "\n");
      }
    std::fprintf(f, "CELLS %zu %zu\n", nc, nc * (nv + 1));
    for (size_t c = 0; c < nc; ++c)
    {
      std::fprintf(f, "%d", nv);
      for (int k = 0; k < nv; ++k)
        std::fprintf(f, " %zu", c * nv + k);
      std::fprintf(f, "\n");
    }
    std::fprintf(f, "CELL_TYPES %zu\n", nc);
    for (size_t c = 0; c < nc; ++c)
      std::fprintf(f, "%d\n", D == 2 ? 9 : 12);

    std::fprintf(f, "CELL_DATA %zu\n", nc);
    const auto scalar = [&](const char *name, const int comp) {
      std::fprintf(f, "SCALARS %s double 1\nLOOKUP_TABLE default\n", name);
      for (size_t c = 0; c < nc; ++c)
        std::fprintf(f, "%.17g\n", gdata[c * (n_var + D + 2) + comp]);
    };
    scalar("rho", 0);
    for (int d = 0; d < D; ++d)
      scalar(("rho_u" + std::to_string(d)).c_str(), 1 + d);
    scalar("rho_E", n_var - 1);
    for (int d = 0; d < D; ++d)
      scalar(("u" + std::to_string(d)).c_str(), n_var + d);
    scalar("p", n_var + D);
    if (s.eos().has_temperature())
      scalar("T", n_var + D + 1);
    std::fclose(f);
  }


  template <int D>
  void write_state_csv(const FluidSolver<D> &s, const std::string &path)
  {
    const int     n_var = Layout<D>::n_var;
    const int32_t n     = s.n_local();
    std::vector<double> local(size_t(n) * (D + n_var));
    for (int32_t i = 0; i < n; ++i)
    {
      const auto x = s.geometry().center(s.forest().local_cell(i));
      for (int d = 0; d < D; ++d)
        local[size_t(i) * (D + n_var) + d] = x[d];
      for (int v = 0; v < n_var; ++v)
        local[size_t(i) * (D + n_var) + D + v] = s.state()[size_t(i) * n_var + v];
    }
    std::vector<double> global;
    gather_doubles(s.mpi_comm(), local, global);
    int rank;
    MPI_Comm_rank(s.mpi_comm(), &rank);
    if (rank != 0)
      return;
    FILE *f = std::fopen(path.c_str(), "w");
    if (!f)
      return;
    std::fprintf(f, "index");
    for (int d = 0; d < D; ++d)
      std::fprintf(f, ",x%d", d);
    std::fprintf(f, ",rho");
    for (int d = 0; d < D; ++d)
      std::fprintf(f, ",rho_u%d", d);
    std::fprintf(f, ",rho_E\n");
    const size_t nc = global.size() / (D + n_var);
    for (size_t c = 0; c < nc; ++c)
    {
      std::fprintf(f, "%zu", c);
      for (int k = 0; k < D + n_var; ++k)
        std::fprintf(f, ",%.17g", global[c * (D + n_var) + k]);
      std::fprintf(f, "\n");
    }
    std::fclose(f);
  }


  // volume weighted averages of rho and p in shells of the radius
  template <int D>
  void write_radial_profile(const FluidSolver<D> &s, const std::string &path, const int nbins,
                            const double rmax, const std::array<double, D> &centre)
  {
    std::vector<double> sum(size_t(nbins) * 3, 0.0); // volume, rho * volume, p * volume
    double              W[Layout<D>::n_prim];
    for (int32_t i = 0; i < s.n_local(); ++i)
    {
      const auto & c  = s.forest().local_cell(i);
      const auto   x  = s.geometry().center(c);
      const double v  = s.geometry().physical_volume(c, s.options().axisymmetric);
      double       r2 = 0;
      for (int d = 0; d < D; ++d)
        r2 += (x[d] - centre[d]) * (x[d] - centre[d]);
      const double r = std::sqrt(r2);
      int          b = int(r / rmax * nbins);
      if (b < 0 || b >= nbins)
        continue;
      s.primitives(i, W);
      sum[size_t(b) * 3 + 0] += v;
      sum[size_t(b) * 3 + 1] += v * W[0];
      sum[size_t(b) * 3 + 2] += v * W[D + 1];
    }
    std::vector<double> gsum(size_t(nbins) * 3, 0.0);
    MPI_Allreduce(sum.data(), gsum.data(), nbins * 3, MPI_DOUBLE, MPI_SUM, s.mpi_comm());
    int rank;
    MPI_Comm_rank(s.mpi_comm(), &rank);
    if (rank != 0)
      return;
    FILE *f = std::fopen(path.c_str(), "w");
    if (!f)
      return;
    std::fprintf(f, "r,volume,rho,p\n");
    for (int b = 0; b < nbins; ++b)
    {
      const double rm = (b + 0.5) * rmax / nbins;
      const double v  = gsum[size_t(b) * 3];
      std::fprintf(f, "%.10g,%.10g,%.10g,%.10g\n", rm, v,
                   v > 0 ? gsum[size_t(b) * 3 + 1] / v : 0.0, v > 0 ? gsum[size_t(b) * 3 + 2] / v : 0.0);
    }
    std::fclose(f);
  }


  template <int D>
  void write_diagnostics_csv(MPI_Comm comm, const std::string &path,
                             const typename FluidSolver<D>::Diagnostics &d, const bool append)
  {
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank != 0)
      return;
    const bool exists = append && std::ifstream(path).good();
    FILE *     f      = std::fopen(path.c_str(), append ? "a" : "w");
    if (!f)
      return;
    if (!exists)
      std::fprintf(f, "time,dt,cfl,n_cells,mass,energy,kinetic,max_u,max_mach\n");
    std::fprintf(f, "%.17g,%.17g,%.10g,%lld,%.17g,%.17g,%.17g,%.17g,%.17g\n", d.time, d.dt, d.cfl,
                 (long long)d.n_cells, d.mass, d.energy, d.kinetic, d.max_u, d.max_mach);
    std::fclose(f);
  }
} // namespace radhydro

#endif
