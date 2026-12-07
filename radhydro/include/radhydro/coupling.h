/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: material export to the coupling grid.
 *
 * export_material() fills one coupling::MaterialCell per coupling cell
 * (flat index order) from the leaves of the fluid solver:
 *
 *   - a coupling cell covered by exactly one leaf takes the value of that
 *     leaf bit for bit (no arithmetic), which is the uniform-grid case;
 *   - a coupling cell covered by several leaves takes the average of
 *     their values weighted by the r-weighted volume of the overlaps
 *     (dx dy, or r_c dr dz in the axisymmetric case);
 *   - a leaf covering several coupling cells puts the same value into
 *     every cell it covers.
 *
 * rho, cv and Z are the r-weighted volume averages of the leaf values.
 * T is NOT the volume average of the leaf temperatures: the radiation
 * model uses B(T) ~ T^4, and the average of T^4 is not the fourth power
 * of the average of T. A cell that is half hot and half cold would emit
 * far too little (T_avg = 0.55 gives T^4 = 0.09 against a true 0.5), and
 * such a cell is exactly the one that escapes most easily, so the escape
 * factor of a sharp edged configuration comes out too low. T is therefore
 * the emission consistent effective temperature
 *
 *     T = ( < T^4 > )^(1/4),
 *
 * so that B(T) is exactly the volume average of B over the leaves. This
 * is exact for a source kappa_a B with kappa_a independent of T; a
 * temperature dependent kappa_a (b != 0 in the gray model) keeps a
 * residual inconsistency that vanishes with the cell size. A cell covered
 * by exactly one leaf keeps that leaf's T bit for bit.
 *
 * The call is collective: every rank of solver.mpi_comm() must call it,
 * and every rank receives the same cells.
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_coupling_h
#define radhydro_coupling_h

#include <radhydro/coupling_grid.h>
#include <radhydro/fluid_solver.h>

#include <mpi.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace radhydro
{
  template <int D>
  void export_material(const FluidSolver<D> &solver, const coupling::Grid &grid,
                       std::vector<coupling::MaterialCell> &cells)
  {
    constexpr int        nv = 4; // rho, T, cv, Z
    const auto &         geo  = solver.geometry();
    const bool           axis = solver.options().axisymmetric;
    const std::size_t    nc   = grid.size();
    if (nc * nv > std::size_t(1) << 30)
      throw std::runtime_error("radhydro: export_material: the coupling grid is too large");

    std::vector<double> sum(nc * nv, 0.0), last(nc * nv, 0.0), wsum(nc, 0.0);
    // the emission consistent temperature: the volume average of T^4
    std::vector<double> sum4(nc, 0.0), last4(nc, 0.0), single4(nc, 0.0);
    std::vector<int>    cnt(nc, 0);
    std::vector<LeafOverlap> ov;
    double              W[FluidSolver<D>::n_prim];
    for (int32_t i = 0; i < solver.n_local(); ++i)
    {
      leaf_overlaps(geo, axis, solver.forest().local_cell(i), grid, ov);
      solver.primitives(i, W);
      const double rho = W[0], p = W[D + 1];
      // mean ion charge: the EOS provides it when it models ionization,
      // otherwise the constant handed to set_ion_charge() (bit for bit
      // the same as before for an EOS without ionization)
      const double Z = solver.eos().has_ion_charge() ? solver.eos().ion_charge(rho, p) : solver.ion_charge();
      const double val[nv] = {rho,
                              solver.eos().has_temperature() ? solver.eos().temperature(rho, p) : 0.0,
                              solver.eos().specific_heat(rho, p),
                              Z};
      for (const auto &o : ov)
      {
        wsum[o.cell] += o.volume;
        ++cnt[o.cell];
        for (int k = 0; k < nv; ++k)
        {
          sum[o.cell * nv + k]  += o.volume * val[k];
          last[o.cell * nv + k] = val[k];
        }
        const double t4 = val[1] * val[1] * val[1] * val[1];
        sum4[o.cell]  += o.volume * t4;
        last4[o.cell] = t4;
      }
    }
    // cells covered by exactly one leaf of this rank keep that value
    std::vector<double> single(nc * nv, 0.0);
    for (std::size_t c = 0; c < nc; ++c)
      if (cnt[c] == 1)
        for (int k = 0; k < nv; ++k)
          single[c * nv + k] = last[c * nv + k];

    for (std::size_t c = 0; c < nc; ++c)
      if (cnt[c] == 1)
        single4[c] = last4[c];

    std::vector<double> gsum(nc * nv), gsingle(nc * nv), gwsum(nc);
    std::vector<double> gsum4(nc), gsingle4(nc);
    std::vector<int>    gcnt(nc);
    const MPI_Comm      comm = solver.mpi_comm();
    MPI_Allreduce(sum.data(), gsum.data(), int(nc * nv), MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(single.data(), gsingle.data(), int(nc * nv), MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(wsum.data(), gwsum.data(), int(nc), MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(cnt.data(), gcnt.data(), int(nc), MPI_INT, MPI_SUM, comm);
    MPI_Allreduce(sum4.data(), gsum4.data(), int(nc), MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(single4.data(), gsingle4.data(), int(nc), MPI_DOUBLE, MPI_SUM, comm);

    cells.assign(nc, coupling::MaterialCell());
    for (std::size_t c = 0; c < nc; ++c)
    {
      if (gcnt[c] == 0)
        throw std::runtime_error("radhydro: export_material: a coupling cell is not covered by the mesh");
      double v[nv];
      if (gcnt[c] == 1)
        for (int k = 0; k < nv; ++k)
          v[k] = gsingle[c * nv + k]; // exactly one leaf: bit for bit
      else
        for (int k = 0; k < nv; ++k)
          v[k] = gwsum[c] > 0 ? gsum[c * nv + k] / gwsum[c] : 0.0;
      cells[c].rho = v[0];
      // one leaf: its temperature, bit for bit. Several leaves: the
      // emission consistent effective temperature (see the header).
      cells[c].T = gcnt[c] == 1
                     ? v[1]
                     : (gsum4[c] > 0 ? std::pow(gsum4[c] / gwsum[c], 0.25) : 0.0);
      cells[c].cv  = v[2];
      cells[c].Z   = v[3];
    }
  }
} // namespace radhydro

#endif
