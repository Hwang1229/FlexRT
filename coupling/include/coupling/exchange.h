/* ---------------------------------------------------------------------
 *
 * coupling/exchange.h: the contract between the fluid solver (radhydro)
 * and the radiation transport solver (examples/phase_space).
 *
 * This header is the single place where the two solvers agree on
 *   - the spatial brick they share,
 *   - the grid on which they exchange cell data,
 *   - the record layouts and the units of the exchanged quantities,
 *   - the binary file layout used for the debug / regression interface.
 *
 * It depends on nothing but the standard library, so that the fluid
 * solver, the transport solver and the coupling driver can all include it
 * without pulling in each other.
 *
 * ---------------------------------------------------------------------
 */
#ifndef coupling_exchange_h
#define coupling_exchange_h

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace coupling
{
  // ---------------------------------------------------------------- brick
  // The spatial brick shared by the fluid forest (D = 2) and by the
  // spatial part of the transport forest. Both forests are built from the
  // same brick (same number of trees, same box), so that every leaf of
  // either forest is a descendant of, or equal to, a leaf of a common
  // refinement: the mapping between the two meshes is a tree traversal
  // and needs no interpolation.
  struct Brick
  {
    std::array<int, 2>    trees{{1, 1}};      // number of trees per direction
    std::array<double, 2> lo{{0.0, 0.0}};     // lower corner
    std::array<double, 2> hi{{1.0, 1.0}};     // upper corner
    bool                  axisymmetric = false; // direction 0 is the radius
  };


  // ----------------------------------------------------------------- grid
  // Uniform grid of level `level` on the brick: the coupling grid of the
  // first version (the general tree-ancestor mapping replaces it once the
  // two meshes are refined independently).
  //
  // Cell (i, j): i along direction 0, j along direction 1,
  //   n_d = trees[d] * 2^level,   flat index = i + n0 * j.
  //
  // Volumes: `volume()` is the measure both solvers discretize with,
  // i.e. dx dy, or r_c dr dz in the axisymmetric case (NO factor 2 pi).
  // `physical_volume()` carries the 2 pi and is used for diagnostics and
  // for physical units only.
  class Grid
  {
  public:
    Grid() = default;

    Grid(const Brick &b, const int level)
      : brick(b)
      , lvl(level)
    {
      for (int d = 0; d < 2; ++d)
      {
        n[d] = b.trees[d] * (1 << level);
        h_[d] = (b.hi[d] - b.lo[d]) / n[d];
      }
    }

    const Brick & get_brick() const
    {
      return brick;
    }
    int level() const
    {
      return lvl;
    }
    int n0() const
    {
      return n[0];
    }
    int n1() const
    {
      return n[1];
    }
    std::size_t size() const
    {
      return std::size_t(n[0]) * std::size_t(n[1]);
    }
    double h(const int d) const
    {
      return h_[d];
    }

    std::size_t index(const int i, const int j) const
    {
      return std::size_t(i) + std::size_t(n[0]) * std::size_t(j);
    }

    std::array<double, 2> lo_corner(const int i, const int j) const
    {
      return {{brick.lo[0] + i * h_[0], brick.lo[1] + j * h_[1]}};
    }
    std::array<double, 2> hi_corner(const int i, const int j) const
    {
      return {{brick.lo[0] + (i + 1) * h_[0], brick.lo[1] + (j + 1) * h_[1]}};
    }
    std::array<double, 2> center(const int i, const int j) const
    {
      return {{brick.lo[0] + (i + 0.5) * h_[0], brick.lo[1] + (j + 0.5) * h_[1]}};
    }

    // Cell containing the point x; false if x is outside the brick.
    bool locate(const std::array<double, 2> &x, int &i, int &j) const
    {
      int c[2];
      for (int d = 0; d < 2; ++d)
      {
        const double s = (x[d] - brick.lo[d]) / h_[d];
        if (!(s >= 0.0) || !(s <= double(n[d])))
          return false;
        c[d] = int(s);
        if (c[d] >= n[d])
          c[d] = n[d] - 1;
      }
      i = c[0];
      j = c[1];
      return true;
    }

    // dx dy, or r_c dr dz in the axisymmetric case (no 2 pi)
    double volume(const int i, const int j) const
    {
      const double v = h_[0] * h_[1];
      return brick.axisymmetric ? center(i, j)[0] * v : v;
    }

    // dx dy, or 2 pi r_c dr dz in the axisymmetric case
    double physical_volume(const int i, const int j) const
    {
      return brick.axisymmetric ? 2.0 * 3.14159265358979323846 * volume(i, j) : volume(i, j);
    }

  private:
    Brick                brick;
    int                  lvl = 0;
    std::array<int, 2>   n{{1, 1}};
    std::array<double, 2> h_{{1.0, 1.0}};
  };


  // -------------------------------------------------------------- records
  // One record per coupling-grid cell, in flat index order.
  //
  // Units: every quantity is a density per unit `Grid::volume()`, i.e.
  // per unit r-weighted volume in the axisymmetric case. The factor 2 pi
  // never appears in the exchanged data; it is applied by whoever reports
  // physical totals (conversion efficiency, energy budget in erg / J).
  //
  // fluid -> transport
  struct MaterialCell
  {
    double rho = 0.0; // mass density
    double T   = 0.0; // temperature
    double cv  = 0.0; // specific heat at constant volume (per unit mass)
    double Z   = 0.0; // mean ion charge (0 if unknown)
  };

  // transport -> fluid
  struct RadiationCell
  {
    // Net radiative power density ADDED to the fluid:
    //   q = absorbed - emitted   (q < 0: the cell cools radiatively)
    double                q               = 0.0;
    // Radiation energy density and flux, for diagnostics.
    double                energy_density = 0.0;
    std::array<double, 2> flux{{0.0, 0.0}};
    // Radiation force density ADDED to the momentum equation of the fluid
    // (the radiation pressure), per unit r-weighted volume:
    //   force = (extinction) * flux / c_light
    // The fluid adds the work done by it, force . u, to the total energy, so
    // that the force does not create energy.
    std::array<double, 2> force{{0.0, 0.0}};
  };


  // ------------------------------------------------------- grid transfer
  // Conservative transfer between an arbitrary set of cells and the
  // coupling grid: the value of a grid cell is the volume-weighted
  // average of the source cells it contains; a source cell larger than a
  // grid cell contributes the same value to every grid cell it covers.
  // `volumes` are Grid::volume() measures of the source cells, `cells`
  // the (i, j) they cover.
  struct CellOverlap
  {
    std::size_t source = 0; // index into the source arrays
    std::size_t target = 0; // flat index of the coupling-grid cell
    double      volume = 0; // measure of the overlap
  };


  // ------------------------------------------------------------- file io
  // Debug / regression interface: a binary file per exchange.
  //
  //   offset 0   char[8]  magic "RCOUPL01"
  //   offset 8   int32    kind (1 = material, 2 = radiation)
  //   offset 12  int32    level
  //   offset 16  int32[2] trees
  //   offset 24  double[2] lo
  //   offset 40  double[2] hi
  //   offset 56  int32    axisymmetric (0 / 1)
  //   offset 60  int32    n0
  //   offset 64  int32    n1
  //   offset 68  int32    record size in doubles (4 = material, 6 = radiation)
  //   offset 72  int32    reserved (0)
  //   offset 76  int32    reserved (0)
  //   offset 80  double[n0 * n1 * record] records in flat index order
  //
  // All little endian, no padding.
  namespace detail
  {
    inline void put(std::FILE *f, const void *p, const std::size_t n)
    {
      if (std::fwrite(p, 1, n, f) != n)
        throw std::runtime_error("coupling: cannot write the exchange file");
    }
    inline void get(std::FILE *f, void *p, const std::size_t n)
    {
      if (std::fread(p, 1, n, f) != n)
        throw std::runtime_error("coupling: cannot read the exchange file");
    }
  } // namespace detail

  inline void write_material(const std::string &path, const Grid &grid,
                             const std::vector<MaterialCell> &cells)
  {
    if (cells.size() != grid.size())
      throw std::runtime_error("coupling: write_material: wrong number of cells");
    std::FILE *f = std::fopen(path.c_str(), "wb");
    if (f == nullptr)
      throw std::runtime_error("coupling: cannot open " + path);
    const char    magic[8] = {'R', 'C', 'O', 'U', 'P', 'L', '0', '1'};
    const std::int32_t kind = 1, level = grid.level(), axis = grid.get_brick().axisymmetric ? 1 : 0;
    const std::int32_t n0 = grid.n0(), n1 = grid.n1(), rec = 4, zero = 0;
    const std::int32_t trees[2] = {grid.get_brick().trees[0], grid.get_brick().trees[1]};
    const double      lo[2]    = {grid.get_brick().lo[0], grid.get_brick().lo[1]};
    const double      hi[2]    = {grid.get_brick().hi[0], grid.get_brick().hi[1]};
    detail::put(f, magic, 8);
    detail::put(f, &kind, 4);
    detail::put(f, &level, 4);
    detail::put(f, trees, 8);
    detail::put(f, lo, 16);
    detail::put(f, hi, 16);
    detail::put(f, &axis, 4);
    detail::put(f, &n0, 4);
    detail::put(f, &n1, 4);
    detail::put(f, &rec, 4);
    detail::put(f, &zero, 4);
    detail::put(f, &zero, 4);
    for (const auto &c : cells)
    {
      const double v[4] = {c.rho, c.T, c.cv, c.Z};
      detail::put(f, v, 32);
    }
    std::fclose(f);
  }

  inline void read_material(const std::string &path, Grid &grid, std::vector<MaterialCell> &cells)
  {
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (f == nullptr)
      throw std::runtime_error("coupling: cannot open " + path);
    char          magic[8];
    std::int32_t  kind, level, trees[2], axis, n0, n1, rec, zero;
    double        lo[2], hi[2];
    detail::get(f, magic, 8);
    if (std::memcmp(magic, "RCOUPL01", 8) != 0)
    {
      std::fclose(f);
      throw std::runtime_error("coupling: " + path + " is not a coupling exchange file");
    }
    detail::get(f, &kind, 4);
    detail::get(f, &level, 4);
    detail::get(f, trees, 8);
    detail::get(f, lo, 16);
    detail::get(f, hi, 16);
    detail::get(f, &axis, 4);
    detail::get(f, &n0, 4);
    detail::get(f, &n1, 4);
    detail::get(f, &rec, 4);
    detail::get(f, &zero, 4);
    detail::get(f, &zero, 4);
    if (kind != 1 || rec != 4)
    {
      std::fclose(f);
      throw std::runtime_error("coupling: " + path + " is not a material file");
    }
    Brick b;
    b.trees        = {{trees[0], trees[1]}};
    b.lo           = {{lo[0], lo[1]}};
    b.hi           = {{hi[0], hi[1]}};
    b.axisymmetric = axis != 0;
    grid           = Grid(b, level);
    cells.assign(grid.size(), MaterialCell());
    for (auto &c : cells)
    {
      double v[4];
      detail::get(f, v, 32);
      c.rho = v[0];
      c.T   = v[1];
      c.cv  = v[2];
      c.Z   = v[3];
    }
    std::fclose(f);
  }

  inline void write_radiation(const std::string &path, const Grid &grid,
                              const std::vector<RadiationCell> &cells)
  {
    if (cells.size() != grid.size())
      throw std::runtime_error("coupling: write_radiation: wrong number of cells");
    std::FILE *f = std::fopen(path.c_str(), "wb");
    if (f == nullptr)
      throw std::runtime_error("coupling: cannot open " + path);
    const char          magic[8] = {'R', 'C', 'O', 'U', 'P', 'L', '0', '1'};
    const std::int32_t  kind = 2, level = grid.level(), axis = grid.get_brick().axisymmetric ? 1 : 0;
    const std::int32_t  n0 = grid.n0(), n1 = grid.n1(), rec = 6, zero = 0;
    const std::int32_t  trees[2] = {grid.get_brick().trees[0], grid.get_brick().trees[1]};
    const double        lo[2]    = {grid.get_brick().lo[0], grid.get_brick().lo[1]};
    const double        hi[2]    = {grid.get_brick().hi[0], grid.get_brick().hi[1]};
    detail::put(f, magic, 8);
    detail::put(f, &kind, 4);
    detail::put(f, &level, 4);
    detail::put(f, trees, 8);
    detail::put(f, lo, 16);
    detail::put(f, hi, 16);
    detail::put(f, &axis, 4);
    detail::put(f, &n0, 4);
    detail::put(f, &n1, 4);
    detail::put(f, &rec, 4);
    detail::put(f, &zero, 4);
    detail::put(f, &zero, 4);
    for (const auto &c : cells)
    {
      const double v[6] = {c.q, c.energy_density, c.flux[0], c.flux[1], c.force[0], c.force[1]};
      detail::put(f, v, 48);
    }
    std::fclose(f);
  }

  inline void read_radiation(const std::string &path, Grid &grid, std::vector<RadiationCell> &cells)
  {
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (f == nullptr)
      throw std::runtime_error("coupling: cannot open " + path);
    char         magic[8];
    std::int32_t kind, level, trees[2], axis, n0, n1, rec, zero;
    double       lo[2], hi[2];
    detail::get(f, magic, 8);
    if (std::memcmp(magic, "RCOUPL01", 8) != 0)
    {
      std::fclose(f);
      throw std::runtime_error("coupling: " + path + " is not a coupling exchange file");
    }
    detail::get(f, &kind, 4);
    detail::get(f, &level, 4);
    detail::get(f, trees, 8);
    detail::get(f, lo, 16);
    detail::get(f, hi, 16);
    detail::get(f, &axis, 4);
    detail::get(f, &n0, 4);
    detail::get(f, &n1, 4);
    detail::get(f, &rec, 4);
    detail::get(f, &zero, 4);
    detail::get(f, &zero, 4);
    if (kind != 2 || rec != 6)
    {
      std::fclose(f);
      throw std::runtime_error("coupling: " + path + " is not a radiation file");
    }
    Brick b;
    b.trees        = {{trees[0], trees[1]}};
    b.lo           = {{lo[0], lo[1]}};
    b.hi           = {{hi[0], hi[1]}};
    b.axisymmetric = axis != 0;
    grid           = Grid(b, level);
    cells.assign(grid.size(), RadiationCell());
    for (auto &c : cells)
    {
      double v[6];
      detail::get(f, v, 48);
      c.q               = v[0];
      c.energy_density = v[1];
      c.flux[0]         = v[2];
      c.flux[1]         = v[3];
      c.force[0]        = v[4];
      c.force[1]        = v[5];
    }
    std::fclose(f);
  }
} // namespace coupling

#endif
