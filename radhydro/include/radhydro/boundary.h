/* ---------------------------------------------------------------------
 *
 * radhydro/fluid: boundary conditions, selected per boundary id.
 *
 * hyperforest::Connectivity<D>::brick() gives the boundary faces of a
 * tree the id of the face number f = 2 d + s (0: lower face of axis 0,
 * 1: upper face of axis 0, ...), so the ids of a box are 0 .. 2D-1.
 *
 * ---------------------------------------------------------------------
 */
#ifndef radhydro_boundary_h
#define radhydro_boundary_h

#include <array>
#include <string>
#include <stdexcept>

namespace radhydro
{
  enum class BCType
  {
    wall,    // reflecting wall: no mass / energy flux, wall pressure p*
    outflow, // zero gradient: the flux of the interior state
    inflow   // prescribed state
  };

  inline BCType bc_type_from_string(const std::string &s)
  {
    if (s == "wall")
      return BCType::wall;
    if (s == "outflow")
      return BCType::outflow;
    if (s == "inflow")
      return BCType::inflow;
    throw std::runtime_error("radhydro: unknown boundary condition '" + s + "'");
  }

  template <int D>
  struct BoundaryCondition
  {
    BCType                type = BCType::wall;
    double                rho  = 1.0; // inflow state
    std::array<double, D> u{};
    double                p = 1.0;
  };
} // namespace radhydro

#endif
