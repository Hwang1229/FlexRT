/* ---------------------------------------------------------------------
 *
 * rte/rte_material_model.h: the replaceable material model of the
 * transport solver (the interface of the NLTE / table driven path).
 *
 * The coupling layer (rte_material_grid.h) used to ask one analytic gray
 * model for its coefficients. An NLTE (non local thermodynamic
 * equilibrium) model does not satisfy Kirchhoff's law: its emission
 * source is NOT kappa_a B, so the transport solver must be able to get
 * the absorption, the scattering and the emission source of every group
 * of every cell separately. That is what this interface is:
 *
 *   coefficients(g, cell, rho, T) ->  kappa_a,g   absorption      [1/L]
 *                                     sigma_s,g   scattering      [1/L]
 *                                     j_g         emission source per unit
 *                                                 solid angle    [E/(L^3 t sr)]
 *                                     dj_g/dT     (optional) temperature
 *                                                 derivative of j_g, for the
 *                                                 Fleck-Cummings linearization
 *
 * The gray model of the first version implements it with
 * j_g = kappa_a,g B_g (Kirchhoff): it is the special case, not the rule.
 *
 * ---------------------------------------------------------------------
 * The Fleck-Cummings factor of a general model
 * ---------------------------------------------------------------------
 * With a time step dt the emission of a cell is linearized in the energy
 * the cell receives. For a model whose emission source is j(T) (per unit
 * solid angle, 4 pi j per unit volume) the net exchange of the cell is
 *
 *   q_net = kappa_a u - 4 pi j - 4 pi (dj/dT) dt q_net / (rho c_v)
 *         = f (kappa_a u - 4 pi j),   f = 1 / (1 + D),
 *   D = 4 pi dt (dj/dT) / (rho c_v),
 *
 * and the coefficients of the transport solver are
 *
 *   extinction  kappa = kappa_a + sigma_s        (unchanged)
 *   source      q     = f j                     (per unit solid angle)
 *   scattering  sigma = sigma_s + kappa_a (1-f) (isotropic)
 *
 * so that div F = -q_net holds for every f, exactly as in the gray case.
 * The gray model is the special case j = kappa_a B with kappa_a frozen in
 * T: D = 4 pi kappa_a dt (dB/dT) / (rho c_v), which is the expression of
 * the first version. Only the model knows what it linearizes, so the
 * denominator D is asked from the model (fleck_cummings_denominator);
 * the gray model evaluates it in the order of the first version, so that
 * its f is bitwise the one of the gray path.
 *
 * A model that has no dj/dT (a table without that column) cannot be
 * linearized: fleck_cummings_denominator() returns false and the field
 * keeps f = 1 in that cell (the explicit coupling, which is always
 * consistent: q_net = kappa_a u - 4 pi j) and prints one warning per
 * field.
 *
 * ---------------------------------------------------------------------
 * Kirchhoff models
 * ---------------------------------------------------------------------
 * kirchhoff() == true means: this model satisfies j_g = kappa_a,g B_g.
 * The field then forms the source and the net exchange as
 *   q     = kappa_a f B_g
 *   q_net = kappa_a f (u - 4 pi B_g)
 * i.e. exactly the expressions of the gray path (bitwise). A table built
 * from an LTE model sets the flag; an NLTE model does not and the field
 * uses its j_g.
 *
 * ---------------------------------------------------------------------
 * Units
 * ---------------------------------------------------------------------
 * The interface is unit agnostic, as the rest of the coupling layer: rho
 * and T in the units of the fluid solver, kappa in 1/length, j in
 * (energy / volume / time / solid angle) of the system in which the
 * transport solver works (its speed of light is 1).
 *
 * ---------------------------------------------------------------------
 */
#ifndef rte_material_model_h
#define rte_material_model_h

#include <cstddef>

namespace rte_coupling
{
  // The coefficients of one photon energy group in one coupling cell.
  struct GroupCoefficients
  {
    double kappa_a   = 0.0; // absorption [1/length]
    double sigma_s   = 0.0; // scattering [1/length]
    // the emission source per unit solid angle, WITHOUT the
    // Fleck-Cummings factor (the gray model: j = kappa_a B)
    double j         = 0.0;
    // d j / dT at constant density; only meaningful if has_dj_dT
    double dj_dT     = 0.0;
    bool   has_dj_dT = false;
  };


  // The material model of the coupling layer. Everything the field needs
  // from a model goes through this interface; the transport solver never
  // sees a formula of a model.
  class MaterialModel
  {
  public:
    virtual ~MaterialModel() = default;

    // ---- the groups ----
    // the number of photon energy groups (1: the gray model)
    virtual int n_groups() const = 0;
    // the photon energy (eV) of the edge g, g = 0 .. G
    virtual double group_edge(const int g) const = 0;

    // ---- the coefficients of a group in a cell ----
    // cell is the flat index of the coupling cell (it lets a model be
    // given per cell; a model that only depends on (rho, T) ignores it).
    virtual void coefficients(const int g, const std::size_t cell, const double rho,
                              const double T, GroupCoefficients &out) const = 0;

    // ---- the Planck function of the group ----
    // Used by the blackbody inflow of the boundary and by the
    // diagnostics; it is the boundary condition / reference spectrum, not
    // the emission of the model (an NLTE model may still use it for the
    // inflow of a radiating boundary).
    virtual double planck_group(const int g, const double T) const = 0;

    // ---- the Fleck-Cummings linearization ----
    // true if the model satisfies j_g = kappa_a,g B_g (see the header
    // comment): the field then uses the expressions of the gray path
    virtual bool kirchhoff() const = 0;
    // The denominator D of the Fleck-Cummings factor f = 1 / (1 + D) of a
    // cell with rho c_v = rcv and time step dt. false: the model cannot
    // linearize its emission (no dj/dT): the field keeps f = 1.
    virtual bool fleck_cummings_denominator(const int g, const std::size_t cell,
                                            const double rho, const double T,
                                            const double dt, const double rcv,
                                            double &D) const = 0;

    // ---- the in-band window ----
    // the fraction of the spectrum of group g that lies inside the window
    // [lo, hi] (eV) at the temperature T
    virtual double inband_fraction(const int g, const double T, const double lo,
                                   const double hi) const = 0;

    virtual const char * name() const
    {
      return "material model";
    }
  };
} // namespace rte_coupling

#endif
