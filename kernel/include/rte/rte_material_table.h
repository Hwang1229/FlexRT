/* ---------------------------------------------------------------------
 *
 * rte/rte_material_table.h: a table driven material model for the
 * coupling layer (the first version of the NLTE / table path).
 *
 * The model answers the MaterialModel interface (rte_material_model.h)
 * from a file instead of from a formula: per photon energy group it gives
 * the absorption kappa_a,g, the scattering sigma_s,g and the emission
 * source j_g (per unit solid angle) of a cell, and optionally dj_g/dT for
 * the Fleck-Cummings linearization. The gray model of the first version
 * is the special case j_g = kappa_a,g B_g.
 *
 * THIS FIRST VERSION CARRIES PLACEHOLDER DATA ONLY: the tables of the
 * verification case are built by sampling the gray model (see
 * write_cell_table / write_rhoT_table below), so that the path
 * table -> material field -> transport solver is exercised end to end.
 * No Sn data, no collisional-radiative populations, no line broadening:
 * a real opacity / emissivity table replaces the file.
 *
 * ---------------------------------------------------------------------
 * The file format (text, one record per line, # starts a comment)
 * ---------------------------------------------------------------------
 *   groups <G>                          number of photon energy groups
 *   edges <e_0> ... <e_G>               group edges in eV (ascending)
 *   columns kappa_a sigma_s j [dj_dT]   the columns of a data line
 *   kirchhoff <0|1>                     1: the tabulated emission is
 *                                       kappa_a B (a table built from an
 *                                       LTE model): the field then forms
 *                                       the source and the net exchange
 *                                       exactly like the gray path. 0 (the
 *                                       default): an NLTE table, the field
 *                                       uses j.
 *   mode cell | rhoT
 *   cells <n>                          (mode cell) number of coupling
 *                                       cells, flat index order
 *   rho <r_1> ... <r_n>                (mode rhoT) the density nodes
 *   T   <T_1> ... <T_n>                (mode rhoT) the temperature nodes
 *   rho_grid <lo> <hi> <n>             (mode rhoT) log-uniform nodes
 *   T_grid   <lo> <hi> <n>
 *
 * followed by the data lines, in the order
 *   mode cell:  for c in 0 .. cells-1: for g in 0 .. G-1
 *   mode rhoT:  for i in 0 .. nrho-1: for k in 0 .. nT-1: for g in 0 .. G-1
 *
 * each with the columns of the header (kappa_a sigma_s j [dj_dT]).
 *
 * The (rho, T) mode interpolates bilinearly in (log rho, log T) and
 * clamps to the table outside its range (one warning per rank); at a node
 * of the table the value of the node is returned exactly.
 *
 * ---------------------------------------------------------------------
 * The Fleck-Cummings factor of a table
 * ---------------------------------------------------------------------
 * With the dj_dT column: D = 4 pi dt (dj_g/dT) / (rho c_v), f = 1/(1+D),
 * the source of the solver is f j_g and the effective scattering
 * sigma_s + kappa_a (1 - f), so that div F = -f (kappa_a u - 4 pi j_g).
 * Without the column the model cannot be linearized:
 * fleck_cummings_denominator() returns false, the field keeps f = 1
 * (explicit coupling, always consistent) and warns once per rank. Set
 * dt = 0 to switch the factor off explicitly.
 *
 * ---------------------------------------------------------------------
 * The Planck function of the groups
 * ---------------------------------------------------------------------
 * planck_group() and inband_fraction() are the boundary inflow and the
 * in-band estimate, not the emission of the model. They use the Planck
 * shape of the group edges of the table with the constants (stefan,
 * group_kb, T_min) of the spectral shape set by set_spectral_shape(); the
 * quadrature is the one of GrayModel (verbatim), so that a table with the
 * edges of the gray model reproduces its Planck weights exactly.
 *
 * ---------------------------------------------------------------------
 */
#ifndef rte_material_table_h
#define rte_material_table_h

#include <rte/rte_material_grid.h>
#include <rte/rte_material_model.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rte_coupling
{
  class TableMaterialModel : public MaterialModel
  {
  public:
    TableMaterialModel() = default;

    // read the table; throws std::runtime_error on a malformed file
    void load(const std::string &file);

    // the constants of the Planck shape of the groups (stefan, group_kb,
    // T_min). The groups and their edges always come from the table.
    void set_spectral_shape(const GrayModel &m)
    {
      stefan    = m.stefan;
      group_kb  = m.group_kb;
      T_min     = m.T_min;
    }

    bool loaded() const
    {
      return loaded_;
    }
    bool has_dj_dT() const
    {
      return has_dj_;
    }
    bool cell_mode() const
    {
      return cell_mode_;
    }
    std::size_t n_cells() const
    {
      return ncells;
    }

    // ------------------------------------------- the MaterialModel interface
    int n_groups() const override
    {
      return G;
    }
    double group_edge(const int g) const override
    {
      if (g < 0 || g > G)
        throw std::runtime_error("rte_coupling: table model: the group edge does not exist");
      return edges[std::size_t(g)];
    }
    void coefficients(const int g, const std::size_t cell, const double rho,
                      const double T, GroupCoefficients &out) const override
    {
      if (!loaded_)
        throw std::runtime_error("rte_coupling: table model: no table loaded");
      if (g < 0 || g >= G)
        throw std::runtime_error("rte_coupling: table model: the group does not exist");
      const std::size_t ncol = has_dj_ ? 4 : 3;
      std::size_t       base = 0;
      if (cell_mode_)
        {
          if (cell >= ncells)
            throw std::runtime_error("rte_coupling: table model: the table has fewer cells "
                                     "than the coupling grid");
          base = (cell * std::size_t(G) + std::size_t(g)) * ncol;
        }
      else
        {
          const double lr = std::log(std::max(rho, 1e-300));
          const double lT = std::log(std::max(T, 1e-300));
          std::size_t    i = 0, k = 0;
          double         s = 0.0, t = 0.0;
          bracket(lrho, lr, i, s);
          bracket(lT_nodes, lT, k, t);
          if (s == 0.0 && t == 0.0)
            base = ((i * lT_nodes.size() + k) * std::size_t(G) + std::size_t(g)) * ncol;
          else
            {
              // bilinear in (log rho, log T); at a node of the table the
              // value of the node is returned exactly
              double v[4];
              const std::size_t i1 = (i + 1 < lrho.size()) ? i + 1 : i;
              const std::size_t k1 = (k + 1 < lT_nodes.size()) ? k + 1 : k;
              const std::size_t idx[4] = {((i * lT_nodes.size() + k) * std::size_t(G) + std::size_t(g)) * ncol,
                                          ((i * lT_nodes.size() + k1) * std::size_t(G) + std::size_t(g)) * ncol,
                                          ((i1 * lT_nodes.size() + k) * std::size_t(G) + std::size_t(g)) * ncol,
                                          ((i1 * lT_nodes.size() + k1) * std::size_t(G) + std::size_t(g)) * ncol};
              for (int q = 0; q < ncol; ++q)
                {
                  v[0] = data[idx[0] + std::size_t(q)];
                  v[1] = data[idx[1] + std::size_t(q)];
                  v[2] = data[idx[2] + std::size_t(q)];
                  v[3] = data[idx[3] + std::size_t(q)];
                  const double a = (1.0 - t) * v[0] + t * v[1];
                  const double b = (1.0 - t) * v[2] + t * v[3];
                  scratch[q]     = (1.0 - s) * a + s * b;
                }
              out.kappa_a   = scratch[0];
              out.sigma_s   = scratch[1];
              out.j         = scratch[2];
              out.dj_dT     = has_dj_ ? scratch[3] : 0.0;
              out.has_dj_dT = has_dj_;
              return;
            }
        }
      out.kappa_a   = data[base + 0];
      out.sigma_s   = data[base + 1];
      out.j         = data[base + 2];
      out.dj_dT     = has_dj_ ? data[base + 3] : 0.0;
      out.has_dj_dT = has_dj_;
    }
    double planck_group(const int g, const double T) const override
    {
      const double t  = std::max(T, T_min);
      const double Bt = stefan * t * t * t * t / pi_;
      if (G == 1)
        return Bt;
      std::vector<double> w;
      planck_weights(t, w);
      return w[std::size_t(g)] * Bt;
    }
    bool kirchhoff() const override
    {
      return kirchhoff_;
    }
    bool fleck_cummings_denominator(const int g, const std::size_t cell, const double rho,
                                    const double T, const double dt, const double rcv,
                                    double &D) const override
    {
      if (!has_dj_)
        return false; // no dj/dT in the table: no linearization (f = 1)
      GroupCoefficients gc;
      coefficients(g, cell, rho, T, gc);
      D = 4.0 * pi_ * dt * gc.dj_dT / rcv;
      return true;
    }
    double inband_fraction(const int g, const double T, const double inband_lo,
                           const double inband_hi) const override
    {
      const double e0 = edges[std::size_t(g)], e1 = edges[std::size_t(g) + 1];
      const double lo = std::max(inband_lo, e0), hi = std::min(inband_hi, e1);
      if (!(hi > lo))
        return 0.0;
      if (lo <= e0 && hi >= e1)
        return 1.0;
      const double xref = e0 / (group_kb * std::max(T, T_min));
      double       Gg = 0.0, Hg = 0.0, Go = 0.0, Ho = 0.0;
      if (!planck_shape_integrals(e0, e1, T, xref, Gg, Hg) || !(Gg > 0.0))
        return (hi - lo) / (e1 - e0); // not representable: the geometric fraction
      if (!planck_shape_integrals(lo, hi, T, xref, Go, Ho))
        return (hi - lo) / (e1 - e0);
      return std::min(1.0, std::max(0.0, Go / Gg));
    }
    const char * name() const override
    {
      return "table model";
    }

  private:
    // the interval of the nodes that contains v and the weight of the
    // upper node; clamped to the table (with one warning per rank)
    void bracket(const std::vector<double> &x, const double v, std::size_t &i, double &t) const
    {
      if (x.size() == 1)
        {
          i = 0;
          t = 0.0;
          return;
        }
      if (v <= x.front())
        {
          if (v < x.front())
            warn_once("the material table is used outside its range (clamped)");
          i = 0;
          t = 0.0;
          return;
        }
      if (v >= x.back())
        {
          if (v > x.back())
            warn_once("the material table is used outside its range (clamped)");
          i = x.size() - 2;
          t = 1.0;
          return;
        }
      const auto it = std::upper_bound(x.begin(), x.end(), v);
      i             = std::size_t(it - x.begin()) - 1;
      t             = (v - x[i]) / (x[i + 1] - x[i]);
    }
    // The integrals of the Planck shape b(E, T) = E^3 / (exp(E / k T) - 1)
    // over [Ea, Eb]: the routine of GrayModel, verbatim (so that a table
    // with the edges of the gray model reproduces its weights exactly).
    bool planck_shape_integrals(const double Ea, const double Eb, const double T,
                                const double x_ref, double &G, double &H) const
    {
      G = 0.0;
      H = 0.0;
      const double t = std::max(T, T_min);
      if (!(Ea > 0.0) || !(Eb > Ea) || !(t > 0.0) || !(group_kb > 0.0))
        return false;
      const double xl = Ea / (group_kb * t), xh = Eb / (group_kb * t);
      if (!(xl > 0.0) || !std::isfinite(xh))
        return false;
      const double ul = std::log(xl), uh = std::log(xh);
      const int    nsub = 16;
      for (int s = 0; s < nsub; ++s)
        {
          const double ua = ul + (uh - ul) * (double(s) / nsub);
          const double ub = ul + (uh - ul) * (double(s + 1) / nsub);
          for (int q = 0; q < 8; ++q)
            {
              const double u = ua + (ub - ua) * gl8_x[q];
              const double x = std::exp(u);
              if (!(x > 0.0) || !std::isfinite(x))
                continue;
              const double den = -std::expm1(-x); // 1 - exp(-x) > 0
              if (!(den > 0.0))
                continue;
              const double lg = 3.0 * std::log(x) - (x - x_ref) - std::log(den);
              if (lg > 700.0)
                return false;
              if (lg < -700.0)
                continue;
              const double w  = (ub - ua) * gl8_w[q];
              G += w * std::exp(lg + std::log(x));
              const double lh = lg + 2.0 * std::log(x) - std::log(t) - std::log(den);
              if (lh > 700.0)
                return false;
              if (lh > -700.0)
                H += w * std::exp(lh);
            }
        }
      return std::isfinite(G) && std::isfinite(H);
    }
    // w[g] = B_g / (stefan T^4 / pi) on the edges of the table
    void planck_weights(const double T, std::vector<double> &w) const
    {
      w.assign(std::size_t(G), 0.0);
      if (G == 1)
        {
          w[0] = 1.0;
          return;
        }
      const double       t    = std::max(T, T_min);
      const double       xref = edges.front() / (group_kb * t);
      std::vector<double> Gi, Hi;
      Gi.assign(std::size_t(G), 0.0);
      Hi.assign(std::size_t(G), 0.0);
      double S = 0.0, Sh = 0.0;
      bool                ok = true;
      for (int g = 0; g < G && ok; ++g)
        {
          ok = planck_shape_integrals(edges[std::size_t(g)], edges[std::size_t(g) + 1], t, xref,
                                      Gi[std::size_t(g)], Hi[std::size_t(g)]);
          S += Gi[std::size_t(g)];
          Sh += Hi[std::size_t(g)];
        }
      if (!ok || !(S > 0.0) || !std::isfinite(S) || !std::isfinite(Sh))
        {
          double tot = 0.0;
          for (int g = 0; g < G; ++g)
            {
              const double e0 = edges[std::size_t(g)], e1 = edges[std::size_t(g) + 1];
              w[std::size_t(g)] = e1 * e1 * e1 - e0 * e0 * e0;
              tot += w[std::size_t(g)];
            }
          for (int g = 0; g < G; ++g)
            w[std::size_t(g)] /= tot;
          return;
        }
      for (int g = 0; g < G; ++g)
        w[std::size_t(g)] = Gi[std::size_t(g)] / S;
    }
    void warn_once(const char *msg) const
    {
      if (warned_)
        return;
      warned_ = true;
      std::cerr << "rte_coupling: warning: " << msg << " (printed once per rank)" << std::endl;
    }

    int                 G           = 0;
    std::vector<double> edges;
    bool                has_dj_     = false;
    bool                kirchhoff_  = false;
    bool                cell_mode_  = false;
    std::size_t         ncells      = 0;
    std::vector<double> rho_nodes, T_nodes;   // the nodes of the file
    std::vector<double> lrho, lT_nodes;       // their logarithms
    std::vector<double> data;
    double              stefan   = 1.0;
    double              group_kb = 8.617333262e-5;
    double              T_min    = 1e-30;
    bool                loaded_  = false;
    mutable bool        warned_  = false;
    mutable double      scratch[4] = {0.0, 0.0, 0.0, 0.0};
  };


  inline void TableMaterialModel::load(const std::string &file)
  {
    std::ifstream in(file);
    if (!in)
      throw std::runtime_error("rte_coupling: table model: cannot open " + file);
    // reset
    G          = 0;
    edges.clear();
    has_dj_    = false;
    kirchhoff_ = false;
    cell_mode_ = false;
    ncells     = 0;
    rho_nodes.clear();
    T_nodes.clear();
    data.clear();
    loaded_ = false;
    bool        have_groups = false, have_edges = false, have_mode = false,
          have_columns = false;
    std::string line;
    int         lineno = 0;
    while (std::getline(in, line))
      {
        ++lineno;
        const auto hash = line.find('#');
        if (hash != std::string::npos)
          line.erase(hash);
        std::istringstream        ss(line);
        std::vector<std::string>  tok;
        for (std::string t; ss >> t;)
          tok.push_back(t);
        if (tok.empty())
          continue;
        const std::string &key = tok[0];
        const auto         bad = [&](const std::string &why) {
          throw std::runtime_error("rte_coupling: table model: " + file + ":" +
                                   std::to_string(lineno) + ": " + why);
        };
        if (key == "groups")
          {
            if (tok.size() != 2)
              bad("groups <G>");
            G = std::stoi(tok[1]);
            if (G < 1)
              bad("the number of groups must be positive");
            have_groups = true;
          }
        else if (key == "edges")
          {
            for (std::size_t i = 1; i < tok.size(); ++i)
              edges.push_back(std::stod(tok[i]));
            have_edges = true;
          }
        else if (key == "columns")
          {
            // the fixed order kappa_a sigma_s j [dj_dT]
            if (tok.size() == 4 && tok[1] == "kappa_a" && tok[2] == "sigma_s" && tok[3] == "j")
              has_dj_ = false;
            else if (tok.size() == 5 && tok[1] == "kappa_a" && tok[2] == "sigma_s" &&
                     tok[3] == "j" && tok[4] == "dj_dT")
              has_dj_ = true;
            else
              bad("columns kappa_a sigma_s j [dj_dT]");
            have_columns = true;
          }
        else if (key == "kirchhoff")
          {
            if (tok.size() != 2)
              bad("kirchhoff <0|1>");
            kirchhoff_ = std::stoi(tok[1]) != 0;
          }
        else if (key == "mode")
          {
            if (tok.size() != 2 || (tok[1] != "cell" && tok[1] != "rhoT"))
              bad("mode cell|rhoT");
            cell_mode_ = tok[1] == "cell";
            have_mode  = true;
          }
        else if (key == "cells")
          {
            if (tok.size() != 2)
              bad("cells <n>");
            ncells = std::stoull(tok[1]);
          }
        else if (key == "rho" || key == "T")
          {
            std::vector<double> &nodes = key == "rho" ? rho_nodes : T_nodes;
            for (std::size_t i = 1; i < tok.size(); ++i)
              nodes.push_back(std::stod(tok[i]));
          }
        else if (key == "rho_grid" || key == "T_grid")
          {
            if (tok.size() != 4)
              bad(key + " <lo> <hi> <n>");
            std::vector<double> &nodes = key == "rho_grid" ? rho_nodes : T_nodes;
            const double         lo = std::stod(tok[1]), hi = std::stod(tok[2]);
            const int            n  = std::stoi(tok[3]);
            if (!(lo > 0.0) || !(hi > lo) || n < 1)
              bad(key + " <lo> <hi> <n> with 0 < lo < hi");
            for (int i = 0; i < n; ++i)
              nodes.push_back(lo * std::pow(hi / lo, n == 1 ? 0.0 : double(i) / (n - 1)));
          }
        else
          {
            // a data line
            if (!have_groups || !have_edges || !have_mode || !have_columns)
              bad("a data line before the header (groups, edges, columns, mode)");
            const std::size_t ncol = has_dj_ ? 4 : 3;
            if (tok.size() != ncol)
              bad("a data line must have " + std::to_string(ncol) + " columns");
            for (const auto &t : tok)
              data.push_back(std::stod(t));
          }
      }
    if (!have_groups || !have_edges || !have_mode || !have_columns)
      throw std::runtime_error("rte_coupling: table model: " + file +
                               ": the header is incomplete (groups, edges, columns, mode)");
    if (edges.size() != std::size_t(G) + 1)
      throw std::runtime_error("rte_coupling: table model: " + file +
                               ": the number of edges must be G + 1");
    for (std::size_t i = 0; i + 1 < edges.size(); ++i)
      if (!(edges[i + 1] > edges[i]))
        throw std::runtime_error("rte_coupling: table model: " + file +
                                 ": the edges must be ascending");
    const std::size_t ncol = has_dj_ ? 4 : 3;
    std::size_t       expected = 0;
    if (cell_mode_)
      {
        if (ncells == 0)
          throw std::runtime_error("rte_coupling: table model: " + file +
                                   ": mode cell needs cells <n>");
        expected = ncells * std::size_t(G) * ncol;
      }
    else
      {
        if (rho_nodes.empty() || T_nodes.empty())
          throw std::runtime_error("rte_coupling: table model: " + file +
                                   ": mode rhoT needs the rho and T nodes");
        for (const auto *nodes : {&rho_nodes, &T_nodes})
          {
            for (std::size_t i = 0; i < nodes->size(); ++i)
              if (!((*nodes)[i] > 0.0))
                throw std::runtime_error("rte_coupling: table model: " + file +
                                         ": the nodes must be positive");
            for (std::size_t i = 0; i + 1 < nodes->size(); ++i)
              if (!((*nodes)[i + 1] > (*nodes)[i]))
                throw std::runtime_error("rte_coupling: table model: " + file +
                                         ": the nodes must be ascending");
          }
        expected = rho_nodes.size() * T_nodes.size() * std::size_t(G) * ncol;
        lrho.resize(rho_nodes.size());
        lT_nodes.resize(T_nodes.size());
        for (std::size_t i = 0; i < rho_nodes.size(); ++i)
          lrho[i] = std::log(rho_nodes[i]);
        for (std::size_t k = 0; k < T_nodes.size(); ++k)
          lT_nodes[k] = std::log(T_nodes[k]);
      }
    if (data.size() != expected)
      throw std::runtime_error("rte_coupling: table model: " + file + ": " +
                               std::to_string(data.size() / ncol) + " records, " +
                               std::to_string(expected / ncol) + " expected");
    loaded_ = true;
  }


  // ---------------------------------------------------------------------
  // The placeholder data of the first version: a table sampled from a
  // model (the gray model of the verification case). j_scale != 1 builds a
  // table that does NOT satisfy Kirchhoff's law (j != kappa_a B), to
  // exercise the NLTE form of the source.
  // ---------------------------------------------------------------------
  inline void write_table_header(std::ostream &os, const MaterialModel &model,
                                 const bool with_dj_dT, const bool kirchhoff)
  {
    const int G = model.n_groups();
    os << "# rte table model (placeholder data sampled from the " << model.name() << ")"
       << std::endl;
    os << "groups " << G << std::endl;
    os << "edges";
    for (int g = 0; g <= G; ++g)
      os << " " << std::setprecision(17) << model.group_edge(g);
    os << std::endl;
    os << "columns kappa_a sigma_s j" << (with_dj_dT ? " dj_dT" : "") << std::endl;
    os << "kirchhoff " << (kirchhoff ? 1 : 0) << std::endl;
  }

  // one record per (cell, group), in the order of the file format
  inline void write_table_record(std::ostream &os, const MaterialModel &model, const int g,
                                 const std::size_t cell, const double rho, const double T,
                                 const bool with_dj_dT, const double j_scale)
  {
    GroupCoefficients gc;
    model.coefficients(g, cell, rho, T, gc);
    os << std::setprecision(17) << gc.kappa_a << " " << gc.sigma_s << " " << (gc.j * j_scale);
    if (with_dj_dT)
      os << " " << (gc.dj_dT * j_scale);
    os << std::endl;
  }

  // mode cell: the coefficients of every group of every coupling cell
  inline void write_cell_table(const std::string &path, const MaterialModel &model,
                               const std::vector<double> &rho, const std::vector<double> &T,
                               const bool with_dj_dT, const bool kirchhoff,
                               const double j_scale = 1.0)
  {
    if (rho.size() != T.size())
      throw std::runtime_error("rte_coupling: write_cell_table: rho and T must have the same size");
    std::ofstream os(path);
    if (!os)
      throw std::runtime_error("rte_coupling: write_cell_table: cannot write " + path);
    write_table_header(os, model, with_dj_dT, kirchhoff);
    os << "mode cell" << std::endl;
    os << "cells " << rho.size() << std::endl;
    const int G = model.n_groups();
    for (std::size_t c = 0; c < rho.size(); ++c)
      for (int g = 0; g < G; ++g)
        write_table_record(os, model, g, c, rho[c], T[c], with_dj_dT, j_scale);
  }

  // mode rhoT: the coefficients on the nodes (rho_nodes x T_nodes)
  inline void write_rhoT_table(const std::string &path, const MaterialModel &model,
                               const std::vector<double> &rho_nodes,
                               const std::vector<double> &T_nodes, const bool with_dj_dT,
                               const bool kirchhoff, const double j_scale = 1.0)
  {
    std::ofstream os(path);
    if (!os)
      throw std::runtime_error("rte_coupling: write_rhoT_table: cannot write " + path);
    write_table_header(os, model, with_dj_dT, kirchhoff);
    os << "mode rhoT" << std::endl;
    os << "rho";
    for (const double v : rho_nodes)
      os << " " << std::setprecision(17) << v;
    os << std::endl;
    os << "T";
    for (const double v : T_nodes)
      os << " " << std::setprecision(17) << v;
    os << std::endl;
    const int G = model.n_groups();
    for (std::size_t i = 0; i < rho_nodes.size(); ++i)
      for (std::size_t k = 0; k < T_nodes.size(); ++k)
        for (int g = 0; g < G; ++g)
          write_table_record(os, model, g, 0, rho_nodes[i], T_nodes[k], with_dj_dT, j_scale);
  }
} // namespace rte_coupling

#endif
