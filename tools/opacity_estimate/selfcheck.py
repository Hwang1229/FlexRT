#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# Self check of the ESTIMATED Sn opacity tables (NOT VALIDATED model).
#
#   python3 tools/opacity_estimate/selfcheck.py --dir runs/opacity_estimate
#
# It re-parses the generated files with the rules of
# kernel/include/rte/rte_material_table.h::load() and checks
#   1. the file format and the record layout,
#   2. the unit conversion against the physical-unit table,
#   3. Kirchhoff: j = kappa_a B_g with the Planck quadrature of the solver,
#      and dj_dT = kappa_a dB_g/dT,
#   4. the Planck weighted group averaging against an independent fine
#      integration of the continuous model spectrum,
#   5. the behaviour of the in-band fraction with T,
#   6. the ratio of the two variants in the band,
#   7. the reproduction of the anchors of the literature.
# ---------------------------------------------------------------------------
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sn_opacity_estimate as m   # noqa: E402

KEYS = ("groups", "edges", "columns", "kirchhoff", "mode", "cells", "rho", "T",
        "rho_grid", "T_grid")


def parse_table(path):
    """A parser that follows TableMaterialModel::load() line by line."""
    G = 0
    edges, rho_nodes, T_nodes, data = [], [], [], []
    has_dj = False
    kirchhoff = False
    cell_mode = False
    have = set()
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            line = line.split("#")[0]
            tok = line.split()
            if not tok:
                continue
            key = tok[0]
            if key == "groups":
                G = int(tok[1])
                have.add("groups")
            elif key == "edges":
                edges += [float(t) for t in tok[1:]]
                have.add("edges")
            elif key == "columns":
                if tok[1:] == ["kappa_a", "sigma_s", "j"]:
                    has_dj = False
                elif tok[1:] == ["kappa_a", "sigma_s", "j", "dj_dT"]:
                    has_dj = True
                else:
                    raise SystemExit("%s:%d: bad columns" % (path, lineno))
                have.add("columns")
            elif key == "kirchhoff":
                kirchhoff = int(tok[1]) != 0
            elif key == "mode":
                cell_mode = tok[1] == "cell"
                have.add("mode")
            elif key in ("rho", "T"):
                (rho_nodes if key == "rho" else T_nodes).extend(float(t) for t in tok[1:])
            elif key in ("rho_grid", "T_grid"):
                nodes = rho_nodes if key == "rho_grid" else T_nodes
                lo, hi, n = float(tok[1]), float(tok[2]), int(tok[3])
                for i in range(n):
                    nodes.append(lo * (hi / lo) ** (0.0 if n == 1 else i / (n - 1)))
            elif key in KEYS:
                pass
            else:
                if not {"groups", "edges", "mode", "columns"} <= have:
                    raise SystemExit("%s:%d: a data line before the header" % (path, lineno))
                ncol = 4 if has_dj else 3
                if len(tok) != ncol:
                    raise SystemExit("%s:%d: %d columns, %d expected"
                                     % (path, lineno, len(tok), ncol))
                data.append([float(t) for t in tok])
    if not {"groups", "edges", "mode", "columns"} <= have:
        raise SystemExit("%s: incomplete header" % path)
    if len(edges) != G + 1:
        raise SystemExit("%s: %d edges, %d expected" % (path, len(edges), G + 1))
    for i in range(G):
        if not edges[i + 1] > edges[i]:
            raise SystemExit("%s: the edges are not ascending" % path)
    for nodes in (rho_nodes, T_nodes):
        for i in range(len(nodes)):
            if not nodes[i] > 0:
                raise SystemExit("%s: a node is not positive" % path)
            if i and not nodes[i] > nodes[i - 1]:
                raise SystemExit("%s: the nodes are not ascending" % path)
    ncol = 4 if has_dj else 3
    expected = len(rho_nodes) * len(T_nodes) * G * ncol
    if len(data) * ncol != expected:
        raise SystemExit("%s: %d records, %d expected"
                         % (path, len(data), expected // ncol))
    return dict(G=G, edges=edges, rho=rho_nodes, T=T_nodes, has_dj=has_dj,
                kirchhoff=kirchhoff, cell_mode=cell_mode,
                data=np.array(data).reshape(len(rho_nodes), len(T_nodes), G, ncol))


def fine_integral(model, edges, rho, T_eV, variant, npts=20001):
    """int kappa b dE and int b dE over the whole range, independent of the
    quadrature of the generator: trapezoid on a dense log grid, refined around
    the narrow line."""
    kb = model.kb_eff
    num = den = 0.0
    e_line = m.ANCHOR["e_line"]
    # ONE global scale factor for the whole range, otherwise the ratio
    # int kappa b / int b would mix different scalings of the groups
    x_ref = edges[0] / (kb * T_eV)
    for g in range(len(edges) - 1):
        ea, eb = edges[g], edges[g + 1]
        E = np.exp(np.linspace(math.log(ea), math.log(eb), npts))
        if ea < e_line < eb:
            fine = np.linspace(e_line - 6 * m.SIGMA_LINE, e_line + 6 * m.SIGMA_LINE, 4001)
            E = np.unique(np.concatenate([E, fine]))
        x = E / (kb * T_eV)
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            b = np.exp(3.0 * np.log(E) - (x - x_ref) - np.log(-np.expm1(-x)))
        kap = model.kappa_total(E, rho, T_eV, variant)
        num += float(np.trapezoid(kap * b, E)) if hasattr(np, "trapezoid") else             float(np.trapz(kap * b, E))
        den += float(np.trapezoid(b, E)) if hasattr(np, "trapezoid") else             float(np.trapz(b, E))
    return num, den


def interp_record(t, rho, T, g, col):
    """The bilinear interpolation in (log rho, log T) of TableMaterialModel."""
    lr = np.log(np.maximum(np.array(t["rho"]), 1e-300))
    lT = np.log(np.maximum(np.array(t["T"]), 1e-300))

    def bracket(x, v):
        if v <= x[0]:
            return 0, 0.0
        if v >= x[-1]:
            return len(x) - 2, 1.0
        i = int(np.searchsorted(x, v, side="right")) - 1
        return i, (v - x[i]) / (x[i + 1] - x[i])

    i, s = bracket(lr, math.log(rho))
    k, u = bracket(lT, math.log(T))
    i1 = min(i + 1, len(lr) - 1)
    k1 = min(k + 1, len(lT) - 1)
    d = t["data"]
    a = (1 - u) * d[i, k, g, col] + u * d[i, k1, g, col]
    b = (1 - u) * d[i1, k, g, col] + u * d[i1, k1, g, col]
    return (1 - s) * a + s * b


def inband_groups(edges):
    return [g for g in range(len(edges) - 1)
            if edges[g] >= m.BAND_LO - 1e-9 and edges[g + 1] <= m.BAND_HI + 1e-9]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/opacity_estimate")
    ap.add_argument("--units-cfg", default=None)
    ap.add_argument("--tol-kirchhoff", type=float, default=1e-9)
    ap.add_argument("--tol-average", type=float, default=1e-4)
    ap.add_argument("--stefan-convention", default="intensity", choices=["intensity", "c1"])
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = args.units_cfg or os.path.join(here, "..", "..", "coupling", "units", "sn_lpp.cfg")
    units = m.Units.from_cfg(os.path.abspath(cfg), convention=args.stefan_convention)
    kb = units.kb_code / units.T0

    files = {}
    for v, name in (("A", "sn_est_A_ground.txt"), ("B", "sn_est_B_multiexc.txt")):
        path = os.path.join(args.dir, name)
        if not os.path.exists(path):
            raise SystemExit("missing %s" % path)
        files[v] = parse_table(path)
    tA, tB = files["A"], files["B"]
    model = m.Model(kb_eff=kb)
    ok = True

    def check(label, cond, text):
        nonlocal ok
        ok = ok and bool(cond)
        print("  [%s] %-46s %s" % ("PASS" if cond else "FAIL", label, text))

    print("1. file format (the rules of rte_material_table.h::load())")
    for v, t in files.items():
        check("variant %s header and records" % v, True,
              "%d groups, %d x %d nodes, %d records, dj_dT %s, kirchhoff %d"
              % (t["G"], len(t["rho"]), len(t["T"]), t["data"].shape[0] * t["data"].shape[1] * t["G"],
                 t["has_dj"], int(t["kirchhoff"])))
        check("variant %s finite and positive" % v,
              np.isfinite(t["data"]).all() and (t["data"][..., 0] > 0).all()
              and (t["data"][..., 1] >= 0).all(),
              "max kappa_a %.3e, min kappa_a %.3e" % (t["data"][..., 0].max(),
                                                      t["data"][..., 0].min()))
    check("the two variants share the axes",
          tA["edges"] == tB["edges"] and tA["rho"] == tB["rho"] and tA["T"] == tB["T"],
          "%d groups, in-band groups %s" % (tA["G"], inband_groups(tA["edges"])))
    check("at least 4 groups in 90.9-92.8 eV", len(inband_groups(tA["edges"])) >= 4,
          "%d in-band groups" % len(inband_groups(tA["edges"])))
    check("12 <= groups <= 16", 12 <= tA["G"] <= 16, "%d groups" % tA["G"])

    print("2. units (code table against the physical table)")
    phys_path = os.path.join(args.dir, "sn_est_A_ground.physical.txt")
    if os.path.exists(phys_path):
        rows = [l.split() for l in open(phys_path) if l.strip() and not l.startswith("#")]
        worst = 0.0
        for r in rows[::137]:
            rho, T, g = float(r[0]), float(r[1]), int(r[2])
            kap_phys = float(r[5])
            i = int(np.argmin([abs(x - rho) for x in tA["rho"]]))
            k = int(np.argmin([abs(x - T) for x in tA["T"]]))
            kap_code = tA["data"][i, k, g, 0]
            # kappa_code = kappa[cm^2/g] * rho[g/cm^3] * L0
            worst = max(worst, abs(kap_code / (kap_phys * rho * units.L0) - 1.0))
        check("kappa_code = kappa[cm^2/g] * rho * L0", worst < 1e-6,
              "worst relative difference %.2e over %d sampled rows" % (worst, len(rows[::137])))
    else:
        print("  [skip] the physical table was not found")
    check("the node axes are in code units",
          abs(tA["rho"][0] / units.rho0 - 1e-5) < 1e-12 and abs(tA["T"][-1] / units.T0 - 200) < 1e-9,
          "rho in [%.3e, %.3e] code, T in [%.3e, %.3e] code"
          % (tA["rho"][0], tA["rho"][-1], tA["T"][0], tA["T"][-1]))

    print("3. Kirchhoff: j = kappa_a B_g with the Planck quadrature of the solver")
    worst_j = worst_dj = 0.0
    for i, rho in enumerate(tA["rho"]):
        for k, T in enumerate(tA["T"]):
            T_code = T / units.T0
            for g in range(tA["G"]):
                ka = tA["data"][i, k, g, 0]
                j = tA["data"][i, k, g, 2]
                dj = tA["data"][i, k, g, 3]
                Bg = m.planck_group(tA["edges"], g, T_code, units.stefan_code, units.kb_code)
                dBg = m.dplanck_group(tA["edges"], g, T_code, units.stefan_code, units.kb_code)
                if Bg > 0:
                    worst_j = max(worst_j, abs(j / (ka * Bg) - 1.0))
                if dBg != 0.0:
                    worst_dj = max(worst_dj, abs(dj / (ka * dBg) - 1.0))
    check("j = kappa_a B_g", worst_j < args.tol_kirchhoff, "worst relative error %.2e" % worst_j)
    check("dj_dT = kappa_a dB_g/dT (frozen kappa)", worst_dj < args.tol_kirchhoff,
          "worst relative error %.2e" % worst_dj)

    print("4. Planck weighted group averaging against an independent integration")
    worst = 0.0
    samples = [(tA["rho"][0], tA["T"][10]), (tA["rho"][8], tA["T"][16]),
               (tA["rho"][12], tA["T"][14])]
    for rho, T in samples:
        for v, t in files.items():
            i = int(np.argmin([abs(x - rho) for x in t["rho"]]))
            k = int(np.argmin([abs(x - T) for x in t["T"]]))
            w, _ = m.planck_weights(t["edges"], T / units.T0, units.kb_code)
            # the table stores kappa_a in code units: kappa[cm^2/g] * rho * L0
            tab = float(np.sum(t["data"][i, k, :, 0] * w)) / (t["rho"][i] * units.L0)
            num, den = fine_integral(model, t["edges"], t["rho"][i], t["T"][k], v)
            worst = max(worst, abs(tab / (num / den) - 1.0))
    check("sum_g kappa_g w_g = int kappa b / int b", worst < args.tol_average,
          "worst relative difference %.2e (rho, T samples %s)"
          % (worst, ", ".join("(%.1e, %.1f)" % s for s in samples)))

    print("5. the in-band fraction as a function of T (rho = 2e-4 g/cm^3)")
    i = int(np.argmin([abs(x - m.ANCHOR["rho_gcm3"]) for x in tA["rho"]]))
    ib = inband_groups(tA["edges"])
    rows = []
    for k, T in enumerate(tA["T"]):
        zb = float(m.zbar_of_T(T, "tf"))
        w, _ = m.planck_weights(tA["edges"], T / units.T0, units.kb_code)
        conv = tA["rho"][i] * units.L0      # code -> cm^2/g
        kA = float(np.sum(tA["data"][i, k, ib, 0] * w[ib]) / np.sum(w[ib])) / conv
        kB = float(np.sum(tB["data"][i, k, ib, 0] * w[ib]) / np.sum(w[ib])) / conv
        eA = float(np.sum(tA["data"][i, k, ib, 2]))
        eB = float(np.sum(tB["data"][i, k, ib, 2]))
        fA = eA / float(np.sum(tA["data"][i, k, :, 2]))
        fB = eB / float(np.sum(tB["data"][i, k, :, 2]))
        rows.append((T, zb, kA, kB, eA, eB, fA, fB))
    print("     T[eV]   Zbar  kappa_ib,A[cm^2/g] kappa_ib,B[cm^2/g]  "
          "in-band emission A / B [code]   in-band fraction A / B")
    for T, zb, kA, kB, eA, eB, fA, fB in rows[::3]:
        print("   %7.2f  %5.2f   %.3e         %.3e        %.3e / %.3e   %.4f / %.4f"
              % (T, zb, kA, kB, eA, eB, fA, fB))
    kB_max = max(rows, key=lambda r: r[3])
    eB_max = max(rows, key=lambda r: r[5])
    check("the in-band opacity is not monotonic in T",
          kB_max[3] > rows[0][3] and kB_max[3] > rows[-1][3],
          "kappa_ib,B peaks at T = %.1f eV (Zbar = %.2f): %.3e cm^2/g"
          % (kB_max[0], kB_max[1], kB_max[3]))
    check("the in-band emission peaks inside the validity window",
          18.3 <= eB_max[0] <= 58.0,
          "in-band emission B peaks at T = %.1f eV (Zbar = %.2f)"
          % (eB_max[0], eB_max[1]))
    print("     (the validity window of the bound-bound model is Zbar 8-16,")
    print("      i.e. T = 18.3-58.0 eV; outside it the bound-bound opacity is ~0)")

    print("6. the two variants in the band, interpolated to the anchor state")
    rho_a, T_a = m.ANCHOR["rho_gcm3"], model.T_anchor
    w, _ = m.planck_weights(tA["edges"], T_a / units.T0, units.kb_code)
    wib = float(np.sum(w[ib]))
    ibA = sum(interp_record(tA, rho_a, T_a, g, 0) * w[g] for g in ib) / wib
    ibB = sum(interp_record(tB, rho_a, T_a, g, 0) * w[g] for g in ib) / wib
    ibA /= (rho_a * units.L0)
    ibB /= (rho_a * units.L0)
    check("B / A in the band at the anchor", abs(ibB / ibA - 100.0 / 34.0) < 0.15,
          "B/A = %.3f from the interpolated tables (the anchors give 100/34 = %.3f)"
          % (ibB / ibA, 100.0 / 34.0))
    check("the multiply-excited part is 66 % of B in the band",
          abs((ibB - ibA) / ibB - 0.66) < 0.15,
          "(B - A)/B = %.3f (anchor 0.66)" % ((ibB - ibA) / ibB))
    kA_exact = float(model.group_average(tA["edges"], rho_a, T_a, "A")[ib].mean())
    kB_exact = float(model.group_average(tB["edges"], rho_a, T_a, "B")[ib].mean())
    print("     (the anchor state is not a node of the table: the interpolation")
    print("      error of the in-band mean is A %.1f %%, B %.1f %% against the"
          % (100 * abs(ibA / kA_exact - 1), 100 * abs(ibB / kB_exact - 1)))
    print("      model values %.3e / %.3e cm^2/g)" % (kA_exact, kB_exact))

    print("7. the anchors of the literature")
    zb = m.ANCHOR["zbar"]
    fa = m.ion_fractions(zb, model.sigma_z)
    check("Zbar = 12.6 at T = %.1f eV" % model.T_anchor,
          abs(float(m.zbar_of_T(model.T_anchor, "tf")) - 12.6) < 1e-9, "Zbar = %.4f"
          % float(m.zbar_of_T(model.T_anchor, "tf")))
    check("Sn12+ + Sn13+ = 80 % of the ions", abs(fa[12] + fa[13] - 0.80) < 1e-6,
          "f12 + f13 = %.4f (sigma_Z = %.4f)" % (fa[12] + fa[13], model.sigma_z))
    E = np.linspace(85.0, 100.0, 30001)
    kline = fa[13] * model.A_line * float(m.gauss(np.array([m.ANCHOR["e_line"]]),
                                                 m.ANCHOR["e_line"], m.SIGMA_LINE)[0])
    check("Sn13+ 13.286 nm line kappa", abs(kline / m.ANCHOR["kappa_line"] - 1) < 1e-6,
          "%.3e cm^2/g (anchor %.3e)" % (kline, m.ANCHOR["kappa_line"]))
    km = sum(fa[Z] * model.A_multi * m.gauss(E, m.multi_center(Z), m.SIGMA_MULTI)
             for Z in m.Z_IONS)
    sel = E <= m.HC_EV_NM / 13.5
    check("multiply-excited peak at lambda > 13.5 nm",
          abs(km[sel].max() / m.ANCHOR["kappa_multi"] - 1) < 1e-6,
          "%.3e cm^2/g (anchor %.3e)" % (km[sel].max(), m.ANCHOR["kappa_multi"]))
    check("in-band shares 19 / 15 / 66 %",
          abs(model.I_classic / model.I_lines - 0.19) < 1e-9
          and abs(model.I_other / model.I_lines - 0.15) < 1e-9
          and abs(model.I_multi / model.I_lines - 0.66) < 1e-9,
          "classic %.4f, other ground %.4f, multiply-excited %.4f"
          % (model.I_classic / model.I_lines, model.I_other / model.I_lines,
             model.I_multi / model.I_lines))
    kff = float(model.kappa_ff(np.array([91.85]), m.ANCHOR["rho_gcm3"], model.T_anchor, zb)[0])
    kfb = float(model.kappa_fb(np.array([91.85]), m.ANCHOR["rho_gcm3"], model.T_anchor, zb)[0])
    print("     (in-band continuum at the anchor: kappa_ff = %.3e, kappa_fb = %.3e cm^2/g;"
          " the band is bound-bound dominated)" % (kff, kfb))
    print("     (the 11 %% share of the classic array in 5-20 nm and the spectral")
    print("      purity 30/45/60 %% can NOT be checked: the out-of-band opacity of")
    print("      this model is incomplete)")

    print("")
    print("RESULT: %s" % ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
