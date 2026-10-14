#!/usr/bin/env python3
"""Direction-split indicator vs the true error (rte_phase_space split_out=1).

Reads <dir>/split-<tag>-cycle<k>.csv (one row per element) and prints per
cycle, over the elements that carry the error (largest err covering 99 % of
sum err), for two estimated splits

  modal: est_x / est_s = energy of the top Legendre modes of u_h in x / in s
  jump : jump_x / jump_s = spatial / angular face parts of eta^2

  - Spearman rank correlation of log(est_x) with log(best_x), log(est_s)
    with log(best_s) (best_* = energy of the exact I beyond the element's
    degree in x / s, i.e. the true local approximation error by direction),
    and of the log ratio est_x / est_s with best_x / best_s;
  - agreement: share of the error (err-weighted) of the elements where the
    estimate picks the same dominant direction as best_x vs best_s;
  - pollution: err_in / err, the part of the error that the element's
    space could represent (transported, not local approximation error).
Optionally (-o) writes a summary CSV.
usage: analyze_split.py <dir> <tag> [-o out.csv] [--near 0.1]
"""
import sys, glob, re, argparse
import numpy as np


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def load(f):
    d = np.genfromtxt(f, delimiter=",", names=True)
    return d


def analyse(d, near=0.1, centre=0.5):
    tiny = 1e-300
    err = d["err"]
    order = np.argsort(-err)
    cum = np.cumsum(err[order]) / max(err.sum(), tiny)
    k = np.searchsorted(cum, 0.99) + 1
    sel = np.zeros(len(err), bool)
    sel[order[:k]] = True
    r = np.hypot(d["x"] - centre, d["y"] - centre)
    out = {"elements": len(err), "selected": int(sel.sum())}
    bx, bs = d["best_x"][sel] + tiny, d["best_s"][sel] + tiny
    w = err[sel]
    true_x = bx > bs
    for name, ex, es in (("modal", d["est_x"], d["est_s"]), ("jump", d["jump_x"], d["jump_s"])):
        ex, es = ex[sel] + tiny, es[sel] + tiny
        out[name + "_rho_x"] = spearman(np.log(ex), np.log(bx))
        out[name + "_rho_s"] = spearman(np.log(es), np.log(bs))
        out[name + "_rho_ratio"] = spearman(np.log(ex / es), np.log(bx / bs))
        out[name + "_agree"] = float(w[(ex > es) == true_x].sum() / w.sum())
    out["share_true_x"] = float(w[true_x].sum() / w.sum())
    out["pollution"] = float(d["err_in"].sum() / max(err.sum(), tiny))
    nf = r < near
    out["near_err"] = float(err[nf].sum() / max(err.sum(), tiny))
    out["near_best_x"] = float(d["best_x"][nf].sum() / max(d["best_x"].sum(), tiny))
    out["near_best_s"] = float(d["best_s"][nf].sum() / max(d["best_s"].sum(), tiny))
    # elements whose true split is decisive (factor > 4 either way)
    dec = np.abs(np.log10(bx / bs)) > np.log10(4.0)
    for name, ex, es in (("modal", d["est_x"], d["est_s"]), ("jump", d["jump_x"], d["jump_s"])):
        ex, es = ex[sel] + tiny, es[sel] + tiny
        out[name + "_agree_dec"] = (float(w[dec & ((ex > es) == true_x)].sum() / w[dec].sum())
                                    if w[dec].sum() > 0 else float("nan"))
    out["decisive"] = float(w[dec].sum() / w.sum())
    # regions: near (r < near), mid, far (r > 0.2): dofs, error, best_x, best_s
    n = (d["px"] + 1) ** 2 * (d["ps"] + 1) ** 2
    for reg, m in (("near", r < near), ("mid", (r >= near) & (r <= 0.2)), ("far", r > 0.2)):
        out[reg + "_dofs"] = float(n[m].sum() / n.sum())
        out[reg + "_errsh"] = float(err[m].sum() / max(err.sum(), tiny))
        out[reg + "_bs_bx"] = float(d["best_s"][m].sum() / max(d["best_x"][m].sum(), tiny))
    far = r > 0.2
    out["far_pollution"] = float(d["err_in"][far].sum() / max(err[far].sum(), tiny))
    out["far_share_true_x"] = float(err[far & (d["best_x"] > d["best_s"])].sum() / max(err[far].sum(), tiny))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("tag")
    ap.add_argument("-o", default=None); ap.add_argument("--near", type=float, default=0.1)
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.dir}/split-{a.tag}-cycle*.csv"),
                   key=lambda f: int(re.search(r"cycle(\d+)", f).group(1)))
    rows = []
    for f in files:
        c = int(re.search(r"cycle(\d+)", f).group(1))
        o = analyse(load(f), a.near)
        o["cycle"] = c
        rows.append(o)
    keys = ["cycle", "elements", "selected", "modal_rho_x", "modal_rho_s", "modal_rho_ratio", "modal_agree",
            "modal_agree_dec", "jump_rho_x", "jump_rho_s", "jump_rho_ratio", "jump_agree", "jump_agree_dec",
            "share_true_x", "decisive", "pollution", "far_pollution", "far_share_true_x",
            "near_dofs", "near_errsh", "near_bs_bx", "mid_dofs", "mid_errsh", "mid_bs_bx",
            "far_dofs", "far_errsh", "far_bs_bx"]
    for k in keys:
        print(f"{k:>18} " + " ".join(f"{o[k]:9.3g}" if isinstance(o[k], float) else f"{o[k]:9d}" for o in rows))
    if a.o:
        with open(a.o, "w") as fo:
            fo.write(",".join(keys) + "\n")
            for o in rows:
                fo.write(",".join(str(o[k]) for k in keys) + "\n")


if __name__ == "__main__":
    main()
