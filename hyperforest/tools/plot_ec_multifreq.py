#!/usr/bin/env python3
"""
Figures for the multi-frequency ec-slab driver (ec_multifreq.py): the
absolute spectrum of the net loss over the 48 frequencies, its deviation
from the stored exact reference, the profile P(x, nu) and the energy check.

usage:
  python3 hyperforest/tools/plot_ec_multifreq.py --out-dir <ec_multifreq output> \
      [--rw 0.8] [--png <file>]

The output directory is the one written by ec_multifreq.py (spectrum.csv,
manifest.json and w%02d_R<rw>/ecloss-*.csv). The reference is
hyperforest/runs/ec_slab/reference.npz (exact integration along the rays);
its x is in metres and its flux is the integral of P over metres, so the
solver profiles (x scaled by L) are divided by L for the comparison.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EC = os.path.join(ROOT, "hyperforest", "runs", "ec_slab")


def read_spectrum(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read_ecloss(directory):
    """(x, P) of the ecloss-*.csv of one frequency (normalized units)."""
    files = sorted(glob.glob(os.path.join(directory, "ecloss-*.csv")))
    if not files:
        raise SystemExit("no ecloss-*.csv in " + directory)
    rows = [l.split(",") for l in open(files[0]).read().splitlines()[2:]]
    x = np.array([float(r[0]) for r in rows])
    P = np.array([float(r[1]) for r in rows])
    return x, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rw", default=None, help="wall reflectivity (default: manifest)")
    ap.add_argument("--ref", default=os.path.join(EC, "reference.npz"))
    ap.add_argument("--meta", default=os.path.join(EC, "meta.json"))
    ap.add_argument("--png", default=None)
    a = ap.parse_args()

    man = json.load(open(os.path.join(a.out_dir, "manifest.json")))
    rw = a.rw if a.rw is not None else man["rw"]
    rows = read_spectrum(os.path.join(a.out_dir, "spectrum.csv"))
    meta = json.load(open(a.meta))
    L = float(meta["L"])
    idx = np.array([int(r["index"]) for r in rows])
    xw = np.array([float(r["omega_over_wc0"]) for r in rows])
    scale = np.array([float(r["scale"]) for r in rows])
    loss = np.array([float(r["net_loss_absolute"]) for r in rows])
    out = np.array([float(r["wall_outflow_absolute"]) for r in rows])
    ratio = np.array([float(r["ratio"]) for r in rows])

    ref = np.load(a.ref, allow_pickle=True)
    rws = "%.2f" % float(rw)   # the stored names use two decimals
    key = "flux_%s" % rws
    if key not in ref.files:
        avail = sorted(k[5:] for k in ref.files if k.startswith("flux_") and not k.startswith("flux8_"))
        raise SystemExit("reference has no R_w = %s (available: %s)" % (rw, ", ".join(avail)))
    fref = ref[key][idx]
    Pref = ref["P_%s" % rws][idx]           # density per metre
    xref = ref["x"] / L

    P = np.array([read_ecloss(os.path.join(a.out_dir, "w%02d_R%s" % (j, rws)))[1] for j in idx])
    x = read_ecloss(os.path.join(a.out_dir, "w%02d_R%s" % (idx[0], rws)))[0]
    Pm = P * scale[:, None] / L              # absolute density per metre
    dev = (loss - fref) / fref * 100.0

    png = a.png or os.path.join(a.out_dir, "spectrum_%s_R%s.png" % (man["config"], rws))
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9.0))
    fig.suptitle("B line: ec-slab spectrum over %d frequencies (config %s, R_w = %s, %d ranks, peak RSS %.0f MB)"
                 % (len(idx), man["config"], rws, man["np"], man.get("peak_rss_mb", float("nan"))),
                 fontsize=12)

    # (a) absolute spectrum against the exact reference
    a0 = ax[0, 0]
    a0.loglog(xw, fref, "-", color="0.55", lw=2.0, label="exact reference (reference.npz)")
    a0.loglog(xw, loss, "o", ms=4.5, color="C0", label="B line: scale x normalized net loss")
    a0.loglog(xw, out, "x", ms=4.0, color="C3", label="B line: wall outflow")
    a0.set_xlabel(r"$\omega/\omega_{c0}$")
    a0.set_ylabel("absolute net loss")
    a0.set_title("(a) spectrum of the net loss")
    a0.grid(True, which="both", alpha=0.3)
    a0.legend(fontsize=9)

    # (b) deviation from the reference
    a1 = ax[0, 1]
    a1.semilogx(xw, dev, "o-", ms=4.0, color="C0")
    a1.axhline(0.0, color="0.4", lw=0.8)
    a1.set_xlabel(r"$\omega/\omega_{c0}$")
    a1.set_ylabel("deviation from the reference [%]")
    a1.set_title("(b) (B line - reference) / reference, max |%.2f| %%" % np.abs(dev).max())
    a1.grid(True, which="both", alpha=0.3)

    # (c) profile P(x, nu)
    a2 = ax[1, 0]
    dx = x[1] - x[0]
    vmax = np.abs(Pm).max()
    im = a2.imshow(Pm, origin="lower", aspect="auto", cmap="RdBu_r",
                   extent=[x[0] - dx / 2, x[-1] + dx / 2, -0.5, len(idx) - 0.5],
                   norm=SymLogNorm(linthresh=vmax * 1e-4, vmin=-vmax, vmax=vmax))
    ticks = [0, 8, 16, 24, 32, 40, 47]
    ticks = [t for t in ticks if t < len(idx)]
    a2.set_yticks(ticks)
    a2.set_yticklabels(["%.2f" % xw[t] for t in ticks])
    a2.set_xlabel("x / L")
    a2.set_ylabel(r"$\omega/\omega_{c0}$")
    a2.set_title("(c) net loss density P(x, nu) = scale x P / L  (blue: negative)")
    fig.colorbar(im, ax=a2, label="P  [per metre]")

    # (d) energy check
    a3 = ax[1, 1]
    a3.semilogx(xw, (ratio - 1.0) * 1e6, "o-", ms=4.0, color="C2")
    a3.axhline(0.0, color="0.4", lw=0.8)
    a3.set_xlabel(r"$\omega/\omega_{c0}$")
    a3.set_ylabel("net loss / wall outflow - 1  [ppm]")
    a3.set_title("(d) energy check, max |%.1f| ppm" % (np.abs(ratio - 1.0).max() * 1e6))
    a3.grid(True, which="both", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png, dpi=150)
    print("wrote", png)
    print("frequencies            :", len(idx))
    print("deviation from reference: min %.4f %%  median %.4f %%  max %.4f %%" % (dev.min(), np.median(dev), dev.max()))
    print("energy check           : max |ratio - 1| = %.2f ppm" % (np.abs(ratio - 1.0).max() * 1e6))
    print("profile peak ratio     : median ref/(ours/L) at the peak = %.6f" %
          np.median([Pref[j][np.argmax(np.abs(Pref[j]))] / Pm[j][np.argmax(np.abs(Pref[j]))] for j in range(len(idx))]))


if __name__ == "__main__":
    main()
