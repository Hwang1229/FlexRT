#!/usr/bin/env python3
"""
A learned estimator for route C: a graph network on the upwind graph of the
phase-space mesh predicts the DWR contribution eta_K of the scalar-flux
error (the label of qoi=efar, written by rte_phase_space ai_out=1, see
runs/ai/gen_data.py) from features that are cheap at run time.

Graph: one node per element, one directed edge j -> i per upwind coupling
(j is upstream of i). Message passing alternates the flow direction
(errors arrive from upstream) and the reverse direction (the importance of
an element comes from downstream, like the adjoint). Features and labels
are normalized per graph, so only the ranking within a mesh is learned
(that is all the marking needs).

usage:
  python3 ai_gnn.py train <data dir> <model.pt> [--layers 12] [--hidden 64] [--epochs 40] [--test 12]
  python3 ai_gnn.py eval  <data dir> <model.pt> [--test 12]
  python3 ai_gnn.py predict <model.pt> <nodes file> <output file>
      (rte_phase_space estimator=external "ai_cmd=python3 ai_gnn.py predict <model.pt>"):
      one float64 indicator per element, exp of the predicted log share
Problems p<k> are sorted; the last --test ones are held out.
"""
import argparse
import glob
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

EPS = 1e-30


def load_graph(nodes_file, meta):
    nc, ec = meta["node_columns"], meta["edge_columns"]
    N = np.fromfile(nodes_file).reshape(-1, len(nc))
    E = np.fromfile(nodes_file[:-len(".nodes")] + ".edges").reshape(-1, len(ec))
    c = {n: i for i, n in enumerate(nc)}
    col = lambda n: N[:, c[n]]
    n = len(N)
    phi, mu = col("phi"), col("mu")
    st = np.sqrt(np.maximum(0.0, 1 - mu ** 2))
    sx, sy = st * np.cos(phi), st * np.sin(phi)
    x, y = col("x"), col("y")

    def exit_dist(px, py, dx, dy):  # distance along (dx, dy) to the boundary of the unit square
        t = np.full(len(px), np.inf)
        for p, d in ((px, dx), (py, dy)):
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = np.where(d > 1e-12, (1 - p) / d, np.where(d < -1e-12, -p / d, np.inf))
            t = np.minimum(t, tt)
        return np.minimum(t, 3.0)

    def rel_log(v):  # log of the share of the graph's total
        v = np.maximum(v, 0.0)
        return np.log(v / max(v.sum(), EPS) + 1e-14) / 10.0

    umax = max(np.abs(col("u_mean")).max(), EPS)
    qmax = max(col("q_mean").max(), EPS)
    phimax = max(np.abs(col("phi_h")).max(), EPS)
    feats = [x, y, sx, sy, mu,
             exit_dist(x, y, sx, sy), exit_dist(x, y, -sx, -sy),
             np.log2(col("hx")) / 8, np.log2(col("hphi")) / 8, np.log2(col("hmu")) / 8,
             col("level") / 8, col("px") - 1, col("ps") - 1, col("beta_hx"),
             col("q_mean") / qmax, (col("q_mean") > 0).astype(float),
             col("u_mean") / umax, col("u_rms") / umax, col("phi_h") / phimax,
             rel_log(col("eta_jump2")), rel_log(col("eta_jump2_x")),
             rel_log(col("eta_jump2") - col("eta_jump2_x")), rel_log(col("eta_res2")),
             rel_log(col("top_x")), rel_log(col("top_s")),
             np.maximum(col("decay_x"), -1), np.maximum(col("decay_s"), -1),
             rel_log(col("measure"))]
    X = np.stack(feats, axis=1).astype(np.float32)
    eta = np.abs(col("eta_goal"))
    y_lab = (np.log(eta / max(eta.sum(), EPS) + 1e-12) / 10.0).astype(np.float32)
    gid = col("gid").astype(np.int64)
    assert np.array_equal(gid, np.arange(n))
    ecol = {nm: i for i, nm in enumerate(ec)}
    src, dst = E[:, ecol["src_gid"]].astype(np.int64), E[:, ecol["dst_gid"]].astype(np.int64)
    bn = E[:, ecol["block_norm"]]
    efe = np.stack([(E[:, ecol["axis"]] == 0).astype(float), (E[:, ecol["axis"]] == 1).astype(float),
                    E[:, ecol["side"]], E[:, ecol["dlevel"]],
                    np.log(bn / max(np.median(bn), EPS) + 1e-12) / 5.0], axis=1).astype(np.float32)
    base = {"jump": col("eta_jump2"), "residual": col("eta_res2")}
    return {"X": X, "y": y_lab, "eta": eta, "src": src, "dst": dst, "E": efe, "base": base,
            "name": os.path.basename(nodes_file)}


def load_dir(root):
    problems = sorted(d for d in glob.glob(os.path.join(root, "p[0-9][0-9][0-9]")) if os.path.isdir(d))
    out = []
    for d in problems:
        js = glob.glob(os.path.join(d, "ai-*.json"))
        if not js:
            continue
        meta = json.load(open(js[0]))
        graphs = []
        for f in sorted(glob.glob(os.path.join(d, "ai-*-cycle*.nodes")),
                        key=lambda f: int(f.split("-cycle")[1].split(".")[0])):
            g = load_graph(f, meta)
            if len(g["X"]) >= 64 and np.isfinite(g["y"]).all():
                g["problem"] = os.path.basename(d)
                graphs.append(g)
        out.append(graphs)
    return out


def mlp(i, h, o, layers=2):
    mods, d = [], i
    for _ in range(layers - 1):
        mods += [nn.Linear(d, h), nn.SiLU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class UpwindGNN(nn.Module):
    """encoder, `layers` x (flow-direction + reverse message passing), decoder"""

    def __init__(self, f_in, f_edge, hidden=64, layers=12):
        super().__init__()
        self.enc = mlp(f_in, hidden, hidden)
        self.fwd = nn.ModuleList([mlp(hidden + f_edge, hidden, hidden) for _ in range(layers)])
        self.rev = nn.ModuleList([mlp(hidden + f_edge, hidden, hidden) for _ in range(layers)])
        self.upd = nn.ModuleList([mlp(3 * hidden, hidden, hidden) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.dec = mlp(hidden, hidden, 1)

    def forward(self, X, src, dst, E, deg_in, deg_out):
        h = self.enc(X)
        for f, r, u, ln in zip(self.fwd, self.rev, self.upd, self.norm):
            mf = torch.zeros_like(h).index_add_(0, dst, f(torch.cat([h[src], E], 1))) / deg_in
            mr = torch.zeros_like(h).index_add_(0, src, r(torch.cat([h[dst], E], 1))) / deg_out
            h = ln(h + u(torch.cat([h, mf, mr], 1)))
        return self.dec(h).squeeze(1)


def to_device(g, dev):
    n = len(g["X"])
    src, dst = torch.from_numpy(g["src"]), torch.from_numpy(g["dst"])
    deg_in = torch.bincount(dst, minlength=n).clamp(min=1).float().unsqueeze(1)
    deg_out = torch.bincount(src, minlength=n).clamp(min=1).float().unsqueeze(1)
    return [torch.from_numpy(g["X"]).to(dev), src.to(dev), dst.to(dev), torch.from_numpy(g["E"]).to(dev),
            deg_in.to(dev), deg_out.to(dev)], torch.from_numpy(g["y"]).to(dev)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def captured(score, eta, frac=1 / 15):
    """share of sum |eta| in the top frac of the elements by score, relative to marking by |eta|"""
    k = max(1, int(frac * len(eta)))
    top = np.argsort(-score)[:k]
    best = np.sort(eta)[::-1][:k].sum()
    return float(eta[top].sum() / max(best, EPS))


def evaluate(model, graphs, dev):
    rows = []
    model.eval()
    with torch.no_grad():
        for g in graphs:
            inp, _ = to_device(g, dev)
            p = model(*inp).cpu().numpy() if model is not None else None
            r = {"name": g["name"], "n": len(g["eta"])}
            for k, v in g["base"].items():
                r[k] = (spearman(v, g["eta"]), captured(v, g["eta"]))
            if p is not None:
                r["gnn"] = (spearman(p, g["eta"]), captured(p, g["eta"]))
            rows.append(r)
    return rows


def summarize(rows, keys):
    out = {}
    for k in keys:
        rho = np.mean([r[k][0] for r in rows if k in r])
        cap = np.mean([r[k][1] for r in rows if k in r])
        out[k] = (rho, cap)
    return out


def predict(model_file, nodes_file, out_file):
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    meta = json.load(open(nodes_file.split("-cycle")[0] + ".json"))
    g = load_graph(nodes_file, meta)
    ck = torch.load(model_file, map_location=dev)
    model = UpwindGNN(ck["f_in"], ck["f_edge"], ck["hidden"], ck["layers"]).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    with torch.no_grad():
        inp, _ = to_device(g, dev)
        p = model(*inp).cpu().numpy().astype(np.float64)
    np.exp(10.0 * p).tofile(out_file)


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        return predict(*sys.argv[2:5])
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("data")
    ap.add_argument("model")
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--test", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    problems = load_dir(a.data)
    train = [g for p in problems[:-a.test] for g in p]
    test = [g for p in problems[-a.test:] for g in p]
    print(f"{len(problems)} problems: {len(train)} training graphs "
          f"({sum(len(g['X']) for g in train)} nodes), {len(test)} test graphs; device {dev}", flush=True)
    f_in, f_edge = train[0]["X"].shape[1], train[0]["E"].shape[1]
    if a.mode == "train":
        model = UpwindGNN(f_in, f_edge, a.hidden, a.layers).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        cache = [to_device(g, dev) for g in train]
        t0 = time.time()
        for ep in range(a.epochs):
            model.train()
            order = list(range(len(cache)))
            random.shuffle(order)
            tot = 0.0
            for i in order:
                inp, y = cache[i]
                loss = torch.mean((model(*inp) - y) ** 2)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item()
            sched.step()
            if ep % 5 == 4 or ep == a.epochs - 1:
                s = summarize(evaluate(model, test, dev), ["gnn", "jump", "residual"])
                print(f"epoch {ep + 1:3d}  train mse {tot / len(cache):.4f}  test: "
                      + "  ".join(f"{k} rho {v[0]:.2f} cap {v[1]:.2f}" for k, v in s.items())
                      + f"  ({time.time() - t0:.0f} s)", flush=True)
        torch.save({"state": model.state_dict(), "f_in": f_in, "f_edge": f_edge, "hidden": a.hidden,
                    "layers": a.layers}, a.model)
    else:
        ck = torch.load(a.model, map_location=dev)
        model = UpwindGNN(ck["f_in"], ck["f_edge"], ck["hidden"], ck["layers"]).to(dev)
        model.load_state_dict(ck["state"])
        rows = evaluate(model, test, dev)
        for r in rows:
            print(f"{r['name'][:60]:60s} n={r['n']:7d}  " +
                  "  ".join(f"{k} {r[k][0]:+.2f}/{r[k][1]:.2f}" for k in ("gnn", "jump", "residual")))
        s = summarize(rows, ["gnn", "jump", "residual"])
        print("mean (Spearman rho / captured share):",
              "  ".join(f"{k} {v[0]:+.2f}/{v[1]:.2f}" for k, v in s.items()))


if __name__ == "__main__":
    main()
