#!/usr/bin/env python3
"""Multi-frequency driver for the electron-cyclotron slab case (case=ec-slab).

The phase-space tree stays 4D (space x (phi, mu)) exactly as in the single
frequency production runs; only the *driver* loops over the 48 per-frequency
extinction tables (tables/w00.txt ... tables/w47.txt), calls the existing
solver once per frequency and assembles the results into a spectrum.

Usage
-----
  # full 48 frequency sweep with the production configuration
  python3 hyperforest/tools/ec_multifreq.py --config N64L1p4 --rw 0.8 \
      --np 4 --out build-newmaster/ec-multifreq

  # only two frequencies (comma separated indices and/or inclusive ranges)
  python3 hyperforest/tools/ec_multifreq.py --config N64L1p4 --rw 0.8 \
      --nu 0,44 --np 2 --out build-newmaster/ec-multifreq-check

  # print the solver command lines without running anything
  python3 hyperforest/tools/ec_multifreq.py --config N64L1p4 --rw 0.8 --dry-run

  # compare an existing output directory against the stored reference runs
  python3 hyperforest/tools/ec_multifreq.py --config N64L1p4 --rw 0.8 \
      --nu 0,44 --out build-newmaster/ec-multifreq-check --verify

Conventions
-----------
* The per-frequency extinction tables are normalised (the emissivity block of
  every table has max exactly 1.0), so the solver output is in "table units".
  The absolute values are obtained by multiplying with the per-frequency
  scale[j] of hyperforest/runs/ec_slab/meta.json
  (net_loss_absolute = scale * net_loss_normalized).  The factor was
  corroborated against reference.npz: the exact reference flux equals
  scale[j] * net_loss_normalized to within the solver error.
* wall_time_s is the measured wall-clock time of the mpirun invocation (not
  the solver internal per-cycle time).
* ratio is taken from the solver log line
  "ec-slab: net loss <X>, wall outflow <Y> (ratio <Z>)".
* The memory watchdog polls the total resident memory of the mpirun process
  group (mpirun plus its ranks) and kills it when it exceeds --mem-limit.
  runs/estimators/safe_run.sh cannot be reused because its pkill pattern only
  matches build-release/rte_phase_space.
"""

import argparse
import csv
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EC_DIR = REPO_ROOT / "hyperforest" / "runs" / "ec_slab"
TABLES_DIR = EC_DIR / "tables"
META_PATH = EC_DIR / "meta.json"


# --------------------------------------------------------------------------
# configuration presets: the solver arguments, in the order used by the
# stored production logs (hyperforest/runs/ec_slab/<config>/w*/log.txt).
# {table}, {walls} and {out} are substituted by the driver.
# --------------------------------------------------------------------------

def _n64_preset(ps, coarse=True):
    args = ["case=ec-slab", "ec={table}", "walls={walls}",
            "mesh=layers:64", "level=1", "px=1", "ps=%d" % ps,
            "output={out}", "vtk=0"]
    if coarse:
        args.append("coarse=mirror")
    args += ["uniform=1", "cycles=1", "max_level=1"]
    return args


PRESETS = {
    "N32L2p1": ["case=ec-slab", "ec={table}", "walls={walls}",
                "mesh=layers:32", "uniform=1", "level=2", "max_level=2",
                "cycles=1", "px=1", "ps=1", "output={out}", "vtk=0"],
    "N64L1p2": _n64_preset(2),
    "N64L1p3": _n64_preset(3),
    "N64L1p4": _n64_preset(4),
    "N64L1p4nc": _n64_preset(4, coarse=False),
    "N64L1p5": _n64_preset(5),
    # adaptive variant (optional; only two frequencies are stored)
    "amr2": ["case=ec-slab", "ec={table}", "walls={walls}",
             "mesh=layers:64", "level=1", "px=1", "ps=2",
             "output={out}", "vtk=0", "coarse=mirror", "uniform=0",
             "cycles=8", "max_level=6", "max_dofs=1e+06"],
}

SPECTRUM_COLUMNS = [
    "index", "omega_over_wc0", "scale",
    "net_loss_normalized", "net_loss_absolute",
    "wall_outflow_normalized", "wall_outflow_absolute",
    "F0", "F1", "ratio", "elements", "dofs", "gmres", "wall_time_s",
]

NET_RE = re.compile(
    r"net loss\s+([-+0-9.eE]+)\s*,\s*wall outflow\s+([-+0-9.eE]+)"
    r"\s*\(\s*ratio\s+([-+0-9.eE]+)\s*\)")
TOTAL_RE = re.compile(r"Total wallclock time elapsed\s*\|\s*([0-9.]+)s")

# tolerance of the --verify comparison (relative difference of any CSV entry)
VERIFY_TOL = 1e-10


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def fmt_float(value):
    """Shortest round-trip representation of a float."""
    return repr(float(value))


def rw_tag(rw):
    """Directory tag of the wall reflectivity, e.g. 0.8 -> 'R0.80'."""
    return "R%.2f" % rw


def rw_spec(rw):
    """Wall reflectivity string, e.g. 0.8 -> '0.8' (as in the stored logs)."""
    return "%g" % rw


def parse_index_spec(spec, count):
    """Parse 'a:b', 'a:', ':b', 'a' and comma separated combinations."""
    idx = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            lo, hi = item.split(":", 1)
            lo = int(lo) if lo.strip() else 0
            hi = int(hi) if hi.strip() else count - 1
            if hi < lo:
                lo, hi = hi, lo
            idx.extend(range(lo, hi + 1))
        else:
            idx.append(int(item))
    return sorted(set(i for i in idx if 0 <= i < count))


def find_ecloss(directory):
    """Return the ecloss CSV of the highest cycle in directory (or None)."""
    files = sorted(Path(directory).glob("ecloss-*-cycle*.csv"))
    if not files:
        return None

    def cycle(path):
        m = re.search(r"-cycle(\d+)\.csv$", path.name)
        return int(m.group(1)) if m else -1

    return max(files, key=cycle)


# --------------------------------------------------------------------------
# output parsing
# --------------------------------------------------------------------------

def parse_ecloss(path):
    """Parse an ecloss-*.csv file -> (header dict, [(x, P), ...])."""
    with open(path, "r") as fh:
        first = fh.readline()
        if not first.startswith("#"):
            raise ValueError("%s: missing '#' header line" % path)
        tokens = [t.strip() for t in first.lstrip("#").strip().split(",")]
        head = {}
        for i in range(0, len(tokens) - 1, 2):
            head[tokens[i]] = float(tokens[i + 1])
        rows = []
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 2 or parts[0].strip() == "x":
                continue            # column header line "x,P"
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
    return head, rows


def parse_log(path):
    """Parse the solver log -> net loss, ratio and the cycle table."""
    info = {"net_loss": None, "wall_outflow": None, "ratio": None,
            "elements": None, "dofs": None, "gmres": None,
            "gmres_last": None, "cycle_time_s": None, "solver_time_s": None,
            "cycles": 0}
    try:
        with open(path, "r") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return info

    for line in lines:
        m = NET_RE.search(line)
        if m:
            info["net_loss"] = float(m.group(1))
            info["wall_outflow"] = float(m.group(2))
            info["ratio"] = float(m.group(3))
        m = TOTAL_RE.search(line)
        if m:
            info["solver_time_s"] = float(m.group(1))

    cols = None
    rows = []
    for line in lines:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "cycle" and "elements" in tok and "dofs" in tok:
            cols = tok
            continue
        if cols and len(tok) == len(cols) and tok[0].isdigit():
            try:
                vals = [0.0 if t == "-" else float(t) for t in tok]
            except ValueError:
                continue
            rows.append(dict(zip(cols, vals)))
    if rows:
        last = rows[-1]
        info["elements"] = int(last["elements"])
        info["dofs"] = int(last["dofs"])
        info["gmres"] = int(sum(r["GMRES"] for r in rows))
        info["gmres_last"] = int(last["GMRES"])
        info["cycle_time_s"] = last.get("time[s]")
        info["cycles"] = len(rows)
    return info


# --------------------------------------------------------------------------
# running the solver under a memory watchdog
# --------------------------------------------------------------------------

def scan_rss(needle):
    """Total RSS (MB) and the matching processes for needle in the cmdline."""
    try:
        res = subprocess.run(["ps", "-A", "-o", "pid=,rss=,command="],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             check=False)
    except OSError:
        return 0.0, []
    total = 0.0
    hits = []
    for line in res.stdout.decode("utf-8", "replace").splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, rss, cmd = parts
        if needle not in cmd:
            continue
        try:
            mb = int(rss) / 1024.0
            ipid = int(pid)
        except ValueError:
            continue
        total += mb
        hits.append((ipid, mb, cmd))
    return total, hits


def kill_tree(proc, hits):
    """Kill the solver process group (mpirun plus its ranks)."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (OSError, AttributeError):
        pass
    for pid, _, _ in hits:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def run_one(cmd, out_dir, mem_limit_mb, poll_s=0.25):
    """Run cmd, capture stdout+stderr into <out_dir>/log.txt, watch memory."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    needle = str(out_dir)
    t0 = time.monotonic()
    with open(out_dir / "log.txt", "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        peak = 0.0
        killed = False
        while proc.poll() is None:
            rss, hits = scan_rss(needle)
            peak = max(peak, rss)
            if mem_limit_mb and rss > mem_limit_mb:
                killed = True
                kill_tree(proc, hits)
                break
            time.sleep(poll_s)
        rc = proc.wait()
        wall = time.monotonic() - t0
    return rc, wall, peak, killed


# --------------------------------------------------------------------------
# spectrum output
# --------------------------------------------------------------------------

def write_spectrum(path, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(SPECTRUM_COLUMNS)
        for row in rows:
            writer.writerow([row[c] for c in SPECTRUM_COLUMNS])


def delta_nu_weights(xw, indices):
    """Delta-nu_j = nu_j (exp(dxi) - 1) with dxi = ln(xw[j+1]/xw[j])."""
    weights = {}
    dxi = None
    for j in range(len(xw) - 1):
        dxi = math.log(xw[j + 1] / xw[j])
    for j in indices:
        if j < len(xw) - 1 and xw[j] > 0 and xw[j + 1] > 0:
            dj = math.log(xw[j + 1] / xw[j])
        else:
            dj = dxi
        weights[j] = xw[j] * (math.exp(dj) - 1.0) if dj is not None else 0.0
    return weights, dxi


def write_summary(path, args, meta, indices, rows, failures, weights, dxi,
                  out_root, solver):
    lines = []
    add = lines.append
    add("EC slab multi-frequency spectrum summary")
    add("=" * 55)
    add("config                 : %s" % args.config)
    add("R_w                    : %s" % rw_tag(args.rw))
    add("solver                 : %s" % solver)
    add("MPI ranks              : %d" % args.np)
    add("frequencies            : %d of %d (indices %s)"
        % (len(rows), len(indices),
           ", ".join(str(i) for i in indices) if len(indices) <= 12
           else "%d..%d" % (indices[0], indices[-1])))
    add("failed                 : %d%s"
        % (len(failures),
           (" (%s)" % ", ".join(str(i) for i in failures)) if failures else ""))
    add("out                    : %s" % out_root)
    add("spectrum.csv           : %s" % (Path(out_root) / "spectrum.csv"))
    add("")
    add("Absolute net loss, DIRECT SUM over the frequencies above")
    total = sum(float(r["net_loss_absolute"]) for r in rows)
    add("    sum_j net_loss_absolute_j                     = %s"
        % fmt_float(total))
    add("")
    add("Absolute net loss, DELTA-NU WEIGHTED SUM")
    if dxi is not None:
        add("    Delta-xi = ln(XW[j+1]/XW[j]) = %s   (XW = omega/omega_c0, "
            "geometric spacing)" % fmt_float(dxi))
    add("    Delta-nu_j = nu_j (exp(Delta-xi) - 1),  nu_j = XW[j]")
    weighted = sum(weights.get(r["index"], 0.0) *
                   float(r["net_loss_absolute"]) for r in rows)
    add("    sum_j Delta-nu_j * net_loss_absolute_j       = %s"
        % fmt_float(weighted))
    if meta and len(meta["XW"]) > 1:
        bandwidth = meta["XW"][-1] - meta["XW"][0]
        add("    (bandwidth normalised: sum / (XW_max - XW_min) = %s)"
            % fmt_float(weighted / bandwidth))
    add("")
    add("NOTE: the physical convention behind the delta-nu weighting (i.e. what")
    add("the weighted sum is meant to represent) is NOT verified; it is only the")
    add("literal Delta-nu_j = nu_j (exp(Delta-xi) - 1) weighting of the per-"
        "frequency")
    add("absolute net losses listed in spectrum.csv.")
    add("")
    add("The absolute values use the per-frequency scale of meta.json")
    add("(net_loss_absolute = scale[j] * net_loss_normalized); the tables are")
    add("per-frequency normalised, so the scale is required for absolute values.")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# verification against the stored reference runs
# --------------------------------------------------------------------------

def rel_diff(a, b):
    if a == b:
        return 0.0
    denom = max(abs(a), abs(b))
    if denom == 0.0:
        return 0.0
    return abs(a - b) / denom


def compare_ecloss(new_path, ref_path):
    """Compare two ecloss CSVs.

    Returns a dict with the maximum relative difference of the header
    quantities (total_net_loss, wall_outflow, F0, F1), of the profile column
    (x, P) and of both together, plus a description of the worst entry.
    """
    head_new, rows_new = parse_ecloss(new_path)
    head_ref, rows_ref = parse_ecloss(ref_path)
    worst_h = 0.0
    where_h = "identical"
    for key in ("total_net_loss", "wall_outflow", "F0", "F1"):
        if key not in head_new or key not in head_ref:
            continue
        d = rel_diff(head_new[key], head_ref[key])
        if d > worst_h:
            worst_h = d
            where_h = "header %s (%.12g vs %.12g)" % (key, head_new[key],
                                                      head_ref[key])
    worst_b = 0.0
    where_b = "identical"
    if len(rows_new) != len(rows_ref):
        worst_b = float("inf")
        where_b = "row count %d vs %d" % (len(rows_new), len(rows_ref))
    for i, ((xn, pn), (xr, pr)) in enumerate(zip(rows_new, rows_ref)):
        d = rel_diff(xn, xr)
        if d > worst_b:
            worst_b = d
            where_b = "row %d x (%.12g vs %.12g)" % (i, xn, xr)
        d = rel_diff(pn, pr)
        if d > worst_b:
            worst_b = d
            where_b = "row %d P (%.12g vs %.12g)" % (i, pn, pr)
    worst = max(worst_h, worst_b)
    where = where_h if worst_h >= worst_b else where_b
    return {"header": worst_h, "body": worst_b, "overall": worst,
            "where": where, "where_header": where_h, "where_body": where_b}


def verify(args, indices, out_root):
    """Compare the fresh output against the stored runs; return max rel diff."""
    print("verify: comparing against %s/%s/w*_%s"
          % (EC_DIR, args.config, rw_tag(args.rw)))
    worst = 0.0
    worst_where = ""
    for j in indices:
        tag = "w%02d_%s" % (j, rw_tag(args.rw))
        new_dir = Path(out_root) / tag
        ref_dir = EC_DIR / args.config / tag
        new_csv = find_ecloss(new_dir) if new_dir.is_dir() else None
        ref_csv = find_ecloss(ref_dir) if ref_dir.is_dir() else None
        if new_csv is None:
            print("  %s: MISSING (no ecloss CSV in %s)" % (tag, new_dir))
            worst = float("inf")
            worst_where = "%s: missing" % tag
            continue
        if ref_csv is None:
            print("  %s: no stored reference in %s (skipped)" % (tag, ref_dir))
            continue
        cmp = compare_ecloss(new_csv, ref_csv)
        diff = cmp["overall"]
        where = cmp["where"]
        status = "ok" if diff <= VERIFY_TOL else "DIFFERS"
        print("  %s: max rel diff %.3e  %-8s  [header %.3e | profile %.3e]  %s"
              % (tag, diff, status, cmp["header"], cmp["body"],
                 "" if diff == 0.0 else where))
        if diff > worst:
            worst = diff
            worst_where = "%s (%s)" % (tag, where)
    print("verify: overall max relative difference = %.3e %s"
          % (worst, ("at " + worst_where) if worst_where else ""))
    return worst


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def build_command(preset, table, out_dir, rw, np_, solver):
    # the preset already carries the "walls=" key
    walls = "0:s%s,1:s%s,2:s1,3:s1" % (rw_spec(rw), rw_spec(rw))
    args = [a.format(table=table, walls=walls, out=out_dir) for a in preset]
    return ["mpirun", "-np", str(np_), str(solver)] + args


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Run rte_phase_space over the 48 ec-slab frequencies and "
                    "assemble the resulting spectrum.")
    ap.add_argument("--config", default="N64L1p4", choices=sorted(PRESETS),
                    help="configuration preset (default: N64L1p4)")
    ap.add_argument("--rw", type=float, default=0.8,
                    help="wall reflectivity R_w (default: 0.8)")
    ap.add_argument("--nu", default="0:47",
                    help="frequency index selection: inclusive ranges 'a:b' "
                         "and/or single indices, comma separated "
                         "(default: 0:47, all 48)")
    ap.add_argument("--np", type=int, default=4,
                    help="MPI ranks (default: 4)")
    ap.add_argument("--solver",
                    default=str(REPO_ROOT / "build-newmaster" /
                                 "rte_phase_space"),
                    help="path to the rte_phase_space executable")
    ap.add_argument("--out",
                    default=str(REPO_ROOT / "build-newmaster" / "ec-multifreq"),
                    help="output directory")
    ap.add_argument("--mem-limit", type=float, default=4000.0,
                    help="kill a run when the total RSS of its process group "
                         "exceeds this many MB (default: 4000)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the solver command lines and exit")
    ap.add_argument("--verify", action="store_true",
                    help="compare the results with the stored reference runs; "
                         "existing results in --out are reused, not re-run")
    args = ap.parse_args(argv)

    if not META_PATH.is_file():
        print("error: %s not found" % META_PATH, file=sys.stderr)
        return 2
    with open(META_PATH) as fh:
        meta = json.load(fh)
    xw = meta["XW"]
    scale = meta["scale"]
    if len(xw) != len(scale):
        print("error: meta.json: XW and scale have different lengths",
              file=sys.stderr)
        return 2

    indices = parse_index_spec(args.nu, len(xw))
    if not indices:
        print("error: --nu selects no frequency", file=sys.stderr)
        return 2

    solver = Path(os.path.expanduser(args.solver)).resolve()
    out_root = Path(os.path.expanduser(args.out)).resolve()
    preset = PRESETS[args.config]

    if args.dry_run:
        for j in indices:
            table = (TABLES_DIR / ("w%02d.txt" % j)).resolve()
            out_dir = out_root / ("w%02d_%s" % (j, rw_tag(args.rw)))
            cmd = build_command(preset, table, out_dir, args.rw, args.np,
                                solver)
            print(" ".join(cmd))
        return 0

    if not solver.is_file():
        print("error: solver %s not found" % solver, file=sys.stderr)
        return 2
    if not TABLES_DIR.is_dir():
        print("error: table directory %s not found" % TABLES_DIR,
              file=sys.stderr)
        return 2

    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.json"
    previous = {}
    old = {}
    if manifest_path.is_file():
        try:
            with open(manifest_path) as fh:
                old = json.load(fh)
            previous = old.get("frequencies", {})
        except (OSError, ValueError):
            previous = {}
            old = {}
    if args.verify and previous:
        if old.get("config") != args.config or \
                abs(float(old.get("rw", args.rw)) - args.rw) > 1e-12:
            print("error: %s was produced with config=%s rw=%s, refusing to "
                  "verify against %s/%s"
                  % (out_root, old.get("config"), old.get("rw"),
                     args.config, rw_tag(args.rw)), file=sys.stderr)
            return 2

    manifest = {"config": args.config, "rw": args.rw, "np": args.np,
                "solver": str(solver), "frequencies": {}, "failures": [],
                "peak_rss_mb": float(old.get("peak_rss_mb", 0.0) or 0.0),
                "written": time.strftime("%Y-%m-%dT%H:%M:%S")}

    def save_manifest():
        manifest["written"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(manifest_path, "w") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
            fh.write("\n")

    rows = []
    failures = []
    for n, j in enumerate(indices):
        table = (TABLES_DIR / ("w%02d.txt" % j)).resolve()
        tag = "w%02d_%s" % (j, rw_tag(args.rw))
        out_dir = out_root / tag
        cmd = build_command(preset, table, out_dir, args.rw, args.np, solver)

        wall = None
        peak = 0.0
        if args.verify and find_ecloss(out_dir) is not None:
            print("[%2d/%2d] %s: existing result reused" % (n + 1, len(indices),
                                                            tag))
            prev = previous.get(str(j), {})
            wall = prev.get("wall_time_s")
            peak = prev.get("peak_rss_mb", 0.0) or 0.0
        else:
            print("[%2d/%2d] %s: running" % (n + 1, len(indices), tag),
                  flush=True)
            try:
                rc, wall, peak, killed = run_one(cmd, out_dir, args.mem_limit)
            except OSError as exc:
                print("  FAILED: %s" % exc, file=sys.stderr)
                failures.append(j)
                manifest["failures"] = failures
                save_manifest()
                continue
            manifest["peak_rss_mb"] = max(manifest["peak_rss_mb"], peak)
            if killed:
                print("  FAILED: memory limit %g MB exceeded (peak RSS %.0f MB)"
                      % (args.mem_limit, peak), file=sys.stderr)
                failures.append(j)
                manifest["failures"] = failures
                save_manifest()
                continue
            if rc != 0:
                print("  FAILED: solver exit code %d" % rc, file=sys.stderr)
                failures.append(j)
                manifest["failures"] = failures
                save_manifest()
                continue

        ecloss = find_ecloss(out_dir)
        if ecloss is None:
            print("  FAILED: no ecloss CSV produced", file=sys.stderr)
            failures.append(j)
            manifest["failures"] = failures
            save_manifest()
            continue
        head, _ = parse_ecloss(ecloss)
        log = parse_log(out_dir / "log.txt")
        net_loss = head.get("total_net_loss", log.get("net_loss"))
        wall_out = head.get("wall_outflow", log.get("wall_outflow"))
        ratio = log.get("ratio")
        if ratio is None and net_loss and wall_out:
            ratio = net_loss / wall_out
        row = {
            "index": j,
            "omega_over_wc0": fmt_float(xw[j]),
            "scale": fmt_float(scale[j]),
            "net_loss_normalized": fmt_float(net_loss),
            "net_loss_absolute": fmt_float(net_loss * scale[j]),
            "wall_outflow_normalized": fmt_float(wall_out),
            "wall_outflow_absolute": fmt_float(wall_out * scale[j]),
            "F0": fmt_float(head.get("F0", float("nan"))),
            "F1": fmt_float(head.get("F1", float("nan"))),
            "ratio": fmt_float(ratio if ratio is not None else float("nan")),
            "elements": log.get("elements")
                        if log.get("elements") is not None else "",
            "dofs": log.get("dofs") if log.get("dofs") is not None else "",
            "gmres": log.get("gmres") if log.get("gmres") is not None else "",
            "wall_time_s": ("%.3f" % wall) if wall is not None else "",
        }
        rows.append(row)
        manifest["frequencies"][str(j)] = {
            "wall_time_s": wall,
            "peak_rss_mb": peak,
            "net_loss_normalized": net_loss,
        }
        save_manifest()
        print("      net loss %s (abs %s)  ratio %s  dofs %s  gmres %s  "
              "%.2f s  peak RSS %.0f MB"
              % (fmt_float(net_loss), fmt_float(net_loss * scale[j]),
                 fmt_float(ratio), log.get("dofs"), log.get("gmres"),
                 wall if wall is not None else float("nan"), peak))

    if not rows:
        print("error: no frequency succeeded", file=sys.stderr)
        return 1

    rows.sort(key=lambda r: r["index"])
    spectrum_path = out_root / "spectrum.csv"
    write_spectrum(spectrum_path, rows)

    weights, dxi = delta_nu_weights(xw, [r["index"] for r in rows])
    write_summary(out_root / "spectrum_summary.txt", args, meta,
                  [r["index"] for r in rows], rows, failures, weights, dxi,
                  out_root, solver)

    manifest["failures"] = failures
    save_manifest()

    print("wrote %s (%d frequencies)" % (spectrum_path, len(rows)))
    print("wrote %s" % (out_root / "spectrum_summary.txt"))
    if failures:
        print("warning: %d frequencies failed: %s"
              % (len(failures), ", ".join(str(i) for i in failures)),
              file=sys.stderr)

    if args.verify:
        worst = verify(args, indices, out_root)
        if worst > VERIFY_TOL:
            print("verify: FAILED (max relative difference %.3e > %g)"
                  % (worst, VERIFY_TOL), file=sys.stderr)
            return 1
        print("verify: PASSED (max relative difference %.3e <= %g)"
              % (worst, VERIFY_TOL))
    return 0


if __name__ == "__main__":
    sys.exit(main())
