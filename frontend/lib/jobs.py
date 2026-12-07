"""Job store: validate, upload the init field, launch on the remote, tail the
log, parse the results. One JSON file per job under the local jobs dir."""
import json
import os
import re
import shlex
import time
import uuid

from . import params as P

STEP_RE = re.compile(
    r"^\s*(\d+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)"
    r"\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+(\d+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*$")


def parse_log(text):
    """Pull the numbers the driver prints. Tolerant: missing pieces stay None."""
    out = {"steps": [], "groups": [], "boundaries": []}

    def grab(pattern, cast=float, group=1):
        m = re.search(pattern, text)
        if not m:
            return None
        try:
            return cast(m.group(group))
        except (TypeError, ValueError):
            return None

    m = re.search(r"steps = (\d+), t = ([-+0-9.eE]+)", text)
    if m:
        out["steps_total"] = int(m.group(1))
        out["t_final"] = float(m.group(2))
    m = re.search(r"radhydro_transport: fluid level (\d+) \((\d+) x (\d+) cells\), "
                  r"coupling grid (\d+) x (\d+), transport level (\d+), (\d+) ranks", text)
    if m:
        out["setup"] = {"fluid_level": int(m.group(1)), "fluid_cells": int(m.group(2)),
                        "coupling": int(m.group(4)), "transport_level": int(m.group(6)),
                        "ranks": int(m.group(7))}
    m = re.search(r"groups = (\d+), Fleck-Cummings = (\d+), c_light = ([-+0-9.eE]+), "
                  r"radiation pressure = (\d+)", text)
    if m:
        out["physics"] = {"groups": int(m.group(1)), "fc": int(m.group(2)),
                          "c_light": float(m.group(3)), "radiation_pressure": int(m.group(4))}
    out["E_fluid_change"] = grab(r"fluid energy: initial [-+0-9.eE]+, final [-+0-9.eE]+, change ([-+0-9.eE]+)")
    out["injected"] = grab(r"radiation injected into the fluid \(time integral of q\): ([-+0-9.eE]+)")
    out["escaped"] = grab(r"radiation escaped through the boundary \(time integral\):\s+([-+0-9.eE]+)")
    out["work"] = grab(r"radiation work of the force \(time integral of force\.u\): ([-+0-9.eE]+)")
    out["budget1"] = grab(r"\(1\) dE_fluid - injected - work = ([-+0-9.eE]+)")
    out["budget2"] = grab(r"\(2\) injected \+ escaped\s+= ([-+0-9.eE]+)")
    out["budget3"] = grab(r"\(3\) dE_fluid \+ escaped\s+= ([-+0-9.eE]+)")
    out["mass_rel_change"] = grab(r"mass: initial [-+0-9.eE]+, final [-+0-9.eE]+, rel change ([-+0-9.eE]+)")
    m = re.search(r"escaping power ([-+0-9.eE]+), total emission ([-+0-9.eE]+), ratio ([-+0-9.eE]+)", text)
    if m:
        out["escape_power"] = float(m.group(1))
        out["total_emission"] = float(m.group(2))
        out["escape_factor"] = float(m.group(3))
    for m in re.finditer(r"id (\d+) = ([-+0-9.eE]+)", text):
        out["boundaries"].append({"id": int(m.group(1)), "power": float(m.group(2))})
    for m in re.finditer(r"^\s*group (\d+): ([-+0-9.eE]+)\s*$", text, re.M):
        out["groups"].append({"g": int(m.group(1)), "power": float(m.group(2))})
    m = re.search(r"in band: ([-+0-9.eE]+)\s+\(fraction of the total ([-+0-9.eE]+)\)", text)
    if m:
        out["inband_power"] = float(m.group(1))
        out["inband_fraction"] = float(m.group(2))

    # ---- laser budget, CE and the collector QoI (printed only with laser=1)
    def grab_into(key, pattern, cast=float, group=1):
        v = grab(pattern, cast, group)
        if v is not None:
            out[key] = v

    m = re.search(r"laser: wavelength ([-+0-9.eE]+) um, I0 = ([-+0-9.eE]+) W/cm\^2, "
                  r"spot ([-+0-9.eE]+) um \((\w+)\), envelope (\w+), Zbar = ([-+0-9.eE]+), "
                  r"n_c = ([-+0-9.eE]+) \(code\) = ([-+0-9.eE]+) cm\^-3", text)
    if m:
        out["laser"] = {"wavelength_um": float(m.group(1)), "I0_Wcm2": float(m.group(2)),
                        "spot_um": float(m.group(3)), "spot_shape": m.group(4),
                        "envelope": m.group(5), "Zbar": float(m.group(6)),
                        "n_c_code": float(m.group(7)), "n_c_cm3": float(m.group(8))}
    m = re.search(r"P_incident = ([-+0-9.eE]+), P_absorbed = ([-+0-9.eE]+)", text)
    if m:
        out["laser_P_incident"] = float(m.group(1))
        out["laser_P_absorbed"] = float(m.group(2))
    m = re.search(r"E_incident = ([-+0-9.eE]+), E_absorbed = ([-+0-9.eE]+) "
                  r"\(grid totals ([-+0-9.eE]+)\)", text)
    if m:
        out["laser_E_incident"] = float(m.group(1))
        out["laser_E_absorbed"] = float(m.group(2))
        out["laser_E_absorbed_grid"] = float(m.group(3))
    grab_into("laser_tau_max", r"tau_max = ([-+0-9.eE]+)")
    grab_into("laser_n_critical_cells", r"cells at or above n_c = (\d+)", cast=int)
    grab_into("laser_P_absorbed_W", r"P_absorbed = [-+0-9.eE]+ erg/s \(([-+0-9.eE]+) W\)")
    grab_into("laser_E_absorbed_J", r"E_absorbed = [-+0-9.eE]+ erg \(([-+0-9.eE]+) J\)")
    # the identity that counts the laser as an energy source of the fluid
    grab_into("budget1_laser",
              r"\(1'\) dE_fluid - injected - work - laser absorbed = ([-+0-9.eE]+)")
    grab_into("escape_power_W",
              r"escaping power of the last step: [-+0-9.eE]+ erg/s \(([-+0-9.eE]+) W\)")
    grab_into("inband_power_W",
              r"in-band escaping power:\s+[-+0-9.eE]+ erg/s \(([-+0-9.eE]+) W\)")
    grab_into("collector_inband_power", r"in-band power in the collector \(2 pi\): ([-+0-9.eE]+)")
    grab_into("collector_fraction", r"fraction of the in-band 2 pi power: ([-+0-9.eE]+)")
    grab_into("collector_inband_power_W",
              r"in-band power in the collector \(physical\): ([-+0-9.eE]+) W")
    grab_into("ce_absorbed", r"CE \(absorbed\) = .* = ([-+0-9.eE]+)")
    for line in text.splitlines():
        s = line.strip()
        if STEP_RE.match(s):
            p = s.split()
            out["steps"].append({"step": int(p[0]), "t": float(p[1]), "dt": float(p[2]),
                                 "E_fluid": float(p[3]), "dE_fluid": float(p[4]),
                                 "injected": float(p[5]), "escaped_cum": float(p[6]),
                                 "gmres": int(p[7]), "balance": float(p[8]),
                                 "max_force": float(p[9])})
    if "Exception:" in text:
        m = re.search(r"Exception: (.*)", text)
        out["exception"] = m.group(1).strip() if m else "unknown"
    return out


def parse_hist(text):
    """<dump>_hist.txt: '# nphi N nmu M nb B' then 'bid iphi imu phi_lo phi_hi mu_lo mu_hi power'."""
    nphi = nmu = nb = None
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            m = re.search(r"nphi (\d+) nmu (\d+) nb (\d+)", s)
            if m:
                nphi, nmu, nb = int(m.group(1)), int(m.group(2)), int(m.group(3))
            continue
        p = s.split()
        if len(p) >= 8:
            try:
                rows.append({"bid": int(p[0]), "iphi": int(p[1]), "imu": int(p[2]),
                             "phi_lo": float(p[3]), "phi_hi": float(p[4]),
                             "mu_lo": float(p[5]), "mu_hi": float(p[6]),
                             "power": float(p[7])})
            except ValueError:
                pass
    if nphi is None or nmu is None:
        return None
    # marginals
    by_mu = [0.0] * nmu
    by_phi = [0.0] * nphi
    grid = [[[0.0] * nmu for _ in range(nphi)] for _ in range(nb or 1)]
    for r in rows:
        by_mu[r["imu"]] += r["power"]
        by_phi[r["iphi"]] += r["power"]
        if r["bid"] < len(grid):
            grid[r["bid"]][r["iphi"]][r["imu"]] += r["power"]
    mu_edges = [-1.0 + 2.0 * i / nmu for i in range(nmu + 1)]
    phi_edges = [3.141592653589793 * i / nphi for i in range(nphi + 1)]
    return {"nphi": nphi, "nmu": nmu, "nb": nb or 1, "by_mu": by_mu, "by_phi": by_phi,
            "mu_edges": mu_edges, "phi_edges": phi_edges, "grid": grid,
            "total": sum(by_mu)}


def parse_groups(text):
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        if len(p) >= 4:
            try:
                out.append({"g": int(p[0]), "e_lo": float(p[1]), "e_hi": float(p[2]),
                            "power": float(p[3])})
            except ValueError:
                pass
    return out


def parse_field(text, ncol):
    """<dump>_material.txt / _radiation.txt: '# n0 .. n1 ..' then rows of ncol numbers."""
    n0 = n1 = None
    rows = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            m = re.search(r"n0 (\d+) n1 (\d+)", s)
            if m:
                n0, n1 = int(m.group(1)), int(m.group(2))
            continue
        p = s.split()
        if len(p) >= ncol:
            try:
                rows.append([float(x) for x in p[:ncol]])
            except ValueError:
                pass
    if n0 is None or n1 is None:
        # the radiation dump has no "# n0 .. n1 .." header: infer it from the indices
        if not rows:
            return None
        n0 = max(int(r[0]) for r in rows) + 1
        n1 = max(int(r[1]) for r in rows) + 1
    return {"n0": n0, "n1": n1, "rows": rows}


class Jobs:
    def __init__(self, cfg, remote, local_dir):
        self.cfg = cfg
        self.remote = remote
        self.dir = local_dir
        os.makedirs(self.dir, exist_ok=True)

    # ------------------------------------------------------------- store
    def _path(self, jid):
        return os.path.join(self.dir, jid + ".json")

    def save(self, job):
        with open(self._path(job["id"]), "w") as f:
            json.dump(job, f, ensure_ascii=False, indent=1)

    def get(self, jid):
        p = self._path(jid)
        if not os.path.exists(p):
            return None
        with open(p) as f:
            return json.load(f)

    def list(self):
        out = []
        for name in sorted(os.listdir(self.dir)):
            if name.endswith(".json"):
                try:
                    with open(os.path.join(self.dir, name)) as f:
                        out.append(json.load(f))
                except Exception:
                    pass
        out.sort(key=lambda j: j.get("created", 0), reverse=True)
        return out

    # ------------------------------------------------------------ create
    def create(self, p):
        jid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        job = {"id": jid, "created": time.time(), "params": p, "status": "new"}
        rdir = "%s/%s" % (self.cfg["remote_jobs_dir"], jid)
        job["remote_dir"] = rdir
        job["log_path"] = rdir + "/log.txt"
        job["init_remote"] = rdir + "/init.txt"
        job["dump_prefix"] = "runs/jobs/%s/dump" % jid

        caps = self.remote.capabilities()
        pv = P.preview(p, self.cfg, caps=caps)
        job["preview"] = pv
        if pv["errors"]:
            job["status"] = "invalid"
            job["errors"] = pv["errors"]
            self.save(job)
            return job

        # init field (local, then upload)
        local_init = os.path.join(self.dir, jid + "-init.txt")
        try:
            meta = P.build_init(p, local_init)
            job["init_meta"] = meta
        except Exception as exc:
            job["status"] = "invalid"
            job["errors"] = ["初始场生成失败：%s" % exc]
            self.save(job)
            return job

        if p.get("stage") == "prepulse":
            argv, cmdline, notes = [], None, []
        else:
            argv, cmdline, notes = P.build_command(
                p, self.cfg, jid, init_remote=job["init_remote"], caps=caps)
        job["argv"] = argv
        job["command"] = cmdline
        seen = set()
        job["notes"] = [n for n in (notes + pv["notes"])
                         if not (n in seen or seen.add(n))]

        if p.get("stage") == "prepulse":
            job["status"] = "prepared"
            self.save(job)
            return job
        if p.get("dry_run"):
            job["status"] = "dry-run"
            self.save(job)
            return job

        if not p.get("compat_mode"):
            with open(local_init) as f:
                text = f.read()
            rc, out, err = self.remote.put_text(
                "%s/%s" % (self.cfg["remote_repo"], job["init_remote"]), text)
            if rc != 0:
                job["status"] = "failed"
                job["errors"] = ["上传初始场失败：%s" % (err or out)[:300]]
                self.save(job)
                return job

        q = " ".join(shlex.quote(a) for a in argv)
        launch = ("cd %s && mkdir -p %s && { nohup %s > %s 2>&1 & echo $! > %s; cat %s; }" % (
            self.remote.q(self.cfg["remote_repo"]), self.remote.q(rdir), q,
            self.remote.q(job["log_path"]), self.remote.q(rdir + "/pid"),
            self.remote.q(rdir + "/pid")))
        rc, out, err = self.remote.ssh(launch, timeout=120)
        if rc != 0:
            job["status"] = "failed"
            job["errors"] = ["提交失败：%s" % (err or out)[:400]]
            self.save(job)
            return job
        try:
            job["pid"] = int(out.strip().splitlines()[-1])
        except Exception:
            job["pid"] = None
        if job["pid"] is None:
            rc2, out2, _err2 = self.remote.cat(
                "%s/%s/pid" % (self.cfg["remote_repo"], rdir), max_bytes=64)
            try:
                job["pid"] = int(out2.strip().splitlines()[-1])
            except Exception:
                job["pid"] = None
        job["status"] = "running"
        job["submitted"] = time.time()
        self.save(job)
        return job

    # --------------------------------------------------------------- log
    def log(self, jid, offset=0):
        job = self.get(jid)
        if not job:
            return None
        if job["status"] in ("dry-run", "prepared", "invalid"):
            return {"offset": 0, "text": "", "status": job["status"], "size": 0}
        path = "%s/%s" % (self.cfg["remote_repo"], job["log_path"])
        size = self.remote.size(path)
        if size < 0:
            return {"offset": offset, "text": "", "status": job["status"], "size": -1}
        rc, out, err = self.remote.ssh(
            "tail -c +%d %s" % (int(offset) + 1, self.remote.q(path)), timeout=180)
        if rc != 0:
            rc, out, err = self.remote.ssh(
                "tail -c +%d %s" % (int(offset) + 1, self.remote.q(path)), timeout=180)
        text = out if rc == 0 else ""
        new_off = offset + len(text.encode("utf-8", "ignore"))
        status = job["status"]
        if job.get("pid") and not self.remote.alive(job["pid"]):
            status = "done"
            if job["status"] != "done":
                # persist it: the job list and a later open of the job read the
                # stored status and load the results only when it says "done"
                job["status"] = "done"
                job["finished"] = time.time()
                self.save(job)
        elif not job.get("pid") and any(m in text for m in ("steps = ", "dump:", "Exception:")):
            status = "done"  # no pid recorded: fall back to the completion markers
            job["status"] = "done"
            job["finished"] = time.time()
            self.save(job)
        return {"offset": new_off, "text": text, "status": status, "size": size}

    def stop(self, jid):
        job = self.get(jid)
        if not job or not job.get("pid"):
            return False, "任务没有可停止的进程"
        ok, msg = self.remote.kill(job["pid"])
        job["status"] = "stopped" if ok else job["status"]
        self.save(job)
        return ok, msg

    # ----------------------------------------------------------- results
    def files(self, jid):
        job = self.get(jid)
        if not job:
            return []
        return self.remote.list_dir("%s/%s" % (self.cfg["remote_repo"], job["remote_dir"]))

    def fetch(self, jid, name):
        job = self.get(jid)
        if not job:
            return None, "no job"
        if "/" in name or name.startswith("."):
            return None, "bad name"
        path = "%s/%s/%s" % (self.cfg["remote_repo"], job["remote_dir"], name)
        rc, out, err = self.remote.cat(path, max_bytes=8_000_000)
        if rc != 0:
            return None, err or out
        return out, None

    def results(self, jid):
        job = self.get(jid)
        if not job:
            return None
        res = {"log": None, "hist": None, "groups": None, "material": None, "radiation": None}
        rc, out, err = self.remote.cat("%s/%s" % (self.cfg["remote_repo"], job["log_path"]),
                                       max_bytes=4_000_000)
        if rc == 0:
            res["log"] = parse_log(out)
        for key, suffix, ncol in (("hist", "_hist.txt", 8), ("groups", "_groups.txt", 4),
                                  ("material", "_material.txt", 7),
                                  ("radiation", "_radiation.txt", 10)):
            path = "%s/%s/dump%s" % (self.cfg["remote_repo"], job["remote_dir"], suffix)
            rc, out, err = self.remote.cat(path, max_bytes=8_000_000)
            if rc != 0:
                continue
            if key == "hist":
                res[key] = parse_hist(out)
            elif key == "groups":
                res[key] = parse_groups(out)
            else:
                res[key] = parse_field(out, ncol)
        return res
