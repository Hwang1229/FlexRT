"""SSH access to the compute machine. Read-only helpers plus file upload.

No shell interpolation of user data: every remote command is assembled from
shlex.quote'd pieces, and ssh is invoked as an argv list.
"""
import json
import shlex
import subprocess
import threading
import time


class Remote:
    def __init__(self, cfg):
        self.cfg = cfg
        self.host = cfg["host"]
        self.repo = cfg["remote_repo"]
        self.ssh_opts = cfg.get("ssh_opts", ["-o", "BatchMode=yes"])
        self._caps = None
        self._caps_t = 0.0
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- paths
    def q(self, path):
        """Quote a remote path, letting a leading ~/ expand in the remote shell."""
        if path.startswith("~/"):
            return '"$HOME/' + path[2:].replace('"', '\\"') + '"'
        return shlex.quote(path)

    # ---------------------------------------------------------------- ssh
    TRANSIENT = ("Connection reset", "kex_exchange_identification",
                 "Connection closed", "Connection refused")

    def ssh(self, cmd, stdin=None, timeout=180, retries=2):
        argv = ["ssh"] + self.ssh_opts + [self.host, cmd]
        last = (1, "", "")
        for attempt in range(retries + 1):
            try:
                p = subprocess.run(argv, input=stdin, capture_output=True,
                                   text=True, timeout=timeout)
                last = (p.returncode, p.stdout, p.stderr)
                if p.returncode == 0 or not any(t in p.stderr for t in self.TRANSIENT):
                    return last
            except subprocess.TimeoutExpired:
                last = (124, "", "ssh timeout after %ss" % timeout)
            except Exception as exc:
                last = (1, "", "ssh failed: %s" % exc)
            if attempt < retries:
                time.sleep(3.0 * (attempt + 1))
        return last

    def reachable(self):
        rc, out, err = self.ssh("hostname; nproc; uptime", timeout=25)
        if rc != 0:
            return False, err.strip() or out.strip()
        lines = [l for l in out.strip().splitlines() if l.strip()]
        info = {"raw": lines}
        if len(lines) >= 3:
            info["hostname"] = lines[0]
            try:
                info["cores"] = int(lines[1])
            except ValueError:
                info["cores"] = None
            info["uptime"] = lines[2]
            load = None
            for tok in lines[2].split("load average:")[-1].split(","):
                try:
                    load = float(tok)
                    break
                except ValueError:
                    pass
            info["load1"] = load
        return True, info

    # -------------------------------------------------------- capabilities
    KEYS = ["init", "freeze_hydro", "freeze_temperature", "units", "domain_r", "domain_z",
            "collector", "material_table", "inband_group", "groups", "fc",
            "laser", "conduction", "eos", "hist_phi", "hist_mu", "dump",
            "dt_freeze", "units_dir", "kappa0_phys", "sigma0_phys", "gas_constant_phys",
            "A", "Zbar", "laser_power", "laser_energy", "laser_duration",
            "laser", "laser_wavelength_um", "laser_I0_Wcm2", "laser_spot_um",
            "laser_spot_flat", "laser_spot_centre_um", "laser_envelope",
            "laser_t_centre_ns", "laser_pulse_ns", "laser_rise_ns", "laser_attenuate",
            "laser_stimulated", "laser_ln_lambda_min", "laser_ln_lambda_max",
            "laser_nc_ratio_max", "laser_level", "group_kb",
            "fluid_level", "coupling_level", "rte_level", "cfl", "skip_fluid", "t_end",
            "kappa0", "group_emin", "group_emax", "inband", "sigma0",
            "radiation_pressure", "px", "ps", "verbose"]

    def _probe_keys(self, binary):
        """Ask the driver itself which keys it understands (`keys=1`).

        The strings of a binary are NOT a reliable source: the compiler merges
        adjacent literals, so "freeze_hydro" shows up as "!freeze_hydro", and
        a one letter key such as "A" is never emitted by `strings -n 2`.
        A binary without the probe does not know keys=1 and silently runs its
        whole default problem instead, hence the timeout and the marker check.
        Returns (set of keys, None) or (None, reason).
        """
        for launcher in ("", "mpirun -np 1 "):
            cmd = "cd %s && timeout 60 %s%s keys=1 2>/dev/null || true" % (
                self.q(self.repo), launcher, self.q(binary))
            rc, out, err = self.ssh(cmd, timeout=120)
            lines = [l.strip() for l in out.splitlines()]
            if "driver-keys" not in lines:
                continue
            found = set()
            for l in lines[lines.index("driver-keys") + 1:]:
                if not l or " " in l or "=" in l:
                    continue        # solver messages, not keys
                found.add(l)
            if len(found) >= 20:
                return found, None
        return None, "驱动没有 keys=1 探针（可能是旧二进制）"

    def _probe_strings(self, binary):
        """Fallback for a binary without keys=1: grep the key literals."""
        pats = " ".join("-e " + shlex.quote(k) for k in self.KEYS)
        # one pass over the binary, not one pass per key
        # -n 2: keys such as "fc" and "eos" are shorter than the strings default
        cmd = "cd %s && strings -a -n 2 %s 2>/dev/null | grep -x %s || true" % (
            self.q(self.repo), self.q(binary), pats)
        rc, out, err = self.ssh(cmd, timeout=180)
        if rc != 0:
            return None, (err or out).strip()[:300]
        return set(l.strip() for l in out.splitlines()), None

    def capabilities(self, binary=None, force=False):
        """Which command line keys the remote binary really understands.

        The solver silently ignores unknown keys, so a missing feature would
        otherwise look like a run that 'worked'. The driver reports its own
        keys (`keys=1`); the strings scan is only a fallback and is known to
        produce false negatives.
        """
        with self._lock:
            if not force and self._caps is not None and time.time() - self._caps_t < 60:
                return self._caps
        binary = binary or self.cfg["binaries"]["coupled"]
        found, why = self._probe_keys(binary)
        method = "keys=1"
        if found is None:
            found, why2 = self._probe_strings(binary)
            method = "strings"
            if found is None:
                return {"_error": why2 or why or "capability probe failed"}
            why = "%s；已回退到 strings 扫描（可能假阴性）" % why
        caps = {k: (k in found) for k in self.KEYS}
        caps["_method"] = method
        caps["_reported"] = len(found)
        caps["_extra"] = sorted(found - set(self.KEYS))
        if why:
            caps["_note"] = why
        with self._lock:
            self._caps = caps
            self._caps_t = time.time()
        return caps

    # ------------------------------------------------------------- files
    def put_text(self, remote_path, text):
        cmd = "mkdir -p %s && cat > %s" % (
            self.q(remote_path.rsplit("/", 1)[0] or "."),
            self.q(remote_path))
        return self.ssh(cmd, stdin=text, timeout=120)

    def cat(self, remote_path, max_bytes=None):
        cmd = "cat %s" % self.q(remote_path)
        if max_bytes:
            cmd = "head -c %d %s" % (int(max_bytes), self.q(remote_path))
        return self.ssh(cmd, timeout=180)

    def size(self, remote_path):
        rc, out, _ = self.ssh("stat -c %%s %s 2>/dev/null || echo -1" % self.q(remote_path),
                              timeout=60)
        try:
            return int(out.strip().splitlines()[-1])
        except Exception:
            return -1

    def list_dir(self, remote_dir):
        """(name, size, mtime) of the regular files of a remote directory.

        The time format must not contain a space: it becomes a second operand
        of ls, which then exits non-zero and loses the whole listing.
        """
        cmd = "ls -l --time-style=+%%Y-%%m-%%dT%%H:%%M %s 2>/dev/null || true" % self.q(remote_dir)
        rc, out, _err = self.ssh(cmd, timeout=60)
        items = []
        for line in out.splitlines():
            parts = line.split()
            if len(parts) < 7 or line.startswith("total") or parts[0].startswith("d"):
                continue
            try:
                size = int(parts[4])
            except ValueError:
                continue
            items.append({"name": parts[6], "size": size, "mtime": parts[5]})
        items.sort(key=lambda d: d["name"])
        return items

    def alive(self, pid):
        if not pid:
            return False
        rc, out, _ = self.ssh("if [ -d /proc/%d ]; then echo 1; else echo 0; fi" % int(pid),
                              timeout=45)
        return out.strip().endswith("1")

    def kill(self, pid):
        """Kill only the pid recorded for one of our own jobs."""
        if not pid:
            return False, "no pid"
        rc, out, err = self.ssh("kill %d" % int(pid), timeout=45)
        return rc == 0, (err or out).strip()
