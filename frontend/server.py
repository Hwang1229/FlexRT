#!/usr/bin/env python3
"""EUV-RadHydro 工作台 —— 本机轻后端。

只做三件事：把参数变成初始场文件与命令行、通过 SSH 在 supertang 上提交并
回收日志、把结果解析成前端能画的数字。计算本身全部在远端。

启动：  python3 server.py            （默认 http://127.0.0.1:8765）
        python3 server.py --port 9000
依赖：  仅 Python 标准库。
"""
import argparse
import json
import os
import pathlib
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lib import params as P          # noqa: E402
from lib.jobs import Jobs            # noqa: E402
from lib.remote import Remote        # noqa: E402
from lib.units import load_preset    # noqa: E402

CFG = json.loads((HERE / "config.json").read_text())
CFG["units_preset_file"] = lambda name: str(
    pathlib.Path(CFG["units_presets_local"]) / (name + ".cfg"))
STATIC = HERE / "static"
LOCAL_JOBS = HERE / CFG.get("local_jobs_dir", "jobs")
REMOTE = Remote(CFG)
JOBS = Jobs(CFG, REMOTE, str(LOCAL_JOBS))

_cache = {"remote": None, "remote_t": 0.0}
_lock = threading.Lock()


def remote_info(force=False):
    with _lock:
        if not force and _cache["remote"] and time.time() - _cache["remote_t"] < 20:
            return _cache["remote"]
    ok, info = REMOTE.reachable()
    data = {"reachable": ok, "info": info if ok else None,
            "error": None if ok else str(info)}
    with _lock:
        _cache["remote"] = data
        _cache["remote_t"] = time.time()
    return data


def unit_presets():
    d = pathlib.Path(CFG["units_presets_local"])
    out = []
    if d.is_dir():
        for f in sorted(d.glob("*.cfg")):
            u = load_preset(f)
            if u:
                out.append(u.as_dict())
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "euvradhydro/1.0"

    def log_message(self, fmt, *args):
        if os.environ.get("FRONTEND_QUIET") != "1":
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ---------------------------------------------------------- helpers
    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _text(self, text, code=200, ctype="text/plain; charset=utf-8"):
        body = text.encode("utf-8") if isinstance(text, str) else text
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return {}

    def _static(self, rel):
        p = (STATIC / rel).resolve()
        if not str(p).startswith(str(STATIC.resolve())) or not p.is_file():
            return self._json({"error": "not found"}, 404)
        ctype = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "application/javascript; charset=utf-8",
                 ".json": "application/json; charset=utf-8",
                 ".svg": "image/svg+xml"}.get(p.suffix, "application/octet-stream")
        self._text(p.read_bytes(), ctype=ctype)

    # -------------------------------------------------------------- GET
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        path = u.path
        q = urllib.parse.parse_qs(u.query)
        try:
            if path in ("/", "/index.html"):
                return self._static("index.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/"):])
            if path == "/api/schema":
                return self._json({"groups": P.SCHEMA, "defaults": P.defaults()})
            if path == "/api/config":
                return self._json({
                    "app_name": CFG["app_name"], "subtitle": CFG.get("subtitle", ""),
                    "host": CFG["host"], "remote_repo": CFG["remote_repo"],
                    "binaries": CFG["binaries"],
                    "remote": remote_info(),
                    "capabilities": REMOTE.capabilities(),
                    "unit_presets": unit_presets(),
                })
            if path == "/api/jobs":
                light = []
                for j in JOBS.list():
                    light.append({k: j.get(k) for k in
                                  ("id", "status", "created", "submitted", "finished",
                                   "command", "params", "pid", "errors", "notes")})
                return self._json({"jobs": light})
            m = path.split("/")
            if len(m) >= 4 and m[1] == "api" and m[2] == "jobs":
                jid = m[3]
                if len(m) == 4:
                    job = JOBS.get(jid)
                    return self._json(job or {"error": "no such job"}, 200 if job else 404)
                if m[4] == "log":
                    off = int((q.get("offset") or ["0"])[0])
                    r = JOBS.log(jid, off)
                    return self._json(r or {"error": "no such job"}, 200 if r else 404)
                if m[4] == "init":
                    p = LOCAL_JOBS / (jid + "-init.txt")
                    if not p.is_file():
                        return self._json({"error": "no local init file"}, 404)
                    return self._text(p.read_text())
                if m[4] == "files":
                    return self._json({"files": JOBS.files(jid)})
                if m[4] == "results":
                    r = JOBS.results(jid)
                    return self._json(r or {"error": "no such job"}, 200 if r else 404)
                if m[4] == "file" and len(m) >= 6:
                    data, err = JOBS.fetch(jid, urllib.parse.unquote(m[5]))
                    if err:
                        return self._json({"error": err}, 404)
                    return self._text(data)
            return self._json({"error": "not found"}, 404)
        except Exception as exc:
            return self._json({"error": "%s: %s" % (type(exc).__name__, exc)}, 500)

    # ------------------------------------------------------------- POST
    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        path = u.path
        try:
            if path == "/api/preview":
                p = P.defaults()
                p.update(self._body() or {})
                caps = REMOTE.capabilities()
                return self._json(P.preview(p, CFG, caps=caps, remote=remote_info()))
            if path == "/api/jobs":
                p = P.defaults()
                p.update(self._body() or {})
                job = JOBS.create(p)
                return self._json(job, 200 if job.get("status") != "invalid" else 400)
            m = path.split("/")
            if len(m) == 5 and m[1] == "api" and m[2] == "jobs" and m[4] == "stop":
                ok, msg = JOBS.stop(m[3])
                return self._json({"ok": ok, "message": msg})
            return self._json({"error": "not found"}, 404)
        except Exception as exc:
            return self._json({"error": "%s: %s" % (type(exc).__name__, exc)}, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=CFG["server"]["host"])
    ap.add_argument("--port", type=int, default=CFG["server"]["port"])
    args = ap.parse_args()
    os.makedirs(LOCAL_JOBS, exist_ok=True)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print("EUV-RadHydro 工作台: http://%s:%d" % (args.host, args.port))
    print("远端: %s  仓库: %s" % (CFG["host"], CFG["remote_repo"]))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
