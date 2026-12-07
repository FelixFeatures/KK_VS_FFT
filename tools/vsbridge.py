#!/usr/bin/env python3
"""vsbridge -- keep the analysis folder on max-jhub in sync with a local copy (VS Code + remote kernel).

The notebook is edited on the laptop (a copy goes to GPFS for others), the kernel runs on max-jhub and imports the code
that lies on GPFS.
This script uploads the local helper files to GPFS whenever you save them, over the Jupyter contents API,
authenticated by your personal API token. No SSH, no browser tab.

    python vsbridge.py token         # once: save your API token to tools/.jhub/token.txt
    python vsbridge.py status        # is my server on max-jhub running?
    python vsbridge.py kernel-url    # server URL for VS Code -> clipboard (contains the token)
    python vsbridge.py diff          # which local files differ from GPFS? uploads nothing
    python vsbridge.py push a.py     # upload single files
    python vsbridge.py watch         # leave running: upload every watched file on save, and pull the
                                     # paths of "pull" (run table, newest plot session; --all: every
                                     # session) from GPFS into a local db copy
    python vsbridge.py pull output/fig.png --to .
    python vsbridge.py ls [folder]

Configuration: vsbridge.json next to this script (user, remote folder, watched files; not secret).
Token: tools/.jhub/token.txt (written by `vsbridge.py token`) or $JHUB_TOKEN. .jhub/ is hidden, so the bridge
never uploads it, and gitignored. It is password-equivalent: it can read and write your files and run code
as you -- do not copy the folder with it to anyone.
"""
from __future__ import annotations

import argparse
import base64
import fnmatch
import hashlib
import json
import os
import posixpath
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ORIGIN = "https://max-jhub.desy.de"
HERE = Path(__file__).resolve().parent
CONFIG_FILE = HERE / "vsbridge.json"
STATE = HERE / ".jhub"                              # local only: never uploaded (hidden), gitignored
TOKEN_FILE = STATE / "token.txt"
PUSHED = STATE / "pushed.json"     # remote path -> sha of our last push (conflict check)
PULLED = STATE / "pulled.json"     # remote path -> last_modified of our last pull


def config() -> dict:
    """vsbridge.json: {"user", "remote_dir", "local_dir", "watch"} -- see the template next to this file."""
    if not CONFIG_FILE.is_file():
        sys.exit(f"no {CONFIG_FILE}: copy the template and fill in your user name and the remote folder")
    cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    if not cfg.get("user") or "<" in cfg["user"] or not cfg.get("remote_dir") or "<" in cfg["remote_dir"]:
        sys.exit(f"fill in 'user' and 'remote_dir' in {CONFIG_FILE}")
    cfg["local_dir"] = (HERE / cfg.get("local_dir", "..")).resolve()
    cfg.setdefault("watch", ["*.py"])
    return cfg


CFG: dict = {}


# ---------------------------------------------------------------- token / http

def token() -> str:
    """API token from $JHUB_TOKEN or tools/.jhub/token.txt -- never printed."""
    tok = os.environ.get("JHUB_TOKEN", "").strip()
    if not tok and TOKEN_FILE.is_file():
        tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
    if not tok:
        sys.exit(f"no token yet: request one at {ORIGIN}/hub/token, then run  python vsbridge.py token")
    if len(tok) < 20 or any(c.isspace() for c in tok):
        sys.exit(f"token in {TOKEN_FILE} looks malformed (expected one long word, no spaces)")
    return tok


def http(method: str, path: str, obj=None, missing_ok=False):
    """Request against the hub; HTTP errors abort with what to do, ``missing_ok`` turns a 404 into None."""
    body = None if obj is None else json.dumps(obj).encode()
    req = urllib.request.Request(ORIGIN + path, data=body, method=method)
    req.add_header("Authorization", "token " + token())
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
            return json.loads(data) if data else {}
    except urllib.error.HTTPError as e:
        detail = (e.read() or b"")[:300].decode("utf-8", "replace")
        if e.code == 404 and missing_ok:
            return None
        if e.code in (401, 403):
            sys.exit(f"{e.code}: token rejected or expired -> new one at {ORIGIN}/hub/token into {TOKEN_FILE}")
        if e.code in (424, 503):
            sys.exit(f"{e.code}: your server is not running -> start it at {ORIGIN}/hub/home")
        sys.exit(f"{method} {path} -> {e.code} {e.reason}\n{detail}")
    except urllib.error.URLError as e:
        sys.exit(f"cannot reach {ORIGIN}: {e.reason}")


def api(p: str) -> str:
    return f"/user/{CFG['user']}/api/{p.lstrip('/')}"


def contents(remote: str) -> str:
    """Contents-API path of ``remote``, relative to the remote analysis folder ('../db' = next to it)."""
    full = posixpath.normpath("/".join(x for x in (CFG["remote_dir"].strip("/"), remote.strip("/")) if x)).lstrip("/")
    full = "" if full == "." else full
    return api("contents/" + urllib.parse.quote(full))


def _remote_stat(remote: str):
    """(sha256, last_modified) of a remote file, or (None, None) if it does not exist."""
    d = http("GET", contents(remote) + "?content=1&type=file&format=base64", missing_ok=True)
    if not d:
        return None, None
    return hashlib.sha256(base64.b64decode(d.get("content", ""))).hexdigest(), d.get("last_modified")


def _mkdirs(remote: str):
    cur = ""
    for seg in remote.strip("/").split("/")[:-1]:
        cur = f"{cur}/{seg}" if cur else seg
        if http("GET", contents(cur) + "?content=0", missing_ok=True) is None:
            http("PUT", contents(cur), {"type": "directory"})


def _load_pushed() -> dict:
    try:
        return json.loads(PUSHED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_pushed(pushed: dict):
    PUSHED.parent.mkdir(exist_ok=True)
    PUSHED.write_text(json.dumps(pushed, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- push / watch

def _push_one(local: Path, remote: str, pushed: dict, force=False) -> str:
    """Upload one file (notebooks too: the GPFS copy is for others to copy, the local one stays the source of
    truth). Refuses a remote file that someone edited after our last push and after the local change."""
    if any(part.startswith(".") for part in remote.split("/")) or local.name == "token.txt":
        return f"{remote}: REFUSED hidden / secret file"
    data = local.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    rsha, rmod = _remote_stat(remote)
    if rsha == sha:
        pushed[remote] = sha
        return f"{remote}: identical"
    if rsha and rsha != pushed.get(remote) and not force:
        lmod = datetime.fromtimestamp(local.stat().st_mtime, timezone.utc)
        if rmod and datetime.fromisoformat(rmod.replace("Z", "+00:00")) > lmod:
            return f"{remote}: CONFLICT edited on GPFS ({rmod}) after your local change -> skipped (--force)"
    _mkdirs(remote)
    http("PUT", contents(remote), {"type": "file", "format": "base64", "content": base64.b64encode(data).decode()})
    pushed[remote] = sha
    return f"{remote}: pushed {len(data)} B" + ("" if rsha else " (new)")


def _watched():
    """[(local file, remote path)] of every file matching CFG['watch'] under the local folder."""
    root = CFG["local_dir"]
    out = []
    for pattern in CFG["watch"]:
        for p in sorted(root.glob(pattern)):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and HERE not in p.parents and not _is_pulled(rel) and not any(
                    part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts):
                out.append((p, rel))
    return out


# ---------------------------------------------------------------- pull (GPFS -> local db copy)

def _pulls() -> list:
    """[(remote, local)] of CFG['pull']: an entry "path" is the same path on both sides (relative to remote_dir and
    local_dir, '../' allowed), an entry ["remote", "local"] names the local target."""
    return [(q, q) if isinstance(q, str) else (q[0], q[1]) for q in CFG.get("pull", [])]


def _is_pulled(rel: str) -> bool:
    """A file under a CFG['pull'] path: it comes down from GPFS and is never pushed back."""
    return any(rel == l.rstrip("/") or rel.startswith(l.rstrip("/") + "/") for _, l in _pulls())


def _download(remote: str, local: str, modified: str, state: dict) -> str | None:
    """Download one remote file to ``local`` (under local_dir) if it changed since the last pull."""
    dest = (CFG["local_dir"] / local).resolve()
    if state.get(remote) == modified and dest.is_file():
        return None
    d = http("GET", contents(remote) + "?content=1&type=file&format=base64")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(base64.b64decode(d.get("content", "")))
    state[remote] = modified
    return f"{remote}: pulled"


SESSION = re.compile(r"\d{4}-\d{2}-\d{2}_\d{6}$")   # a plot session (a pass through the notebook); 'job' = the job's


def _pull_tree(remote: str, local: str, state: dict, newest_only: bool) -> list:
    """Pull a file or a folder (recursively). ``newest_only`` (db/plots/<scan>/<session>/): the newest scan folder
    (by modification), in it the newest session (by name, date and time) and the job's figures ('job')."""
    d = http("GET", contents(remote) + "?content=0", missing_ok=True)
    if d is None:
        return []
    if d["type"] != "directory":
        return [x for x in [_download(remote, local, d.get("last_modified"), state)] if x]
    kids = http("GET", contents(remote) + "?content=1").get("content") or []
    dirs = {c["name"]: c.get("last_modified", "") for c in kids if c["type"] == "directory"}
    out = [x for c in kids if c["type"] != "directory"
           for x in [_download(f"{remote}/{c['name']}", f"{local}/{c['name']}", c.get("last_modified"), state)] if x]
    pick, deeper = sorted(dirs), False
    if newest_only and dirs:
        newest = max(dirs, key=dirs.get)
        if SESSION.match(newest) or newest == "job":
            pick = sorted(n for n in dirs if SESSION.match(n))[-1:] + [n for n in dirs if n == "job"]
        else:
            pick, deeper = [newest], True                 # a scan folder: its newest session below
    for name in pick:
        out += _pull_tree(f"{remote}/{name}", f"{local}/{name}", state, deeper)
    return out


def _load_pulled() -> dict:
    try:
        return json.loads(PULLED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def pull_db(newest_only: bool) -> list:
    """Pull every path of CFG['pull'] (run table, plots) into the local folder; returns what changed."""
    state = _load_pulled()
    out = [x for r, l in _pulls() for x in _pull_tree(r.rstrip("/"), l.rstrip("/"), state,
                                                     newest_only and r.rstrip("/").endswith("plots"))]
    PULLED.parent.mkdir(exist_ok=True)
    PULLED.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return out


def cmd_push(a):
    pushed = _load_pushed()
    lines = []
    for f in a.files:
        p = Path(f).resolve()
        try:
            remote = p.relative_to(CFG["local_dir"]).as_posix()
        except ValueError:
            remote = p.name
        lines.append(_push_one(p, remote, pushed, a.force) if p.is_file() else f"{f}: ERROR not found")
    _save_pushed(pushed)
    print("\n".join(lines))
    return 1 if any("ERROR" in l or "CONFLICT" in l for l in lines) else 0


def cmd_diff(a):
    for p, remote in _watched():
        rsha, _ = _remote_stat(remote)
        state = ("missing on GPFS" if rsha is None else
                 "identical" if rsha == hashlib.sha256(p.read_bytes()).hexdigest() else "differs")
        print(f"  {state:<16} {remote}")


def _pull_logged(newest_only: bool):
    try:
        for line in pull_db(newest_only):
            print(f"[{datetime.now():%H:%M:%S}] {line}")
    except SystemExit as e:                       # server culled / token expired: keep watching
        print(f"[{datetime.now():%H:%M:%S}] pull: {e}")


def cmd_watch(a):
    pushed = _load_pushed()
    seen = {p: p.stat().st_mtime for p, _ in _watched()}
    print(f"watching {len(seen)} files in {CFG['local_dir']} ({', '.join(CFG['watch'])}), Ctrl-C to stop")
    if CFG.get("pull"):
        print(f"pulling {', '.join(r for r, _ in _pulls())} from GPFS every {a.pull_interval:g} s "
              + ("(first: every plot session)" if a.all else "(the newest plot session; --all for every one)"))
        _pull_logged(newest_only=not a.all)
    last_pull = time.time()
    try:
        while True:
            time.sleep(a.interval)
            if CFG.get("pull") and time.time() - last_pull >= a.pull_interval:
                _pull_logged(newest_only=True)    # then only the current plot session
                last_pull = time.time()
            for p, remote in _watched():          # also picks up new files
                mtime = p.stat().st_mtime
                if seen.get(p) == mtime:
                    continue
                time.sleep(0.4)                   # let the editor finish writing
                try:
                    print(f"[{datetime.now():%H:%M:%S}] " + _push_one(p, remote, pushed, a.force))
                except SystemExit as e:           # server culled / token expired: keep watching
                    print(f"[{datetime.now():%H:%M:%S}] {remote}: {e}")
                seen[p] = mtime
                _save_pushed(pushed)
    except KeyboardInterrupt:
        print("\nstopped")


# ---------------------------------------------------------------- the rest

def cmd_status(a):
    st = http("GET", api("status"))
    print(f"server of {CFG['user']}: running, {st.get('kernels')} kernel(s), last activity {st.get('last_activity')}")
    for s in http("GET", api("sessions")) or []:
        print(f"  {s.get('path', '')} | {s['kernel']['name']} | {s['kernel']['execution_state']}")


def cmd_ls(a):
    d = http("GET", contents(a.remote))
    for c in sorted(d.get("content") or [d], key=lambda c: (c["type"] != "directory", c["name"])):
        print(f"  {c['name']}{'/' if c['type'] == 'directory' else ''}  {c.get('last_modified', '')}")


def cmd_pull(a):
    out = Path(a.to).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for remote in a.remote:
        d = http("GET", contents(remote) + "?content=1&type=file&format=base64")
        (out / Path(remote).name).write_bytes(base64.b64decode(d.get("content", "")))
        print(f"{remote} -> {out / Path(remote).name}")


def cmd_token(a):
    """Ask for the token (not echoed), save it to tools/.jhub/token.txt, check it against the hub."""
    import getpass
    print(f"request a token at {ORIGIN}/hub/token (it is shown once), then paste it here")
    tok = getpass.getpass("token: ").strip()
    if len(tok) < 20 or any(c.isspace() for c in tok):
        sys.exit("that does not look like a token (one long word, no spaces) -- nothing saved")
    TOKEN_FILE.parent.mkdir(exist_ok=True)
    TOKEN_FILE.write_text(tok + "\n", encoding="utf-8")
    try:
        TOKEN_FILE.chmod(0o600)                       # owner only (no effect on Windows)
    except OSError:
        pass
    print(f"saved to {TOKEN_FILE}")
    if CFG.get("user"):
        cmd_status(a)                                 # proves the token works (needs a running server)


def cmd_kernel_url(a):
    url = f"{ORIGIN}/user/{CFG['user']}/?token={token()}"
    if a.show:
        print(url)
        return
    for clip in (["clip"], ["pbcopy"], ["xclip", "-selection", "clipboard"]):
        try:
            enc = url.encode("utf-16-le") if clip == ["clip"] else url.encode()
            subprocess.run(clip, input=enc, check=True, capture_output=True)
            print("server URL (with token) on the clipboard -> VS Code: 'Jupyter: Specify Jupyter server "
                  "for connections' -> paste")
            return
        except (OSError, subprocess.CalledProcessError):
            continue
    print("no clipboard tool found; run with --show to print the URL (it contains the token)")


# ---------------------------------------------------------------- run a script on the jhub server

def _ws_url(kernel_id: str) -> str:
    return ORIGIN.replace("https://", "wss://") + api(f"kernels/{kernel_id}/channels")


def run_script(code: str, kernel: str | None = None, timeout: float = 1800.0, cwd: str | None = None) -> int:
    """Execute ``code`` in a fresh kernel of the user's running jhub server (kernelspec ``kernel``, default
    CFG['kernel']), working directory ``cwd`` (default CFG['remote_abs'], the GPFS main folder; cmd_run passes the
    project folder of the script) with its packages/ and the main folder's common/ first on sys.path; stdout,
    stderr and tracebacks are printed as they arrive. Returns 0 if the script ended without an error. The kernel
    is shut down afterwards."""
    import uuid
    from websockets.sync.client import connect
    name = kernel or CFG.get("kernel", "xfel-current")
    cwd = cwd or CFG.get("remote_abs")
    preamble = ""
    if cwd:
        common = CFG.get("remote_abs", cwd).rstrip("/") + "/common"
        preamble = (f"import os as _os, sys as _sys\n_os.chdir({cwd!r})\n"
                    f"_sys.path.insert(0, {common!r})\n_sys.path.insert(0, {cwd + '/packages'!r})\n")
    k = http("POST", api("kernels"), {"name": name})
    kid = k["id"]
    print(f"[kernel {name} {kid[:8]}] started", flush=True)
    session = uuid.uuid4().hex
    msg_id = uuid.uuid4().hex
    msg = {"header": {"msg_id": msg_id, "username": CFG["user"], "session": session, "msg_type": "execute_request",
                      "version": "5.3", "date": datetime.now(timezone.utc).isoformat()},
           "parent_header": {}, "metadata": {}, "channel": "shell",
           "content": {"code": preamble + code, "silent": False, "store_history": False, "user_expressions": {},
                       "allow_stdin": False, "stop_on_error": True}}
    status = 1
    t0 = time.time()
    try:
        with connect(_ws_url(kid), additional_headers={"Authorization": "token " + token()}, max_size=None,
                     open_timeout=60) as ws:
            ws.send(json.dumps(msg))
            while True:
                left = timeout - (time.time() - t0)
                if left <= 0:
                    print(f"[kernel] TIMEOUT after {timeout:g} s", flush=True)
                    break
                try:
                    raw = ws.recv(timeout=min(left, 60))
                except TimeoutError:
                    continue
                m = json.loads(raw)
                if m.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                t, c = m["header"]["msg_type"], m.get("content", {})
                if t == "stream":
                    print(c.get("text", ""), end="", flush=True)
                elif t in ("display_data", "execute_result"):
                    print(c.get("data", {}).get("text/plain", ""), flush=True)
                elif t == "error":
                    print("\n".join(re.sub(r"\x1b\[[0-9;]*m", "", l) for l in c.get("traceback", [])), flush=True)
                elif t == "execute_reply":
                    status = 0 if c.get("status") == "ok" else 1
                    break
    finally:
        http("DELETE", api(f"kernels/{kid}"), missing_ok=True)
        print(f"[kernel {kid[:8]}] stopped after {time.time() - t0:.0f} s, {'ok' if status == 0 else 'ERROR'}", flush=True)
    return status


def cmd_run(a):
    code = Path(a.script).read_text(encoding="utf-8") if a.script != "-" else sys.stdin.read()
    if a.push:
        pushed = _load_pushed()
        for f in a.push:
            p = Path(f).resolve()
            print(_push_one(p, p.relative_to(CFG["local_dir"]).as_posix(), pushed, False))
        _save_pushed(pushed)
    cwd = None
    if a.script != "-":                               # the project folder of the script: <project>/tests/x.py
        parts = Path(a.script).resolve().relative_to(CFG["local_dir"]).parts
        cwd = CFG["remote_abs"].rstrip("/") + "/" + parts[0] if len(parts) > 1 else None
    return run_script(code, a.kernel, a.timeout, cwd)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vsbridge", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("token", help="save your API token to tools/.jhub/token.txt (asks for it)")
    sub.add_parser("status", help="is my server running? kernels and sessions")
    p = sub.add_parser("kernel-url", help="VS Code server URL -> clipboard")
    p.add_argument("--show", action="store_true", help="print it instead (contains the token)")
    sub.add_parser("diff", help="compare watched files with GPFS, upload nothing")
    p = sub.add_parser("push", help="upload files")
    p.add_argument("files", nargs="+")
    p.add_argument("--force", action="store_true", help="overwrite a file edited on GPFS")
    p = sub.add_parser("watch", help="upload watched files on every save")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--pull-interval", type=float, default=10.0, help="seconds between pulls of the db copy")
    p.add_argument("--all", action="store_true", help="first pull every plot session, not only the newest")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("pull", help="download files from the remote folder")
    p.add_argument("remote", nargs="+")
    p.add_argument("--to", default=".")
    p = sub.add_parser("ls", help="list the remote folder")
    p.add_argument("remote", nargs="?", default="")
    p = sub.add_parser("run", help="run a local python script in a fresh kernel on the jhub server (cwd = its project folder on GPFS)")
    p.add_argument("script", help="local .py file ('-' = stdin); it runs on GPFS, so push the modules it imports first")
    p.add_argument("--kernel", default=None, help="kernelspec name (default: vsbridge.json 'kernel')")
    p.add_argument("--timeout", type=float, default=1800.0, help="seconds before the kernel is killed")
    p.add_argument("--push", nargs="*", default=None, help="files to upload before running (e.g. the module under test)")
    a = ap.parse_args(argv)
    if a.cmd == "token":                              # works before vsbridge.json is filled in
        try:
            CFG.update(config())
        except SystemExit:
            pass
        return cmd_token(a)
    CFG.update(config())
    return {"status": cmd_status, "kernel-url": cmd_kernel_url, "diff": cmd_diff, "push": cmd_push,
            "watch": cmd_watch, "pull": cmd_pull, "ls": cmd_ls, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
