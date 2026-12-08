"""Runs INSIDE the sandbox (Docker container or restricted subprocess). Not imported by the benchmark itself:
sandbox.py copies this file next to the generated program and executes it with `python -I runner.py`.

Protocol
  stdin  : "<nonce>\\n<json job>"   (the job is NEVER written to disk, so the untrusted program cannot read the
           expected outputs; the nonce authenticates our result line)
  stdout : exactly one line  @@RESULT@@<nonce>:<json result>
  The untrusted program runs as a child with its stdout/stderr redirected to files, and (POSIX) in its own
  process group so a timeout kills everything it spawned, not just the direct child.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, InvalidOperation

# Subprocess sandbox only (the host sets it; never in Docker, whose container already bounds every process)
SUBPROCESS = os.environ.get("LLMB_SUBPROCESS") == "1"

# --- Hardening 1: become non-dumpable (PR_SET_DUMPABLE=0). On Linux this makes /proc/<this pid>/{mem,environ,fd/*}
# unreadable to other processes of the same user - including the untrusted child. Without it the child could open
# /proc/<ppid>/fd/1 and print a forged "@@RESULT@@..." line into our stdout pipe.
try:
    import ctypes
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
except Exception:
    pass

# --- Hardening 2: resource limits (inherited by the child)
try:
    import resource
    _mem = int(os.environ.get("LLMB_MEM_MB", "2048")) * 1024 * 1024
    for _lim, _val in ((resource.RLIMIT_AS, _mem), (resource.RLIMIT_FSIZE, 64 * 1024 * 1024),
                       (resource.RLIMIT_CORE, 0)):
        try:
            resource.setrlimit(_lim, (_val, _val))
        except (ValueError, OSError):
            pass
except ImportError:
    pass

# --- Hardening 3 (subprocess sandbox): child subreaper + process limit (v2.4.6)
def _in_child_userns():
    """True inside a user namespace made by `unshare -r` (the init namespace maps the whole uid range 0 -> 0)."""
    try:
        with open("/proc/self/uid_map") as fh:
            first = fh.read().split()
        return first[:3] != ["0", "0", "4294967295"]
    except (OSError, IndexError):
        return False


def _user_tasks():
    """Processes + threads that RLIMIT_NPROC counts for this user. In the init user namespace the kernel counts every
    task of the uid (in any namespace), so all of them are counted; inside a namespace made by `unshare -r` it counts
    only the tasks of that namespace, so only those are."""
    child_ns = _in_child_userns()
    mine = os.readlink("/proc/self/ns/user") if child_ns else None
    uid, n = os.getuid(), 0
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            if os.stat("/proc/" + d).st_uid != uid:
                continue
            if child_ns and os.readlink("/proc/%s/ns/user" % d) != mine:
                continue
            n += len(os.listdir("/proc/%s/task" % d))
        except OSError:
            continue
    return n


if SUBPROCESS:
    try:            # PR_SET_CHILD_SUBREAPER: a descendant that leaves with setsid() or double-forks is re-parented
        import ctypes   # here, not to init, so _kill_tree() still finds it
        ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    except Exception:
        pass
    try:            # RLIMIT_NPROC counts every task of the user, so allow the current count plus a margin
        import resource
        _cap = _user_tasks() + int(os.environ.get("LLMB_NPROC_EXTRA", "64"))
        _soft, _hard = resource.getrlimit(resource.RLIMIT_NPROC)
        if _hard != resource.RLIM_INFINITY:
            _cap = min(_cap, _hard)
        resource.setrlimit(resource.RLIMIT_NPROC, (_cap, _cap))
    except Exception:
        pass


def _kill_tree():
    """Subprocess sandbox: kill every process still below this runner. As a subreaper, orphans of the program
    (setsid, double fork) are re-parented here, so rounds of 'kill my children' reach the whole tree."""
    if not SUBPROCESS:
        return
    me = os.getpid()
    for _ in range(200):
        try:
            while os.waitpid(-1, os.WNOHANG)[0] > 0:
                pass
        except ChildProcessError:
            pass
        kids = []
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open("/proc/%s/stat" % d) as fh:
                    rest = fh.read().rsplit(")", 1)[1].split()
            except (OSError, IndexError):
                continue
            if int(rest[1]) == me and rest[0] != "Z":
                kids.append(int(d))
        if not kids:
            return
        for pid in kids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.02)


if SUBPROCESS:      # the host's timeout sends SIGTERM first: take the whole tree down, then go
    signal.signal(signal.SIGTERM, lambda *_: (_kill_tree(), os._exit(1)))

# --- Job description from stdin
_raw = sys.stdin.buffer.read()
_nonce, _, _body = _raw.partition(b"\n")
NONCE = _nonce.decode("ascii", "replace")
spec = json.loads(_body)

PROG = os.path.abspath("prog.py")
SCRATCH = tempfile.mkdtemp()
TIMEOUT = float(spec["timeout"])
SENTINEL = spec.get("sentinel")


def _kill_group(p):
    try:
        if hasattr(os, "killpg"):
            os.killpg(p.pid, signal.SIGKILL)
        else:
            p.kill()
    except (OSError, ProcessLookupError):
        pass


def run(stdin_text, sentinel=None):
    """Execute prog.py once. Returns (returncode, stdout, stderr, timed_out).
    When `sentinel` is given (script mode, F7), prog.py is run via runpy from a stdin bootstrap so the sentinel never
    appears in prog.py, /proc/self/cmdline, or os.environ, and sys.exit(0)/sys.excepthook cannot trigger it."""
    op, ep = os.path.join(SCRATCH, "out"), os.path.join(SCRATCH, "err")
    if sentinel:
        cmd = [sys.executable, "-I", "-", PROG]
        inp = (
            "import os as _o, runpy as _r, sys as _s\n"
            "_w = _o.write\n"
            "_p = _s.argv[1]\n"
            "_s.argv = [_p]\n"
            "_r.run_path(_p, run_name='__main__')\n"
            f"_w(1, {(chr(10) + sentinel + chr(10)).encode()!r})\n"
        ).encode("utf-8")
    else:
        cmd = [sys.executable, "-I", PROG]
        inp = stdin_text.encode("utf-8", "replace")
    with open(op, "wb") as fo, open(ep, "wb") as fe:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=fo, stderr=fe,
                             cwd=SCRATCH, start_new_session=True)
        try:
            p.communicate(input=inp, timeout=TIMEOUT)
            rc, to = p.returncode, False
        except subprocess.TimeoutExpired:
            _kill_group(p)
            try:
                p.communicate(timeout=5)
            except Exception:
                pass
            rc, to = -9, True
        else:
            _kill_group(p)            # reap anything the program left running in the background
    _kill_tree()                      # subprocess sandbox: also what left the process group (setsid, double fork)
    out = open(op, "rb").read(4000000).decode("utf-8", "replace")
    err = open(ep, "rb").read(20000).decode("utf-8", "replace")
    return rc, out, err, to


def num_eq(u, v):
    """One output token u against the expected token v. An INTEGER expected value is compared exactly (grader 2.1.2:
    "1000005.0" is not "1000000", and a float that lost precision is not the exact integer); only a real float expected
    value gets the 1e-5 relative tolerance (LeetCode's 10^-5 spec, e.g. 7/6 vs 1.16667)."""
    if u == v:
        return True
    if v.lstrip("+-").isdigit():
        try:
            return Decimal(u) == int(v)
        except (InvalidOperation, ValueError):
            return False
    try:
        fu, fv = float(u), float(v)
    except ValueError:
        return False
    return abs(fu - fv) <= 1e-5 * max(1.0, abs(fv))


def same_text(out, exp):
    a = [l.rstrip() for l in out.strip().splitlines()]
    b = [l.rstrip() for l in exp.strip().splitlines()]
    if a == b:
        return True
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        tx, ty = x.split(), y.split()
        if len(tx) != len(ty) or not all(num_eq(u, v) for u, v in zip(tx, ty)):
            return False
    return True


def json_eq(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if isinstance(b, int):                    # grader 2.1.2: an integer answer is exact (1000009 is not 1000000)
            return a == b
        return abs(a - b) <= 1e-5 * max(1.0, abs(b))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_eq(a[k], b[k]) for k in a)
    return a == b


def same_json(out, exp):
    lines = [l for l in out.strip().splitlines() if l.strip()]
    if not lines:
        return False
    try:
        return json_eq(json.loads(lines[-1]), json.loads(exp))
    except ValueError:
        return lines[-1].strip() == exp.strip()


mode = spec["mode"]
res = {"ok": False, "reason": ""}
if mode == "script":
    rc, out, err, to = run("", sentinel=SENTINEL)
    if to:
        res["reason"] = "timeout"
    elif rc != 0:
        res["reason"] = (err.strip().splitlines() or ["exit %d" % rc])[-1][:200]
    elif SENTINEL and SENTINEL not in out:
        # Exit code 0 but the line appended after the tests never printed: the program quit early
        # (sys.exit / exit / os._exit at module level) before the tests ran. That is not a pass.
        res["reason"] = "program exited before the tests finished"
    else:
        res["ok"] = True
else:
    tests, passed = spec["tests"], 0
    res["total"] = len(tests)
    for i, t in enumerate(tests):
        rc, out, err, to = run(t["input"])
        if to:
            res["reason"] = "timeout on test %d" % i
            break
        if rc != 0:
            res["reason"] = "runtime error on test %d: %s" % (i, (err.strip().splitlines() or ["exit %d" % rc])[-1][:160])
            break
        if not (same_json(out, t["output"]) if mode == "call" else same_text(out, t["output"])):
            res["reason"] = "wrong answer on test %d" % i
            break
        passed += 1
    else:
        res["ok"] = True
    res["passed"] = passed
print("@@RESULT@@" + NONCE + ":" + json.dumps(res), flush=True)
