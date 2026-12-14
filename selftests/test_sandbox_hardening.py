"""Review F8: subprocess sandbox hardening (Docker mode unchanged).
  - without network isolation (`unshare -rn`) the subprocess sandbox refuses to run unless
    EVAL_CODE_SANDBOX_ALLOW_NETWORK=true;
  - a process limit (RLIMIT_NPROC = the user's current tasks + NPROC_EXTRA);
  - the runner is a child subreaper and kills the program's whole process tree, also processes that left the process
    group with setsid() or double-forked, on timeout and on a normal end.
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
import types

import pytest

from llmbench.evals import cache as cache_mod
from llmbench.evals import sandbox

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux") or not os.path.isdir("/proc"),
                                reason="process-tree handling is Linux-only")


def _cfg(**kw):
    c = types.SimpleNamespace(eval_code_sandbox="subprocess", eval_sandbox_resolved="subprocess", eval_code_mem_mb=512,
                              eval_code_sandbox_allow_network=False, eval_code_docker_image="python:3.11-slim")
    c.__dict__.update(kw)
    return c


# --------------------------------------------------------------------------- network isolation required

def test_subprocess_without_network_isolation_is_refused(monkeypatch):
    # deliberately WITHOUT the sandbox_network_opt_in fixture: nothing may have opted in for this test
    assert "EVAL_CODE_SANDBOX_ALLOW_NETWORK" not in os.environ
    monkeypatch.setattr(sandbox, "_can_unshare", lambda: False)
    with pytest.raises(SystemExit) as e:
        sandbox.resolve_sandbox(_cfg(), run_selftest=False)
    assert "EVAL_CODE_SANDBOX_ALLOW_NETWORK" in str(e.value)
    assert sandbox.resolve_sandbox(_cfg(eval_code_sandbox_allow_network=True), run_selftest=False) == "subprocess"


def test_subprocess_with_network_isolation_needs_no_opt_in(monkeypatch):
    monkeypatch.setattr(sandbox, "_can_unshare", lambda: True)
    assert sandbox.resolve_sandbox(_cfg(), run_selftest=False) == "subprocess"


def test_the_setting_is_read_from_the_environment(monkeypatch):
    from llmbench.config import load_config
    assert load_config().eval_code_sandbox_allow_network is False
    monkeypatch.setenv("EVAL_CODE_SANDBOX_ALLOW_NETWORK", "true")
    assert load_config().eval_code_sandbox_allow_network is True


# --------------------------------------------------------------------------- Docker mode unchanged

def test_hardening_is_subprocess_only(tmp_path):
    _, env = sandbox._subprocess_cmd(_cfg(), str(tmp_path))
    assert env["LLMB_SUBPROCESS"] == "1" and int(env["LLMB_NPROC_EXTRA"]) == sandbox.NPROC_EXTRA
    cmd = sandbox._docker_cmd(_cfg(), "n", str(tmp_path))
    assert not any("LLMB_SUBPROCESS" in a or "LLMB_NPROC" in a for a in cmd)     # the container never gets it


def test_subprocess_cmd_uses_pid_namespace_when_available(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "_can_unshare", lambda: True)
    monkeypatch.setattr(sandbox, "_can_unshare_pid", lambda: True)
    cmd, _ = sandbox._subprocess_cmd(_cfg(), str(tmp_path))
    assert cmd[:4] == ["unshare", "-rnpf", "--mount-proc", "--kill-child"]
    monkeypatch.setattr(sandbox, "_can_unshare_pid", lambda: False)
    cmd_fb, _ = sandbox._subprocess_cmd(_cfg(), str(tmp_path))
    assert cmd_fb[:2] == ["unshare", "-rn"]
    monkeypatch.setattr(sandbox, "_can_unshare", lambda: False)
    cmd_plain, _ = sandbox._subprocess_cmd(_cfg(), str(tmp_path))
    assert cmd_plain[0] == sys.executable


def _run_runner(tmp_path, program, env_extra):
    runner_py = os.path.join(os.path.dirname(cache_mod.__file__), "sandbox_runner.py")
    (tmp_path / "prog.py").write_text(program, encoding="utf-8")
    spec = {"mode": "script", "timeout": 10.0, "tests": [], "sentinel": None}
    env = {"PATH": os.environ.get("PATH", ""), **env_extra}
    p = subprocess.run([sys.executable, "-I", runner_py], cwd=tmp_path, env=env, capture_output=True,
                       input=("N\n" + json.dumps(spec)).encode(), timeout=60)
    return json.loads(p.stdout.decode().split("@@RESULT@@N:", 1)[1])


@linux_only
def test_runner_without_the_flag_changes_no_limit(tmp_path):
    """What the Docker container runs: no LLMB_SUBPROCESS -> RLIMIT_NPROC and the subreaper flag stay as inherited."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
    prog = ("import resource, ctypes\n"
            f"assert resource.getrlimit(resource.RLIMIT_NPROC) == ({soft}, {hard})\n"
            "v = ctypes.c_int(0)\nctypes.CDLL(None).prctl(37, ctypes.byref(v), 0, 0, 0)\n"   # PR_GET_CHILD_SUBREAPER
            "import os\nassert os.getppid() > 1\n")
    assert _run_runner(tmp_path, prog, {})["ok"] is True
    capped = _run_runner(tmp_path, f"import resource\nassert resource.getrlimit(resource.RLIMIT_NPROC)[0] < {soft}\n"
                         if soft != resource.RLIM_INFINITY else "import resource\n"
                         "assert resource.getrlimit(resource.RLIMIT_NPROC)[0] != resource.RLIM_INFINITY\n",
                         {"LLMB_SUBPROCESS": "1", "LLMB_NPROC_EXTRA": "64"})
    assert capped["ok"] is True


# --------------------------------------------------------------------------- the whole process tree dies

def _escape(marker, tail):
    return ("import os, time\n"
            "if os.fork() == 0:\n    os.setsid()\n    time.sleep(1.5)\n"
            f"    open({str(marker)!r}, 'w').write('escaped')\n    os._exit(0)\n" + tail)


@linux_only
@pytest.mark.parametrize("tail,timeout,ok", [("while True:\n    pass\n", 1, False),    # killed at the timeout
                                             ("print('done')\n", 5, True)])          # program ends normally
def test_setsid_child_does_not_survive(tmp_path, tail, timeout, ok):
    marker = tmp_path / "escaped.txt"
    assert sandbox.run_in_sandbox(_cfg(), _escape(marker, tail), "script", [], timeout)[0] is ok
    time.sleep(2.5)
    assert not marker.exists()


@linux_only
def test_double_fork_does_not_survive(tmp_path):
    marker = tmp_path / "escaped.txt"
    prog = ("import os, time\n"
            "if os.fork() == 0:\n    os.setsid()\n    if os.fork() == 0:\n        time.sleep(1.5)\n"
            f"        open({str(marker)!r}, 'w').write('escaped')\n        os._exit(0)\n    os._exit(0)\n")
    assert sandbox.run_in_sandbox(_cfg(), prog, "script", [], 5) == (True, "")
    time.sleep(2.5)
    assert not marker.exists()


@linux_only
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="RLIMIT_NPROC does not bind root")
def test_fork_bomb_is_capped(tmp_path):
    prog = ("import os, time\nn = 0\ntry:\n    for _ in range(400):\n        if os.fork() == 0:\n"
            "            time.sleep(30)\n            os._exit(0)\n        n += 1\nexcept OSError:\n    pass\n"
            f"assert n <= {sandbox.NPROC_EXTRA}, n\n")
    assert sandbox.run_in_sandbox(_cfg(), prog, "script", [], 10) == (True, "")


@linux_only
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="RLIMIT_NPROC does not bind root")
def test_process_limit_without_a_user_namespace(tmp_path):
    """EVAL_CODE_SANDBOX_ALLOW_NETWORK=true path (no `unshare -r`): the kernel counts every task of the user, so the
    limit must start from that count - the program still runs, and a fork bomb is still capped."""
    bomb = ("import os, time\nn = 0\ntry:\n    for _ in range(400):\n        if os.fork() == 0:\n"
            "            time.sleep(30)\n            os._exit(0)\n        n += 1\nexcept OSError:\n    pass\n"
            "assert 0 < n <= 64, n\n")
    assert _run_runner(tmp_path, bomb, {"LLMB_SUBPROCESS": "1", "LLMB_NPROC_EXTRA": "64"})["ok"] is True


# --------------------------------------------------------------------------- programs graded in parallel

def _max_concurrency(monkeypatch, can_unshare, resolved="subprocess"):
    import threading
    monkeypatch.setattr(sandbox, "_can_unshare", lambda: can_unshare)
    state = {"now": 0, "max": 0}
    lock = threading.Lock()

    def fake(cfg, program, mode, tests, t):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
        time.sleep(0.2)
        with lock:
            state["now"] -= 1
        return True, ""
    monkeypatch.setattr(sandbox, "_run_in_sandbox", fake)
    ts = [threading.Thread(target=sandbox.run_in_sandbox, args=(_cfg(eval_sandbox_resolved=resolved), "", "script", [], 1))
          for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return state["max"]


def test_shared_process_limit_runs_programs_one_at_a_time(monkeypatch):
    """Without a user namespace RLIMIT_NPROC is per USER: programs graded in parallel would share it, so there they run
    one at a time. With `unshare -rn` (own namespace, own count) and in Docker they stay parallel."""
    assert _max_concurrency(monkeypatch, can_unshare=False) == 1
    assert _max_concurrency(monkeypatch, can_unshare=True) == 3
    assert _max_concurrency(monkeypatch, can_unshare=False, resolved="docker") == 3


@linux_only
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="RLIMIT_NPROC does not bind root")
@pytest.mark.parametrize("own_namespace", [True, False])
def test_a_neighbour_cannot_push_a_program_over_its_limit(monkeypatch, own_namespace):
    """Three programs graded in parallel: one holds 60 processes; another, started first, then needs 10. The second
    must still pass, in both modes (own user namespace, or the one-at-a-time rule of the shared limit)."""
    import threading
    if own_namespace and not sandbox._can_unshare():
        pytest.skip("unshare -rn not available here")
    monkeypatch.setattr(sandbox, "_can_unshare", lambda: own_namespace)
    hog = ("import os, time\nfor _ in range(60):\n    if os.fork() == 0:\n        time.sleep(2)\n        os._exit(0)\n"
           "time.sleep(2)\n")
    victim = ("import os, time\ntime.sleep(0.8)\nkids = []\nfor _ in range(10):\n    pid = os.fork()\n"
              "    if pid == 0:\n        time.sleep(0.3)\n        os._exit(0)\n    kids.append(pid)\n"
              "for k in kids:\n    os.waitpid(k, 0)\n")
    res = {}

    def go(name, prog, delay):
        time.sleep(delay)
        res[name] = sandbox.run_in_sandbox(_cfg(), prog, "script", [], 10)
    ts = [threading.Thread(target=go, args=a) for a in (("victim", victim, 0.0), ("hog", hog, 0.2),
                                                        ("plain", "assert 1 + 1 == 2\n", 0.1))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert res == {"victim": (True, ""), "hog": (True, ""), "plain": (True, "")}


def test_the_opt_in_never_leaks():
    """No autouse fixture sets it, the package never sets it, and a real run or --demo reads it only from the shell or
    the settings file (default false)."""
    import pathlib
    import re
    from llmbench.config import load_config
    assert "EVAL_CODE_SANDBOX_ALLOW_NETWORK" not in os.environ
    assert load_config().eval_code_sandbox_allow_network is False
    conftest = (pathlib.Path(__file__).parent / "conftest.py").read_text(encoding="utf-8")
    for block in conftest.split("@pytest.fixture")[1:]:
        if block.startswith("(autouse=True)"):
            assert "EVAL_CODE_SANDBOX_ALLOW_NETWORK" not in block
    pkg = pathlib.Path(sandbox.__file__).resolve().parents[1]
    setter = re.compile(r"(environ\[|setenv|putenv|environ\.setdefault|environ\.update)[^\n]*EVAL_CODE_SANDBOX_ALLOW_NETWORK")
    assert [p.name for p in pkg.rglob("*.py") if setter.search(p.read_text(encoding="utf-8"))] == []
