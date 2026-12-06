"""Test gaps found by the 2026-12-04 review (tests only, no behaviour change):
  - client.wait_ready after an outage (the eval re-ask and the speed-phase retry depend on it);
  - runner.longctx_done, the --resume check that keeps a model's long-context results;
  - the Docker sandbox's isolation flags (the security boundary, invariant 5).
"""
from __future__ import annotations

import types

import pytest
import requests

from llmbench import client
from llmbench.evals import sandbox
from llmbench.evals.runner import longctx_done


# --------------------------------------------------------------------------- wait_ready

class _Clock:
    """time.monotonic / time.sleep stand-ins: sleeping advances the clock, nothing really waits."""
    def __init__(self):
        self.t, self.slept = 1000.0, []

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


class _Session:
    def __init__(self, answers):
        self.answers, self.urls = list(answers), []

    def get(self, url, timeout=None):
        self.urls.append(url)
        a = self.answers.pop(0) if self.answers else self.answers_last
        if isinstance(a, Exception):
            raise a
        return types.SimpleNamespace(status_code=a)


def _cfg(wait=600, backend="llama-swap"):
    return types.SimpleNamespace(server_wait=wait, backend=backend, base_url="http://srv:8000",
                                 models_url="http://srv:8000/v1/models")


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()
    monkeypatch.setattr(client.time, "monotonic", c.monotonic)
    monkeypatch.setattr(client.time, "sleep", c.sleep)
    return c


def test_wait_ready_returns_when_the_server_is_back(clock, capsys):
    s = _Session([requests.ConnectionError("refused"), 502, 503, 200])
    assert client.wait_ready(_cfg(), s) is True
    assert len(s.urls) == 4 and set(s.urls) == {"http://srv:8000/v1/models"}
    out = capsys.readouterr().out
    assert out.count("[wait]") == 1 and "answering again" in out            # said once, then the all-clear
    assert all(0.2 <= x <= 5.0 for x in clock.slept)


def test_wait_ready_gives_up_at_the_deadline(clock):
    s = _Session([])
    s.answers_last = requests.ConnectionError("refused")
    assert client.wait_ready(_cfg(wait=12), s) is False
    assert clock.t >= 1012.0 and sum(clock.slept) <= 12.0 + 1e-9           # never sleeps past SERVER_WAIT_SECONDS


def test_wait_ready_disabled_or_immediate(clock, capsys):
    s = _Session([200])
    assert client.wait_ready(_cfg(wait=0), s) is False and s.urls == []    # SERVER_WAIT_SECONDS=0: do not wait
    assert client.wait_ready(_cfg(), s) is True and clock.slept == []      # up already: no wait, no message
    assert capsys.readouterr().out == ""
    s = _Session([503, 200])
    assert client.wait_ready(_cfg(), s, quiet=True) is True and capsys.readouterr().out == ""
    assert client.wait_ready(_cfg(), _Session([404]), deadline_s=5) is True   # any answer below 500 is "up"


def test_wait_ready_uses_the_secondary_server_url(clock):
    s = _Session([200])
    assert client.wait_ready(_cfg(backend="strata"), s) is True
    assert s.urls == ["http://srv:8000/v1/models"]


# --------------------------------------------------------------------------- longctx_done (--resume)

def _lc_cfg(lengths=(32768, 65536, 131072)):
    return types.SimpleNamespace(longctx_lengths=lengths)


def test_longctx_done_needs_every_length_that_fits():
    r = {"longctx_32k_pct": 100.0, "longctx_64k_pct": 87.5}
    assert longctx_done(_lc_cfg(), r, 92160) is True             # 128k does not fit 90k: not needed
    assert longctx_done(_lc_cfg(), r, 131072) is False           # 128k fits and has no result: run it again
    assert longctx_done(_lc_cfg(), dict(r, longctx_128k_pct=0.0), 131072) is True   # 0% is a result
    assert longctx_done(_lc_cfg(), {"longctx_32k_pct": 100.0}, 92160) is False      # 64k missing
    assert longctx_done(_lc_cfg(), r, None) is False             # unknown context: every length is needed
    assert longctx_done(_lc_cfg(()), r, 131072) is False         # no lengths configured: nothing to keep
    assert longctx_done(_lc_cfg((65536, 92160)), {"longctx_64k_pct": 100.0, "longctx_90k_pct": 75.0}, 92160) is True


# --------------------------------------------------------------------------- Docker isolation flags

def _flag_values(cmd, flag):
    return [cmd[i + 1] for i, a in enumerate(cmd) if a == flag]


def test_docker_command_isolation_flags():
    cfg = types.SimpleNamespace(eval_code_mem_mb=2048, eval_code_docker_image="python:3.11-slim")
    cmd = sandbox._docker_cmd(cfg, "llmbench-abc", "/tmp/work")
    assert cmd[:3] == ["docker", "run", "-i"]
    assert _flag_values(cmd, "--network") == ["none"]
    assert "--read-only" in cmd and "--init" in cmd
    assert _flag_values(cmd, "--cap-drop") == ["ALL"]
    assert _flag_values(cmd, "--security-opt") == ["no-new-privileges"]
    assert _flag_values(cmd, "--user") == ["65534:65534"]
    assert _flag_values(cmd, "--memory") == _flag_values(cmd, "--memory-swap") == ["2048m"]   # no swap on top
    assert _flag_values(cmd, "--cpus") == ["1"] and _flag_values(cmd, "--pids-limit") == ["256"]
    assert set(_flag_values(cmd, "--ulimit")) == {"nofile=256:256", "core=0"}
    assert _flag_values(cmd, "--tmpfs") == ["/tmp:rw,noexec,nosuid,size=256m"]
    assert _flag_values(cmd, "-v") == ["/tmp/work:/work:ro"]                # the program cannot write its folder
    assert _flag_values(cmd, "--label") == [f"{sandbox.LABEL}=1"]           # cleanup_orphans() finds leftovers
    assert cmd[-4:] == ["python:3.11-slim", "python", "-I", "runner.py"]
    for bad in ("--privileged", "--network=host", "-p", "--publish", "--pid", "--ipc", "--cap-add", "--rm",
                "--device", "--userns", "--volumes-from"):
        assert bad not in cmd, bad
    assert not any(a.startswith(("--network=", "--cap-add", "--privileged")) for a in cmd)


def test_docker_memory_has_a_floor():
    cfg = types.SimpleNamespace(eval_code_mem_mb=64, eval_code_docker_image="img")
    assert _flag_values(sandbox._docker_cmd(cfg, "n", "/w"), "--memory") == ["256m"]
