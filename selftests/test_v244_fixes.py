"""Tests for v2.4.4 (review of runs 20261202_123323 / 20261203_110549):
  - F1: a long-prompt speed test that was due but FAILED counts 0 in the Agent score's speed factor (it used to be left
        out, so a timeout scored better than a finished test: Ornith 86.75 -> 92.59 on real numbers).
  - F2: LiveCodeBench grader 2.1.2: an integer expected value is compared exactly; real floats keep 1e-5 (3763 passes).
        Cached 2.1.1 passes with complete code are re-graded locally, cut-off passes carried over and tagged.
  - F3: a record with an API error in any attempt, or a sandbox / grader failure, is never cached and counts as an API
        error (re-asked once like an outage). Same rule on the LCB re-grade path.
  - F4: private LCB tests that cannot be read fail the item (not graded, not cached); tests used are recorded.
  - Nit: the truncation cause comes from the attempt that was cut off, not a retry that ended in an error.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from llmbench.common import BenchError
from llmbench.config import load_config
from llmbench.evals import cache as cache_mod
from llmbench.evals import grading
from llmbench.evals.cache import (ResultCache, budget_free_key, cacheable, grader_version, infra_failure,
                                  lcb_prior_action, question_key, reask_worthy)
from llmbench.evals.runner import DatasetRun
from llmbench.reload import rows_from_json
from llmbench.reporting.json_out import _model_entry
from llmbench.scoring import blank, finalize, speed_factor
from llmbench.speed import failed_long_prompt_tests

# --------------------------------------------------------------------------- helpers

# Ornith-1.5-35B-A3B Q4_K_M as measured in run 20261203_110549 (score 86.75, rank 4)
ORNITH = dict(tech_tps=74.57202535448863, logic_tps=75.77070115534376, avg_tps=75.1713632549162,
              prefill_tps=1185.229204839961, prefill_64k_tps=1211.419617770583, prefill_128k_tps=1017.6457636588077,
              prefill_depth_tps=1043.0865387812096, prefill_depth_tokens=62719, agent_ttft_s=18.135858,
              eval_avg_sec=38.559999999999995)
ORNITH_QUALITY = 99.67136150234742


def _score(cfg, r):
    return ORNITH_QUALITY * (1 - cfg.agent_speed_weight + cfg.agent_speed_weight * speed_factor(r, cfg))


class _Transport:
    """Scripted chat replies (dict) or failures (exception), in order."""
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    async def chat(self, payload, timeout):
        self.calls += 1
        s = self.script.pop(0)
        if isinstance(s, Exception):
            raise s
        return s


def _run(cfg, tmp_path, key, items, transport, cache=None):
    cfg.eval_stream = False
    cache = cache or ResultCache(tmp_path / "cache")
    me = types.SimpleNamespace(cfg=cfg, transport=transport, pool=ThreadPoolExecutor(max_workers=1), model="m.gguf",
                               r={"model": "m.gguf"}, sink=lambda rec: None, cache=cache, sanity=None, refresh=False,
                               ctx=131072, props={}, fp="fp244", slots=4, kv_unified=True, think_tags=True,
                               upstream="http://127.0.0.1:8000")
    dr = DatasetRun(me, key, items, stage="quick", inflight=1)
    recs, _ = asyncio.run(dr.run())
    return dr, recs, cache


def _stored(tmp_path):
    return [json.loads(line)["rec"] for f in (tmp_path / "cache").glob("*.jsonl")
            for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]


def _reply(text, finish="stop", tokens=20):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish}], "usage": {"completion_tokens": tokens}}


def _runner_verdict(tmp_path, program, mode, tests):
    """Run sandbox_runner.py directly (as the sandbox does) on `program` -> result dict."""
    runner_py = os.path.join(os.path.dirname(cache_mod.__file__), "sandbox_runner.py")
    (tmp_path / "prog.py").write_text(program, encoding="utf-8")
    spec = {"mode": mode, "timeout": 5.0, "tests": tests}
    p = subprocess.run([sys.executable, "-I", runner_py], cwd=tmp_path, input=("N244\n" + json.dumps(spec)).encode(),
                       capture_output=True, check=True)
    return json.loads(p.stdout.decode().split("@@RESULT@@N244:", 1)[1])


# --------------------------------------------------------------------------- F1: failed speed tests

def test_ornith_failed_prompt_tests_no_longer_raise_the_score():
    cfg = load_config()
    measured = blank("Ornith-1.5-35B-A3B-Q4_K_M.gguf")
    measured.update(ORNITH)
    assert _score(cfg, measured) == pytest.approx(86.75, abs=0.01)          # as in the real run

    # v2.4.3 behaviour, kept for tests switched off for the whole run: both prompt tests absent -> re-weighted
    switched_off = dict(measured, prefill_depth_tps=None, prefill_depth_tokens=None, agent_ttft_s=None)
    assert _score(cfg, switched_off) == pytest.approx(92.59, abs=0.01)

    # The same tests attempted and FAILED (timeout / HTTP error): 0 credit, never above the measured score
    failed = dict(switched_off, speed_failed=["prefill_depth", "agent_ttft"])
    assert _score(cfg, failed) < _score(cfg, measured)
    assert _score(cfg, failed) == pytest.approx(ORNITH_QUALITY * (0.7 + 0.3 * (0.3 * (1 / (1 + 38.56 / 60))
                                                                              + 0.2 * __import__("math").log(75.1713632549162)
                                                                              / __import__("math").log(200))), abs=0.01)
    only_depth = dict(measured, prefill_depth_tps=None, speed_failed=["prefill_depth"])
    assert _score(cfg, only_depth) < _score(cfg, measured)


def test_failed_tests_never_climb_the_ranking():
    """End to end through finalize(): a model whose prompt tests failed must not pass a model that finished them."""
    cfg = load_config()

    def row(name, **kw):
        r = blank(name)
        r.update(ORNITH, vram_gb=12.0, vram_total_gb=16.0, ctx_size=131072, eval_avg_sec=None, **kw)
        return r
    fast = row("Fast-9B-Q4_K_M.gguf", agent_ttft_s=12.0, prefill_depth_tps=1400.0)
    broken = row("Broken-9B-Q4_K_M.gguf", agent_ttft_s=None, prefill_depth_tps=None, prefill_depth_tokens=None,
                 speed_failed=["prefill_depth", "agent_ttft"])
    finalize([fast, broken], cfg)
    assert broken["score_agent"] < fast["score_agent"]


def test_failed_long_prompt_tests_lists_only_due_tests():
    cfg = load_config()
    cfg.prefill_ctx_tests, cfg.defer_prefill = (8192, 65536, 131072), ()
    cfg.prefill_depth, cfg.prefill_depth_auto, cfg.agent_prompt_tokens = 65536, True, 20000
    r = {"ctx_size": 92160, "prefill_8k_tps": 3000.0, "prefill_64k_tps": None, "prefill_depth_tps": None,
         "agent_ttft_s": 9.0}
    # 128k does not fit 92160: not a failure; 64k and the depth test were due and have no result
    assert failed_long_prompt_tests(cfg, r) == ["prefill_64k", "prefill_depth"]
    cfg.prefill_depth, cfg.agent_prompt_tokens = 0, 0                       # switched off for the run
    assert failed_long_prompt_tests(cfg, dict(r, agent_ttft_s=None)) == ["prefill_64k"]
    cfg.defer_prefill = (65536,)                                            # measured later by the long-ctx test
    assert failed_long_prompt_tests(cfg, r) == []


def test_fallback_prefill_counts_zero_when_a_longer_length_failed():
    cfg = load_config()
    r = blank("X-9B-Q4_K_M.gguf")
    r.update(avg_tps=80.0, eval_avg_sec=30.0, prefill_64k_tps=1500.0)       # depth / TTFT off for the run
    ok = speed_factor(r, cfg)
    r["speed_failed"] = ["prefill_128k"]                                    # the longer, slower length failed
    assert speed_factor(r, cfg) < ok
    r["speed_failed"] = ["prefill_8k"]                                      # a shorter length failing changes nothing
    assert speed_factor(r, cfg) == pytest.approx(ok)


def test_speed_failed_round_trips_through_the_json():
    r = blank("X-9B-Q4_K_M.gguf")
    r["speed_failed"] = ["agent_ttft"]
    entry = _model_entry(r)
    assert entry["context"]["speed_failed"] == ["agent_ttft"]
    assert rows_from_json({"models": [entry]})[0]["speed_failed"] == ["agent_ttft"]


# --------------------------------------------------------------------------- F2: integers exact

@pytest.mark.parametrize("out,exp,ok", [
    ("1000005.0", "1000000", False),                    # an integer answer is exact
    ("1000000.0", "1000000", True),                     # the same value written as a float is still right
    ("1.2345678901234568e+17", "123456789012345678", False),   # a float that lost precision is not the integer
    ("1000000", "1000000", True),
    ("1.1666666666666667", "1.16667", True),            # real floats keep 1e-5 relative (3763)
    ("1.1667", "1.16667", False),
])
def test_stdin_numbers(tmp_path, out, exp, ok):
    res = _runner_verdict(tmp_path, f"print({out!r})\n", "stdin", [{"input": "", "output": exp + "\n"}])
    assert res["ok"] is ok


@pytest.mark.parametrize("value,exp,ok", [
    ("1000009", "1000000", False),                      # was a pass at 1e-5 relative (and 1e-6 before v2.4.3)
    ("1000005.0", "1000000", False),
    ("1000000.0", "1000000", True),
    ("7 / 6", "1.16667", True),                         # 3763 still passes
    ("[1, 2, 1000009]", "[1, 2, 1000000]", False),      # nested integers too
])
def test_call_numbers(tmp_path, value, exp, ok):
    res = _runner_verdict(tmp_path, f"import json\nprint(json.dumps({value}))\n", "call",
                          [{"input": "", "output": exp}])
    assert res["ok"] is ok


def test_lcb_grader_212_and_prior_actions():
    assert grader_version("livecodebench") == "2.1.2"
    assert grader_version("mmlu_pro") == grader_version("humaneval") == "2.1.0"     # other datasets keep their cache
    code = "```python\nclass Solution:\n    def f(self):\n        return 1\n```"
    cut = "```python\nclass Solution:\n    def f(self):\n        return"
    assert lcb_prior_action({"correct": True, "response": code}, "2.1.1") == ("regrade", code)
    assert lcb_prior_action({"correct": True, "response": cut, "code": "x = 1"}, "2.1.1") == ("regrade", "x = 1")
    act, note = lcb_prior_action({"correct": True, "response": cut}, "2.1.1")
    assert act == "carry_cut" and "pass not re-graded" in note
    # a response at the 4,000-char storage cap may be cut even when its fences balance (BigBang 3196 in 20261203)
    at_cap = ("```python\nx = 1\n```\n" + "y" * 4000)[:4000]
    assert lcb_prior_action({"correct": True, "response": at_cap}, "2.1.1")[0] == "carry_cut"
    assert lcb_prior_action({"correct": False, "reason": "wrong answer on test 0", "response": code}, "2.1.1")[0] == "carry"
    assert lcb_prior_action({"correct": False, "reason": "wrong answer on test 0", "response": code}, "2.1.0")[0] == "regrade"
    assert lcb_prior_action({"correct": False, "reason": "runtime error on test 0"}, "2.1.0")[0] == "carry"
    assert lcb_prior_action({"api_error": True}, "2.1.1")[0] == "reask"


def _lcb_item(qid, tests):
    return {"id": qid, "prompt": "p", "mode": "call", "func": "f", "tests": tests}


def _old_rec(qid, response, correct=True, reason=""):
    return {"model": "m.gguf", "dataset": "livecodebench", "id": qid, "correct": correct, "na": False, "reason": reason,
            "finish": "stop", "flag": "", "api_error": False, "trunc": False, "degraded": False, "capped": False,
            "tokens": 100, "think_tokens": 10, "seconds": 2.0, "grade_s": 0.1,
            "attempts": [{"mode": "think", "end": "stop", "tokens": 100}], "response": response}


def _store_old(cfg, tmp_path, items_recs, grader="2.1.1"):
    cfg.eval_stream = False                                         # the same request settings _run() uses
    rc = ResultCache(tmp_path / "cache")
    probe = DatasetRun(types.SimpleNamespace(cfg=cfg, model="m.gguf", r={"model": "m.gguf"}, ctx=131072, slots=4,
                                             kv_unified=True, think_tags=True, props={}),
                       "livecodebench", [], stage="quick", inflight=1)
    for it, rec in items_recs:
        payload = probe._payload(it)
        rc.store("m.gguf", "fp244", question_key(cfg, "livecodebench", it, payload, probe.budget, grader=grader), rec,
                 budget_free_key(cfg, "livecodebench", it, payload, grader=grader))
    return rc


def test_cached_211_passes_are_regraded_or_carried_without_asking(tmp_path):
    cfg = load_config()
    cfg.eval_sandbox_resolved = "subprocess"
    near = _lcb_item("near", [{"input": "", "output": "1000000"}])
    floaty = _lcb_item("3763", [{"input": "", "output": "1.16667"}])
    cut = _lcb_item("cut", [{"input": "", "output": "1"}])
    body = lambda expr: f"```python\nclass Solution:\n    def f(self):\n        return {expr}\n```"
    rc = _store_old(cfg, tmp_path, [(near, _old_rec("near", body("1000009"))),
                                    (floaty, _old_rec("3763", body("7 / 6"))),
                                    (cut, _old_rec("cut", "```python\nclass Solution:\n    def f(self):\n        ret"))])
    t = _Transport([])
    dr, recs, _ = _run(cfg, tmp_path, "livecodebench", [near, floaty, cut], t, cache=rc)
    by = {r["id"]: r for r in recs}
    assert t.calls == 0                                             # no model was asked
    assert by["near"]["correct"] is False and by["near"]["reason"].startswith("wrong answer")
    assert by["near"]["regraded_from"] == "2.1.1" and by["near"]["tests_n"] == 1
    assert by["3763"]["correct"] is True
    assert by["cut"]["correct"] is True and "pass not re-graded" in by["cut"]["regrade_note"]
    assert dr._regraded == 2
    for it in (near, floaty, cut):                                  # next run: direct hits under 2.1.2
        assert rc.lookup("m.gguf", "fp244", question_key(cfg, "livecodebench", it, dr._payload(it), dr.budget))


def test_regrade_infra_failure_is_an_api_error_and_not_stored(tmp_path, monkeypatch):
    cfg = load_config()
    item = _lcb_item("q1", [{"input": "", "output": "1"}])
    rc = _store_old(cfg, tmp_path, [(item, _old_rec("q1", "```python\nclass Solution:\n    def f(self):\n        return 1\n```"))])
    monkeypatch.setattr("llmbench.evals.runner.grade_item",
                        lambda *a, **k: (False, None, "sandbox error: docker: no space left on device"))
    dr, recs, _ = _run(cfg, tmp_path, "livecodebench", [item], _Transport([]), cache=rc)
    assert recs[0]["api_error"] is True and recs[0]["correct"] is False
    assert dr.tally.errors == 1
    assert rc.lookup("m.gguf", "fp244", question_key(cfg, "livecodebench", item, dr._payload(item), dr.budget)) is None


# --------------------------------------------------------------------------- F3: failures are never cached answers

def test_retry_outage_after_a_cut_off_is_an_api_error(tmp_path):
    cfg = load_config()
    cut = _reply("Let me think step by step... 12 + 30 =", finish="length", tokens=9000)
    dr, recs, _ = _run(cfg, tmp_path, "gsm8k", [{"id": "gsm8k-1", "prompt": "12+30?", "gold": "42"}],
                       _Transport([cut, BenchError("connection error: server disconnected")]))
    r = recs[0]
    assert r["api_error"] is True and r["reason"].startswith("api error: connection error")
    assert [a["end"] for a in r["attempts"]] == ["length", "error"]
    assert _stored(tmp_path) == []
    assert dr.tally.trunc == 0 and dr.tally.trunc_nt == 0          # nit: no NO_THINK_MAX_TOKENS warning


def test_sandbox_failure_is_an_api_error_and_not_stored(tmp_path, monkeypatch):
    cfg = load_config()
    monkeypatch.setattr(grading, "run_in_sandbox", lambda *a, **k: (False, "sandbox error: no space left on device"))
    row = {"task_id": "HumanEval/0", "entry_point": "add", "prompt": "def add(a, b):\n",
           "test": "def check(c): assert c(1, 1) == 2\n"}
    dr, recs, _ = _run(cfg, tmp_path, "humaneval", [{"id": "HumanEval/0", "prompt": "add", "row": row}],
                       _Transport([_reply("```python\ndef add(a, b):\n    return a + b\n```")]))
    assert recs[0]["api_error"] is True and recs[0]["reason"].startswith("sandbox error")
    assert dr.tally.errors == 1 and _stored(tmp_path) == []


@pytest.mark.parametrize("reason,infra,reask", [
    ("sandbox error: no output", True, True), ("sandbox timeout", True, True),
    ("grader error: ValueError: x", True, True), ("test load error: private tests could not be read", True, False),
    ("wrong answer on test 0", False, False), ("timeout on test 3", False, False), ("AssertionError", False, False),
])
def test_infra_reasons(reason, infra, reask):
    assert infra_failure(reason) is infra and reask_worthy(reason) is reask


def test_store_and_lookup_skip_records_with_a_failed_attempt(tmp_path):
    rc = ResultCache(tmp_path / "c")
    bad = {"correct": False, "api_error": False, "reason": "", "attempts": [{"end": "length"}, {"end": "error"}]}
    assert not cacheable(bad)
    rc.store("m", "fp", "k1", bad)
    assert not (tmp_path / "c").exists()
    # a record written by an older version is not served either
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "m__fp.jsonl").write_text(json.dumps({"qkey": "k2", "rec": {"correct": False,
                                                 "reason": "sandbox error: x", "attempts": []}}) + "\n")
    assert ResultCache(tmp_path / "c").lookup("m", "fp", "k2") is None


# --------------------------------------------------------------------------- F4: private tests

class _BadDS:
    def select_columns(self, cols):
        raise OSError("read failed")


def test_unreadable_private_tests_fail_the_item():
    cfg = load_config()
    item = {"tests": None, "row": {"public_test_cases": '[{"input": "1\\n", "output": "1\\n"}]'}, "ds": _BadDS(),
            "idx": 0, "id": "x", "mode": "stdin"}
    ok, pred, why = grading.grade_item(cfg, "livecodebench", item, "```python\nprint(1)\n```", "stop")
    assert ok is False and why.startswith("test load error") and item["tests"] is None
    with pytest.raises(grading.TestLoadError):
        grading._decode_lcb_private("not json, not base64 !!")
    assert grading._decode_lcb_private("") == []                   # a problem without private tests is fine


def test_unreadable_private_tests_are_not_cached_or_reasked(tmp_path, monkeypatch):
    cfg = load_config()
    cfg.eval_sandbox_resolved = "subprocess"
    item = {"id": "x", "prompt": "p", "tests": None, "row": {"public_test_cases": '[{"input": "1\\n", "output": "1\\n"}]'},
            "ds": _BadDS(), "idx": 0, "mode": "stdin", "func": None}
    dr, recs, _ = _run(cfg, tmp_path, "livecodebench", [item], _Transport([_reply("```python\nprint(1)\n```")]))
    assert recs[0]["api_error"] is True and _stored(tmp_path) == []
    assert not reask_worthy(recs[0]["reason"])


def test_tests_used_are_recorded(tmp_path):
    cfg = load_config()
    cfg.eval_sandbox_resolved = "subprocess"
    item = {"id": "y", "prompt": "p", "tests": None, "ds": None, "idx": 0, "mode": "stdin", "func": None,
            "row": {"public_test_cases": '[{"input": "1\\n", "output": "1\\n"}, {"input": "2\\n", "output": "2\\n"}]'}}

    class _EmptyPrivate:
        def select_columns(self, cols):
            return [{"private_test_cases": ""}]
    item["ds"] = _EmptyPrivate()
    _, recs, _ = _run(cfg, tmp_path, "livecodebench", [item],
                      _Transport([_reply("```python\nprint(input())\n```")]))
    assert recs[0]["correct"] is True and recs[0]["tests_n"] == 2
    assert _stored(tmp_path)[0]["tests_n"] == 2


# --------------------------------------------------------------------------- nit: truncation cause

def test_trunc_cause_uses_the_attempt_that_was_cut_off():
    cfg = load_config()
    dr = DatasetRun(types.SimpleNamespace(cfg=cfg, model="m", r={"model": "m"}, ctx=131072, slots=4, kv_unified=True,
                                          think_tags=True, props={}), "gsm8k", [], stage="quick", inflight=1)
    rec = {"max_tokens": 9000, "prompt_tokens": 100, "thinking_fallback_used": True,
           "attempts": [{"mode": "think", "end": "length", "tokens": 9000}, {"mode": "no-think", "end": "error"}]}
    assert dr._trunc_cause(rec) == "max_tokens"
    rec["attempts"][1] = {"mode": "no-think", "end": "length", "tokens": 8192}
    assert dr._trunc_cause(rec) == "no_think"


# --------------------------------------------------------------------------- F3 follow-up: who failed, model or machine

from llmbench.evals import sandbox as sandbox_mod  # noqa: E402

DAEMON_DOWN = ("failed to connect to the docker API at unix:///var/run/docker.sock; check if the path is correct and if "
               "the daemon is running: dial unix /var/run/docker.sock: connect: no such file or directory")


@pytest.mark.parametrize("rc,stderr,docker,oom,reason,infra", [
    (137, "", True, True, "memory limit exceeded", False),                           # kernel OOM kill: the program's
    (137, "", True, False, "program killed the sandbox runner (exit 137)", False),   # it killed its own runner
    (-9, "", False, False, "program killed the sandbox runner (exit -9)", False),    # same, subprocess sandbox
    (1, "Traceback ...\nFileNotFoundError: out", True, False, "no result from the sandbox runner", False),
    (1, DAEMON_DOWN, True, False, "sandbox error: failed to connect to the docker API", True),   # docker CLI >= 25
    (1, "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?", True,
     False, "sandbox error: Cannot connect", True),                                 # older docker CLI
    (125, "docker: Error response from daemon: failed to create task", True, False, "sandbox error:", True),
    (125, "Unable to find image 'x:1' locally", True, False, "sandbox error:", True),
    (1, "OSError: [Errno 28] No space left on device", False, False, "sandbox error:", True),
])
def test_no_result_is_blamed_on_the_right_side(rc, stderr, docker, oom, reason, infra):
    ok, why = sandbox_mod.classify_no_result(rc, stderr, docker, oom)
    assert ok is False and why.startswith(reason)
    assert infra_failure(why) is infra and reask_worthy(why) is infra


class _FakeProc:
    def __init__(self, rc, stderr):
        self.returncode, self._err, self.pid = rc, stderr.encode(), 999999

    def communicate(self, input=None, timeout=None):
        return b"", self._err


def _fake_docker(monkeypatch, rc, stderr, oom):
    calls = []

    def fake_run(cmd, *a, **k):
        calls.append(cmd[:2])
        return types.SimpleNamespace(returncode=0, stdout="true\n" if oom else "false\n", stderr="")
    monkeypatch.setattr(sandbox_mod.subprocess, "Popen", lambda *a, **k: _FakeProc(rc, stderr))
    monkeypatch.setattr(sandbox_mod.subprocess, "run", fake_run)
    return calls


def test_oom_killed_program_is_a_wrong_answer(monkeypatch):
    cfg = types.SimpleNamespace(eval_sandbox_resolved="docker", eval_code_mem_mb=2048,
                                eval_code_docker_image="python:3.11-slim")
    calls = _fake_docker(monkeypatch, 137, "", oom=True)
    assert sandbox_mod.run_in_sandbox(cfg, "x = 1\n", "script", [], 5) == (False, "memory limit exceeded")
    assert ["docker", "inspect"] in calls and ["docker", "rm"] in calls          # inspected, then removed
    assert "--rm" not in sandbox_mod._docker_cmd(cfg, "n", "/tmp")               # else State.OOMKilled is gone


def test_daemon_failure_is_infrastructure(monkeypatch):
    cfg = types.SimpleNamespace(eval_sandbox_resolved="docker", eval_code_mem_mb=2048,
                                eval_code_docker_image="python:3.11-slim")
    _fake_docker(monkeypatch, 1, DAEMON_DOWN, oom=False)
    ok, why = sandbox_mod.run_in_sandbox(cfg, "x = 1\n", "script", [], 5)
    assert ok is False and why.startswith("sandbox error") and reask_worthy(why)


def _he_items(n):
    row = {"task_id": "HE", "entry_point": "f", "prompt": "def f():\n", "test": "def check(c): assert c() == 1\n"}
    return [{"id": f"HumanEval/{i}", "prompt": "f", "row": dict(row, task_id=f"HumanEval/{i}")} for i in range(n)]


def test_memory_failures_are_cached_and_never_count_as_consecutive_errors(tmp_path, monkeypatch):
    cfg = load_config()
    cfg.eval_max_consec_errors = 2
    monkeypatch.setattr(grading, "run_in_sandbox", lambda *a, **k: (False, "memory limit exceeded"))
    answer = _reply("```python\ndef f():\n    return [0] * 10 ** 12\n```")
    dr, recs, _ = _run(cfg, tmp_path, "humaneval", _he_items(4), _Transport([answer] * 4))
    assert len(recs) == 4 and not dr._aborted                                   # 4 in a row did not stop the dataset
    assert all(r["api_error"] is False and r["correct"] is False for r in recs)
    assert dr.tally.errors == 0 and dr.tally.consec == 0
    assert len(_stored(tmp_path)) == 4                                          # wrong answers, cached as before


def test_daemon_failures_are_api_errors_and_not_cached(tmp_path, monkeypatch):
    cfg = load_config()
    monkeypatch.setattr(grading, "run_in_sandbox", lambda *a, **k: (False, f"sandbox error: {DAEMON_DOWN[:80]}"))
    answer = _reply("```python\ndef f():\n    return 1\n```")
    dr, recs, _ = _run(cfg, tmp_path, "humaneval", _he_items(2), _Transport([answer] * 2))
    assert all(r["api_error"] is True for r in recs) and dr.tally.errors == 2
    assert _stored(tmp_path) == []
