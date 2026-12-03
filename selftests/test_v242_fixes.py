"""Tests for v2.4.2 post-run fixes (run 20261202_123323):
  - Fix 1: No-Thinking retries report NO_THINK_BUDGET (not self.budget) in _why/_verdict and separate summary lines.
  - Fix 2: Truncation warnings name the actual limit (NO_THINK_MAX_TOKENS / dynamic max_tokens / context);
           kv_unified inferred from /props when total_slots > 1.
  - Fix 3: LiveCodeBench 1e-5 float tolerance, lcb_exclude skip list before sampling, per-dataset grader version,
           and local re-grading of cached responses on grader-only changes.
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

from llmbench.config import load_config
from llmbench.evals import cache as cache_mod
from llmbench.evals import datasets as ds_mod
from llmbench.evals.cache import (GRADER_VERSION, ResultCache, budget_free_key, grader_version, lcb_210_to_211_action,
                                  model_fingerprint, question_key, response_key)
from llmbench.evals.lcb_exclude import LCB_EXCLUDE, lcb_exclude_reason
from llmbench.evals.runner import DatasetRun, ModelEval, Reply, inflight_cap
from llmbench.evals.streaming import FAIL_THINK_CAP
from llmbench.modelinfo import infer_kv_unified


def _cfg(monkeypatch, tmp_path):
    monkeypatch.setenv("ENV_FILE", str(tmp_path / "empty.env"))
    cfg = load_config()
    cfg.eval_cache_dir = tmp_path / "tests"
    cfg.eval_result_cache_dir = tmp_path / "cache"
    cfg.eval_code_sandbox = "subprocess"
    return cfg


def _dummy_run(cfg, ctx=131072, kv_unified=True, key="livecodebench"):
    me = types.SimpleNamespace(
        cfg=cfg, transport=None, pool=ThreadPoolExecutor(max_workers=1),
        model="test-model.gguf", r={"model": "test-model.gguf"}, sink=lambda rec: None,
        cache=None, sanity=None, refresh=False, ctx=ctx, props={}, fp="fp123",
        slots=4, kv_unified=kv_unified, think_tags=True, upstream="http://127.0.0.1:8000",
    )
    items = [{"id": "q1", "prompt": "solve", "mode": "call", "func": "f", "tests": []}]
    return DatasetRun(me, key, items, stage="quick", inflight=1)


# --- Fix 1: No-Thinking cap reporting -----------------------------------------------------------------------

def test_no_think_cap_verdict_uses_no_think_budget(monkeypatch, tmp_path):
    cfg = _cfg(monkeypatch, tmp_path)
    cfg.eval_think_budget = 32768
    cfg.no_think_budget = 1024
    dr = _dummy_run(cfg)
    reply = Reply(text="", finish=None, tokens=1025, think_tokens=1025, abort="budget")
    v = asyncio.run(dr._verdict({"id": "3292"}, reply, salvaged=False, mode="no-think", cap=1024))
    assert v["flag"] == FAIL_THINK_CAP
    assert "budget 1,024" in v["reason"]
    assert "32,768" not in v["reason"]
    assert "ignores enable_thinking=false" in v["reason"]


def test_report_stopped_separates_think_and_no_think_caps(monkeypatch, tmp_path, capsys):
    cfg = _cfg(monkeypatch, tmp_path)
    cfg.eval_think_budget = 32768
    cfg.no_think_budget = 1024
    dr = _dummy_run(cfg)
    # One think-mode cap (recovered by no-think retry)
    dr._account({
        "correct": True, "capped": True, "flag": "",
        "attempts": [{"mode": "think", "end": "budget"}, {"mode": "no-think", "end": "stop"}],
    })
    # Two no-think caps after attempt-1 timeout (both counted as wrong)
    for _ in range(2):
        dr._account({
            "correct": False, "capped": True, "flag": FAIL_THINK_CAP,
            "thinking_fallback_used": True, "fallback_why": "timeout",
            "attempts": [{"mode": "think", "end": "timeout"}, {"mode": "no-think", "end": "budget"}],
        })
    dr._report_stopped()
    out = capsys.readouterr().out
    assert "1 question(s) used more than the thinking budget of 32,768 tokens (1 recovered, 0 counted as wrong)" in out
    assert "2 question(s) used more than the no-think budget of 1,024 tokens" in out
    assert "model ignores enable_thinking=false" in out


# --- Fix 2a: Truncation warning names the actual limit ------------------------------------------------------

def test_truncation_warning_names_no_think_max_tokens(monkeypatch, tmp_path, capsys):
    cfg = _cfg(monkeypatch, tmp_path)
    cfg.no_think_max_tokens = 8192
    dr = _dummy_run(cfg, ctx=131072)
    for _ in range(4):
        dr._account({
            "correct": False, "trunc": True, "max_tokens": 36864, "prompt_tokens": 900, "tokens": 8192,
            "thinking_fallback_used": True, "fallback_why": "timeout",
            "attempts": [{"mode": "think", "end": "timeout", "tokens": 20000},
                         {"mode": "no-think", "end": "length", "tokens": 8192}],
        })
    dr._report_warnings()
    out = capsys.readouterr().out
    assert "NO_THINK_MAX_TOKENS (8,192)" in out
    assert "context size (-c)" not in out


def test_truncation_warning_names_dynamic_max_tokens(monkeypatch, tmp_path, capsys):
    cfg = _cfg(monkeypatch, tmp_path)
    dr = _dummy_run(cfg, ctx=131072)
    for _ in range(4):
        dr._account({
            "correct": False, "trunc": True, "max_tokens": 4096, "prompt_tokens": 500, "tokens": 4096,
            "attempts": [{"mode": "think", "end": "length", "tokens": 4096}],
        })
    dr._report_warnings()
    out = capsys.readouterr().out
    assert "dynamic max_tokens limit" in out
    assert "context size (-c)" not in out


def test_truncation_warning_names_context_when_context_full(monkeypatch, tmp_path, capsys):
    cfg = _cfg(monkeypatch, tmp_path)
    dr = _dummy_run(cfg, ctx=8192)
    for _ in range(4):
        dr._account({
            "correct": False, "trunc": True, "max_tokens": 8192, "prompt_tokens": 4100, "tokens": 4092,
            "attempts": [{"mode": "think", "end": "length", "tokens": 4092}],
        })
    dr._report_warnings()
    out = capsys.readouterr().out
    assert "context size (-c)" in out


# --- Fix 2b: kv_unified from /props -------------------------------------------------------------------------

def test_infer_kv_unified_from_props():
    shared = {"total_slots": 4, "default_generation_settings": {"n_ctx": 131072}}
    split = {"total_slots": 4, "default_generation_settings": {"n_ctx": 32768}}
    assert infer_kv_unified(shared, configured_ctx=131072, argv_kv_unified=None, argv_parallel=None) is True
    assert infer_kv_unified(split, configured_ctx=131072, argv_kv_unified=None, argv_parallel=None) is False
    # /props wins even if argv had -np 4 without -kvu when server actually shares the pool
    assert infer_kv_unified(shared, configured_ctx=131072, argv_kv_unified=None, argv_parallel=4) is True
    # Fallback to argv when /props is unavailable
    assert infer_kv_unified({}, configured_ctx=131072, argv_kv_unified=True, argv_parallel=4) is True
    assert infer_kv_unified({}, configured_ctx=131072, argv_kv_unified=None, argv_parallel=4) is False
    assert infer_kv_unified({}, configured_ctx=131072, argv_kv_unified=None, argv_parallel=None) is None


def test_inflight_cap_no_spurious_message_and_same_arithmetic(monkeypatch, tmp_path):
    cfg = _cfg(monkeypatch, tmp_path)
    cfg.eval_concurrency = 4
    cfg.eval_think_budget = -1
    me = types.SimpleNamespace(slots=4, ctx=131072, kv_unified=True)
    items = [{"id": f"q{i}", "prompt": "x" * 1600} for i in range(4)]
    n, why = inflight_cap(cfg, me, "livecodebench", items)
    assert n == 3
    assert "--kv-unified not seen" not in why
    # Cache fingerprint does not include kv_unified
    r1 = {"model": "m.gguf", "kv_unified": None}
    r2 = {"model": "m.gguf", "kv_unified": True}
    props = {"total_slots": 4, "default_generation_settings": {"n_ctx": 131072}}
    assert model_fingerprint(r1, props, "hw") == model_fingerprint(r2, props, "hw")


# --- Fix 3: LCB float tolerance, exclude list, per-dataset grader version & re-grade ------------------------

def test_sandbox_runner_float_tolerance_1e5(tmp_path):
    runner_py = os.path.join(os.path.dirname(cache_mod.__file__), "sandbox_runner.py")
    prog = tmp_path / "prog.py"
    prog.write_text("import json, sys\nprint(json.dumps(7 / 6))\n", encoding="utf-8")
    nonce = "NONCE123"
    # 7/6 = 1.1666666666666667 vs 1.16667 (diff 3.33e-6): must PASS at 1e-5
    spec_ok = {"mode": "call", "timeout": 5.0, "tests": [{"input": "", "output": "1.16667"}]}
    p = subprocess.run([sys.executable, "-I", runner_py], cwd=tmp_path,
                       input=(f"{nonce}\n" + json.dumps(spec_ok)).encode(), capture_output=True, check=True)
    res_ok = json.loads(p.stdout.decode().split(f"@@RESULT@@{nonce}:", 1)[1])
    assert res_ok["ok"] is True
    # 7/6 vs 1.16670 (diff 3.33e-5): must FAIL at 1e-5
    spec_bad = {"mode": "call", "timeout": 5.0, "tests": [{"input": "", "output": "1.16670"}]}
    p2 = subprocess.run([sys.executable, "-I", runner_py], cwd=tmp_path,
                        input=(f"{nonce}\n" + json.dumps(spec_bad)).encode(), capture_output=True, check=True)
    res_bad = json.loads(p2.stdout.decode().split(f"@@RESULT@@{nonce}:", 1)[1])
    assert res_bad["ok"] is False


def test_lcb_exclude_applies_after_sampling_and_preserves_remaining_sample(monkeypatch, tmp_path):
    cfg = _cfg(monkeypatch, tmp_path)
    cfg.eval_lcb_since = ""
    assert "abc337_e" in LCB_EXCLUDE and "abc311_c" in LCB_EXCLUDE
    assert lcb_exclude_reason("abc337_e")
    assert lcb_exclude_reason("ok_id", '{"interactive": true}')
    assert lcb_exclude_reason("ok_id", '{"special_judge": true}')
    assert lcb_exclude_reason("ok_id", '{"func_name": "solve"}') is None

    # Build a 100-row dataset containing abc337_e and abc311_c
    all_rows = [{"question_id": f"p_{i}", "metadata": "{}", "contest_date": "2024-06-01"} for i in range(100)]
    all_rows[10]["question_id"] = "abc337_e"
    all_rows[25]["question_id"] = "abc311_c"

    class FakeDS:
        column_names = ["question_id", "metadata", "contest_date"]
        rows = all_rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, i): return self.rows[i]
        def select_columns(self, cols):
            return [{c: r[c] for c in cols} for r in self.rows]

    # lcb_candidates() must NOT remove excluded ids before sampling (only EVAL_LCB_SINCE)
    assert ds_mod.lcb_candidates(cfg, FakeDS()) is None

    # Sample 43 rows with EVAL_SEED=42 (same as v2.4.2), then apply filter_lcb_excluded()
    idxs = ds_mod.sample_indices(len(all_rows), 43, 42, "livecodebench", None)
    sampled = [{"id": all_rows[i]["question_id"], "row": all_rows[i], "_row": i} for i in idxs]
    expected_remaining = [it["id"] for it in sampled if it["id"] not in ("abc337_e", "abc311_c")]
    kept, n_excl = ds_mod.filter_lcb_excluded(sampled)
    # Exact same remaining ids in exact same order, with NO top-up
    assert [it["id"] for it in kept] == expected_remaining
    assert len(kept) + n_excl == 43


def test_lcb_210_to_211_widening_rule_and_cache_flow(monkeypatch, tmp_path):
    cfg = _cfg(monkeypatch, tmp_path)
    # Global GRADER_VERSION untouched; non-LCB datasets keep 2.1.0
    assert GRADER_VERSION == "2.1.0"
    assert grader_version("mmlu_pro") == "2.1.0"
    assert grader_version("humaneval") == "2.1.0"
    assert grader_version("mbpp") == "2.1.0"
    assert grader_version("toolcall") == "2.1.0"
    assert grader_version("livecodebench") == "2.1.2"           # v2.4.4: integers exact (was 2.1.1)

    # Unit checks on lcb_210_to_211_action
    assert lcb_210_to_211_action({"correct": True, "reason": "", "response": "x" * 4000})[0] == "carry"
    assert lcb_210_to_211_action({"correct": False, "flag": FAIL_THINK_CAP, "reason": "Fail: Think cap: ..."})[0] == "carry"
    assert lcb_210_to_211_action({"correct": False, "reason": "runtime error on test 0: ValueError"})[0] == "carry"
    assert lcb_210_to_211_action({"correct": False, "reason": "timeout on test 8"})[0] == "carry"
    # 'wrong answer' re-grades only when a complete fenced block (or 'code' field) is present
    assert lcb_210_to_211_action({"correct": False, "reason": "wrong answer on test 1",
                                  "thinking_fallback_used": True, "response": "```python\nx=1\n```"})[0] == "regrade"
    long_closed = "x" * 3950 + "\n```python\ndef f():\n    return 1\n```\n" + "y" * 50
    assert len(long_closed) >= 4000
    assert lcb_210_to_211_action({"correct": False, "reason": "wrong answer on test 0", "response": long_closed})[0] == "regrade"
    # Cut-off response that STILL parses as valid Python (no closing ``` fence): carry over, do NOT re-grade or re-ask
    cutoff_valid_py = "```python\ndef f():\n    return 1\n# " + "a" * 3970
    assert len(cutoff_valid_py) >= 4000
    act, note = lcb_210_to_211_action({"correct": False, "reason": "wrong answer on test 0", "response": cutoff_valid_py})
    assert act == "carry_cut" and "cut at 4,000 chars" in note
    # Odd fence count (earlier closed block + second cut-off block): also carry_cut
    odd_fence = "```python\nx = 1\n```\ntext\n```python\ndef f():\n    return 2\n"
    assert lcb_210_to_211_action({"correct": False, "reason": "wrong answer on test 0", "response": odd_fence})[0] == "carry_cut"
    # Stored 'code' field rescues a truncated response
    assert lcb_210_to_211_action({"correct": False, "reason": "wrong answer on test 0",
                                  "response": cutoff_valid_py, "code": "def f(): return 1"}) == ("regrade", "def f(): return 1")

    # End-to-end DatasetRun: 1 carry-over (think-cap) + 1 carry_cut (valid Python cut off) + 1 re-grade (3763), 0 model calls
    rc = ResultCache(tmp_path / "cache")
    item_pass = {
        "id": "3763", "prompt": "Separate squares", "mode": "call", "func": "separateSquares",
        "tests": [{"input": "[[0,0,2],[1,1,1]]", "output": "1.16667"}],
    }
    item_carry = {
        "id": "3292", "prompt": "Mark indices", "mode": "call", "func": "f",
        "tests": [{"input": "[]", "output": "0"}],
    }
    item_cut = {
        "id": "3153", "prompt": "Cut off", "mode": "call", "func": "f",
        "tests": [{"input": "[]", "output": "1"}],
    }
    me = types.SimpleNamespace(
        cfg=cfg, transport=None, pool=ThreadPoolExecutor(max_workers=1),
        model="m.gguf", r={"model": "m.gguf"}, sink=lambda rec: None,
        cache=rc, sanity=None, refresh=False, ctx=131072, props={}, fp="fp_abc",
        slots=4, kv_unified=True, think_tags=True, upstream="http://127.0.0.1:8000",
    )
    dr = DatasetRun(me, "livecodebench", [item_pass, item_carry, item_cut], stage="quick", inflight=1)
    for it, old_rec in (
        (item_pass, {
            "model": "m.gguf", "dataset": "livecodebench", "id": "3763", "correct": False, "na": False,
            "reason": "wrong answer on test 1", "finish": "stop", "flag": "", "api_error": False,
            "trunc": False, "degraded": False, "capped": False, "tokens": 120, "think_tokens": 50,
            "seconds": 3.0, "grade_s": 0.2, "attempts": [{"mode": "think", "end": "stop", "tokens": 120}],
            "response": "```python\nclass Solution:\n    def separateSquares(self, squares):\n        return 7 / 6\n```",
        }),
        (item_carry, {
            "model": "m.gguf", "dataset": "livecodebench", "id": "3292", "correct": False, "na": False,
            "reason": "Fail: Think cap: 1,025 thinking tokens, budget 1,024", "finish": "abort:budget",
            "flag": FAIL_THINK_CAP, "api_error": False, "trunc": False, "degraded": False, "capped": True,
            "tokens": 1025, "think_tokens": 1025, "seconds": 45.0, "grade_s": 0.0,
            "attempts": [{"mode": "think", "end": "timeout"}, {"mode": "no-think", "end": "budget"}],
            "response": "",
        }),
        (item_cut, {
            "model": "m.gguf", "dataset": "livecodebench", "id": "3153", "correct": False, "na": False,
            "reason": "wrong answer on test 0", "finish": "stop", "flag": "", "api_error": False,
            "trunc": False, "degraded": False, "capped": False, "tokens": 1500, "think_tokens": 200,
            "seconds": 20.0, "grade_s": 0.2, "attempts": [{"mode": "think", "end": "stop", "tokens": 1500}],
            "response": cutoff_valid_py,
        }),
    ):
        payload = dr._payload(it)
        oq = question_key(cfg, "livecodebench", it, payload, dr.budget, grader="2.1.0")
        oa = budget_free_key(cfg, "livecodebench", it, payload, grader="2.1.0")
        rc.store("m.gguf", "fp_abc", oq, old_rec, oa)

    recs, _ = asyncio.run(dr.run())
    by_id = {r["id"]: r for r in recs}
    assert by_id["3763"]["correct"] is True and by_id["3763"]["cached"] is True
    assert by_id["3292"]["correct"] is False and by_id["3292"]["flag"] == FAIL_THINK_CAP
    assert by_id["3153"]["correct"] is False and "cut at 4,000 chars" in by_id["3153"].get("regrade_note", "")
    assert getattr(dr, "_regraded", 0) == 1
    # All three stored under the current LCB grader version, so subsequent runs are direct cache hits
    for it in (item_pass, item_carry, item_cut):
        nq = question_key(cfg, "livecodebench", it, dr._payload(it), dr.budget)
        assert rc.lookup("m.gguf", "fp_abc", nq) is not None
