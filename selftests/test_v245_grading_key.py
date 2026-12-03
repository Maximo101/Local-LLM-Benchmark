"""v2.4.5 (review F9): grading-only settings (EVAL_CODE_TIMEOUT, EVAL_LCB_MAX_TESTS, EVAL_TOOLCALL_STRICT) and the
grader version live in a per-dataset GRADING key, not in the reply keys (question_key / budget_free_key /
response_key). A cached reply whose grading key changed is re-graded locally, never re-asked; anything that changes
the model's reply still changes the question key, so such a reply is never reused."""
from __future__ import annotations

import asyncio
import json
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from llmbench.config import load_config
from llmbench.evals import cache as cache_mod
from llmbench.evals import runner as runner_mod
from llmbench.evals.cache import (GRADING_SETTINGS, ResultCache, budget_free_key, grading_key, question_key,
                                  regrade_text, response_key)
from llmbench.evals.runner import DatasetRun

ITEM = {"id": "q1", "prompt": "What?"}


def _cfg():
    cfg = load_config()
    cfg.eval_stream = False
    cfg.eval_sandbox_resolved = "subprocess"
    return cfg


def _payload(**kw):
    p = {"model": "m.gguf", "messages": [{"role": "user", "content": "What?"}], "max_tokens": 4096, "seed": 42,
         "stream": False}
    p.update(kw)
    return p


def _keys(cfg, key="humaneval", payload=None, budget=8192):
    payload = payload or _payload()
    return (question_key(cfg, key, ITEM, payload, budget), budget_free_key(cfg, key, ITEM, payload),
            response_key(cfg, key, ITEM, payload, budget))


# --------------------------------------------------------------------------- key separation

@pytest.mark.parametrize("setting,value", [("eval_code_timeout", 99.0), ("eval_lcb_max_tests", 3),
                                           ("eval_toolcall_strict", "flip")])
def test_grading_settings_never_change_the_reply_keys(setting, value):
    cfg = _cfg()
    before = {k: _keys(cfg, k) for k in ("mmlu_pro", "humaneval", "livecodebench", "toolcall")}
    grading_before = {k: grading_key(cfg, k) for k in before}
    setattr(cfg, setting, (not getattr(cfg, setting)) if value == "flip" else value)
    for k in before:
        assert _keys(cfg, k) == before[k]                                  # every reply key unchanged
        affected = setting in GRADING_SETTINGS.get(k, ())
        assert (grading_key(cfg, k) != grading_before[k]) is affected      # grading key only where it applies


def test_grading_settings_apply_only_to_their_datasets():
    assert GRADING_SETTINGS["humaneval"] == GRADING_SETTINGS["mbpp"] == ("eval_code_timeout",)
    assert set(GRADING_SETTINGS["livecodebench"]) == {"eval_code_timeout", "eval_lcb_max_tests"}
    assert GRADING_SETTINGS["toolcall"] == ("eval_toolcall_strict",)
    for k in ("mmlu_pro", "gpqa", "gsm8k", "math"):
        assert k not in GRADING_SETTINGS


def test_grader_version_is_grading_only(monkeypatch):
    cfg = _cfg()
    keys, gk = _keys(cfg, "mmlu_pro"), grading_key(cfg, "mmlu_pro")
    monkeypatch.setitem(cache_mod.DATASET_GRADER_VERSION, "mmlu_pro", "9.9.9")
    assert _keys(cfg, "mmlu_pro") == keys and grading_key(cfg, "mmlu_pro") != gk


@pytest.mark.parametrize("change", [
    lambda c, p: setattr(c, "eval_loop_abort", not c.eval_loop_abort),
    lambda c, p: setattr(c, "eval_salvage", not c.eval_salvage),
    lambda c, p: setattr(c, "eval_retry_on_length", not c.eval_retry_on_length),
    lambda c, p: setattr(c, "eval_stream", not c.eval_stream),
    lambda c, p: setattr(c, "eval_budget_forcing", not c.eval_budget_forcing),
    lambda c, p: p.update(messages=[{"role": "user", "content": "What, exactly?"}]),
    lambda c, p: p.update(temperature=0.0),
    lambda c, p: p.update(seed=7),
    lambda c, p: p.update(chat_template_kwargs={"enable_thinking": False}),
])
def test_anything_that_changes_the_reply_changes_both_reply_keys(change):
    cfg, p = _cfg(), _payload()
    q, a, _ = _keys(cfg, payload=dict(p))
    change(cfg, p)
    q2, a2, _ = _keys(cfg, payload=p)
    assert q2 != q and a2 != a


@pytest.mark.parametrize("change", [
    lambda c, p: setattr(c, "no_think_budget", 2048),
    lambda c, p: setattr(c, "no_think_max_tokens", 4096),
    lambda c, p: p.update(max_tokens=8192),
])
def test_budget_limits_change_the_question_key(change):
    """The thinking budget, max_tokens and No-Thinking caps are in the question key; the budget-free key leaves them
    out on purpose (v2.3.7: reused only for one natural attempt within both limits, fits_budget)."""
    cfg, p = _cfg(), _payload()
    q, a, _ = _keys(cfg, payload=dict(p))
    change(cfg, p)
    assert _keys(cfg, payload=p)[0] != q and _keys(cfg, payload=p)[1] == a
    assert _keys(cfg, payload=_payload(), budget=4096)[0] != q


def test_regrade_text():
    assert regrade_text({"code": "x = 1"}, "code") == "```python\nx = 1\n```"
    assert regrade_text({}, "code") == ""                       # nothing was extracted: grading an empty program
    assert regrade_text({"grade_text": "T"}, "tool") == "T" and regrade_text({}, "tool") is None
    assert regrade_text({"response": "Answer: B"}, "qa") == "Answer: B"
    assert regrade_text({"response": "x" * 4000}, "qa") is None   # cut at the storage cap: ask again


# --------------------------------------------------------------------------- end to end through DatasetRun

class _Transport:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    async def chat(self, payload, timeout):
        self.calls += 1
        return self.replies.pop(0)


def _reply(text, finish="stop"):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish}], "usage": {"completion_tokens": 30}}


def _run(cfg, cache, key, items, replies):
    t = _Transport(replies)
    me = types.SimpleNamespace(cfg=cfg, transport=t, pool=ThreadPoolExecutor(max_workers=1), model="m.gguf",
                               r={"model": "m.gguf"}, sink=lambda rec: None, cache=cache, sanity=None, refresh=False,
                               ctx=131072, props={}, fp="fp245", slots=4, kv_unified=True, think_tags=True,
                               upstream="http://127.0.0.1:8000")
    dr = DatasetRun(me, key, items, stage="quick", inflight=1)
    recs, _ = asyncio.run(dr.run())
    return dr, recs, t


LCB = {"id": "lc1", "prompt": "p", "mode": "call", "func": "f", "tests": [{"input": "", "output": "1"}]}
LCB_REPLY = "```python\nclass Solution:\n    def f(self):\n        return 1\n```"


def test_code_grading_setting_change_regrades_locally(tmp_path):
    cfg, cache = _cfg(), ResultCache(tmp_path / "c")
    _, recs, t = _run(cfg, cache, "livecodebench", [dict(LCB)], [_reply(LCB_REPLY)])
    assert t.calls == 1 and recs[0]["correct"] is True and recs[0]["graded"] is True
    for setting, value in (("eval_code_timeout", 20.0), ("eval_lcb_max_tests", 5)):
        setattr(cfg, setting, value)
        dr, recs, t = _run(cfg, cache, "livecodebench", [dict(LCB)], [])
        assert t.calls == 0, setting                                   # never asked again
        assert dr._regraded == 1 and recs[0]["correct"] is True and recs[0]["regraded"] is True
        assert recs[0]["grading"] == grading_key(cfg, "livecodebench")
    dr, _, t = _run(cfg, cache, "livecodebench", [dict(LCB)], [])      # now stored under the new grading key
    assert t.calls == 0 and getattr(dr, "_regraded", 0) == 0


def test_strict_tool_grading_regrades_from_the_full_reply(tmp_path, monkeypatch):
    seen = []

    def fake_grade(cfg, key, item, text, finish=None):
        seen.append(text)
        return bool(cfg.eval_toolcall_strict), None, f"strict={cfg.eval_toolcall_strict}"
    monkeypatch.setattr(runner_mod, "grade_item", fake_grade)
    cfg, cache = _cfg(), ResultCache(tmp_path / "c")
    cfg.eval_toolcall_strict = False
    long_reply = "call " + "y" * 5000                                   # longer than the 4,000-char response cap
    item = {"id": "tool-1", "prompt": "p"}
    _, recs, _ = _run(cfg, cache, "toolcall", [dict(item)], [_reply(long_reply)])
    assert recs[0]["correct"] is False and recs[0]["grade_text"] == long_reply
    cfg.eval_toolcall_strict = True
    dr, recs, t = _run(cfg, cache, "toolcall", [dict(item)], [])
    assert t.calls == 0 and recs[0]["correct"] is True and seen[-1] == long_reply


def test_a_reply_setting_change_asks_again(tmp_path):
    cfg, cache = _cfg(), ResultCache(tmp_path / "c")
    _run(cfg, cache, "livecodebench", [dict(LCB)], [_reply(LCB_REPLY)])
    cfg.eval_loop_abort = not cfg.eval_loop_abort
    _, recs, t = _run(cfg, cache, "livecodebench", [dict(LCB)], [_reply(LCB_REPLY)])
    assert t.calls == 1 and recs[0].get("cached") is False


def test_grader_bump_regrades_complete_replies_and_reasks_cut_ones(tmp_path, monkeypatch):
    cfg, cache = _cfg(), ResultCache(tmp_path / "c")
    short = {"id": "s", "prompt": "p", "gold": "B", "letters": "ABCD"}
    long_ = {"id": "l", "prompt": "p", "gold": "B", "letters": "ABCD"}
    _run(cfg, cache, "mmlu_pro", [dict(short), dict(long_)],
         [_reply("The answer is (B)"), _reply("x" * 4100 + " The answer is (B)")])
    monkeypatch.setitem(cache_mod.DATASET_GRADER_VERSION, "mmlu_pro", "9.9.9")
    dr, recs, t = _run(cfg, cache, "mmlu_pro", [dict(short), dict(long_)], [_reply("x" * 4100 + " The answer is (B)")])
    by = {r["id"]: r for r in recs}
    assert t.calls == 1                                                # only the cut-off one is asked again
    assert by["s"]["regraded"] is True and by["s"]["correct"] is True and by["l"].get("cached") is False


def test_ungraded_reply_keeps_its_verdict(tmp_path, monkeypatch):
    cfg, cache = _cfg(), ResultCache(tmp_path / "c")
    cfg.eval_retry_on_length = False
    item = {"id": "n", "prompt": "p", "gold": "B", "letters": "ABCD"}
    _, recs, _ = _run(cfg, cache, "mmlu_pro", [dict(item)], [_reply("Let me think about", finish="length")])
    assert recs[0]["na"] is True and recs[0]["graded"] is False       # N/A: never reached the grader
    monkeypatch.setitem(cache_mod.DATASET_GRADER_VERSION, "mmlu_pro", "9.9.9")
    monkeypatch.setattr(runner_mod, "grade_item", lambda *a, **k: pytest.fail("must not grade"))
    _, recs, t = _run(cfg, cache, "mmlu_pro", [dict(item)], [])
    assert t.calls == 0 and recs[0]["na"] is True and recs[0]["grading"] == grading_key(cfg, "mmlu_pro")


def test_regrade_infra_failure_is_an_api_error_and_keeps_the_old_record(tmp_path, monkeypatch):
    cfg, cache = _cfg(), ResultCache(tmp_path / "c")
    _run(cfg, cache, "livecodebench", [dict(LCB)], [_reply(LCB_REPLY)])
    cfg.eval_code_timeout = 30.0
    monkeypatch.setattr(runner_mod, "grade_item", lambda *a, **k: (False, None, "sandbox error: daemon down"))
    dr, recs, t = _run(cfg, cache, "livecodebench", [dict(LCB)], [])
    assert t.calls == 0 and recs[0]["api_error"] is True and dr.tally.errors == 1
    lines = [json.loads(x)["rec"] for f in (tmp_path / "c").glob("*.jsonl") for x in f.read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["correct"] is True                # nothing new stored
