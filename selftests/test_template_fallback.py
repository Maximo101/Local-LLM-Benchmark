"""Tests for Jinja chat-template fallback when enable_thinking=false raises an exception (e.g. Qwen4)."""
import asyncio
import re
import types

from llmbench.client import is_outage, is_template_error
from llmbench.common import BenchError
from llmbench.config import load_config
from llmbench.evals import longctx, runner
from llmbench.evals.streaming import StreamResult
from llmbench.scoring import blank

QWEN4_ERR = (
    'HTTP 500: {"error":{"code":500,"message":"\\n------------\\n'
    'While executing CallExpression at line 111, column 28 in source:\\n'
    "...!= 'off' -%}↵        {{- raise_exception('Cannot disable thinking')\"}}"
)


def _reply_all_codes(prompt):
    codes = dict(re.findall(r"the access code for vault (\w+) is (\d{6})\.", prompt))
    m = re.search(r"each of these vaults: ([^.]+)\.", prompt)
    asked = [n.strip() for n in m.group(1).split(",")] if m else list(codes)
    return "\n".join(f"Vault {n}: {codes[n]}" for n in asked if n in codes)


def test_is_template_error_and_not_outage():
    assert is_template_error(QWEN4_ERR) is True
    assert is_outage(QWEN4_ERR) is False
    assert is_template_error("HTTP 500: internal server error") is False
    assert is_outage("HTTP 500: internal server error") is True
    assert is_outage("connection error: refused") is True
    assert is_outage("timeout after 600s") is False


def test_longctx_falls_back_to_reasoning_effort_off_and_remembers(monkeypatch):
    seen_kwargs = []

    def fake_post_chat(cfg, session, payload, timeout):
        kw = dict(payload.get("chat_template_kwargs") or {})
        seen_kwargs.append(kw)
        if kw.get("enable_thinking") is False and kw.get("reasoning_effort") != "off":
            raise BenchError(QWEN4_ERR)
        prompt = payload["messages"][0]["content"]
        return {
            "choices": [{"message": {"content": _reply_all_codes(prompt)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 60000},
            "timings": {"prompt_per_second": 1500.0, "cache_n": 0},
        }

    monkeypatch.setattr(longctx, "post_chat", fake_post_chat)
    cfg = load_config()
    cfg.longctx_lengths = [65536, 92160]
    cfg.longctx_trials = 2
    cfg.longctx_keys = 2
    cfg.longctx_borderline_trials = 0
    cfg.longctx_no_think = True
    cfg.eval_seed = 42
    cfg.eval_timeout = 60.0
    r = blank("Qwen4-35B-A3B-xHigh")
    r["kv_type"] = "q8_0"
    r["tok_per_word"] = 1.2

    longctx.run_longctx(cfg, None, r, 131072)

    assert r["longctx_64k_pct"] == 100.0
    assert r["longctx_90k_pct"] == 100.0
    # 1 failed initial probe + 4 successful trials (2 lengths x 2 trials), all remembered
    assert len(seen_kwargs) == 5
    assert seen_kwargs[0] == {"enable_thinking": False}
    assert all(kw == {"enable_thinking": False, "reasoning_effort": "off"} for kw in seen_kwargs[1:])
    assert "reasoning_effort=off" in (r["longctx_note"] or "")


def test_longctx_falls_back_to_thinking_when_both_rejected(monkeypatch):
    seen = []

    def fake_post_chat(cfg, session, payload, timeout):
        kw = dict(payload.get("chat_template_kwargs") or {})
        seen.append((kw, payload["max_tokens"]))
        if kw.get("enable_thinking") is False:
            raise BenchError(QWEN4_ERR)
        prompt = payload["messages"][0]["content"]
        return {
            "choices": [{"message": {"content": _reply_all_codes(prompt)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 60000},
            "timings": {"prompt_per_second": 1500.0, "cache_n": 0},
        }

    monkeypatch.setattr(longctx, "post_chat", fake_post_chat)
    cfg = load_config()
    cfg.longctx_lengths = [65536]
    cfg.longctx_trials = 2
    cfg.longctx_keys = 2
    cfg.longctx_borderline_trials = 0
    cfg.longctx_no_think = True
    cfg.eval_seed = 42
    cfg.eval_timeout = 60.0
    r = blank("Strict-Template-Model")
    r["kv_type"] = "q8_0"
    r["tok_per_word"] = 1.2

    longctx.run_longctx(cfg, None, r, 131072)

    assert r["longctx_64k_pct"] == 100.0
    # 2 failed probes (enable_thinking, reasoning_effort) + 2 successful trials with thinking enabled
    assert seen[0] == ({"enable_thinking": False}, 400)
    assert seen[1] == ({"enable_thinking": False, "reasoning_effort": "off"}, 400)
    assert seen[2] == ({}, longctx.THINKING_RETRY_TOKENS)
    assert seen[3] == ({}, longctx.THINKING_RETRY_TOKENS)
    assert "asked with thinking enabled" in (r["longctx_note"] or "")


def test_runner_no_thinking_falls_back_to_reasoning_effort_off_and_remembers():
    seen_kwargs = []

    class FakeTransport:
        async def stream(self, payload, timeout, guard):
            kw = dict(payload.get("chat_template_kwargs") or {})
            seen_kwargs.append(kw)
            if not kw:
                return StreamResult(text="", reasoning="", finish=None, tokens=32769, think_tokens=32769,
                                    abort="budget", loop=None, seconds=1.0)
            if kw.get("enable_thinking") is False and kw.get("reasoning_effort") != "off":
                raise BenchError(QWEN4_ERR)
            return StreamResult(text="Answer: A", reasoning="", finish="stop", tokens=5, think_tokens=0,
                                abort=None, loop=None, seconds=0.2)

    cfg = load_config()
    cfg.eval_stream = True
    cfg.eval_retry_on_length = True
    cfg.eval_think_budget = 32768
    cfg.eval_budget_forcing = False
    me = types.SimpleNamespace(cfg=cfg, model="Qwen4-35B-A3B-xHigh", ctx=131072, transport=FakeTransport(),
                               think_tags=False, upstream="http://127.0.0.1:1", pool=None, row={})
    dr = runner.DatasetRun(me, "mmlu_pro", [], stage="moderate", inflight=1)
    item = {"id": "1", "prompt": "Q?", "letters": "ABCD", "gold": "A"}
    payload = dr._payload(item)

    # Question 1: hits template error once, retries with reasoning_effort='off', succeeds
    attempts1 = []
    out1 = asyncio.run(dr._run_attempts(item, payload, attempts1))
    assert out1["err"] is None
    assert out1["reply"].text == "Answer: A"
    assert getattr(me, "no_think_effort_off", False) is True

    # Question 2: goes straight to reasoning_effort='off' without hitting the 500 again
    attempts2 = []
    out2 = asyncio.run(dr._run_attempts(item, payload, attempts2))
    assert out2["err"] is None
    assert out2["reply"].text == "Answer: A"
    assert seen_kwargs == [
        {},
        {"enable_thinking": False},
        {"enable_thinking": False, "reasoning_effort": "off"},
        {},
        {"enable_thinking": False, "reasoning_effort": "off"},
    ]
