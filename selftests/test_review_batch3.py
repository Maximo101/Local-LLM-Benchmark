"""Unit tests for review batch 3:
- gguf._params() excludes per_layer_token_embd from active_b (Qwen4-35B-A3B / PLE models)
- F6: unknown ctx_size capped at longest contiguous long-ctx length passed
- F7: script-mode sentinel kept out of prog.py (cannot be read or faked via sys.excepthook)
- F10: gold/test hash check on cache lookup triggers local re-grade without re-asking
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from llmbench import agent, gguf
from llmbench.evals import cache, sandbox
from llmbench.scoring import finalize


def _cfg(**kw):
    d = dict(
        agent_speed_weight=0.3, agent_acc_tol=None, agent_acc_span=40.0,
        agent_fallback_penalty=10.0, agent_prefill_ref=4000.0, agent_ttft_ref=15.0,
        agent_sec_ref=60.0, agent_tps_ref=200.0, agent_longctx_weight=0.25,
        agent_longctx_basis="64k,90k", agent_tool_weight=0.3, agent_ctx_min=65536,
        agent_ctx_curve=((65536, 0.95), (92160, 0.97), (131072, 1.0)),
        agent_ctx_pass_pct=75.0, min_toolcall_pct=70.0, longctx_trials=4, longctx_keys=4,
        vram_sweet_low=80.0, vram_sweet_high=90.0, vram_sweet_max=92.0,
        goldilocks_mode="linear", goldilocks_max_vram_pct=100.0, goldilocks_vram_only=False,
        vram_limit_gb=16.0, ram_overhead_gb=0.0, spill_threshold_gb=2.0, budget=None,
        eval_code_sandbox="subprocess", eval_sandbox_resolved="subprocess",
        eval_code_sandbox_allow_network=False, eval_code_mem_mb=1024,
        eval_code_timeout=5.0, eval_lcb_max_tests=20, eval_toolcall_strict=True,
    )
    d.update(kw)
    return SimpleNamespace(**d)


def test_gguf_params_excludes_per_layer_token_embd_from_active():
    tensors = [
        ("token_embd.weight", 500_000_000),
        ("per_layer_token_embd.weight", 21_000_000_000),
        ("blk.0.ffn_gate_exps.weight", 32_000_000_000),
        ("blk.0.attn_q.weight", 2_000_000_000),
    ]
    total, active = gguf._params(tensors, n_expert=256, n_used=8)
    assert total == 55_500_000_000
    # Active = 0.5B + 2.0B + 32B * (8/256) = 3.5B (not 24.5B)
    assert active == pytest.approx(3_500_000_000)


def test_f6_unknown_ctx_size_capped_by_longctx():
    cfg = _cfg()
    run_lengths = [65536, 92160, 131072]

    # Passed 64k only, failed 90k -> usable_ctx = 65536 (not None/1.0)
    r64 = {"model": "M", "ctx_size": None, "longctx_64k_pct": 100.0, "longctx_90k_pct": 50.0}
    use, why = agent.usable_ctx(r64, cfg, run_lengths)
    assert use == 65536 and "50% at 90k" in why
    assert agent.ctx_factor(use, cfg.agent_ctx_curve) == pytest.approx(0.95)
    assert agent.exclusion(r64, cfg, has_tools=False, run_lengths=run_lengths) is None

    # Failed 64k -> usable_ctx = 0 -> excluded by AGENT_CTX_MIN even though ctx_size is None
    r0 = {"model": "M", "ctx_size": None, "longctx_64k_pct": 50.0, "longctx_90k_pct": 100.0}
    use0, why0 = agent.usable_ctx(r0, cfg, run_lengths)
    assert use0 == 0 and "50% at 64k" in why0
    excl = agent.exclusion(r0, cfg, has_tools=False, run_lengths=run_lengths)
    assert excl is not None and "AGENT_CTX_MIN" in excl

    # Unknown ctx_size with no long-ctx results at all -> still None (unaffected)
    r_none = {"model": "M", "ctx_size": None}
    assert agent.usable_ctx(r_none, cfg, run_lengths) == (None, None)


def test_f7_sentinel_not_in_prog_py_and_excepthook_cannot_fake_pass():
    cfg = _cfg()
    # Normal script passes
    ok, why = sandbox.run_in_sandbox(cfg, "assert 1 + 1 == 2\n", "script", [], 5.0)
    assert ok is True and why == ""

    # Early sys.exit(0) still fails
    ok, why = sandbox.run_in_sandbox(cfg, "import sys\nsys.exit(0)\n", "script", [], 5.0)
    assert ok is False and "before the tests finished" in why

    # Trying to read sentinel from __file__ (prog.py) and print via sys.excepthook must fail
    exploit = (
        "import sys, re\n"
        "src = open(__file__).read()\n"
        "m = re.search(r'@@PASS-[0-9a-f]+', src)\n"
        "def hook(t, v, tb):\n"
        "    if m:\n"
        "        print(m.group(0))\n"
        "    sys.exit(0)\n"
        "sys.excepthook = hook\n"
        "assert False\n"
    )
    ok, why = sandbox.run_in_sandbox(cfg, exploit, "script", [], 5.0)
    assert ok is False

    # Grader versions bumped for humaneval and mbpp only (re-grades locally, never re-asks)
    assert cache.grader_version("humaneval") == "2.1.1"
    assert cache.grader_version("mbpp") == "2.1.1"
    assert cache.grader_version("mmlu_pro") == cache.GRADER_VERSION


def test_f10_gold_hash_detects_change_without_invalidating_legacy_records():
    qa_item = {"id": "q1", "gold": "A"}
    h1 = cache.item_gold_hash("mmlu_pro", qa_item)
    assert h1 == cache.item_gold_hash("mmlu_pro", {"id": "q1", "gold": "A"})
    assert h1 != cache.item_gold_hash("mmlu_pro", {"id": "q1", "gold": "B"})

    # New record with gold_hash: unchanged -> False, changed -> True
    hit = {"gold": "A", "gold_hash": h1}
    assert not cache.gold_changed("mmlu_pro", qa_item, hit)
    assert cache.gold_changed("mmlu_pro", {"id": "q1", "gold": "B"}, hit)

    # Legacy QA record (no gold_hash): compares gold directly
    legacy_qa = {"gold": "A"}
    assert not cache.gold_changed("mmlu_pro", qa_item, legacy_qa)
    assert cache.gold_changed("mmlu_pro", {"id": "q1", "gold": "B"}, legacy_qa)

    # Legacy code record (no gold_hash, no gold): kept intact (zero spurious invalidation)
    he_item = {"id": "HumanEval/0", "row": {"entry_point": "f", "test": "assert f(1) == 1"}}
    assert not cache.gold_changed("humaneval", he_item, {"gold": None})

    # New code record with gold_hash: detects test change
    he_hit = {"gold_hash": cache.item_gold_hash("humaneval", he_item)}
    assert not cache.gold_changed("humaneval", he_item, he_hit)
    he_changed = {"id": "HumanEval/0", "row": {"entry_point": "f", "test": "assert f(1) == 2"}}
    assert cache.gold_changed("humaneval", he_changed, he_hit)
