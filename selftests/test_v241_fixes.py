"""Regression tests for the 2026-12-01 server-run fixes (fixes 1-6):
  1. agent_notes() ignores '; ' inside parentheses (e.g. v2.4 long-ctx basis text).
  2. longctx remembers models that ignore enable_thinking=false (no wasted 400-token retries on later trials/lengths).
  3. DatasetRun caps thinking tokens to NO_THINK_BUDGET on a 'no-think' retry.
  4. modelinfo computes _gguf_identity while /proc/<pid>/root is alive, so model_fingerprint stays strong after unload.
  5. pause._end() clears pause_since in run_status.json.
  6. pause._report() backs off console log frequency during long pauses.
"""
from __future__ import annotations

import asyncio
import types

import pytest

import mock_server
from llmbench import envspec, pause, status
from llmbench.config import load_config
from llmbench.evals import longctx, runner
from llmbench.evals.cache import ResultCache, budget_free_key, file_identity, model_fingerprint, question_key, weak_model_fingerprint
from llmbench.evals.streaming import StreamResult
from llmbench.reporting.json_out import build_report
from llmbench.scoring import agent_notes, blank, finalize
from test_v23_ui import _req, ui  # noqa: F401  (fixture)


# --------------------------------------------------------------------------- 1. agent_notes
def test_agent_notes_ignores_semicolon_inside_parentheses():
    r1 = blank("A-27B-Q4_K_M")
    r1["agent_basis"] = "evals 45% · tools 30% · long-ctx 25% (64k, 90k; each model on those its context fits)"
    assert agent_notes([r1]) == []

    r2 = blank("B-27B-Q4_K_M")
    r2["agent_basis"] = (
        "evals 45% · tools 30% · long-ctx 25% (64k, 90k; each model on those its context fits); "
        "prefill at depth compared at 64k: models measured at another depth are scored on their cold agent TTFT"
    )
    assert agent_notes([r1, r2]) == [
        "prefill at depth compared at 64k: models measured at another depth are scored on their cold agent TTFT"
    ]


# --------------------------------------------------------------------------- 2. longctx remembers thinking models
def test_longctx_remembers_model_ignoring_no_think(monkeypatch):
    seen_max_tokens = []

    def fake_ask_once(cfg, session, model, prompt, timeout, max_tokens=None):
        mt = max_tokens or (400 if cfg.longctx_no_think else longctx.THINKING_RETRY_TOKENS)
        seen_max_tokens.append(mt)
        if mt < longctx.THINKING_RETRY_TOKENS:
            return "", 60000, {"prompt_per_second": 1000.0, "cache_n": 0}, "length", 400
        # Return all asked codes from the prompt so score_reply scores 100%
        codes = dict(longctx._CODE_RE.findall(prompt)) if hasattr(longctx, "_CODE_RE") else {}
        import re
        pairs = re.findall(r"([A-Z]+-\d+):\s*([A-Z0-9-]+)", prompt)
        reply = "\n".join(f"{k}: {v}" for k, v in pairs)
        return reply, 60000, {"prompt_per_second": 1000.0, "cache_n": 0}, "stop", 120

    monkeypatch.setattr(longctx, "_ask_once", fake_ask_once)
    cfg = load_config()
    cfg.longctx_lengths = [65536, 92160]
    cfg.longctx_trials = 3
    cfg.longctx_keys = 2
    cfg.longctx_borderline_trials = 0
    cfg.longctx_no_think = True
    cfg.eval_seed = 42
    cfg.eval_timeout = 60.0
    r = blank("Inkling-2-Mini")
    r["kv_type"] = "q8_0"
    r["tok_per_word"] = 1.2
    records = []
    longctx.run_longctx(cfg, None, r, 131072, sink=records.append)

    # 2 lengths x 3 trials = 6 trials total: ONLY trial 0 of length 0 tries 400 tokens; all remaining 5 go straight to 4096
    assert seen_max_tokens == [400] + [longctx.THINKING_RETRY_TOKENS] * 6
    assert r["longctx_note"].count("ignores enable_thinking=false") == 1
    assert all(rec["thinking_retry"] for rec in records)


# --------------------------------------------------------------------------- 3. no-think retry budget cap
def test_no_think_retry_uses_capped_thinking_budget():
    seen_budgets = []

    class FakeTransport:
        async def stream(self, payload, timeout, guard):
            seen_budgets.append(guard.budget)
            if len(seen_budgets) == 1:
                return StreamResult(text="", reasoning="", finish=None, tokens=32769, think_tokens=32769,
                                    abort="budget", loop=None, seconds=1.0)
            return StreamResult(text="", reasoning="", finish=None, tokens=guard.budget + 1,
                                think_tokens=guard.budget + 1, abort="budget", loop=None, seconds=0.2)

    cfg = load_config()
    cfg.eval_stream = True
    cfg.eval_retry_on_length = True
    cfg.eval_think_budget = 32768
    cfg.eval_budget_forcing = False
    me = types.SimpleNamespace(cfg=cfg, model="Inkling-2-Mini", ctx=131072, transport=FakeTransport(),
                               think_tags=False, upstream="http://127.0.0.1:1", pool=None, row={})
    dr = runner.DatasetRun(me, "mmlu_pro", [], stage="moderate", inflight=1)
    attempts = []
    item = {"id": "707", "prompt": "Q?", "letters": "ABCD", "gold": "A"}
    payload = dr._payload(item)
    out = asyncio.run(dr._run_attempts(item, payload, attempts))

    assert seen_budgets == [32768, runner.NO_THINK_BUDGET]
    assert out["fallback"] is True
    assert len(attempts) == 2 and attempts[1]["mode"] == "no-think" and attempts[1]["end"] == "budget"
    assert "no-think retry" in attempts[1]["detail"]


# --------------------------------------------------------------------------- 4. eager _gguf_identity
def test_model_fingerprint_uses_eager_gguf_identity_after_path_vanishes(tmp_path):
    f = tmp_path / "model.gguf"
    f.write_bytes(b"GGUF" + b"\x00" * 4096)
    ident = file_identity(str(f))
    assert ident is not None

    r_live = {"model": "M", "_gguf_path": str(f)}
    fp_live, strong_live = model_fingerprint(r_live, {"build_info": "b1"}, "RTX 5070 Ti")
    assert strong_live is True

    # Simulate /proc/<pid>/root/models/M.gguf disappearing after llama-swap unloads the process
    f.unlink()
    r_dead_no_ident = {"model": "M", "_gguf_path": str(f)}
    _, strong_dead = model_fingerprint(r_dead_no_ident, {"build_info": "b1"}, "RTX 5070 Ti")
    assert strong_dead is False

    r_dead_with_ident = {"model": "M", "_gguf_path": str(f), "_gguf_identity": ident}
    fp_cached, strong_cached = model_fingerprint(r_dead_with_ident, {"build_info": "b1"}, "RTX 5070 Ti")
    assert strong_cached is True
    assert fp_cached == fp_live


# --------------------------------------------------------------------------- 5 & 6. pause_since cleared & log backoff
def test_pause_clears_pause_since_and_backs_off_reports(tmp_path, monkeypatch, capsys):
    status.start(tmp_path, stamp="20261202_000000", models=1)
    ctl = type(pause.CONTROL)()
    ctl.configure(types.SimpleNamespace(output_dir=tmp_path, base_url="http://127.0.0.1:1", max_gpu_temp=0,
                                        gpu_temp_resume_delta=10, gpu_temp_max_restarts=3, gpu_poll_ms=200),
                  "20261202_000000")
    ctl.manual = True
    t0 = ctl._begin("before test")
    snap = status.read(tmp_path)
    assert snap["paused"] is True and snap["pause_since"] is not None

    # Simulate 2 hours of pause in 60s steps with default REPORT_S = 60.0
    monkeypatch.setattr(pause, "REPORT_S", 60.0)
    fake_t = [t0]
    monkeypatch.setattr(pause, "now", lambda: fake_t[0])
    monkeypatch.setattr(pause.time, "monotonic", lambda: fake_t[0])
    ctl._last_report = t0
    capsys.readouterr()
    for mins in range(1, 121):
        fake_t[0] = t0 + mins * 60.0
        ctl._report(t0)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "still paused" in ln]
    # First 5 min: 4 lines (1..4m), 5..30m: ~5 lines (5, 10, 15, 20, 25m), 30..120m: ~10 lines (30..120m) -> ~19 vs 120
    assert 15 <= len(lines) <= 22

    ctl._end(t0)
    snap2 = status.read(tmp_path)
    assert snap2["paused"] is False and snap2["pause_since"] is None
    status.finish("complete")


# --------------------------------------------------------------------------- 7. NO_THINK_BUDGET & NO_THINK_MAX_TOKENS
def test_no_think_settings_in_cache_key_payload_and_json(monkeypatch):
    monkeypatch.setenv("NO_THINK_BUDGET", "512")
    monkeypatch.setenv("NO_THINK_MAX_TOKENS", "4096")
    cfg = load_config()
    assert cfg.no_think_budget == 512 and cfg.no_think_max_tokens == 4096

    item = {"id": "707", "prompt": "Q?"}
    payload = {"model": "M", "messages": [{"role": "user", "content": "Q?"}], "max_tokens": 36864}
    k1 = question_key(cfg, "mmlu_pro", item, payload, 32768)
    a1 = budget_free_key(cfg, "mmlu_pro", item, payload)

    cfg2 = load_config()
    cfg2.no_think_budget = 1024
    assert question_key(cfg2, "mmlu_pro", item, payload, 32768) != k1
    assert budget_free_key(cfg2, "mmlu_pro", item, payload) == a1       # budget_free_key does not depend on no_think_*

    cfg3 = load_config()
    cfg3.no_think_max_tokens = 8192
    assert question_key(cfg3, "mmlu_pro", item, payload, 32768) != k1
    assert budget_free_key(cfg3, "mmlu_pro", item, payload) == a1

    nt_payload = runner.no_thinking(payload, cfg.no_think_max_tokens)
    assert nt_payload["max_tokens"] == 4096
    assert payload["max_tokens"] == 36864                                # original payload untouched
    assert runner.no_thinking(payload, 0)["max_tokens"] == 36864         # 0 = no cap

    # Recorded under evaluation in results.json
    r = blank("M")
    r["status"] = "ok"
    r["eval_mmlu_pro_pct"], r["eval_mmlu_pro_n"] = 80.0, 10
    doc = build_report([r], cfg, {"id": "test", "status": "complete"})
    assert doc["evaluation"]["no_think_budget"] == 512
    assert doc["evaluation"]["no_think_max_tokens"] == 4096


# --------------------------------------------------------------------------- 8. weak -> strong cache migration
def test_cache_weak_to_strong_migration(tmp_path):
    from llmbench.evals.cache import GRADER_VERSION, _sha
    gguf = tmp_path / "M.gguf"
    gguf.write_bytes(b"GGUF" + b"\x11" * 4096)
    props = {"build_info": "b12843", "model_path": "/models/M.gguf", "total_slots": 4}
    r_weak = {"model": "M.gguf"}
    weak_fp, is_strong = model_fingerprint(r_weak, props, "RTX 5070 Ti")
    assert not is_strong
    r_strong = {"model": "M.gguf", "_gguf_identity": file_identity(str(gguf))}
    strong_fp, is_strong2 = model_fingerprint(r_strong, props, "RTX 5070 Ti")
    assert is_strong2 and strong_fp != weak_fp
    assert weak_model_fingerprint(r_strong, props, "RTX 5070 Ti") == weak_fp

    cfg = load_config()
    item1 = {"id": "1", "prompt": "Q1?"}
    item2 = {"id": "2", "prompt": "Q2?"}
    payload1 = {"model": "M.gguf", "messages": [{"role": "user", "content": "Q1?"}], "max_tokens": 36864}
    payload2 = {"model": "M.gguf", "messages": [{"role": "user", "content": "Q2?"}], "max_tokens": 36864}

    def old_qkey(item, payload):
        body = {k: v for k, v in payload.items() if k not in ("model", "stream", "stream_options")}
        old_settings = {"budget": 32768, "loop": cfg.eval_loop_abort, "salvage": cfg.eval_salvage,
                        "retry": cfg.eval_retry_on_length, "stream": cfg.eval_stream,
                        "forcing": cfg.eval_budget_forcing, "strict": cfg.eval_toolcall_strict,
                        "lcb_tests": cfg.eval_lcb_max_tests, "code_timeout": cfg.eval_code_timeout,
                        "grader": GRADER_VERSION}
        return _sha({"dataset": "mmlu_pro", "id": item["id"], "body": body, "settings": old_settings})

    akey1 = budget_free_key(cfg, "mmlu_pro", item1, payload1)
    akey2 = budget_free_key(cfg, "mmlu_pro", item2, payload2)
    new_qkey1 = question_key(cfg, "mmlu_pro", item1, payload1, 32768)
    assert old_qkey(item1, payload1) != new_qkey1

    cache = ResultCache(tmp_path / "cache")
    clean_rec = {"id": "1", "correct": True, "tokens": 500, "think_tokens": 200, "finish": "stop",
                 "attempts": [{"mode": "think", "end": "stop", "tokens": 500}]}
    retry_rec = {"id": "2", "correct": True, "tokens": 9000, "think_tokens": 8000, "thinking_fallback_used": True,
                 "attempts": [{"mode": "think", "end": "budget", "tokens": 32769},
                              {"mode": "no-think", "end": "stop", "tokens": 9000}]}
    cache.store("M.gguf", weak_fp, old_qkey(item1, payload1), clean_rec, akey=akey1)
    cache.store("M.gguf", weak_fp, old_qkey(item2, payload2), retry_rec, akey=akey2)

    # Migrate weak -> strong: copies raw JSONL lines (including akey), leaves weak file intact
    copied = cache.migrate("M.gguf", weak_fp, strong_fp)
    assert copied == 2
    assert cache._path("M.gguf", weak_fp).exists()
    assert cache._path("M.gguf", strong_fp).exists()

    # Exact new question_key misses (includes no_think_*), but clean 1-attempt record hits via lookup_any_budget()
    assert cache.lookup("M.gguf", strong_fp, new_qkey1) is None
    hit = cache.lookup_any_budget("M.gguf", strong_fp, akey1, 32768, 36864)
    assert hit is not None and hit["correct"] is True and hit["id"] == "1"
    # 2-attempt no-think record misses lookup_any_budget() (must be re-asked under new caps)
    assert cache.lookup_any_budget("M.gguf", strong_fp, akey2, 32768, 36864) is None

    # Second call does nothing once strong file exists
    assert cache.migrate("M.gguf", weak_fp, strong_fp) == 0


# --------------------------------------------------------------------------- 9. settings UI missing .env.example
def test_settings_ui_missing_env_example(ui, tmp_path, monkeypatch):
    u = ui()
    monkeypatch.setattr(envspec, "EXAMPLE_PATH", tmp_path / "missing.env.example")
    code, _, body = _req(u.port, "GET", "/api/state")
    assert code == 500
    assert "'.env.example' not found next to benchmark.py" in body.get("error", "")


# --------------------------------------------------------------------------- 10. prefill 90k (92160) slot
def test_prefill_90k_slot_csv_json_dashboard_and_no_score_change(monkeypatch, tmp_path):
    from llmbench import reload as reload_mod
    from llmbench.config import PREFILL_SLOTS
    from llmbench.reporting import dashboard, json_out
    from llmbench.scoring import FIELDS

    assert PREFILL_SLOTS[92160] == "90k"
    # Append-only CSV header: prefill_90k_tps is appended at the end, existing order unchanged
    assert FIELDS[-1] == "prefill_90k_tps"
    assert FIELDS.index("prefill_128k_tps") == FIELDS.index("prefill_64k_tps") + 1
    assert "prefill_90k_tps" in json_out._GROUPS["context"]

    monkeypatch.setenv("PREFILL_CTX_TESTS", "65536,92160,131072")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    cfg = load_config()
    assert cfg.prefill_ctx_tests == (65536, 92160, 131072)

    # Zero scoring change: adding prefill_90k_tps does not alter score_agent or score_sweet
    def make_row(with_90k):
        r = blank("GLM-4.7-90k")
        r.update(ctx_size=92160, avg_tps=90.0, tech_tps=90.0, logic_tps=90.0, prefill_tps=3000.0,
                 prefill_64k_tps=830.0, vram_gb=14.0, vram_total_gb=16.0, vram_delta_gb=13.5,
                 eval_mmlu_pro_pct=80.0, eval_mmlu_pro_n=43, eval_toolcall_pct=95.0, eval_toolcall_n=43,
                 longctx_64k_pct=100.0, longctx_90k_pct=100.0)
        if with_90k:
            r["prefill_90k_tps"] = 610.0
        return r

    r_without, r_with = make_row(False), make_row(True)
    finalize([r_without], cfg)
    finalize([r_with], cfg)
    assert r_with["score_agent"] == r_without["score_agent"]
    assert r_with["score_sweet"] == r_without["score_sweet"]

    # JSON round-trip & dashboard META.prefill_lengths
    doc = build_report([r_with], cfg, {"id": "20261202_120000", "status": "complete"})
    assert doc["models"][0]["context"]["prefill_90k_tps"] == 610.0
    rows_back = reload_mod.rows_from_json(doc)
    assert rows_back[0]["prefill_90k_tps"] == 610.0

    out_html = tmp_path / "dash.html"
    dashboard.render_dashboard([r_with], cfg, out_html, "RAPL", "RTX 5070 Ti")
    html = out_html.read_text(encoding="utf-8")
    assert '"prefill_lengths": ["64k", "90k", "128k"]' in html
    assert '"prefill_90k_tps": 610.0' in html
