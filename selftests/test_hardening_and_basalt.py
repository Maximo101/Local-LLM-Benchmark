"""Tests for security hardening, Basalt fidelity, long-ctx early-skip, and tie-zone awareness."""
from __future__ import annotations

import json
import os
import stat
from types import SimpleNamespace

import pytest

from llmbench import cli, modelinfo, scoring, speed
from llmbench.client import extract_model_meta
from llmbench.config import load_config
from llmbench.evals import longctx
from llmbench.evals.cache import ResultCache
from llmbench.reporting.json_out import build_report
from llmbench.scoring import blank, tie_lines
from selftests.test_ui import _req, ui


def test_atomic_run_lock_permissions_and_stale_replace(tmp_path):
    cfg = SimpleNamespace(output_dir=tmp_path)
    p = cli.run_lock(cfg, tmp_path / "run.log", exclusive=True)
    assert p is not None and p.exists()
    if os.name == "posix":
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
    # Stale lock (dead PID) is atomically replaced
    p.write_text(json.dumps({"pid": 99999999, "started": "2026-01-01 00:00:00", "host": ""}), encoding="utf-8")
    p2 = cli.run_lock(cfg, tmp_path / "run2.log", exclusive=True)
    assert p2 == p
    assert json.loads(p.read_text(encoding="utf-8"))["pid"] == os.getpid()
    cli.release_lock(p)
    assert not p.exists()


def test_json_report_redaction_preserves_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("SERVER_URL", "http://192.168.2.200:8080")
    monkeypatch.setenv("HA_URL", "http://192.168.2.200:8123")
    monkeypatch.setenv("NOTIFY_URL", "http://192.168.2.200:8123/api/webhook/secret")
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "results"))
    cfg = load_config()
    cfg.ha_cpu_entity = "sensor.rossiserver_cpu_power"
    cfg.gguf_search_dirs = ("/mnt/AI-Models",)
    r = blank("Demo-35B-A3B")
    r.update(status="ok", score_agent=97.19, avg_tps=293.5)
    info = {
        "stamp": "20261211_124231",
        "artifacts": {
            "log": "/mnt/user/scripts/llama/results/benchmark_20261211_124231.log",
            "json": "/mnt/user/scripts/llama/results/benchmark_20261211_124231.json",
        },
    }
    doc = build_report([r], cfg, info, redact=True)
    assert doc["run"]["base_url"] == "http://<redacted>"
    assert doc["config"]["base_url"] == "http://<redacted>"
    assert doc["config"]["ha_url"] == "http://<redacted>"
    assert doc["config"]["ha_cpu_entity"] == "<redacted>"
    assert doc["config"]["notify_url"] == "http://<redacted>"
    assert doc["config"]["output_dir"] == "<redacted>"
    assert doc["config"]["gguf_search_dirs"] == []
    assert doc["artifacts"]["log"] == "benchmark_20261211_124231.log"
    assert doc["models"][0]["scores"]["score_agent"] == 97.19
    assert "192.168.2.200" not in json.dumps(doc)
    assert "rossiserver" not in json.dumps(doc).lower()


def test_result_cache_private_permissions(tmp_path):
    cache_dir = tmp_path / "cache"
    c = ResultCache(cache_dir)
    c.store("DemoModel", "fp123", "qk1", {"correct": True, "reason": "ok"})
    if os.name == "posix":
        assert stat.S_IMODE(cache_dir.stat().st_mode) == 0o700
        files = list(cache_dir.glob("*.jsonl"))
        assert len(files) == 1
        assert stat.S_IMODE(files[0].stat().st_mode) == 0o600


def test_ui_post_rejects_cross_site_sec_fetch_site(ui):
    u = ui(token="")
    body = {"values": {}}
    st_bad, _, _ = _req(u.port, "POST", "/api/check", body, headers={"Sec-Fetch-Site": "cross-site"})
    assert st_bad == 403
    st_ok, _, _ = _req(u.port, "POST", "/api/check", body, headers={"Sec-Fetch-Site": "same-origin"})
    assert st_ok == 200


def test_cache_test_reports_none_when_server_omits_cache_n(monkeypatch):
    cfg = SimpleNamespace(prefill_words=100, timeout_logic=30.0)
    calls = iter([
        {"cache_n": None, "prompt_n": 120, "ttft_ms": 1000.0},
        {"cache_n": None, "prompt_n": 130, "ttft_ms": 50.0},
    ])
    monkeypatch.setattr(speed, "measure", lambda *a, **kw: next(calls))
    res = speed.cache_test(cfg, None, None, None, None, "BasaltModel")
    assert res["hit"] is None
    assert res["speedup"] == pytest.approx(20.0)


def test_basalt_sidecar_config_and_file_size(tmp_path, monkeypatch):
    pack = tmp_path / "Cyber-Frost-35B.basalt"
    pack.write_bytes(b"\x00" * 4096)
    (tmp_path / "config.json").write_text(json.dumps({
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 48,
        "max_position_embeddings": 131072,
        "quantization_config": {"quant_method": "NVFP4"},
    }), encoding="utf-8")
    r = blank("Cyber-Frost-35B")
    assert r["arch"] is None
    cfg = SimpleNamespace(gguf_inspect=True, gguf_path_map=[], gguf_search_dirs=[str(tmp_path)],
                          strata_models_meta={}, server_name="basalt")
    monkeypatch.setattr(modelinfo, "get_props", lambda *a, **kw: {"model_path": str(pack), "n_ctx": 131072})
    monkeypatch.setattr(modelinfo, "_launch", lambda *a, **kw: (None, "none"))
    modelinfo.collect(cfg, None, None, "Cyber-Frost-35B", r, strata=False, warned={"launch": True})
    assert r["arch"] == "MoE"
    assert r["expert_count"] == 128
    assert r["expert_used"] == 8
    assert r["n_layers"] == 48
    assert r["n_ctx_train"] == 131072
    assert r["quant"] == "NVFP4"
    assert r["gguf_gb"] == pytest.approx(4096 / (1024 ** 3))

    props_meta = extract_model_meta({"num_local_experts": 64, "num_experts_per_tok": 4, "num_hidden_layers": 32})
    assert props_meta["arch"] == "MoE"
    assert props_meta["expert_count"] == 64
    assert props_meta["expert_used"] == 4
    assert props_meta["n_layers"] == 32


def test_longctx_skips_non_basis_length_after_earlier_fail(monkeypatch):
    asked_lengths = []

    def fake_ask(cfg, session, model, prompt, timeout, max_tokens=None, no_think_mode="enable_thinking"):
        n_tok = len(prompt.split())
        asked_lengths.append(n_tok)
        # First length (32k) passes 100%, 64k and 90k fail 0%
        return ("", n_tok, {"cache_n": 0})

    monkeypatch.setattr(longctx, "_ask", fake_ask)
    scores_by_call = iter([1.0, 0.0, 0.0])
    monkeypatch.setattr(longctx, "score_reply", lambda *a, **kw: next(scores_by_call))
    cfg = SimpleNamespace(
        longctx_kv_min="q8_0",
        longctx_kv_action="flag",
        longctx_lengths=[32768, 65536, 92160, 131072],
        longctx_trials=1,
        longctx_keys=4,
        longctx_borderline_trials=0,
        agent_ctx_pass_pct=75.0,
        agent_longctx_basis="64k,90k",
        defer_prefill=(92160, 131072),
        eval_timeout=60.0,
        eval_seed=42,
    )
    r = blank("Gemma4")
    r.update(kv_type="fp8", tok_per_word=1.0, prefill_depth_tps=2891.1, agent_ttft_s=2.2)
    longctx.run_longctx(cfg, None, r, ctx=131072)
    assert r["longctx_32k_pct"] == 100.0
    assert r["longctx_64k_pct"] == 0.0
    assert r["longctx_90k_pct"] == 0.0
    assert r["longctx_128k_pct"] is None
    assert len(asked_lengths) == 3
    assert "128k: skipped" in (r.get("longctx_note") or "")


def test_tie_zone_marks_close_top_models_even_with_zero_miss_cost(monkeypatch):
    cfg = load_config()
    a, b, c = blank("Top1"), blank("Top2"), blank("Third")
    a.update(status="ok", score_agent=97.19, agent_quality=100.0, rank_state="ranked")
    b.update(status="ok", score_agent=97.01, agent_quality=100.0, rank_state="ranked")
    c.update(status="ok", score_agent=94.21, agent_quality=99.88, rank_state="ranked")
    rows = [a, b, c]
    monkeypatch.setattr(scoring, "one_miss_cost",
                        lambda results, cfg: {"Top1": (0.0, False), "Top2": (0.0, False), "Third": (0.21, False)})
    scoring._fill_ties(rows, cfg)
    assert a["agent_tie_with"] == "Top2"
    assert b["agent_tie_with"] is None
    lines = tie_lines(rows)
    assert any("Top1 97.19 vs Top2 97.01" in ln and "both in quality tie zone" in ln for ln in lines)
