"""Tests for non-GGUF quantisation parsing, SECONDARY_NAME / engine auto-detection, and multi-model secondary servers."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llmbench import client, compare, diagnostics, estimate, reload as reload_mod
from llmbench.config import backend_label, load_config, secondary_label
from llmbench.reporting.dashboard import render_dashboard
from llmbench.reporting.json_out import write_json
from llmbench.scoring import _QUANT_BPW, blank, parse_quant, proxy_quality


# --------------------------------------------------------------------------- quantisation formats
@pytest.mark.parametrize("name,expected", [
    ("Qwen4-35B-A3B-NVFP4", "NVFP4"),
    ("gemma4-26b-a4b-nvfp4", "NVFP4"),
    ("Llama-3-70B-MXFP4", "MXFP4"),
    ("Model-27B-FP4", "FP4"),
    ("Model-27B-FP8", "FP8"),
    ("Model-27B-FP8_E4M3", "FP8_E4M3"),
    ("Model-27B-FP8_E4M3FN", "FP8_E4M3FN"),
    ("Model-27B-FP8_E5M2", "FP8_E5M2"),
    ("Model-27B-INT4", "INT4"),
    ("Model-27B-INT8", "INT8"),
    ("Model-27B-W4A16", "W4A16"),
    ("Model-27B-W8A8", "W8A8"),
    ("Model-27B-AWQ", "AWQ"),
    ("Model-27B-GPTQ", "GPTQ"),
    ("Model-27B-EXL2", "EXL2"),
    ("Model-27B-EXL3", "EXL3"),
    ("Model-27B-FP16", "FP16"),
    ("Qwen3.8-Flash-Next-IQ3", "IQ3"),
    ("Ternary-Bonsai-TQ2_0.gguf", "TQ2_0"),
    ("Qwen4-35B-A3B", "unknown"),
    ("gemma4-26b-a4b", "unknown"),
    ("Release-2026Q4-Model", "unknown"),
])
def test_parse_quant_supports_non_gguf_formats(name, expected):
    assert parse_quant(name) == expected
    if expected != "unknown":
        assert expected in _QUANT_BPW


def test_proxy_quality_handles_nvfp4():
    r = blank("Qwen4-35B-A3B-NVFP4")
    r.update(params_b=35.0, active_b=3.0, quant="NVFP4")
    q = proxy_quality(r)
    assert q is not None and q > 0


# --------------------------------------------------------------------------- engine auto-detection & model metadata
def test_detect_secondary_name_from_headers_models_and_endpoints():
    assert client.detect_secondary_name(headers={"Server": "Basalt/0.5.1"}) == "Basalt"
    assert client.detect_secondary_name(headers={"Server": "uvicorn"}) is None
    assert client.detect_secondary_name(headers={"Server": "BaseHTTP/0.6 Python/3.12.3"}) is None
    # known engine from owned_by beats generic or unknown HTTP library headers
    assert client.detect_secondary_name(
        headers={"Server": "BaseHTTP/0.6 Python/3.12.3"},
        models_data=[{"id": "Qwen4-35B-A3B", "owned_by": "basalt"}],
    ) == "Basalt"
    assert client.detect_secondary_name(
        headers={"Server": "SomeHTTPFramework/2.0"},
        models_data=[{"id": "m", "owned_by": "unsloth"}],
    ) == "Unsloth"
    assert client.detect_secondary_name(models_data=[{"id": "m", "owned_by": "vllm"}]) == "vLLM"
    assert client.detect_secondary_name(models_data=[{"id": "m", "owned_by": "openai"}]) is None
    assert client.detect_secondary_name(found={"/health": {"status": "ok", "engine": "basalt"}}) == "Basalt"
    assert client.detect_secondary_name(found={"/version": {"server": "strata/1.2"}}) == "Strata"


def test_extract_model_meta_reads_quant_and_ctx():
    m = client.extract_model_meta({"id": "Qwen4-35B-A3B", "quantization": "nvfp4", "max_model_len": 131072})
    assert m == {"quant": "NVFP4", "ctx": 131072}
    m2 = client.extract_model_meta({"id": "gemma4-26b-a4b", "details": {"dtype": "fp8", "context_length": 65536}})
    assert m2 == {"quant": "FP8", "ctx": 65536}
    # generic container format like "safetensors" is ignored
    assert client.extract_model_meta({"id": "x", "format": "safetensors"}) == {}


# --------------------------------------------------------------------------- multi-model secondary server
class _FakeResp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code = status
        self.ok = 200 <= status < 300
        self._body = body
        self.headers = headers or {}
        self.text = json.dumps(body) if body is not None else ""

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class _FakeSession:
    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    def get(self, url, **kw):
        return self.request("GET", url, **kw)

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw.get("json")))
        return self._handler(method, url, kw.get("json"))


def test_detect_backend_lists_all_secondary_models_and_detects_engine(monkeypatch):
    def handler(method, url, body):
        if ":8000" in url:
            raise requests.ConnectionError("refused")
        if url.endswith("/health"):
            return _FakeResp(200, {"status": "ok"}, headers={"Server": "Basalt/0.3"})
        if url.endswith("/v1/models"):
            return _FakeResp(200, {"data": [
                {"id": "Qwen4-35B-A3B", "quantization": "nvfp4", "max_model_len": 131072},
                {"id": "gemma4-26b-a4b", "quantization": "nvfp4"},
                {"id": "Qwen3.8-Flash-Next-IQ3"},
            ]})
        return _FakeResp(404)

    monkeypatch.setattr(client, "make_session", lambda cfg, backend: _FakeSession(handler))
    cfg = load_config()
    cfg.base_url = "http://h:8000"
    cfg.strata_url = "http://h:8080"
    cfg.secondary_name = None
    cfg.strata_model = None
    cfg.include_models = ()
    cfg.exclude_models = ("gemma4-26b-a4b",)
    cfg.model_filter = ""

    _, models = client.detect_backend(cfg)
    assert cfg.backend == "strata"
    assert models == ["Qwen4-35B-A3B", "Qwen3.8-Flash-Next-IQ3"]
    assert secondary_label(cfg) == "Basalt"
    assert backend_label(cfg) == "Basalt"
    assert cfg.strata_models_meta["Qwen4-35B-A3B"] == {"quant": "NVFP4", "ctx": 131072}


def test_check_servers_probes_first_listed_model(monkeypatch, capsys):
    seen_chat_models = []

    def handler(method, url, body):
        if ":8000" in url:
            raise requests.ConnectionError("refused")
        if url.endswith("/health"):
            return _FakeResp(200, {"status": "ok"}, headers={"Server": "Basalt/0.3"})
        if url.endswith("/v1/models"):
            return _FakeResp(200, {"data": [{"id": "Qwen4-35B-A3B"}, {"id": "gemma4-26b-a4b"}]})
        if url.endswith("/v1/chat/completions"):
            seen_chat_models.append(body["model"])
            return _FakeResp(200, {"choices": []})
        return _FakeResp(404)

    monkeypatch.setattr(diagnostics, "make_session", lambda cfg, backend: _FakeSession(handler))
    cfg = load_config()
    cfg.base_url = "http://h:8000"
    cfg.strata_url = "http://h:8080"
    cfg.secondary_name = None
    cfg.strata_model = None
    diagnostics._check_servers(cfg)
    out = capsys.readouterr().out
    assert seen_chat_models == ["Qwen4-35B-A3B"]
    assert "Secondary server: http://h:8080 (engine: Basalt)" in out
    assert "2 model(s) listed" in out
    assert "POST /v1/chat/completions (model=Qwen4-35B-A3B) -> HTTP 200" in out


def test_primary_server_detects_engine_and_reads_meta_n_ctx(monkeypatch, capsys):
    def handler(method, url, body):
        if url.endswith("/v1/models"):
            return _FakeResp(200, {"data": [
                {"id": "Qwen4-35B-A3B", "owned_by": "basalt", "meta": {"n_ctx": 131072}},
                {"id": "Qwen3.8-Flash-Next-IQ3", "owned_by": "basalt", "meta": {"n_ctx": 65536}},
            ]})
        return _FakeResp(404)

    monkeypatch.setattr(client, "make_session", lambda cfg, backend: _FakeSession(handler))
    monkeypatch.setattr(diagnostics, "make_session", lambda cfg, backend: _FakeSession(handler))
    cfg = load_config()
    cfg.base_url = "http://h:8080"
    cfg.server_name = None
    cfg.strata_url = None
    cfg.include_models = ()
    cfg.exclude_models = ()
    cfg.model_filter = ""

    sess, models = client.detect_backend(cfg)
    assert models == ["Qwen4-35B-A3B", "Qwen3.8-Flash-Next-IQ3"]
    assert backend_label(cfg) == "Basalt"
    assert client.get_ctx(cfg, sess, "Qwen4-35B-A3B", props={}) == 131072
    assert client.get_ctx(cfg, sess, "Qwen3.8-Flash-Next-IQ3", props={}) == 65536

    diagnostics._check_servers(cfg)
    out = capsys.readouterr().out
    assert "Main server: http://h:8080" in out
    assert "2 model(s) listed (engine: Basalt)" in out


def test_kv_precision_includes_int8_and_fp8():
    from llmbench.modelinfo import kv_at_least
    assert kv_at_least("int8", "q8_0") is True
    assert kv_at_least("fp8", "q8_0") is True
    assert kv_at_least("fp4", "q8_0") is False


def test_lowercase_active_params_and_model_path_and_api_n_params():
    from llmbench.modelinfo import _apply_api_and_path_meta
    from llmbench.scoring import parse_active
    assert parse_active("gemma4-26b-a4b") == 4.0

    # NVFP4 picked up from props["model_path"] when alias has no quant
    r = blank("Qwen4-35B-A3B")
    r["quant"] = "unknown"
    _apply_api_and_path_meta(r, "/models/basalt-packs/Qwen4-35B-A3B-NVFP4.basalt")
    assert r["quant"] == "NVFP4"

    # more specific IQ3_XXS from model_path upgrades bare IQ3 from alias
    r2 = blank("Qwen3.8-Flash-Next-IQ3")
    r2["quant"] = "IQ3"
    api_meta = client.extract_model_meta({"id": "Qwen3.8-Flash-Next-IQ3", "meta": {"n_params": 80_000_000_000, "n_ctx_train": 262144}})
    _apply_api_and_path_meta(r2, "/models/basalt-packs/Qwen3.8-FN-UD-IQ3_XXS.basalt", api_meta)
    assert r2["quant"] == "IQ3_XXS"
    assert r2["params_b"] == 80.0
    assert r2["n_ctx_train"] == 262144


# --------------------------------------------------------------------------- dashboard, json_out, reload, compare
def test_secondary_engine_name_flows_through_json_dashboard_reload_and_compare(tmp_path):
    cfg = load_config()
    cfg.output_dir = tmp_path
    cfg.backend = "strata"
    cfg.secondary_name = "Basalt"
    r = blank("Qwen4-35B-A3B-NVFP4")
    r.update(avg_tps=95.0, vram_gb=12.0, vram_total_gb=16.0, quant="NVFP4", params_b=35.0, active_b=3.0)

    jpath, _ = write_json([r], cfg, {"stamp": "20261208_100000", "status": "complete", "mode": "speed"}, "20261208_100000")
    doc = json.loads(jpath.read_text(encoding="utf-8"))
    assert doc["run"]["backend"] == "strata"
    assert doc["run"]["backend_name"] == "Basalt"
    assert doc["config"]["secondary_name"] == "Basalt"

    dash = tmp_path / "dash.html"
    render_dashboard([r], cfg, dash)
    html = dash.read_text(encoding="utf-8")
    assert '"backend": "Basalt"' in html and '"is_secondary": true' in html

    # reload preserves "Basalt" even when current .env has SECONDARY_NAME unset
    cfg2 = load_config()
    cfg2.output_dir = tmp_path
    cfg2.secondary_name = None
    reloaded = reload_mod.reload_dashboard(cfg2, str(jpath))
    assert '"backend": "Basalt"' in reloaded.read_text(encoding="utf-8")

    # compare labels the run as "Basalt ..."
    assert compare.label_of(doc, jpath).startswith("Basalt ")
    # legacy JSON (no backend_name and no secondary_name) still labels as "Strata"
    legacy = json.loads(jpath.read_text(encoding="utf-8"))
    legacy["run"].pop("backend_name", None)
    legacy["config"].pop("secondary_name", None)
    assert compare.label_of(legacy, jpath).startswith("Strata ")


# --------------------------------------------------------------------------- engine-aware launch flags & RAM spill
def test_basalt_and_vllm_launch_flags_and_kv_precision():
    from llmbench.modelinfo import _apply_launch, kv_at_least
    from llmbench.telemetry.host import parse_launch_args

    basalt_argv = ["--serve", "--model", "/models/basalt-packs/Qwen3.8-FN-UD-IQ3_XXS.basalt",
                   "--kv", "int8", "--resident-budget-gib", "38", "--vram-reserve-mib", "1650",
                   "--max-context", "65536", "--gpu", "0"]
    info = parse_launch_args(basalt_argv, exe="basalt")
    assert info["engine"] == "basalt"
    assert info["ctx"] == 65536
    assert info["ctk"] == "int8" and info["ctv"] == "int8"
    assert info["resident_budget_gib"] == 38.0

    r = blank("Qwen3.8-Flash-Next-IQ3")
    _apply_launch(r, info)
    assert r["kv_type"] == "int8"
    assert r["offload"] == "resident-budget 38G"
    assert r["ubatch"] is None and r["batch"] is None and r["flash_attn"] is None and r["jinja"] is None
    assert kv_at_least("int8", "q8_0") is True
    assert kv_at_least("fp8", "q8_0") is True
    assert kv_at_least("fp8_e4m3", "q8_0") is True
    assert kv_at_least("fp4", "q8_0") is False
    assert kv_at_least("int4", "q8_0") is False

    # Basalt without explicit offload flag must NOT claim offload="none" or fake f16 KV
    info2 = parse_launch_args(["--serve", "--model", "/models/Gemma-4.basalt", "--kv", "fp8", "--max-context", "131072"],
                              exe="basalt")
    r2 = blank("gemma4-26b-a4b")
    _apply_launch(r2, info2)
    assert r2["offload"] == ""
    assert r2["kv_type"] == "fp8"

    # vLLM flags
    vinfo = parse_launch_args(["--model", "Qwen/Qwen3", "--max-model-len", "65536",
                               "--kv-cache-dtype", "fp8_e4m3", "--cpu-offload-gb", "12"], exe="vllm")
    assert vinfo["engine"] == "vllm"
    assert vinfo["ctx"] == 65536
    assert vinfo["ctk"] == "fp8_e4m3"
    rv = blank("Qwen3")
    _apply_launch(rv, vinfo)
    assert rv["kv_type"] == "fp8_e4m3"
    assert rv["offload"] == "cpu-offload 12G"


def test_basalt_ram_spill_not_zeroed_when_main_server():
    from llmbench.modelinfo import _apply_launch
    from llmbench.scoring import finalize
    from llmbench.telemetry.host import parse_launch_args

    cfg = load_config()
    cfg.ram_overhead_gb = None
    cfg.spill_threshold_gb = 2.0

    r1 = blank("Qwen4-35B-A3B")
    _apply_launch(r1, parse_launch_args(["--serve", "--model", "/m/q.basalt", "--kv", "int8", "--ple-io", "direct"],
                                        exe="basalt"))
    r1.update(status="ok", tech_tps=290.0, logic_tps=280.0, vram_gb=14.0, vram_total_gb=16.0, ram_proc_gb=21.6)

    r2 = blank("gemma4-26b-a4b")
    _apply_launch(r2, parse_launch_args(["--serve", "--model", "/m/g.basalt", "--kv", "fp8"], exe="basalt"))
    r2.update(status="ok", tech_tps=290.0, logic_tps=275.0, vram_gb=13.4, vram_total_gb=16.0, ram_proc_gb=6.9)

    r3 = blank("Qwen3.8-Flash-Next-IQ3")
    _apply_launch(r3, parse_launch_args(["--serve", "--model", "/m/fn.basalt", "--kv", "int8",
                                         "--resident-budget-gib", "38"], exe="basalt"))
    r3.update(status="ok", tech_tps=100.0, logic_tps=110.0, vram_gb=14.2, vram_total_gb=16.0, ram_proc_gb=45.6)

    finalize([r1, r2, r3], cfg)
    assert r1["ram_overhead_gb"] is None
    assert r1["ram_spill_gb"] == pytest.approx(21.6)
    assert r2["ram_spill_gb"] == pytest.approx(6.9)
    assert r3["ram_spill_gb"] == pytest.approx(45.6)

    # With explicit RAM_OVERHEAD_GB, baseline is subtracted for both explicit and auto-offload models
    cfg.ram_overhead_gb = 2.0
    finalize([r1, r2, r3], cfg)
    assert r1["ram_spill_gb"] == pytest.approx(19.6)
    assert r2["ram_spill_gb"] == pytest.approx(4.9)
    assert r3["ram_spill_gb"] == pytest.approx(43.6)


def test_get_props_falls_back_to_root_props_for_direct_engines():
    cfg = load_config()
    cfg.backend = "llama-swap"
    cfg.base_url = "http://basalt:8080"

    def handler(method, url, body):
        if url == "http://basalt:8080/upstream/Qwen4-35B-A3B/props":
            return _FakeResp(404)
        if url == "http://basalt:8080/props":
            return _FakeResp(200, {"default_generation_settings": {"n_ctx": 131072}, "n_params": 35_000_000_000})
        return _FakeResp(404)

    props = client.get_props(cfg, _FakeSession(handler), "Qwen4-35B-A3B")
    assert props["default_generation_settings"]["n_ctx"] == 131072
    assert client.extract_model_meta(props)["params_b"] == 35.0


def test_engine_aware_sampling_and_inflight_wording():
    from llmbench.config import sampling_label
    from llmbench.evals.runner import inflight_cap

    cfg = load_config()
    cfg.eval_temperature = None
    cfg.eval_concurrency = 4
    cfg.server_name = "Basalt"
    assert sampling_label(cfg, "Qwen4-35B-A3B", ["--serve", "--kv", "int8"]) == "server: Basalt defaults"

    me = SimpleNamespace(slots=None, ctx=131072, kv_unified=None, r={"_launch_engine": "basalt"})
    want, why = inflight_cap(cfg, me, "mmlu_pro", [{"prompt": "hello", "kind": "mc"}])
    assert want == 1 or "--kv-unified not seen" not in why
    me_small = SimpleNamespace(slots=None, ctx=65536, kv_unified=None, r={"_launch_engine": "basalt"})
    items = [{"prompt": "x" * 100, "kind": "mc"}] * 4
    _, why2 = inflight_cap(cfg, me_small, "mmlu_pro", items)
    assert "--kv-unified not seen" not in why2
    assert "KV pool assumed shared" in why2
