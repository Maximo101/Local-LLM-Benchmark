"""What the server actually loaded: launch flags, /props and the GGUF header, flattened into result-row fields.

Sources, in order of trust:
  1. the llama-server process's command line (/proc/<pid>/cmdline; the RAM sampler already finds the process)
  2. llama-swap's /running entry, if it includes the command (used when /proc is not readable)
  3. llama-server's /props (n_ctx, model_path, total_slots)
  4. the GGUF file header (architecture, experts, attention layout, total/active params, file size)
Everything is optional: a missing source leaves its columns blank and prints one warning per run.
"""
from __future__ import annotations

import os

from .client import get_props, props_ctx, running_cmd
from .gguf import KV_PRECISION, GGUFError, find_readable, inspect, kv_bytes
from .telemetry.host import offload_summary, parse_launch_args

_CACHE: dict = {}           # GGUF path -> inspect() result (a model benchmarked twice is read once)
GB = 1024 ** 3


def kv_label(k, v):
    """'q8_0' when K and V match, 'q8_0/q4_0' when they differ, None when unknown."""
    if not k and not v:
        return None
    k, v = k or "f16", v or "f16"
    return k if k == v else f"{k}/{v}"


def kv_rank(label):
    """Precision rank of a KV label (the LOWER of K and V). None if unknown."""
    if not label:
        return None
    ranks = [KV_PRECISION.get(x) for x in label.split("/")]
    return None if None in ranks else min(ranks)


def kv_at_least(label, minimum):
    """True / False when both are known, None when the model's KV type is unknown."""
    a, b = kv_rank(label), KV_PRECISION.get(minimum)
    return None if a is None or b is None else a >= b


def _launch(cfg, session, host, model, strata):
    if strata:
        return None, "none"
    hint = getattr(cfg, "server_name", None) or getattr(cfg, "server_name_detected", None)
    info = host.ram.launch_info() if host is not None else None
    if info:
        if hint and info.get("engine") == "llama.cpp":
            from .telemetry.host import detect_launch_engine
            info["engine"] = detect_launch_engine(info.get("argv") or [], engine_hint=hint)
        return info, "process"
    argv = running_cmd(cfg, session, model)
    if argv:
        exe = os.path.basename(argv[0]) if argv and not argv[0].startswith("-") else None
        args = argv[1:] if argv and not argv[0].startswith("-") else argv
        info = parse_launch_args(args, exe=exe, engine_hint=hint)
        info["pid"] = None
        return info, "/running"
    return None, "none"


def infer_kv_unified(props, configured_ctx=None, argv_kv_unified=None, argv_parallel=None):
    """Determine whether llama-server shares one KV pool across slots.
    Prefers /props when total_slots > 1 and the configured context (-c) is known:
      - n_ctx >= configured_ctx (within 5%): every slot sees the full context -> shared pool (True)
      - n_ctx <= configured_ctx / total_slots (within 15%): pool is divided per slot -> split (False)
    Falls back to launch argv only when /props cannot decide."""
    props = props or {}
    slots = props.get("total_slots")
    p_ctx = props_ctx(props)
    if slots and slots > 1 and p_ctx and configured_ctx:
        if p_ctx >= configured_ctx * 0.95:
            return True
        if p_ctx <= (configured_ctx / slots) * 1.15:
            return False
    if argv_kv_unified is not None:
        return argv_kv_unified
    if argv_parallel not in (None, -1):
        return False                    # explicit -np N without -kvu: every slot owns ctx / N
    return None


def _apply_launch(r, info):
    engine = info.get("engine") or "llama.cpp"
    is_llama = engine == "llama.cpp"
    r["_launch_engine"] = engine
    r["offload"] = offload_summary(info) or ("none" if is_llama else "")
    r["kv_type"] = kv_label(info["ctk"], info["ctv"]) or ("f16" if is_llama else None)
    r["flash_attn"] = info["fa"] or ("auto" if is_llama else None)
    r["ngl"] = info["ngl"]
    r["n_cpu_moe"] = info["n_cpu_moe"]
    r["ubatch"] = info["ubatch"] or (512 if is_llama else None)
    r["batch"] = info["batch"] or (2048 if is_llama else None)
    r["parallel"] = info["parallel"]
    r["kv_unified"] = info.get("kv_unified")
    if r["kv_unified"] is None and info.get("parallel") not in (None, -1):
        r["kv_unified"] = False         # explicit -np N without -kvu: every slot owns ctx / N
    r["_launch_argv"] = info.get("argv")
    r["mmproj"] = os.path.basename(info["mmproj"]) if info["mmproj"] else None
    r["jinja"] = info["jinja"] if is_llama else (True if info["jinja"] else None)
    r["override_tensor"] = info["ot"]


def _apply_gguf(cfg, r, g, kv):
    r["gguf_gb"] = g["file_bytes"] / GB
    r["bpw"] = g["bpw"]
    r["gguf_arch"] = g["gguf_arch"]
    r["attn_type"] = g.get("attn_type")
    r["n_layers"] = g.get("n_layers")
    r["full_attn_layers"] = g.get("full_attn_layers")
    r["swa_layers"] = g.get("swa_layers")
    r["n_ctx_train"] = g.get("n_ctx_train")
    r["expert_count"], r["expert_used"] = g.get("expert_count"), g.get("expert_used")
    if g.get("params_total"):
        r["params_b"] = round(g["params_total"] / 1e9, 1)
    if g.get("params_active"):
        r["active_b"] = round(g["params_active"] / 1e9, 1)
    r["arch"] = "MoE" if g.get("expert_count") else "Dense"
    k, v = (kv.split("/") + [kv])[:2] if kv else ("f16", "f16")
    per_tok, swa_fixed = kv_bytes(g, k, v)
    if per_tok is not None:
        r["kv_kib_token"] = per_tok / 1024
        r["kv_swa_gb"] = (swa_fixed or 0) / GB or None
        r["kv_approx"] = bool(g.get("kv_approx")) or not kv       # KV type unknown: f16 assumed


def _apply_api_and_path_meta(r, path, *metas):
    """Fill missing quant / params_b / active_b / n_ctx_train / file size from /v1/models, /props, and model_path."""
    from .scoring import parse_active, parse_params, parse_quant
    for meta in metas:
        if not meta:
            continue
        if meta.get("quant") and (not r.get("quant") or r["quant"] == "unknown"):
            r["quant"] = meta["quant"]
        if meta.get("params_b") and not r.get("params_b"):
            r["params_b"] = meta["params_b"]
        if meta.get("active_b") and not r.get("active_b"):
            r["active_b"] = meta["active_b"]
            r["arch"] = "MoE"
        if meta.get("expert_count") and not r.get("expert_count"):
            r["expert_count"] = meta["expert_count"]
            r["arch"] = "MoE"
        if meta.get("expert_used") and not r.get("expert_used"):
            r["expert_used"] = meta["expert_used"]
        if meta.get("n_layers") and not r.get("n_layers"):
            r["n_layers"] = meta["n_layers"]
        if meta.get("arch") and (not r.get("arch") or r["arch"] == "Dense"):
            r["arch"] = meta["arch"]
        if meta.get("n_ctx_train") and not r.get("n_ctx_train"):
            r["n_ctx_train"] = meta["n_ctx_train"]
        if meta.get("file_bytes") and not r.get("gguf_gb"):
            r["gguf_gb"] = meta["file_bytes"] / GB
    if path:
        base = os.path.basename(path)
        qp = parse_quant(base)
        cur = r.get("quant")
        if qp != "unknown" and (not cur or cur == "unknown" or qp.startswith(cur + "_")):
            r["quant"] = qp
        if not r.get("params_b"):
            r["params_b"] = parse_params(base)
        if not r.get("active_b"):
            ab = parse_active(base)
            if ab:
                r["active_b"] = ab
                r["arch"] = "MoE"


def _inspect_sidecar_config(real):
    """Best-effort metadata from a sibling config.json next to a non-GGUF model file (.basalt / .safetensors).
    Reads at most 256 KB and never raises."""
    import json
    from .scoring import parse_quant
    cfg_path = os.path.join(os.path.dirname(real), "config.json")
    try:
        if not os.path.isfile(cfg_path) or os.path.getsize(cfg_path) > 262_144:
            return {}
        with open(cfg_path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    for k in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
        v = data.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and v > 1:
            out["expert_count"] = v
            out["arch"] = "MoE"
            break
    for k in ("num_experts_per_tok", "num_experts_per_token", "top_k"):
        v = data.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 64:
            out["expert_used"] = v
            break
    for k in ("num_hidden_layers", "n_layer", "num_layers"):
        v = data.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 1024:
            out["n_layers"] = v
            break
    for k in ("max_position_embeddings", "n_positions", "seq_length"):
        v = data.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and 512 <= v <= 16_777_216:
            out["n_ctx_train"] = v
            break
    qcfg = data.get("quantization_config")
    if isinstance(qcfg, dict):
        for k in ("quant_method", "format", "dtype", "weights"):
            v = qcfg.get(k)
            if isinstance(v, str) and v.strip():
                q = parse_quant(v)
                if q != "unknown":
                    out["quant"] = q
                    break
    return out


def collect(cfg, session, host, model, r, strata, warned):
    """Fill r with launch flags, /props and GGUF facts. `warned` is a per-run dict so each warning prints once."""
    from .client import extract_model_meta
    props = get_props(cfg, session, model)
    model_meta = (getattr(cfg, "strata_models_meta", None) or {}).get(model) or {}
    props_meta = extract_model_meta(props)
    meta_ctx = model_meta.get("ctx")
    r["ctx_size"] = props_ctx(props) or (cfg.strata_ctx or meta_ctx or cfg.strata_ctx_detected if strata else meta_ctx)
    if props.get("build_info"):
        r["build_info"] = str(props["build_info"])[:80]     # v2.3.1: which llama.cpp build produced these speeds
    if props.get("total_slots"):
        r["parallel"] = props["total_slots"]
    info, source = _launch(cfg, session, host, model, strata)
    if info:
        _apply_launch(r, info)
        r["ctx_size"] = r["ctx_size"] or info["ctx"]
        if props.get("total_slots"):
            r["parallel"] = props["total_slots"]
        r["kv_unified"] = infer_kv_unified(props, info.get("ctx"), info.get("kv_unified"), info.get("parallel"))
    elif not strata and not warned.get("launch"):
        warned["launch"] = True
        print("  [warn] launch flags not readable (no matching process in /proc, and /running shows no command): "
              "KV type, -fa, -ub/-b and CPU offload are blank. Run on the server host, as root, and check "
              "RAM_PROCESS_PATTERN with --check")
    path = (info or {}).get("model_path") or props.get("model_path")
    _apply_api_and_path_meta(r, path, model_meta, props_meta)
    if not cfg.gguf_inspect:
        return
    if not path:
        return
    real = find_readable(path, (info or {}).get("pid"), cfg.gguf_path_map, cfg.gguf_search_dirs)
    if not real:
        if not warned.get("gguf"):
            warned["gguf"] = True
            print(f"  [warn] model file not readable from here ({path}): GGUF size, BPW and architecture are blank. "
                  "Run as root (reads it through /proc/<pid>/root) or set GGUF_PATH_MAP=/container/path=/host/path")
        return
    r["_gguf_path"] = real                      # for the result-cache fingerprint (never exported)
    from .evals.cache import file_identity
    ident = file_identity(real)
    if ident:
        r["_gguf_identity"] = ident             # computed while /proc/<pid>/root is alive (eval phase runs after unload)
    if real.lower().endswith((".basalt", ".safetensors", ".bin", ".pt")):
        if not r.get("gguf_gb"):
            try:
                r["gguf_gb"] = os.path.getsize(real) / GB
            except OSError:
                pass
        sidecar = _inspect_sidecar_config(real)
        if sidecar:
            _apply_api_and_path_meta(r, None, sidecar)
        return
    try:
        if real not in _CACHE:
            _CACHE[real] = inspect(real)
        g = _CACHE[real]
    except (OSError, GGUFError, ValueError) as e:
        if not warned.get("gguf_err"):
            warned["gguf_err"] = True
            print(f"  [warn] could not read the GGUF header of {real}: {e}")
        return
    _apply_gguf(cfg, r, g, r.get("kv_type"))
    mm = (info or {}).get("mmproj")
    if mm:
        mreal = find_readable(mm, (info or {}).get("pid"), cfg.gguf_path_map, cfg.gguf_search_dirs)
        if mreal:
            try:
                r["mmproj_gb"] = os.path.getsize(mreal) / GB
            except OSError:
                pass


def max_ctx_at(r, pct):
    """Context (tokens) that would fit with VRAM at `pct` % of the GPU, from the measured VRAM at the loaded context
    and the KV cost per token: ctx + (pct% x total - measured) / bytes-per-token. None when KV is not on the GPU
    (-nkvo), or a figure is missing. Capped at the model's training context."""
    kib, ctx, used, total = r.get("kv_kib_token"), r.get("ctx_size"), r.get("vram_gb"), r.get("vram_total_gb")
    if not kib or not ctx or used is None or not total or "KV on CPU" in (r.get("offload") or ""):
        return None
    extra = (pct / 100 * total - used) * GB / (kib * 1024)
    n = int(max(0, ctx + extra) // 1024 * 1024)
    return min(n, int(r["n_ctx_train"])) if r.get("n_ctx_train") else n
