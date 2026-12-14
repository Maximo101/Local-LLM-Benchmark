"""--estimate: predict how long a run with the current .env settings would take, before starting it.

Sources, best first, per model:
  1. earlier runs of this tool: every benchmark_*.json in OUTPUT_DIR (newest wins per model and field). v2.1 runs
     carry measured per-phase seconds; v2.0 runs still give tok/s, prefill tok/s by length, load time, and per
     dataset the seconds and tokens per question.
  2. a batch-probe result (results/batch_probe_*.json) for the gain of EVAL_CONCURRENCY > 1.
  3. otherwise a rough model: generation tok/s from the model's size and quantisation (parsed from its name) on a
     card with ESTIMATE_GPU_BW_GBS of memory bandwidth (default auto: the detected GPU in gpubw.GPU_TABLE, else 670
     GB/s), and typical tokens per
     question for each dataset (thinking models write 4-10x more than non-thinking ones).
Every line says which source it used. Nothing is sent to the models; only GET /v1/models is used, if reachable.
"""
from __future__ import annotations

import glob
import json
from copy import copy
import math
import os
from pathlib import Path

from . import gpubw
from .common import fmt_hr_m_s, median
from .config import EVAL_SPECS, LONGCTX_SLOTS, PREFILL_SLOTS, PROFILE_ROWS, depth_for, funnel_stages, rows_for, stage_rows
from .scoring import parse_active, parse_params, parse_quant, _QUANT_BPW

# typical tokens generated per question (all attempts): (thinking model, non-thinking model).
# Calibrated on a real run (RTX 5070 Ti, 19 models, profile moderate, 2026-11-07): effective tokens per question
# (seconds x tok/s) had medians of MMLU-Pro ~4,100, HumanEval ~2,600, MBPP ~3,000, tool calling ~130, with nearly
# every model thinking. GPQA, LiveCodeBench, GSM8K and MATH are scaled from those by their usual ratios (unmeasured).
TYPICAL_TOK = {"gpqa": (10000, 700), "mmlu_pro": (4400, 450), "humaneval": (2800, 350), "mbpp": (3200, 300),
               "livecodebench": (12000, 900), "gsm8k": (2000, 250), "math": (5500, 600), "toolcall": (130, 130)}
THINKING_SHARE = 0.9          # share of models assumed to think, when nothing is known
AVAILABLE = {"gpqa": 198, "mmlu_pro": 12032, "humaneval": 164, "mbpp": 500, "livecodebench": 1055, "gsm8k": 1319,
             "math": 500, "toolcall": 96}          # tool calling: the built-in pool (v2.3.6; 32 before)
SANDBOX_S = 1.5               # seconds per program run in Docker (hidden by pipelined grading in v2.1)
FUNNEL_SURVIVE = 0.85         # share of models assumed to pass each funnel gate when no earlier run says (v2.4:
                              # was 0.5; the v2.3.3 gate with its margin keeps most of a crowded field: 2026-11-16
                              # and -19 kept 87-100% at each gate)


def _history(cfg):
    """{model: merged row-like dict} from earlier JSON exports, newest first."""
    files = sorted(glob.glob(str(cfg.output_dir / "benchmark_*.json")), key=os.path.getmtime, reverse=True)
    out = {}
    for f in files[:30]:
        try:
            doc = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for m in doc.get("models") or []:
            if m.get("status") != "ok":
                continue
            h = out.setdefault(m["model"], {"_sources": []})
            h["_sources"].append(Path(f).name)
            flat = {}
            for group, vals in m.items():                     # every flat group (speed, launch, budget, timing...)
                if isinstance(vals, dict) and group not in ("evaluation", "other"):
                    flat.update({k: v for k, v in vals.items() if v is not None and not isinstance(v, dict)})
            for k, d in ((m.get("evaluation") or {}).get("datasets") or {}).items():
                for f2, v in d.items():
                    if v is not None:
                        flat[f"eval_{k}_{f2}"] = v
            for k, v in flat.items():
                h.setdefault(k, v)                   # newest file wins
    return out


def _probe(cfg):
    """{model: {level: steady-state gain}} from batch_probe_*.json (recomputed, so older probe files count too)."""
    from .batchprobe import steady_gain
    files = [f for f in glob.glob(str(cfg.output_dir / "batch_probe_*.json")) if not f.endswith("_details.jsonl")]
    files.sort(key=os.path.getmtime, reverse=True)
    gains = {}
    for f in files[:10]:
        try:
            doc = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for m in doc.get("models") or []:
            base = next((x for x in m.get("levels") or [] if x.get("level") == 1), None)
            for lvl in m.get("levels") or []:
                g = steady_gain(lvl, base) if base else None
                gains.setdefault(m["model"], {}).setdefault(lvl["level"], g)
    return gains


def _class_gain(gains, history, model, level):
    """Gain for a model the probe did not cover: the median gain of probed models in the same class (fully on the
    GPU vs partly on the CPU, from the launch flags), else of all probed models, else 1 (no speed-up assumed)."""
    if level <= 1:
        return 1.0, "x1"
    own = (gains.get(model) or {}).get(level)
    if own:
        return own, "probe"
    off = lambda m: (history.get(m) or {}).get("offload") not in (None, "none")
    same = [g[level] for m, g in gains.items() if g.get(level) and off(m) == off(model)]
    pool = same or [g[level] for g in gains.values() if g.get(level)]
    if not pool:
        return 1.0, "no probe"
    from statistics import median
    return round(median(pool), 2), "probe class" if same else "probe median"


def _skipped(cfg, h):
    """Why EVAL_SKIP_INELIGIBLE would skip this model's evals, judged from its last results (or None)."""
    if cfg.eval_skip_ineligible == "false" or not h:
        return None
    if h.get("ctx_ok") is False:
        return "below MIN_CTX"
    if h.get("budget_pass") is False and (cfg.eval_skip_ineligible == "true" or cfg.budget_podium_pass_only) \
            and cfg.budget:
        return f"budget: {h.get('budget_fails') or 'fails'}"
    return None


def _guess_tps(model, bw):
    """Rough single-stream tok/s: bandwidth / bytes read per token (active params x bits per weight), at ~60%."""
    p = parse_params(model)
    if not p:
        return None
    active = parse_active(model) or p
    bpw = _QUANT_BPW.get(parse_quant(model).upper(), 4.8)
    return 0.6 * bw / max(0.3, active * bpw / 8)


def _prefill_s(tokens, h, guess_tps):
    """Seconds to prefill `tokens`: measured prefill tok/s at the nearest length, else ~40x generation speed,
    falling with length."""
    best = None
    for n, slot in PREFILL_SLOTS.items():
        v = h.get(f"prefill_{slot}_tps")
        if v and (best is None or abs(math.log(n / tokens)) < abs(math.log(best[0] / tokens))):
            best = (n, v)
    if best:
        return tokens / best[1]
    base = h.get("prefill_tps") or (guess_tps or 50) * 40
    return tokens / (base / (1 + math.log2(max(1, tokens / 4096)) * 0.35))


def _eval_secs(cfg, h, key, tps, conc_gain):
    """(seconds per question, source)."""
    if h.get(f"eval_{key}_sec1"):
        return h[f"eval_{key}_sec1"] / conc_gain, "measured (single-stream)"
    if h.get(f"eval_{key}_sec") and (h.get(f"eval_{key}_concurrency") or 1) == 1:
        return h[f"eval_{key}_sec"] / conc_gain, "measured"
    if h.get(f"eval_{key}_tok") and tps:
        return h[f"eval_{key}_tok"] / tps / conc_gain, "tokens measured"
    think, plain = TYPICAL_TOK[key]
    tok = THINKING_SHARE * think + (1 - THINKING_SHARE) * plain
    return (tok / tps if tps else 30.0) / conc_gain, "typical"


def estimate_model(cfg, model, h, bw, gains, history_all=None):
    """-> {phase: seconds}, notes."""
    history_all = history_all or {}
    tps = h.get("avg_tps") or (median([h.get("tech_tps"), h.get("logic_tps")]) if h.get("tech_tps") else None)
    src = "history" if tps else "guess"
    tps = tps or _guess_tps(model, bw) or 50.0
    out = {}
    if cfg.run_speed_tests:
        if h.get("time_speed_s"):
            out["speed"] = h["time_speed_s"]
        else:
            load = h.get("load_s") or 12.0
            sp = cfg.settle + cfg.cooldown + load
            sp += cfg.runs * (cfg.max_tokens_tech + cfg.max_tokens_logic) / tps
            if cfg.prefill_words:
                sp += cfg.runs * (3 if cfg.cache_test else 1) * _prefill_s(cfg.prefill_words * 1.25, h, tps)
            for n in cfg.prefill_ctx_tests:
                if n not in cfg.defer_prefill:
                    sp += _prefill_s(n, h, tps)
            if cfg.agent_prompt_tokens:
                sp += _prefill_s(cfg.agent_prompt_tokens, h, tps) + 1
            ctx = h.get("ctx_size")
            depth = depth_for(cfg, ctx)
            if depth:                                                                       # prefill at depth (v2.3)
                if depth not in cfg.prefill_ctx_tests or depth in cfg.defer_prefill:
                    sp += _prefill_s(depth, h, tps)                                         # its own cold prompt
                sp += _prefill_s(4096, h, tps) * 1.3 + 1                                     # the new block, at depth
            out["speed"] = sp
    skip = _skipped(cfg, h) if cfg.run_eval_tests else None
    if skip:
        out["_notes"] = f"evals skipped ({skip})"
        out["_skip"] = True
        return out
    if cfg.run_eval_tests:
        if cfg.eval_longctx:
            lc = 0.0
            ctx = h.get("ctx_size")
            for n in cfg.longctx_lengths:
                if ctx and n > ctx:
                    continue
                lc += _prefill_s(n, h, tps) + cfg.longctx_trials * (3 + 60 / tps)     # one cold prefill per length
            out["longctx"] = lc
        conc = cfg.eval_concurrency
        gain, gsrc = _class_gain(gains, history_all, model, conc)
        rows = stage_rows(cfg)
        ev = 0.0
        notes = set()
        out["_ev"] = []
        for key in cfg.eval_datasets:
            kr = rows_for(key, rows)                # tool calling: every case at every stage (v2.3)
            k = AVAILABLE.get(key, 500) if kr is None else min(kr, AVAILABLE.get(key, kr))
            spq, how = _eval_secs(cfg, h, key, tps, gain)
            notes.add(how)
            ev += k * spq
            out["_ev"].append((key, k, spq))
            if EVAL_SPECS[key]["kind"] == "code" and conc <= 1:
                ev += 0.0               # pipelined grading hides the sandbox behind generation
        out["evals_full"] = ev + 15.0   # + the eval-phase model load
        out["_notes"] = f"tok/s {tps:.0f} ({src}); evals: {', '.join(sorted(notes)) or '-'}" + \
                        (f"; x{conc} gain {gain:.1f} ({gsrc})" if conc > 1 else "")
    return out


def cache_mode(cfg):
    if not cfg.eval_result_cache:
        return "false"
    return "refresh" if cfg.eval_cache_refresh else "true"


def cached_answers(cfg):
    """{model: {dataset: number of questions with a cached answer}} from the result cache. Per model only its newest
    cache file counts: a new file means the model's fingerprint changed (file, launch flags, llama.cpp build, ...), and
    then the older answers are not reused. Whether the CURRENT fingerprint matches cannot be known without loading
    the model, so this is what a rerun with unchanged models and settings would reuse."""
    root = cfg.eval_result_cache_dir
    if cache_mode(cfg) != "true" or not root or not Path(root).is_dir():
        return {}
    newest = {}
    for f in Path(root).glob("*.jsonl"):
        try:
            with open(f, encoding="utf-8") as fh:
                first = json.loads(fh.readline() or "{}")
        except (OSError, ValueError):
            continue
        model = (first.get("rec") or {}).get("model")
        if model and (model not in newest or f.stat().st_mtime > newest[model].stat().st_mtime):
            newest[model] = f
    out = {}
    for model, f in newest.items():
        ids = {}
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)["rec"]
                    except (ValueError, KeyError, TypeError):
                        continue
                    if not rec.get("api_error"):
                        ids.setdefault(rec.get("dataset"), set()).add(rec.get("id"))
        except OSError:
            continue
        out[model] = {k: len(v) for k, v in ids.items()}
    return out


def observed_survival(cfg):
    """v2.4: (share of models that passed a funnel gate, runs it comes from) from the newest finished funnel runs in
    OUTPUT_DIR (their evaluation.funnel.gates), or (FUNNEL_SURVIVE, 0). Hard-rule models (no Agent score) count as
    not passing, as in a real run."""
    kept = total = runs = 0
    for p in sorted(glob.glob(str(cfg.output_dir / "benchmark_*.json")), key=os.path.getmtime, reverse=True)[:5]:
        try:
            with open(p, encoding="utf-8") as fh:
                gates = ((json.load(fh).get("evaluation") or {}).get("funnel") or {}).get("gates") or []
        except (OSError, ValueError, AttributeError):
            continue
        if not gates:
            continue
        runs += 1
        kept += sum(1 for g in gates if g.get("kept"))
        total += len(gates)
        if runs >= 3:
            break
    return (kept / total, runs) if total >= 10 else (FUNNEL_SURVIVE, 0)


def _stage_shape(cfg, n_models, survive=FUNNEL_SURVIVE):
    """[(cumulative share of the final rows, expected share of models still in)] per stage."""
    if cfg.eval_profile != "funnel":
        return [(1.0, 1.0)]
    stages = funnel_stages(cfg)
    final = stages[-1][1] if stages[-1][1] is not None else 500
    alive, out = float(n_models), []
    for _, r in stages:
        out.append(((r if r is not None else 500) / final, alive / max(1, n_models)))
        alive = max(min(cfg.eval_leaders, n_models), alive * survive)
    return out


def _key_shape(cfg, key, k, shape):
    """The stage shape of one dataset: a "full" dataset is asked in full at the first stage; one with "min_rows"
    (tool calling, v2.3.6) asks max(min_rows, stage rows) at each stage, so its first stage is a larger share."""
    spec = EVAL_SPECS.get(key, {})
    if spec.get("full"):
        return [(1.0, 1.0)]
    if not spec.get("min_rows") or cfg.eval_profile != "funnel" or not k:
        return shape
    rows = [r for _, r in funnel_stages(cfg)]
    return [(min(1.0, (rows_for(key, r) or k) / k), alive) for r, (_, alive) in zip(rows, shape)]


def _uncached_work(shape, cached_share):
    """Expected share of a dataset's final rows this model will be asked, with the first `cached_share` of the rows
    already answered (nested sampling: every profile is a prefix of one question order, so cached answers from
    earlier runs with the same EVAL_SEED are the first questions)."""
    work, prev = 0.0, 0.0
    for f, alive in shape:
        work += alive * max(0.0, f - max(prev, cached_share))
        prev = f
    return work


def _strata_models(cfg):
    """Models a secondary run benchmarks (SECONDARY_MODEL if forced, else all ids from /v1/models, else "strata"),
    after INCLUDE/EXCLUDE/MODEL_FILTER. [] if no secondary server is configured."""
    from .client import detect_secondary_name, make_session, select_models
    if not getattr(cfg, "strata_url", None):
        return []
    if cfg.strata_model:
        return select_models(cfg, [cfg.strata_model])
    ids = []
    try:
        s = make_session(cfg, "strata")
        r = s.get(cfg.strata_url + "/v1/models", timeout=5)
        if r.ok:
            data = r.json().get("data") or []
            ids = [m["id"] for m in data if isinstance(m, dict) and m.get("id")]
            if not getattr(cfg, "secondary_name", None) and not getattr(cfg, "secondary_name_detected", None):
                cfg.secondary_name_detected = detect_secondary_name(headers=r.headers, models_data=data)
    except Exception:
        ids = []
    if not ids and getattr(cfg, "strata_model_id", None):
        ids = [cfg.strata_model_id]
    return select_models(cfg, ids or ["strata"])


def _models(cfg, history):
    from .client import make_session, select_models
    from .config import secondary_label
    if getattr(cfg, "backend", None) == "strata":
        return _strata_models(cfg), secondary_label(cfg)
    try:
        s = make_session(cfg, "llama-swap")
        r = s.get(cfg.models_url, timeout=5)
        r.raise_for_status()
        ids = select_models(cfg, [m["id"] for m in r.json().get("data", [])])
        if ids:
            return ids, "server"
    except Exception:
        pass
    ids = _strata_models(cfg)                                    # --estimate on its own, llama-swap stopped
    if ids:
        return ids, f"{secondary_label(cfg)} (llama-swap not reachable)"
    return sorted(history), "history (server not reachable)"


def loaded_props(cfg):
    """Live /props for any model(s) the server already has loaded, without loading or swapping anything.
    Tries llama-swap's /running first, then falls back to direct /props (Basalt, llama-server, Strata).
    Returns {model_name_or_empty: props_dict} or {} when nothing is loaded or the server is unreachable."""
    if not cfg or not getattr(cfg, "base_url", None):
        return {}
    from .client import get_props, make_session
    strata = getattr(cfg, "backend", None) == "strata"
    out = {}
    try:
        s = make_session(cfg, "strata" if strata else "llama-swap")
    except Exception:
        return {}
    if not strata:
        try:
            r = s.get(cfg.base_url + "/running", timeout=5)
            if r.status_code == 200:
                j = r.json()
                for e in (j.get("running", []) if isinstance(j, dict) else j or []):
                    m = e.get("model") if isinstance(e, dict) else None
                    if m:
                        p = get_props(cfg, s, m)
                        if p:
                            out[m] = p
        except Exception:
            pass
    if not out:
        try:
            r = s.get(cfg.base_url + "/props", timeout=5)
            if r.status_code == 200:
                p = r.json()
                if isinstance(p, dict) and p:
                    name = p.get("model_alias") or (getattr(cfg, "strata_model", "") if strata else "") or ""
                    out[name] = p
        except Exception:
            pass
    return out


def current_build(cfg, live=None):
    """v2.3.7+: the server/engine build running now, read from a model the server already has loaded (/running or
    direct /props for Basalt/llama-server), so nothing is loaded for it. None when unavailable."""
    live = loaded_props(cfg) if live is None else live
    for p in (live or {}).values():
        b = (p or {}).get("build_info")
        if b:
            return b
    return None


def stale_builds(cfg, models, history, build=None, live=None):
    """-> (current build, {model: build of its last results}) for models whose last results came from another
    server/engine build. The build is part of every model's result-cache fingerprint, so their cache will not match."""
    build = build or current_build(cfg, live=live)
    if not build:
        return None, {}
    return build, {m: history[m]["build_info"] for m in models
                   if (history.get(m) or {}).get("build_info") and history[m]["build_info"] != build}


def stale_props(models, history, live):
    """-> {model: [change descriptions]} for currently loaded models whose live /props total_slots or n_ctx differ
    from their last results (both are part of the result-cache fingerprint, so their cache will not match)."""
    out = {}
    for m in models:
        p = (live or {}).get(m)
        h = (history or {}).get(m)
        if not p or not h:
            continue
        diffs = []
        live_slots, prev_slots = p.get("total_slots"), h.get("parallel")
        if live_slots and prev_slots:
            try:
                if int(live_slots) != int(prev_slots):
                    diffs.append(f"slots {int(prev_slots)} -> {int(live_slots)}")
            except (TypeError, ValueError):
                pass
        live_ctx = (p.get("default_generation_settings") or {}).get("n_ctx")
        prev_ctx = h.get("ctx_size")
        if live_ctx and prev_ctx:
            try:
                if int(live_ctx) != int(prev_ctx):
                    diffs.append(f"ctx {int(prev_ctx)} -> {int(live_ctx)}")
            except (TypeError, ValueError):
                pass
        if diffs:
            out[m] = diffs
    return out


def estimate(cfg, brief=False, done=None):
    """Print the estimate. brief=True: one line, for the start of a normal run. Returns total seconds or None.
    done (v2.4): {model: "speed" | "all"} for a --resume run: models whose speed test (and long-context) the rows
    file already holds cost nothing there; "all" = nothing is redone (only cached evals are reused anyway)."""
    done = done or {}
    cfg = copy(cfg)                              # never change the settings of the run that asked
    history = _history(cfg)
    gains = _probe(cfg)
    bw, bw_src = gpubw.resolve(os.getenv("ESTIMATE_GPU_BW_GBS"))
    if cfg.run_eval_tests and cfg.eval_longctx:
        cfg.defer_prefill = tuple(n for n in cfg.prefill_ctx_tests if n in cfg.longctx_lengths and n != cfg.prefill_depth)
    models, where = _models(cfg, history)
    if not models:
        if not brief:
            print("--estimate: no models (server not reachable and no earlier JSON results in "
                  f"{cfg.output_dir}). Nothing to estimate.")
        return None
    per = {m: estimate_model(cfg, m, history.get(m, {}), bw, gains, history) for m in models}
    for m, what in done.items():          # v2.4: --resume keeps these models' speed rows (and long-ctx)
        if m in per:
            per[m].pop("speed", None)
            if what == "all":
                per[m].pop("longctx", None)
    funnel = cfg.eval_profile == "funnel" and cfg.run_eval_tests
    total_full = sum(sum(v for k, v in e.items() if not k.startswith("_")) for e in per.values())
    mode = cache_mode(cfg) if cfg.run_eval_tests else "false"
    cache = cached_answers(cfg) if cfg.run_eval_tests else {}
    live = loaded_props(cfg) if cfg.run_eval_tests and mode == "true" else {}
    build, stale = stale_builds(cfg, models, history, live=live) if cfg.run_eval_tests and mode == "true" else (None, {})
    props_stale = stale_props(models, history, live) if cfg.run_eval_tests and mode == "true" else {}
    for m in stale:                       # v2.3.7: a build update means a new fingerprint, so nothing is reused
        cache.pop(m, None)
    for m in props_stale:                 # slots or n_ctx changed in live /props -> new fingerprint, not reused
        cache.pop(m, None)
    olds = sorted(set(stale.values()))
    stale_txt = (f"server build changed ({', '.join(olds)} -> {build}): the result cache will NOT be reused for "
                 f"{len(stale)} of {len(models)} model(s)") if stale else ""
    props_parts = [f"{m}: {', '.join(d)}" for m, d in props_stale.items()]
    props_txt = (f"live server config changed ({'; '.join(props_parts)}): the result cache will NOT be reused"
                 + ("; any other unloaded models with changed slots/context will also re-run"
                    if len(models) > len(props_stale) else "")) if props_stale else ""
    survive, survive_runs = observed_survival(cfg) if funnel else (FUNNEL_SURVIVE, 0)
    shape = _stage_shape(cfg, max(1, sum(1 for m in models if not per[m].get("_skip"))), survive)
    survive_txt = (f"funnel: assumes {survive:.0%} of the models pass each gate"
                   + (f", as in the last {survive_runs} run(s)" if survive_runs else ""))
    sanity = cfg.eval_sanity_pct / 100 if mode == "true" else 0.0
    total = 0.0
    for m, e in per.items():
        ev, cached_n, planned_n, recheck = 0.0, 0, 0, 0.0
        for key, k, spq in e.get("_ev") or []:
            c = min(k, (cache.get(m) or {}).get(key, 0))
            sh = _key_shape(cfg, key, k, shape)
            share = _uncached_work(sh, c / k if k else 0.0)
            ev += k * spq * share
            exp_rows = k * _uncached_work(sh, 0.0)               # expected rows asked with an empty cache
            cached_n += round(exp_rows - k * share)
            planned_n += round(exp_rows)
            if sanity and c:
                reused = exp_rows - k * share
                # adaptive: each matching answer halves the rate, so a stable model is checked only a few times
                n_chk = sanity * reused if not cfg.eval_sanity_adaptive else min(sanity * reused, 2 + math.log2(1 + sanity * reused))
                recheck += n_chk
                ev += n_chk * spq
        if e.get("_ev"):
            e["evals"] = ev + 15.0 * len(shape)
            e["_cached"] = (cached_n, planned_n, recheck)
        total += sum(v for k, v in e.items() if not k.startswith("_") and k != "evals_full")
    if brief:
        reused = sum((e.get("_cached") or (0, 0, 0))[0] for e in per.values())
        print(f"Estimated run time: ~{fmt_hr_m_s(total)} for {len(models)} model(s)"
              + (f" ({survive_txt})" if funnel else "")
              + (f"; {len(done)} resumed" if done else "")
              + (f"; {stale_txt}" if stale_txt else "")
              + (f"; {props_txt}" if props_txt else "")
              + (f"; ~{reused} answers from the result cache" if reused else
                 "; full re-run (EVAL_RESULT_CACHE=refresh)" if mode == "refresh" else
                 "; full re-run (result cache off)" if mode == "false" and cfg.run_eval_tests else "")
              + (f"; {sum(1 for m in models if m in history)} with earlier results" if history else "; no earlier "
                 "results, rough guess"))
        return total
    print(f"Run-time estimate for {len(models)} model(s) from {where}; profile {cfg.eval_profile}"
          + (f" (final {cfg.eval_funnel_final})" if funnel else "")
          + f", datasets {', '.join(EVAL_SPECS[k]['short'] for k in cfg.eval_datasets) or 'none'}"
          + f", concurrency {cfg.eval_concurrency}\n")
    if cfg.run_eval_tests:
        print("  Result cache: " + {
            "true": "on: answers already in the cache are reused (counted below from each model's newest cache file)"
                    + (f"; sanity check re-asks {cfg.eval_sanity_pct:g}% of them"
                       + (", halving per model while answers match" if cfg.eval_sanity_adaptive else "")
                       if sanity else ""),
            "refresh": "refresh: FULL re-run, every question is asked again and replaces the cached answer",
            "false": "off: FULL re-run, nothing is reused or stored"}[mode]
              + (f"\n  [warn] {stale_txt} (the build is part of each model's cache fingerprint)" if stale_txt else "")
              + (f"\n  [warn] {props_txt} (slots and context are part of each model's cache fingerprint)" if props_txt else "")
              + "\n")
    w = max(len(m) for m in models)
    show_c = mode == "true" and cfg.run_eval_tests
    print(f"  {'model':<{w}}  {'speed':>8}  {'long-ctx':>8}  {'evals':>8}" + (f"  {'cached':>11}" if show_c else "")
          + "  source")
    for m in models:
        e = per[m]
        f = lambda k: fmt_hr_m_s(e[k]).replace(" hr ", "h").replace(" m ", "m").replace(" s", "s") if e.get(k) else "-"
        c = e.get("_cached")
        cs = (f"{c[0]}/{c[1]}" + (f" +{c[2]:.0f}?" if c[2] >= 0.5 else "") if c else "-") if show_c else None
        print(f"  {m:<{w}}  {f('speed'):>8}  {f('longctx'):>8}  {f('evals'):>8}" + (f"  {cs:>11}" if show_c else "")
              + f"  {e.get('_notes', '')}")
    reused = sum((e.get("_cached") or (0, 0, 0))[0] for e in per.values())
    print(f"\n  Total: ~{fmt_hr_m_s(total)}" + (f"  (the funnel assumes {round(survive * 100)}% of models pass each "
                                               f"gate{' (as in the last ' + str(survive_runs) + ' run(s))' if survive_runs else ''}"
                                               f", never fewer than EVAL_LEADERS={cfg.eval_leaders})" if funnel else ""))
    if show_c:
        print(f"  cached = answers expected to be reused / questions expected to be asked"
              + (" (+ ~sanity re-asks)" if sanity else "") + (f"; {reused} reused in all" if reused else "; nothing "
              "cached yet") + ". Reuse needs the same model file, launch flags, llama.cpp build, context, hardware, "
              "EVAL_SEED and eval settings as the cached run; anything changed is asked again. Speed tests and "
              "long context are always measured.")
    if cfg.eval_concurrency > 1 and not gains:
        print("  EVAL_CONCURRENCY > 1 but no batch-probe result: no speed-up assumed. Run --batch-probe to measure it.")
    skipped = [m for m in models if per[m].get("_skip")]
    if skipped:
        print(f"  {len(skipped)} model(s) skipped (EVAL_SKIP_INELIGIBLE={cfg.eval_skip_ineligible}, from their last "
              "results): " + ", ".join(skipped))
    missing = [m for m in models if m not in history]
    if missing:
        print(f"  {len(missing)} model(s) without earlier results use a rough guess (GPU bandwidth {bw:g} GB/s from {bw_src}; "
              "ESTIMATE_GPU_BW_GBS sets it, "
              f"{int(THINKING_SHARE * 100)}% thinking models); a run records the real figures.")
    return total
