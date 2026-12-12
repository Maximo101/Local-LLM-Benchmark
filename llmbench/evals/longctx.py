"""Long-context retrieval check: several "needles" hidden in a long filler text, all asked for at once (multi-key).

For each length in LONGCTX_LENGTHS (default 64k, 90k (92160) and 128k tokens) ONE haystack is built that hides
LONGCTX_TRIALS x LONGCTX_KEYS vault codes at spread-out depths, plus as many decoy vaults that are never asked for.
The model then gets LONGCTX_TRIALS questions about that same document, each asking for a different set of
LONGCTX_KEYS vaults. Score = share of asked codes returned correctly, over all questions of that length.

v2.1 - WHY ONE HAYSTACK: the document is the prompt's prefix and identical for every question of a length, so after
the first question llama-server reuses it from its prompt cache and only the short question is processed. v2.0.0
built a fresh 64k / 128k document for every trial and paid the full prefill each time (the single most expensive
request of a run). The questions share a document, so they are not independent samples; each asks different needles
at different depths, and a vault asked in one question is a decoy for the others.

The FIRST question of a length is a cold, unique prompt of that length, so its prompt tokens/s is a prefill-at-length
measurement. When the speed phase deferred that length (PREFILL_CTX_TESTS also lists it, see cli.py), the value is
written to prefill_<len>_tps here instead of sending a second, separate long prompt.

What this measures: whether the model (at the KV-cache precision it is deployed with) can still find and keep apart
facts deep in a long context. It does not measure reasoning over that context. A length that does not fit the loaded
context is skipped and reported ("ctx too small"), so a model loaded at 90k gets a 64k result and no 128k result, and one loaded at 90112 (88k) holds neither 90k (92160) nor 128k.

KV-cache precision: the benchmark cannot change the server's -ctk / -ctv (they are launch flags in llama-swap's
config). It reads them, and LONGCTX_KV_MIN (default q8_0) says how low they may go: a model whose KV type is below it is
flagged (LONGCTX_KV_ACTION=flag, the default) or not tested (skip). Lower the setting (e.g. q4_0) to accept such runs.
"""
from __future__ import annotations

import math
import random
import re
import time

from ..client import is_template_error, post_chat
from ..pause import CONTROL
from ..common import BenchError, add_time, avg, now
from ..config import LONGCTX_SLOTS, PREFILL_SLOTS
from ..modelinfo import kv_at_least
from .answers import strip_think

_WORDS = ("river stone copper window engine garden signal marble orbit harvest paper lantern thunder velvet compass "
          "anchor meadow circuit whisper granite ember canvas harbor quartz timber mirror falcon cobalt prairie summit "
          "voyage lattice monsoon plume fabric glacier beacon orchard ledger saddle crater tundra pillar").split()
_NAMES = ("Amber Basalt Cedar Delta Echo Falcon Garnet Harbor Indigo Juniper Kestrel Lumen Maple Nimbus Onyx Pebble "
          "Quill Raven Sable Tundra Umber Vesper Willow Xenon Yarrow Zephyr").split()
_SUFFIX = ("", "Ridge", "Point", "Hollow")
_OVER = re.compile(r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)")         # 104 distinct one-word vault names (LONGCTX_KEYS x TRIALS x 2 <= 104)


def _sentence(rng):
    n = rng.randint(8, 16)
    w = [rng.choice(_WORDS) for _ in range(n)]
    return "The " + " ".join(w) + "."


def build_haystack(tokens, tpw, n_needles, seed):
    """-> (document, {name: code} needles to ask about, {name: code} decoys). `tpw` = tokens per word."""
    rng = random.Random(seed)
    pool = [n + s for s in _SUFFIX for n in _NAMES]
    names = rng.sample(pool, 2 * n_needles)
    asked = {n: f"{rng.randint(100000, 999999)}" for n in names[:n_needles]}
    decoy = {n: f"{rng.randint(100000, 999999)}" for n in names[n_needles:]}
    words_total = max(200, int(tokens / (tpw * 1.08)))           # punctuation makes sentences ~8% denser than words
    filler, count = [], 0
    while count < words_total:
        s = _sentence(rng)
        filler.append(s)
        count += len(s.split())
    needles = [(n, c) for n, c in {**asked, **decoy}.items()]
    rng.shuffle(needles)
    k = len(needles)
    for i, (n, c) in enumerate(needles):          # spread over 5%..95% depth, jittered
        depth = 0.05 + 0.9 * (i + rng.uniform(0.2, 0.8)) / k
        filler.insert(int(depth * len(filler)), f"Remember this: the access code for vault {n} is {c}.")
    doc = ("Below is a long document. Somewhere in it are access codes for several vaults.\n\n<document>\n"
           + " ".join(filler) + "\n</document>\n\n")
    return doc, asked, decoy


def question(names):
    return (f"Give the access code for each of these vaults: {', '.join(names)}. Reply with one line per vault in the "
            "form 'Vault <name>: <code>' and nothing else.")


def build_prompt(tokens, tpw, n_keys, seed):
    """One complete prompt asking for every hidden needle -> (prompt, asked, decoys)."""
    doc, asked, decoy = build_haystack(tokens, tpw, n_keys, seed)
    return doc + question(list(asked)), asked, decoy


def score_reply(text, asked, decoy):
    """Share of asked vaults whose code is given. A line naming the vault decides; if the model wrote bare codes, a
    code counts when it appears and no decoy code does."""
    body = strip_think(text)
    hit = 0
    any_decoy = any(c in body for c in decoy.values())
    for name, code in asked.items():
        m = re.search(rf"\b{re.escape(name)}\b\D{{0,40}}?(\d{{6}})", body, re.I)
        if m:
            hit += m.group(1) == code
        elif code in body and not any_decoy:
            hit += 1
    return hit / len(asked)


THINKING_RETRY_TOKENS = 4096   # a model that ignores enable_thinking=false spends a 400-token reply on thinking


def _ask(cfg, session, model, prompt, timeout, max_tokens=None, no_think_mode="enable_thinking"):
    """-> (reply text, prompt tokens, timings dict). A reply with no visible answer because the model used the whole
    reply budget for thinking is asked again (same prompt, so the document comes from the prompt cache) with room to
    finish: v2.0 scored every LFM2.5 reply as 0% because its chat template ignores enable_thinking=false and all 400
    tokens went to reasoning_content, leaving an empty answer.

    If a Jinja chat template rejects enable_thinking=false with an exception (e.g. Qwen4 when reasoning_effort != 'off'),
    retries with reasoning_effort='off', and if that also raises a template error, falls back to asking without
    disabling thinking (using THINKING_RETRY_TOKENS)."""
    def _call(mt, mode):
        if mode == "enable_thinking":
            return _ask_once(cfg, session, model, prompt, timeout, mt)
        return _ask_once(cfg, session, model, prompt, timeout, mt, no_think_mode=mode)

    mode, mt = no_think_mode, max_tokens
    try:
        text, used, timings, finish, reasoning = _call(mt, mode)
    except BenchError as e:
        if not (cfg.longctx_no_think and is_template_error(e)):
            raise
        if mode == "enable_thinking":
            try:
                mode = "reasoning_effort"
                text, used, timings, finish, reasoning = _call(mt, mode)
            except BenchError as e2:
                if not is_template_error(e2):
                    raise
                mode, mt = "none", max(mt or 0, THINKING_RETRY_TOKENS)
                text, used, timings, finish, reasoning = _call(mt, mode)
        elif mode == "reasoning_effort":
            mode, mt = "none", max(mt or 0, THINKING_RETRY_TOKENS)
            text, used, timings, finish, reasoning = _call(mt, mode)
        else:
            raise
    if mode != no_think_mode:
        timings = {**timings, "no_think_mode": mode}
    if not strip_think(text).strip() and (reasoning or finish == "length") and (mt or 0) < THINKING_RETRY_TOKENS:
        text, used2, timings2, finish, reasoning = _call(THINKING_RETRY_TOKENS, mode)
        timings = {**timings2, "first_prompt_per_second": timings.get("prompt_per_second"),
                   "first_cache_n": timings.get("cache_n"), "thinking_retry": True}
        if mode != no_think_mode:
            timings["no_think_mode"] = mode
        used = used or used2
    return text, used, timings


def _ask_once(cfg, session, model, prompt, timeout, max_tokens=None, no_think_mode="enable_thinking"):
    no_think = cfg.longctx_no_think and no_think_mode != "none"
    p = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
         "temperature": 0.0, "max_tokens": max_tokens or (400 if no_think else THINKING_RETRY_TOKENS),
         "cache_prompt": True}
    if cfg.eval_extra_body:
        p.update(cfg.eval_extra_body)
    p["stream"] = False                         # EVAL_EXTRA_BODY must not switch the reader's mode (v2.0.0 bug B6)
    if no_think:
        kw = {**(p.get("chat_template_kwargs") or {}), "enable_thinking": False}
        if no_think_mode == "reasoning_effort":
            kw["reasoning_effort"] = "off"
        p["chat_template_kwargs"] = kw
    data = post_chat(cfg, session, p, timeout)
    ch = (data.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    return (msg.get("content") or "", (data.get("usage") or {}).get("prompt_tokens"), data.get("timings") or {},
            ch.get("finish_reason"), len(msg.get("reasoning_content") or ""))


def haystack_tpw(tpw):
    """v2.3.7: the tokens-per-word figure the document is built from, rounded UP to a 0.02 step, so a model whose
    measured figure moves a little between runs (1.172 -> 1.177) gets the same document (the seeded haystack's length,
    and so its needle positions, follow this figure). Rounding up only ever makes the document shorter (at most
    ~1.7%), never too long for the context."""
    return math.ceil((tpw or 1.25) * 50 - 1e-9) / 50


def borderline(hits, asked, pass_pct):
    """v2.4: True when a long-context result is within one retrieval of the pass mark: it failed by one code or
    passed with none to spare (8 codes, 75%: 5/8 and 6/8). One code more or less would flip the usable context there,
    so the model is asked LONGCTX_BORDERLINE_TRIALS more questions before the result stands."""
    if not asked or not pass_pct:
        return False
    need = pass_pct / 100 * asked
    return need - 1 <= hits < need + 1 - 1e-9


def run_longctx(cfg, session, r, ctx, sink=None):
    """Fill r['longctx_<len>_pct'], r['longctx_kv_ok'], r['longctx_note'] (and deferred prefill_<len>_tps).
    Blocking (call from a thread)."""
    model, notes = r["model"], []
    ok = kv_at_least(r.get("kv_type"), cfg.longctx_kv_min)
    r["longctx_kv_ok"] = ok
    if ok is False:
        msg = f"KV {r.get('kv_type')} is below LONGCTX_KV_MIN {cfg.longctx_kv_min}"
        if cfg.longctx_kv_action == "skip":
            r["longctx_note"] = msg + " (skipped)"
            print(f"    Long-ctx   skipped: {msg}")
            return
        notes.append(msg)
    tpw = haystack_tpw(r.get("tok_per_word"))
    t_all = now()
    think_room = False          # once a model ignores enable_thinking=false, skip the wasted 400-token first attempt
    no_think_mode = "enable_thinking"   # falls back to "reasoning_effort" or "none" if Jinja raises on enable_thinking=false

    def _ask_model(prompt, timeout):
        mt = THINKING_RETRY_TOKENS if think_room else None
        if no_think_mode == "enable_thinking":
            return _ask(cfg, session, model, prompt, timeout, mt)
        return _ask(cfg, session, model, prompt, timeout, mt, no_think_mode=no_think_mode)

    basis_cfg = getattr(cfg, "agent_longctx_basis", None)
    if isinstance(basis_cfg, str) and basis_cfg.strip().lower() not in ("", "common", "all"):
        explicit_basis = {p.strip().lower() for p in basis_cfg.split(",") if p.strip()}
    elif isinstance(basis_cfg, (list, tuple, set)):
        explicit_basis = {str(p).strip().lower() for p in basis_cfg if str(p).strip()}
    else:
        explicit_basis = None
    failed_below = False

    for n in cfg.longctx_lengths:
        label = LONGCTX_SLOTS[n]
        if ctx and n > ctx:
            notes.append(f"{label}: ctx {ctx // 1024}k too small")
            continue
        pass_pct = getattr(cfg, "agent_ctx_pass_pct", 75.0)
        # Once an earlier length failed AGENT_CTX_PASS_PCT, usable context is already capped below it. Any longer
        # length outside the explicit scoring basis (and not needed as the only prefill speed metric) cannot change
        # the Agent score, so skip it to save time on failing models.
        need_prefill = (n in getattr(cfg, "defer_prefill", ()) and r.get("prefill_depth_tps") is None
                        and r.get("agent_ttft_s") is None)
        if failed_below and explicit_basis is not None and label not in explicit_basis and not need_prefill:
            notes.append(f"{label}: skipped (earlier length below {pass_pct:g}% and not in basis)")
            print(f"    Long-ctx   {label:<4} skipped (earlier length below {pass_pct:g}% and not in basis)")
            continue
        # Room for the question and the reply. The words -> tokens estimate can be ~1.5% off, so when the test length
        # is the whole loaded context keep 3% back: v2.0 asked for 130,472 tokens at ctx 131,072 and got prompts of
        # 131,644-132,331 tokens (HTTP 400, no 128k result).
        target = (min(n, ctx) if ctx else n) - 600
        if ctx and n >= ctx:
            target = ctx - max(1024, int(0.03 * ctx))
        trials, keys = cfg.longctx_trials, cfg.longctx_keys
        extra = getattr(cfg, "longctx_borderline_trials", 0)
        timeout = max(cfg.eval_timeout, n / 100 + 120)
        scores, toks, cached, t0 = [], [], [], now()
        first = None
        for attempt in range(2):            # one rebuild if the server still says the prompt is too long
            # v2.4: the needles of the borderline questions are always in the document, so it is the same document
            # whether or not they are asked.
            doc, needles, decoys = build_haystack(target, tpw, (trials + extra) * keys, f"{cfg.eval_seed}:{n}")
            names = list(needles)
            try:
                first = _ask_model(doc + question(names[:keys]), timeout)
                CONTROL.checkpoint()
                break
            except BenchError as e:
                over = _OVER.search(str(e))
                if attempt == 0 and over:
                    want, avail = int(over.group(1)), int(over.group(2))
                    target = int(target * (avail - 1024) / want)
                    continue
                notes.append(f"{label}: {e}")
                break
        if first is None:
            continue
        if first[2].get("no_think_mode"):
            no_think_mode = first[2]["no_think_mode"]
        probed = False
        trial = 0
        while trial < trials + (extra if probed else 0):
            ask_names = names[trial * keys:(trial + 1) * keys]
            asked = {k: needles[k] for k in ask_names}
            others = {**decoys, **{k: v for k, v in needles.items() if k not in asked}}
            try:
                text, used, timings = (first if trial == 0 else
                                       _ask_model(doc + question(ask_names), timeout))
            except BenchError as e:
                notes.append(f"{label}: {e}")
                break
            CONTROL.checkpoint()      # too hot: the long-context test of this model restarts (pause.py)
            if timings.get("no_think_mode"):
                no_think_mode = timings["no_think_mode"]
            if used:
                toks.append(used)
            if trial == 0:
                slot = PREFILL_SLOTS.get(n)
                pps = timings.get("first_prompt_per_second") or timings.get("prompt_per_second")
                # v2.3.1: only when the prompt really was cold. The document is the same in every run (seeded), so a
                # model still loaded from an earlier run would answer from its prompt cache and report a prefill
                # speed over a handful of tokens.
                reused = timings.get("first_cache_n") if timings.get("thinking_retry") else timings.get("cache_n")
                cold = not reused or not used or reused < 0.05 * used
                if slot and pps and n in cfg.defer_prefill and r.get(f"prefill_{slot}_tps") is None:
                    if cold:
                        r[f"prefill_{slot}_tps"] = pps      # this cold prompt IS the prefill-at-length test
                    else:
                        notes.append(f"{label}: prefill speed not recorded (the server reused {reused:,} cached "
                                     "prompt tokens, so the prompt was not cold)")
            if timings.get("cache_n") is not None:
                cached.append(timings["cache_n"])
            if timings.get("thinking_retry"):
                think_room = True
            s = score_reply(text, asked, others)
            scores.append(s)
            if sink:
                sink({"model": model, "dataset": "longctx", "id": f"longctx-{label}-{trial}", "correct": s == 1.0,
                      "score": s, "prompt_tokens": used, "cache_n": timings.get("cache_n"), "asked": asked,
                      "thinking_retry": bool(timings.get("thinking_retry") or think_room), "response": text[:1000]})
            trial += 1
            if trial == trials and extra and not probed and borderline(round(sum(scores) * keys), len(scores) * keys,
                                                                       pass_pct):
                probed = True
                notes.append(f"{label}: {round(sum(scores) * keys)}/{len(scores) * keys} is within one code of "
                             f"{pass_pct:g}%, asked {extra * keys} more")
        if scores:
            pct = 100 * avg(scores)
            r[f"longctx_{label}_pct"] = pct
            r[f"longctx_{label}_n"] = len(scores) * keys
            if pct < pass_pct:
                failed_below = True
            k = f"{avg(toks) / 1024:.0f}k tok" if toks else "? tok"
            reuse = f", prefix reused {max(cached) / 1024:.0f}k" if cached and max(cached) > 1024 else ""
            print(f"    Long-ctx   {label:<4} {pct:5.1f}%  ({len(scores)} x {keys} keys, {k}, "
                  f"{now() - t0:.0f}s, KV {r.get('kv_type') or '?'}{reuse})")
    if no_think_mode == "reasoning_effort":
        notes.append("chat template rejected enable_thinking=false, retried with reasoning_effort=off")
    elif no_think_mode == "none":
        notes.append(f"chat template rejected enable_thinking=false and reasoning_effort=off, asked with thinking "
                     f"enabled ({THINKING_RETRY_TOKENS:,} tokens)")
    if think_room:
        notes.append(f"thinking used the whole 400-token reply, asked again with {THINKING_RETRY_TOKENS:,} tokens "
                     "(the model ignores enable_thinking=false)")
    add_time(r, "longctx", now() - t_all)
    r["longctx_note"] = "; ".join(notes) or None
    if notes:
        print("    Long-ctx   note: " + "; ".join(notes))
