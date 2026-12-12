"""Per-question result cache: resume a crashed run, and rerun without re-asking questions that cannot have changed.

A cached answer is reused only when EVERYTHING that could change it is identical:

  model fingerprint   the model file (size + SHA-256 of its first and last MiB), the server's launch command
                      (normalised: port / host / threads / logging / API key removed), llama.cpp's build_info, the
                      loaded n_ctx and slots, a hash of the chat template, the model id, and the hardware string
                      (latencies are reused too, so a different GPU must not share a cache)
  question key        dataset, question id, the exact request body (prompt, max_tokens, temperature, tools,
                      EVAL_EXTRA_BODY), the thinking budget, loop abort / salvage / retry / budget-forcing switches:
                      everything that can change the model's REPLY, and nothing else
  grading key         v2.4.5: what turns a reply into a verdict: the dataset's grader version plus the grading-only
                      settings of that dataset (GRADING_SETTINGS: code timeout, LiveCodeBench tests, strict tool
                      calls). A cached reply whose grading key differs is RE-GRADED locally from its stored program /
                      text (never re-asked); when the full text is not stored it is asked again

If the model file cannot be read from this machine (evals-only from another host, Strata) the fingerprint falls back
to what the server reports; that is weaker (a file swapped under the same path and name would not be noticed), so a
warning is printed. The speed tests are never cached: they measure the machine as it is now.

Storage: one append-only JSONL file per model fingerprint in EVAL_RESULT_CACHE_DIR (default results/cache, which is
git-ignored). Lines hold the same record as eval_details_*.jsonl, so GPQA answers live here too: never publish it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from pathlib import Path

GRADER_VERSION = "2.1.0"        # NOT the tool version; bump only when global answer extraction / grading / prompts change
DATASET_GRADER_VERSION: dict[str, str] = {
    # 2.1.1: float tolerance 1e-6 -> 1e-5 in sandbox_runner (LeetCode 1e-5 spec; fixes 3763)
    # 2.1.2: an INTEGER expected value is compared exactly (the relative tolerance had accepted 1000009 for 1000000)
    "livecodebench": "2.1.2",
    # 2.1.1 (F7): script-mode sentinel kept out of prog.py (run via stdin bootstrap) so code cannot read/fake it
    "humaneval": "2.1.1",
    "mbpp": "2.1.1",
}

# v2.4.4: grading failures that are the machine's, not the model's. Such a record is an API error: never cached, and
# (except a test-load failure, which asking again cannot fix) asked once more like an outage.
INFRA_REASONS = ("sandbox error", "sandbox timeout", "grader error")
TEST_LOAD_ERROR = "test load error"


def infra_failure(reason):
    """Is this verdict reason a failure of the grading machinery (sandbox, grader, test data) rather than the model?"""
    r = str(reason or "")
    return r.startswith(INFRA_REASONS) or r.startswith(TEST_LOAD_ERROR)


def reask_worthy(reason):
    """An infrastructure failure that asking again can fix (not a test-load failure)."""
    return str(reason or "").startswith(INFRA_REASONS)


def cacheable(rec):
    """v2.4.4: only a real answer is cached: no API error, no attempt that ended in an error, no infrastructure
    failure of the grading."""
    if rec.get("api_error") or infra_failure(rec.get("reason")):
        return False
    return not any(a.get("end") == "error" for a in rec.get("attempts") or [])


def grader_version(key=None):
    """Per-dataset grader version so a single-dataset grading fix never invalidates other datasets' caches."""
    return DATASET_GRADER_VERSION.get(key, GRADER_VERSION)

_DROP_FLAGS = {"--port", "--host", "-t", "--threads", "-tb", "--threads-batch", "--api-key", "--api-key-file",
               "--log-file", "--metrics", "--slots", "--props", "--alias", "-a", "--timeout", "-to", "--verbose",
               "-v", "--log-verbosity", "-lv", "--log-prefix", "--log-timestamps", "--log-colors", "--no-webui",
               "--webui", "--ssl-key-file", "--ssl-cert-file", "--path", "--threads-http"}
_VALUELESS = {"--metrics", "--slots", "--props", "--verbose", "-v", "--log-prefix", "--log-timestamps", "--no-webui",
              "--webui"}


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def file_identity(path, mib=1):
    """size + SHA-256 of the first and last `mib` MiB: fast on a 20 GB file, and any re-quantisation changes it."""
    try:
        size = os.path.getsize(path)
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            h.update(fh.read(mib << 20))
            if size > (mib << 21):
                fh.seek(-(mib << 20), os.SEEK_END)
                h.update(fh.read(mib << 20))
        return f"{size}:{h.hexdigest()}"
    except OSError:
        return None


def normalise_argv(argv):
    """Launch tokens that can change a model's answers, with run-specific noise removed."""
    if not argv:
        return None
    out, skip = [], False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            continue
        if a in _DROP_FLAGS:
            skip = a not in _VALUELESS
            continue
        if i == 0 and not a.startswith("-") and ("llama-server" in a or a.endswith("server")):
            continue                                   # the binary's path
        out.append(a)
    return out


def _fingerprint_parts(r, props, hardware, ident):
    props = props or {}
    return {"model": r["model"], "file": ident, "argv": normalise_argv(r.get("_launch_argv")),
            "build": props.get("build_info"), "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx"),
            "slots": props.get("total_slots"), "model_path": props.get("model_path"),
            "template": hashlib.sha256((props.get("chat_template") or "").encode()).hexdigest()[:16],
            "hardware": hardware or ""}


def model_fingerprint(r, props, hardware):
    """-> (hex digest, strong: bool). `r` is the result row (it may carry _gguf_identity / _gguf_path / _launch_argv)."""
    ident = r.get("_gguf_identity") or (file_identity(r["_gguf_path"]) if r.get("_gguf_path") else None)
    return _sha(_fingerprint_parts(r, props, hardware, ident))[:24], ident is not None


def weak_model_fingerprint(r, props, hardware):
    """The fingerprint `model_fingerprint()` produces with file=None (for one-time weak -> strong cache migration)."""
    return _sha(_fingerprint_parts(r, props, hardware, None))[:24]


def _reply_settings(cfg):
    """Settings that change what the model replies (or which of its attempts is the answer). v2.4.5: grading-only
    settings are NOT here (they live in grading_key), so changing one re-grades instead of re-asking."""
    return {"loop": cfg.eval_loop_abort, "salvage": cfg.eval_salvage,
            "retry": cfg.eval_retry_on_length, "stream": cfg.eval_stream, "forcing": cfg.eval_budget_forcing,
            "no_think_budget": getattr(cfg, "no_think_budget", 1024),
            "no_think_max_tokens": getattr(cfg, "no_think_max_tokens", 8192)}


def question_key(cfg, key, item, payload, think_budget):
    """The REPLY key: dataset, question, the request body and every setting that changes the reply. v2.4.5: no
    grading setting and no grader version (see grading_key)."""
    body = {k: v for k, v in payload.items() if k not in ("model", "stream", "stream_options")}
    settings = dict(_reply_settings(cfg), budget=think_budget)
    return _sha({"dataset": key, "id": item["id"], "body": body, "settings": settings, "v": "q2"})


def response_key(cfg, key, item, payload, think_budget):
    """Kept for the cache-line format (rkey); since v2.4.5 question_key() itself holds no grading setting."""
    body = {k: v for k, v in payload.items() if k not in ("model", "stream", "stream_options")}
    settings = dict(_reply_settings(cfg), budget=think_budget)
    return _sha({"dataset": key, "id": item["id"], "body": body, "settings": settings, "v": "rk2"})


def budget_free_key(cfg, key, item, payload):
    """v2.3.7: question_key() without the thinking budget, max_tokens and the No-Thinking caps. Records stored with
    it can be reused under another budget when they could not have been affected by it (lookup_any_budget)."""
    body = {k: v for k, v in payload.items() if k not in ("model", "stream", "stream_options", "max_tokens")}
    settings = {k: v for k, v in _reply_settings(cfg).items()
                if k not in ("no_think_budget", "no_think_max_tokens")}
    return _sha({"dataset": key, "id": item["id"], "body": body, "settings": settings, "v": "nb2"})


# v2.4.5: settings that only change how a reply is GRADED, per dataset they apply to. A dataset not listed has none.
GRADING_SETTINGS = {
    "humaneval": ("eval_code_timeout",),
    "mbpp": ("eval_code_timeout",),
    "livecodebench": ("eval_code_timeout", "eval_lcb_max_tests"),
    "toolcall": ("eval_toolcall_strict",),
}


def grading_key(cfg, key):
    """What turns a reply of dataset `key` into a verdict: its grader version and its grading-only settings."""
    return _sha({"dataset": key, "grader": grader_version(key),
                 "settings": {s: getattr(cfg, s, None) for s in GRADING_SETTINGS.get(key, ())}})[:16]


def item_gold_hash(key, item):
    """Short hash of an item's reference answer or tests (F10), without changing question_key.
    Used at cache lookup to detect upstream dataset fixes and trigger local re-grade."""
    row = item.get("row") or {}
    if key == "humaneval":
        data = {"ep": row.get("entry_point"), "test": row.get("test")}
    elif key == "mbpp":
        data = {"setup": row.get("test_setup_code"), "tests": row.get("test_list")}
    elif key == "livecodebench":
        data = {"pub": row.get("public_test_cases"), "mode": item.get("mode"), "func": item.get("func")}
    elif key == "toolcall":
        data = {"expected": item.get("expected")}
    else:
        data = {"gold": item.get("gold")}
    return _sha(data)[:16]


def gold_changed(key, item, hit):
    """F10: True when the item's gold answer or tests differ from what the cached record was graded against.
    Legacy records without gold_hash still compare stored 'gold' for QA/math and keep code/tool hits intact."""
    stored_h = hit.get("gold_hash")
    if stored_h is not None:
        return stored_h != item_gold_hash(key, item)
    if item.get("gold") is not None and hit.get("gold") is not None:
        return str(hit["gold"]) != str(item["gold"])
    return False


_NATURAL_END = ("stop", "tool_calls")


def fits_budget(rec, budget, max_tokens):
    """Would this answer have come out the same under `budget` thinking tokens and `max_tokens`? Only when it was one
    attempt that ended on its own (no cap, timeout, loop or length cut) and used no more than either limit: then
    neither limit was ever reached, whichever budget it was asked with. Anything else is asked again."""
    att = rec.get("attempts") or []
    if len(att) != 1 or att[0].get("end") not in _NATURAL_END:
        return False
    if rec.get("capped") or rec.get("trunc") or rec.get("degraded") or rec.get("api_error") or rec.get("forced"):
        return False
    think, total = rec.get("think_tokens") or 0, rec.get("tokens")
    if total is None:
        return False
    if budget and budget > 0 and think > budget:
        return False
    return not max_tokens or total <= max_tokens


def build_changes(results, prev):
    """v2.3.7: {(old build, new build): [models]} for models whose llama.cpp build differs from the newest finished run
    (`prev` = cli.previous_speeds()). The build is part of every model fingerprint, so these models' cached answers
    will not be reused. Rows without a build on either side are left out (unknown is not a change)."""
    out = {}
    for r in results:
        p = (prev or {}).get(r.get("model")) or {}
        old, new = p.get("build"), r.get("build_info")
        if r.get("status") == "ok" and old and new and old != new and not r.get("_resumed"):
            out.setdefault((old, new), []).append(r["model"])
    return out


def build_change_lines(changes, n_models):
    lines = []
    for (old, new), models in changes.items():
        lines.append(f"[warn] llama.cpp build changed since the last run ({old} -> {new}) for {len(models)} of "
                     f"{n_models} model(s). The build is part of the result cache's key, so their cached answers will "
                     "NOT be reused: every question is asked again (the start-of-run estimate may have assumed reuse).")
    return lines


RESPONSE_CAP = 4000         # records store response[:4000] (runner._finish)


def regrade_text(rec, kind):
    """The text to re-grade a cached record from when its grading key changed, or None when it cannot be re-graded
    faithfully (then the question is asked again). Code: the extracted program (stored in full, re-wrapped in one
    fence so extract_code() returns it unchanged). Tool calls: the full graded reply (grade_text). Multiple choice and
    math: the stored response, only when it was not cut at RESPONSE_CAP."""
    if kind == "code":
        code = rec.get("code")
        return f"```python\n{code}\n```" if code else ""
    if kind == "tool":
        return rec.get("grade_text")
    resp = rec.get("response")
    return resp if resp is not None and len(resp) < RESPONSE_CAP else None


class ResultCache:
    """Thread-safe append-only store. lookup() returns a copy of the cached record or None."""

    def __init__(self, root):
        self.root = Path(root)
        self._mem: dict = {}            # fingerprint -> {qkey: record}
        self._alt: dict = {}            # fingerprint -> {budget-free key: [records]} (v2.3.7)
        self._rkey: dict = {}           # fingerprint -> {response_key: record} (grader-independent)
        self._lock = threading.Lock()

    def _path(self, model, fp):
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model)[:80]
        return self.root / f"{slug}__{fp}.jsonl"

    def _load(self, model, fp):
        if fp in self._mem:
            return self._mem[fp]
        recs, alt, rkeys = {}, {}, {}
        p = self._path(model, fp)
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        obj = json.loads(line)
                        recs[obj["qkey"]] = obj["rec"]
                        if obj.get("akey"):
                            alt.setdefault(obj["akey"], []).append(obj["rec"])
                        if obj.get("rkey"):
                            rkeys[obj["rkey"]] = obj["rec"]
                    except (ValueError, KeyError, TypeError):
                        continue                # a half-written last line after a crash
        self._mem[fp] = recs
        self._alt[fp] = alt
        self._rkey[fp] = rkeys
        return recs

    def lookup(self, model, fp, qkey):
        with self._lock:
            rec = self._load(model, fp).get(qkey)
        return dict(rec) if rec is not None and cacheable(rec) else None

    def lookup_any_budget(self, model, fp, akey, budget, max_tokens):
        """v2.3.7: a cached answer asked with another thinking budget, if fits_budget() says this budget could not have
        changed it (the newest such record). Only records written by v2.3.7 or later carry the budget-free key."""
        with self._lock:
            self._load(model, fp)
            recs = self._alt.get(fp, {}).get(akey) or []
        for rec in reversed(recs):
            if fits_budget(rec, budget, max_tokens) and cacheable(rec):
                return dict(rec)
        return None

    def store(self, model, fp, qkey, rec, akey=None, rkey=None):
        if not cacheable(rec):
            return                              # a server or grading failure is not an answer: ask again next time
        with self._lock:
            self._load(model, fp)[qkey] = rec
            line = {"qkey": qkey, "rec": rec}
            if akey:
                line["akey"] = akey
                self._alt.setdefault(fp, {}).setdefault(akey, []).append(rec)
            if rkey:
                line["rkey"] = rkey
                self._rkey.setdefault(fp, {})[rkey] = rec
            self.root.mkdir(parents=True, exist_ok=True)
            from ..common import chmod_private
            chmod_private(self.root, 0o700)
            p = self._path(model, fp)
            with open(p, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
            chmod_private(p, 0o600)

    def count(self, model, fp):
        with self._lock:
            return len(self._load(model, fp))

    def migrate(self, model, old_fp, new_fp):
        """One-time weak -> strong migration: copy records from `old_fp` into `new_fp` when `new_fp` has no cache file
        yet and `old_fp` does. Leaves `old_fp` untouched (copy, never move). Returns the number of records copied."""
        if not old_fp or not new_fp or old_fp == new_fp:
            return 0
        with self._lock:
            dst, src = self._path(model, new_fp), self._path(model, old_fp)
            if dst.exists() or not src.exists():
                return 0
            lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                return 0
            self.root.mkdir(parents=True, exist_ok=True)
            from ..common import chmod_private
            chmod_private(self.root, 0o700)
            dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
            chmod_private(dst, 0o600)
            self._mem.pop(new_fp, None)
            self._alt.pop(new_fp, None)
            self._rkey.pop(new_fp, None)
            return len(lines)


def same_answer(kind, fresh, cached):
    """Does a re-asked question give the same result as its cached answer? Code and tool calls: same pass/fail (the
    code text itself may differ harmlessly). Multiple choice and math: same extracted answer and same verdict."""
    if bool(fresh.get("correct")) != bool(cached.get("correct")):
        return False
    if kind in ("code", "tool"):
        return True
    norm = lambda a: re.sub(r"\s+", "", str(a)).lower() if a is not None else None
    return norm(fresh.get("answer")) == norm(cached.get("answer"))


class SanityCheck:
    """EVAL_SANITY_PCT: re-ask a random share of the answers that would come from the cache, to check they still hold.

    Each model starts at EVAL_SANITY_PCT. With EVAL_SANITY_ADAPTIVE, every re-asked answer that matches the cached one
    halves that model's rate, rounded down to a whole percent, and below 2% it becomes 0 (no more checks of that model
    in this run; the next run starts again at EVAL_SANITY_PCT). A different answer puts it back to EVAL_SANITY_PCT:
    a model that keeps answering the same is checked less and less, one that changes keeps being checked at the full
    rate. Example from 20%: 20 -> 10 -> 5 -> 2 -> 0. The fresh answer is the one
    scored and stored (it is the newest measurement under identical settings). The random picks differ per run, so
    repeated runs check different questions."""

    def __init__(self, pct, adaptive=True, seed=None):
        self.base = max(0.0, min(100.0, pct)) / 100
        self.adaptive = adaptive
        self.seed = seed if seed is not None else int.from_bytes(os.urandom(4), "little")
        self._rng = __import__("random").Random(self.seed)
        self.rate: dict = {}                # model -> current probability
        self.stats: dict = {}               # model -> {"checked", "different"}

    def pick(self, model):
        rate = self.rate.setdefault(model, self.base)
        return rate > 0 and self._rng.random() < rate

    def result(self, model, same):
        st = self.stats.setdefault(model, {"checked": 0, "different": 0})
        st["checked"] += 1
        st["different"] += not same
        if self.adaptive:
            if same:
                pct = math.floor(100 * self.rate.get(model, self.base) / 2 + 1e-9)
                self.rate[model] = pct / 100 if pct >= 2 else 0.0
            else:
                self.rate[model] = self.base

    def current_pct(self, model):
        return 100 * self.rate.get(model, self.base)
