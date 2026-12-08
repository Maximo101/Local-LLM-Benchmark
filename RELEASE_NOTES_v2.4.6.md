# 🧰 Local-LLM-Benchmark v2.4.6: Qwen4 Jinja template fallback, feature-named selftests & cumulative updates since v2.4.1

Consolidated release covering all changes since the last GitHub release (**v2.4.1**), including **v2.4.2–v2.4.5** and the new **v2.4.6** Qwen4 chat-template fallback.

## ✨ What's new in v2.4.6

### 💬 Jinja chat-template fallback for `enable_thinking=false` (Qwen4 & `reasoning_effort` templates)
* Some newer chat templates (such as **Qwen4**) raise a Jinja `raise_exception` (HTTP 500) when a request sends `chat_template_kwargs: {"enable_thinking": false}` while `reasoning_effort` is not `'off'`. Previously this broke every long-context probe (64k / 90k / 128k) and caused Qwen4 models to fail the hard 64k Agent rule with no Agent score, and also caused No-Thinking retries on eval timeouts to fail.
* **Long-context (`llmbench/evals/longctx.py`):** on a Jinja template exception with `enable_thinking=false`, automatically retries with `{"enable_thinking": false, "reasoning_effort": "off"}`, and if that is also rejected, falls back to asking with thinking enabled (`4,096` tokens). The working mode is remembered per model across all remaining trials and lengths (only one 5ms probe hits the 500) and noted in `longctx_note`.
* **Eval No-Thinking retries (`llmbench/evals/runner.py`):** on a Jinja template exception during a No-Thinking retry, retries with `reasoning_effort="off"` and remembers it for subsequent questions on that model.
* **Outage detection (`llmbench/client.py`):** added `is_template_error()` and excluded Jinja template exceptions from `is_outage()`, so template rejections are never misclassified as server outages.
* Verified live on an RTX 5070 Ti host: all three Qwen4-35B-A3B variants passed **100%** long-context at 64k, 90k and 128k, and Qwen4 No-Thinking retries on LiveCodeBench succeeded with zero failed requests.

### 🧪 Cleaner selftest layout
* Renamed all 21 versioned/review test files (`test_v21.py`–`test_v245_grading_key.py`, `test_review2_*.py`) to descriptive feature-based names (`test_agent_scoring.py`, `test_rundiff.py`, `test_grading_key.py`, `test_ui.py`, etc.), added `selftests/test_template_fallback.py`, and updated `docs/PROJECT_STRUCTURE.md` (481 tests total, zero tests removed).

---

## 📦 Cumulative highlights since v2.4.1 (v2.4.2 – v2.4.5)

* **Separate reply key & per-dataset grading key (v2.4.5):** grading-only settings (`EVAL_CODE_TIMEOUT`, `EVAL_LCB_MAX_TESTS`, `EVAL_TOOLCALL_STRICT`) and grader versions moved out of the reply cache key into a per-dataset grading key. Changing a grading setting or grader version now **re-grades cached replies locally** instead of re-asking the model.
* **Honest Agent speed credit & no cached infrastructure failures (v2.4.4):**
  * A long-prompt speed test (prefill at length, prefill at depth, agent-prompt TTFT) that was due and **failed** now counts `0` toward the speed factor instead of being omitted (so a timeout can no longer score higher than a finished test); failed tests are recorded in `speed_failed`.
  * **LiveCodeBench grader `2.1.2`:** integer expected values are compared exactly while floats keep the `1e-5` relative tolerance; missing/unreadable private tests fail with `test load error` instead of silently grading on public tests only.
  * Failed No-Thinking retries and machine-side grading failures (`sandbox error`, `sandbox timeout`, `grader error`) are treated as API errors and never cached as wrong answers.
* **Capped No-Thinking retries, 90k prefill & strong cache fingerprints (v2.4.2):**
  * Added `NO_THINK_BUDGET` (default `1024`) and `NO_THINK_MAX_TOKENS` (default `8192`) so models that ignore `enable_thinking=false` don't burn a second full thinking pass on retry.
  * Added `92160` (`90k`) as a `PREFILL_CTX_TESTS` slot (`prefill_90k_tps`), reused from the 90k long-context cold prompt when enabled.
  * `modelinfo.collect()` captures GGUF identity while `/proc/<pid>/root` is alive, keeping strong cache fingerprints after llama-swap unloads the model, with automatic one-time migration from weak cache files.
* **Subprocess sandbox hardening & pairwise Agent tie markers:** subprocess sandbox requires `unshare -rn` network isolation unless `EVAL_CODE_SANDBOX_ALLOW_NETWORK=true`, enforces `RLIMIT_NPROC`, and cleans up full process trees; Agent scores within one missed long-context retrieval are flagged as pairwise ties (`agent_tie_with`) without changing scores.

## 🔧 Fixes
* Jinja `raise_exception` HTTP 500s on `enable_thinking=false` no longer break Qwen4 long-context or eval No-Thinking retries.
* Long-context models ignoring `enable_thinking=false` are remembered per model after trial 0 (no wasted 400-token retries on later trials/lengths).
* Fixed truncated `[note]` lines when `agent_notes()` split inside parentheses, missing `.env.example` error handling in `--ui`, and pause log spam / stale `pause_since`.
* Accurate truncation warning attribution (`NO_THINK_MAX_TOKENS` vs dynamic `max_tokens` vs context) and `kv_unified` inference from `/props`.

## 🛡️ Security
* Subprocess sandbox hardened with mandatory `unshare -rn` network isolation (unless explicitly opted out), `RLIMIT_NPROC`, and subreaper process-tree cleanup. Docker sandbox isolation flags unchanged (`--network none`, non-root `65534:65534`, read-only rootfs, memory/CPU/PID limits).
* Result cache and `eval_details_*.jsonl` remain private and must never be published after a GPQA run.

## How old and new results compare
* **v2.4.5 → v2.4.6:** No scoring, prompt, or grading changes (`scoring.py`, `grading.py`, `sandbox_runner.py`, and `GRADER_VERSION` are untouched). Existing models' scores and cache keys are identical; models whose chat templates previously returned HTTP 500 on `enable_thinking=false` (e.g. Qwen4) now complete long-context and No-Thinking retries cleanly.
* **v2.4.1 → v2.4.6:** Because v2.4.5 separated the reply and grading keys, the first run after upgrading from v2.4.1 re-baselines the result cache; subsequent grading-setting changes re-grade locally. Capping No-Thinking retries (`NO_THINK_BUDGET=1024`, `NO_THINK_MAX_TOKENS=8192`) and counting failed speed tests as `0` prevent slow/failing models from gaining unintended score boosts.

## Verification
* `pytest selftests/`: **479 passed, 2 skipped**.
* `benchmark.py --demo`: passed.
* Live GPU / `llama-server` verification of the Qwen4 fallback confirmed on an RTX 5070 Ti host (run `20261206_085714`).
