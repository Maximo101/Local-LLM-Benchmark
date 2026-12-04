# 🧰 Local-LLM-Benchmark v2.4.2: No-Thinking retry caps, strong cache migration & server-run fixes

Fixes and safeguards from the first full v2.4.1 server run (`20261201_100249`, 17 models on the author's Unraid server).

## ✨ What changes

### 🛑 Capped No-Thinking retries (`NO_THINK_BUDGET`, `NO_THINK_MAX_TOKENS`)
* **`NO_THINK_BUDGET`** (default `1024`, `0` = unlimited): caps thinking tokens during a No-Thinking retry. Models whose chat template ignores `enable_thinking=false` (e.g. Inkling-2-Mini, LFM2.5, flint-40B) previously ran a second full 32,768-token thinking pass (7–9 minutes wasted per question) when retried.
* **`NO_THINK_MAX_TOKENS`** (default `8192`, `0` = same as attempt 1): caps total reply tokens on a No-Thinking retry. Even when a model obeys `enable_thinking=false` (`think=0`), a stuck retry could previously burn up to 36,864 answer tokens (e.g. 570 s on MMLU-Pro 707). Across the 47 no-think retries in `20261201_100249`, the largest correct `think=0` answer was 2,746 tokens, so `8192` leaves ~3× headroom.
* Both settings live in PART 3 of `.env.example`, are recorded under `evaluation` in `results.json`, and are included in `question_key()` (not `budget_free_key()`).

### 🗄️ Strong GGUF cache fingerprints & automatic one-time migration
* `modelinfo.collect()` now computes `_gguf_identity` while `/proc/<pid>/root/...` is still alive during the speed phase, so `model_fingerprint()` keeps a strong file-hash fingerprint in the eval phase even after llama-swap unloads that process.
* **Automatic migration:** when a model gets a strong fingerprint and its strong cache file does not exist yet, `ResultCache.migrate()` checks for the old weak-fingerprint file (`file=None`), **copies** (never moves) its records into the strong file, and logs one line per model. Clean 1-attempt answers (`stop` / `tool_calls`) then hit immediately via `budget_free_key`, avoiding a multi-hour full cache miss on upgrade; records that used a `no-think` retry miss intentionally and are re-asked under the new caps.

### ⚡ 90k (`92160`) prefill test length (`PREFILL_CTX_TESTS`)
* Added `92160` (`"90k"`) as a supported `PREFILL_CTX_TESTS` slot (`prefill_90k_tps`), so 90k-context models (e.g. GLM-4.7, Nemotron-Lightning, Qwen3.8 at `-c 92160`) get a prefill figure above 64k. When `LONGCTX_LENGTHS` also includes `92160`, the 90k prefill speed is taken from the long-context test's first cold 90k prompt (just like 128k), with no extra request. Appended `prefill_90k_tps` at the end of the CSV header (`FIELDS`), added it to `results.json` (`context`) and the dashboard table/chart, with **no scoring change**.

### 🔧 Fixes
* **Truncated `[note]` line:** `scoring.agent_notes()` now splits on `"; "` only outside parentheses, fixing the v2.4 regression that printed `[note] each model on those its context fits)`.
* **Long-context models ignoring `enable_thinking=false`:** `evals/longctx.py` now remembers per model once trial 0 triggers the 400 → 4,096 thinking retry, skipping wasted 400-token first attempts on all remaining trials and lengths and logging the note once per model instead of once per length.
* **Settings page (`--ui`) missing `.env.example`:** `/api/state` now catches `FileNotFoundError` for `.env.example` and returns a clear error shown on the page (`'.env.example' not found next to benchmark.py – copy it from the repo`) instead of dropping the connection (`Failed to fetch`).
* **Pause status & log spam:** `pause._end()` now clears `pause_since=None` in `run_status.json`, and `pause._report()` backs off `[pause] still paused` console lines during long pauses (every `REPORT_S` for `< 5×`, `5×` for `5–30×`, `10×` thereafter) while keeping `run_status.json` updates frequent.

### 🛡️ Security
* No change to the code sandbox, `--ui` token/CSRF/Host-header protections, or secret masking.

## How old and new results compare

* **Clean 1-attempt answers:** identical to v2.4.1 and reused directly from the migrated cache via `budget_free_key`.
* **No-Thinking retries (score impact):** models that ignore `enable_thinking=false` previously got a second full thinking attempt, while models that obey it got a real no-think answer. Capping `no-think` retries to `NO_THINK_BUDGET=1024` and `NO_THINK_MAX_TOKENS=8192` makes both groups comparable.
* On real run `20261201_100249` (17 models, 47 no-think retries), **4** retries were correct only because the model kept thinking past 1,024 tokens:

| Model | Dataset | Question | Retry think tokens | Retry total tokens | Effect under v2.4.2 |
| --- | --- | --- | ---: | ---: | --- |
| `Inkling-2-Mini-26B-A3B-Unbound-IQ3_M.gguf` | MMLU-Pro | `1314` | 3,756 | 3,409 | Wrong (MMLU-Pro 83.72% → 81.40%) |
| `Inkling-2-Mini-26B-A3B-Unbound-IQ3_M.gguf` | HumanEval | `HumanEval/76` | 8,249 | 8,523 | Wrong (HumanEval 97.67% → 95.35%) |
| `Inkling-2-Mini-26B-A3B-Unbound-IQ3_M.gguf` | MBPP | `mbpp-286` | 25,186 | 25,540 | Wrong (MBPP 97.67% → 95.35%) |
| `LFM2.5-24B-A2B-UD-IQ3_XXS.gguf` | MMLU-Pro | `4659` | 9,728 | 10,217 | Wrong (MMLU-Pro 90.91% → 81.82%; already unranked for Agent due to 64k long-ctx 56% < 75%) |

* **Net effect on `20261201_100249`:**
  * `Inkling-2-Mini-26B-A3B-Unbound-IQ3_M.gguf` `eval_avg_pct` drops from **94.77% → 93.02%** (`-1.74` pts).
  * `LFM2.5-24B-A2B-UD-IQ3_XXS.gguf` `eval_avg_pct` drops from **96.95% → 94.67%** (unranked in Agent either way).
  * All other 15 models' scores are unchanged; zero correct `think=0` no-think retries exceeded 2,746 tokens.
* `GRADER_VERSION` is unchanged (`2.1.0`).

## Not verified here
Real GPU, real llama-server / llama-swap, Docker sandbox and Hugging Face downloads were not available in the test environment. All logic was verified with `pytest selftests/` and `benchmark.py --demo`.
