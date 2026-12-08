# 🧰 Local-LLM-Benchmark v2.4.7: Multi-engine auto-detection, NVFP4 / non-GGUF quantisation & eval integrity fixes

## ✨ What's new in v2.4.7

### 🔌 Generic Main / Secondary servers & automatic engine detection
* Both the **Main server** (`SERVER_URL`) and **Secondary server** (`SECONDARY_URL`) now auto-detect the inference engine from `/v1/models` (`owned_by`, `engine`, `backend`, `server`), HTTP headers (`Server`, `X-Engine`, `X-Server`), and probed info endpoints — recognising **Basalt**, **Unsloth**, **Ollama**, **vLLM**, **SGLang**, **Strata**, **llama.cpp**, **llama-swap**, **LM Studio**, **MLX**, **TabbyAPI**, **ExLlamaV2/3**, **KoboldCpp**, **ik_llama.cpp**, **LocalAI**, **Jan**, and custom forks, while ignoring generic HTTP libraries (`BaseHTTP`, `uvicorn`, `nginx`, etc.).
* Added optional `SERVER_NAME` (PART 1) and `SECONDARY_NAME` (PART 3) overrides in `.env.example` for servers that do not advertise themselves.
* The Settings UI, `.env.example`, and `--check` now use generic **Main server** / **Secondary server** menus instead of hardcoding a specific engine, while `--check`, `results.json` (`run.backend_name`), `--reload`, `--compare`, and the dashboard top header report the detected engine (legacy run JSONs without `backend_name` continue to display as `Strata`).
* **Multi-model secondary servers:** `detect_backend()` and `--estimate` now benchmark all models returned by the secondary server's `/v1/models` matching `INCLUDE_MODELS` / `EXCLUDE_MODELS` / `MODEL_FILTER` (unless `SECONDARY_MODEL` forces a single model).
* **Per-model API metadata:** reads `meta.n_ctx` / `max_model_len`, `n_params` / `parameter_size`, `n_ctx_train`, `quantization` / `dtype`, and `size` from `/v1/models` and `/props` on both main and secondary servers.

### 🏷️ Non-GGUF quantisation formats & `model_path` fallback
* Extended `scoring.parse_quant()` and `_QUANT_BPW` to recognise **`NVFP4`**, **`MXFP4`** / **`MXFP6`** / **`MXFP8`**, **`FP4`**, **`FP8`** (`FP8_E4M3`, `FP8_E4M3FN`, `FP8_E5M2`), **`FP16`**, **`FP32`**, **`INT4`**, **`INT8`**, **`W4A16`** / **`W4A8`** / **`W8A8`** / **`W8A16`**, **`AWQ`**, **`GPTQ`**, **`EXL2`** / **`EXL3`**, **`TQ1_0`** / **`TQ2_0`**, and bare **`IQ1`–`IQ4`**.
* `modelinfo.collect()` now parses `props["model_path"]` when the model alias omits quantisation or parameter size (or uses a coarser tag like `IQ3` when the underlying file is `IQ3_XXS`), so aliases like `Qwen4-35B-A3B` backed by `Qwen4-35B-A3B-NVFP4.basalt` automatically report **`NVFP4`**.
* Added `int8`, `fp8`, `fp16`, `fp32`, `fp4`, and `int4` to `gguf.KV_PRECISION` so non-llama.cpp KV cache precision names participate properly in `LONGCTX_KV_MIN` and budget checks.

## 🔧 Fixes
* **`--check` secondary chat probe:** sends the first model ID listed by `/v1/models` instead of `"strata"`, fixing false HTTP 404s on servers that validate model IDs (e.g. Basalt).
* **Case-insensitive active MoE params:** `_ACTIVE_RE` in `scoring.py` is now case-insensitive so lowercase tags like `gemma4-26b-a4b` are recognised as `26B / 4B active (MoE)` instead of Dense.
* **Unknown `ctx_size` Agent rule (F6):** `agent.usable_ctx()` caps unknown `ctx_size` at the longest contiguous long-context length passed, and `agent.exclusion()` enforces `AGENT_CTX_MIN` on it.
* **Upstream gold/test change detection (F10):** `cache.item_gold_hash()` + `cache.gold_changed()` trigger a local re-grade when a dataset's expected answer or tests change, without invalidating the reply cache key.
* **GGUF `per_layer_token_embd` active params:** `gguf._params()` excludes `per_layer_token_embd` lookup tables from `params_active` (fixing `active_b` on Qwen4-35B-A3B from `24.4B` to `~3.5B` while keeping `params_b` at `56.4B`).
* **Monotonic timing:** `evals/datasets.py` now uses `common.now()` instead of `time.time()` for dataset load timing.

## 🛡️ Security
* **Code sandbox script-mode sentinel (F7):** moved the completion sentinel out of `prog.py` into stdin `runpy` bootstrap inside `evals/sandbox_runner.py`, so model-generated code cannot inspect or spoof the sentinel in its own source file. Bumped `DATASET_GRADER_VERSION` for `humaneval` and `mbpp` to `2.1.1`.
* Docker and subprocess sandbox isolation flags are unchanged; `results/cache/` and `eval_details_*.jsonl` remain private and must never be published after a GPQA run.

## How old and new results compare
* **v2.4.6 → v2.4.7:** No reply cache keys changed — zero model re-asks on existing baselines. HumanEval and MBPP bump to grader `2.1.1` and **re-grade locally** from cached code. Existing Agent scores are unchanged unless a model previously had `ctx_size=None` and passed no long-context length up to `AGENT_CTX_MIN` (F6), or ran in `--speed-only` mode with a newly recognised quant/MoE tag (`NVFP4`, lowercase `a4b`).

## Verification
* `pytest selftests/`: **513 passed, 2 skipped** (including 31 new tests in `selftests/test_secondary_engine.py` and 4 in `selftests/test_review_batch3.py`).
* `node --check` on `llmbench/reporting/dashboard.html` and `llmbench/ui/settings.html`: passed.
* `benchmark.py --demo`: passed.
* Live GPU speed test verified on an RTX 5070 Ti host against Basalt `0.7.1` (`Qwen4-35B-A3B` NVFP4, `gemma4-26b-a4b` NVFP4, `Qwen3.8-Flash-Next-IQ3` IQ3_XXS).
