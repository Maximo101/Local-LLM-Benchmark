# PROJECT_STRUCTURE.md: navigation map for Local-LLM-Benchmark (v2.4.8)

Read this file FIRST, then open only the files the task needs. It is self-contained: it describes every module, entry
point, data flow, output file, test file and rule, so no other document is needed to find your way. It is a map, not
documentation. Function names are stable and line numbers are not, so find code with `grep -n "def name" file`.

- Repo: https://github.com/Maximo101/Local-LLM-Benchmark (formerly llama-swap-llm-benchmark).
- Version string: `llmbench/common.py` (`__version__`, the only place).
- Licence and credits: the README section "Credits, datasets and licences".
- Coding agent: Google Antigravity. Its rules file (`AGENTS.md`) and workflows live in the maintainer's workspace
  folder, one level above this repo, together with private notes. They are not part of the repo. All paths in this
  map are relative to the repo root. Cline files (`.clinerules/`, `.clineignore`) are retired.
- Last updated: 2026-12-21 (v2.4.8: Basalt `/pause`+`/wake` unload, `prompt_tokens_details.cached_tokens` fallback, decode warmup, UI startup stderr capture & `Content-Length` hardening, PID-namespace sandbox, `--diff-runs` UI, CI).

## 0. Repository files (root)

| Path | Tracked | Role |
| --- | --- | --- |
| `benchmark.py` | yes | 29-line launcher -> `llmbench/cli.py:main()` |
| `llmbench/` | yes | the package (section 5) |
| `selftests/` | yes | test suite with mocks (section 8) |
| `.env.example` | yes | THE documented list of settings (three PARTs); parsed by `envspec.py` |
| `README.md`, `LICENSE` (MIT) | yes | docs |
| `.github/workflows/ci.yml` | yes | GitHub Actions CI (`pytest selftests/` + `--demo` with Node on PATH) |
| `requirements.txt`, `requirements-dev.txt` | yes | dependencies |
| `assets/` | yes (on GitHub) | dashboards linked from the README (`demo_dashboard.html`, `5070_benchmark_dashboard.html`, `5070ti_benchmark_dashboard.html`); not in the project archive, so don't delete it on import |
| `docs/PROJECT_STRUCTURE.md` | yes | this map (the only file in `docs/`) |
| `.gitignore` | yes | secrets, `results/`, `tests/`, `configs/*.env`, venvs, `*.pyc`, `benchmark_dashboard.html`, `benchmark_compare.html`, `RELEASE_NOTES_*.md` |
| `.env`, `.env.bak`, `configs/*.env` | **no** | the owner's settings and tokens; never read or print |
| `results/`, `tests/`, `RELEASE_NOTES_*.md` | **no** | run outputs and cache; HF dataset cache; local-only release notes (used to draft GitHub Release descriptions) |

## 1. What it is

Benchmarks every model behind a llama-swap server (or Strata) on the machine it will be deployed on:

- **speed:** generation, prefill at deployed lengths and at depth, agent TTFT;
- **cost:** VRAM, RAM, power, energy;
- **accuracy:** GPQA, MMLU-Pro, HumanEval, MBPP, LiveCodeBench, GSM8K, MATH-500, built-in tool calling, generated
  long-context retrieval.

It ranks models for agent use (Agent score) and writes a dashboard, CSV/history, JSON, Markdown and per-question JSONL.

Pure Python 3.9+: `requests` (sync), `aiohttp` (evals, optional), `datasets` (HF), `python-dotenv`, `nvidia-ml-py`.
The settings page and the run-diff report use only the standard library.

Run the speed test ON the GPU machine (telemetry is local). Evals, `--reload`, `--rescore`, `--compare`, `--diff-runs`
and `--estimate` work from anywhere that can read the files or reach the server.

## 2. Context-budget rules (for any model working on this repo)

- Never open these whole; `grep -n` them, then read a 40-80 line range:
  - `llmbench/reporting/vendor/chart.umd.js` (minified Chart.js);
  - `README.md` (~117 KB);
  - `llmbench/reporting/dashboard.html` (~140 KB);
  - `llmbench/ui/settings.html` (~58 KB);
  - `.env.example` (~25 KB);
  - `RELEASE_NOTES_*.md`.
- Big Python files, read by function:

  | File | Lines |
  | --- | --- |
  | `evals/runner.py` | 1115 |
  | `config.py` | 948 |
  | `ui/server.py` | 945 |
  | `cli.py` | 861 |
  | `rundiff.py` | 783 |
  | `scoring.py` | 630 |
  | `envspec.py` | 534 |
  | `estimate.py` | 501 |
  | `speed.py` | 468 |
  | `toolcall_cases.py` | 418 |
  | `pause.py` | 402 |
  | `client.py` | 391 |

- Everything else is under 340 lines and can be read whole.
- `selftests/`: open only the test file of the module you change (section 8).
- Never read or print: `.env`, `.env.bak`, `configs/*.env` (tokens), `results/` contents with GPQA details, `tests/`.

## 3. Entry points (`python benchmark.py ...`)

`benchmark.py` -> `llmbench/cli.py:main()`. The dispatch order inside `main()` matters:

| Flag(s) | Goes to | Notes |
| --- | --- | --- |
| `--check-env [ENV]` | `envspec.check_env_cli()` | BEFORE `load_config()`; changes nothing |
| `--ui` | `ui/server.py:serve()` | BEFORE `load_config()` (never loads .env into its own env) |
| `--validate` | `config.load_config()` | prints OK or the error |
| `--pause`, `--resume` (while a run is live) | `pause.request()` (imported as `request_pause`) | writes `run_control.json` |
| `--compare [JSON ...]` | `compare.compare_runs()` | pools runs into one ranking; `--force` overrides refusals |
| `--diff-runs [RUN ...]` (+ `--diff-rescore`) | `rundiff.diff_runs()` | v2.4.1; same models across runs, noise-judged |
| `--forget-run STAMP [--force]` | `forget.forget_run()` | lists unless `--force` |
| `--rescore [JSON]` | `rescore.rescore_run()` | recomputes scores, writes `rescored_<id>.json` |
| `--reload [JSON]` | `reload.reload_dashboard()` | stored scores, new dashboard code |
| `--batch-probe` | `batchprobe.batch_probe()` | takes the run lock, own log |
| `--check`, `--probe-strata`, `--list-models`, `--download-datasets`, `--estimate` | `cli._utility_command()` -> `diagnostics.check`, `client`, `evals/datasets.download_datasets`, `estimate.estimate` | |
| `--demo` | synthetic rows from `diagnostics.demo_results()` | output to `results/demo/` only |
| normal run, `--speed-only`, `--evals-only`, `--resume [RUN]` | `cli._run()` (section 4) | |

Run modifiers: `--models`, `--exclude`, `--profile`, `--output-dir` (these set env vars), `--env FILE`, `--force`, `--redact`.

Exit codes: 0 complete, 2 partial (internal error, results kept), 130 Ctrl+C / SIGTERM / Stop, 1 could not run.

## 4. Main run flow (`cli.py`)

```
main()  parse flags -> env overrides -> load_config() -> run_lock() (.benchmark_run.json) -> status.start()
 _run()
   detect_backend(cfg)                    client.py   session + model list (llama-swap, else Strata)
   --resume: load_prior()                 reads results/run_<stamp>.rows.json (checkpoint)
   _speed_phase()                         one model at a time, telemetry ON, ThermalGuard (MAX_GPU_TEMP)
       bench_model()  [speed.py]          idle baseline -> cold load -> timed runs -> prefill_at_lengths
                                          -> prefill_at_depth -> agent_ttft   (returns one result row = dict)
       st.save() after EVERY model        status.save_rows -> run_<stamp>.rows.json
   _eval_phase()  [after telemetry stops] evals/runner.py:run_evals() -> EvalPhase.run()
       per funnel stage, per model:  _model_stage(): long-ctx check (+ borderline probes), then each dataset
       per question: build prompt -> transport -> streaming guard -> grade -> ResultCache -> aggregate
   finalize(results, cfg)                 scoring.py   derived metrics, budget checks, Agent score, Sweet score
   _write_outputs()                       csv_out, dashboard, markdown, json_out (JSON LAST: lists all artifacts)
 finally: status.finish(), release_lock(), notify()   (NOTIFY_URL webhook)
```

A "result row" is a plain `dict` from `scoring.blank(model)`. Its columns are `scoring.FIELDS` plus non-CSV keys
(`tps_*`, `eval_<dataset>_<field>`, `longctx_<len>_pct/_n`). Keys starting with `_` are internal and live in the rows
file only.

JSON <-> rows: `reporting/json_out._model_entry()` groups a row; `reload.rows_from_json()` flattens it back. Readers of
a run JSON use `tool.version`, never `tool.name`.

## 5. Module map (`llmbench/`)

**Core / config**
- `common.py`: `__version__`, `SCHEMA_VERSION`, `now()` monotonic clock (use for every interval), `Clock`,
  `TimeSeries`, `BenchError`, stat helpers.
- `config.py`:
  - `.env` loading (`ENV_FILE` for `--env`), `Config` dataclass, `load_config()`;
  - `EVAL_SPECS` (dataset -> HF repo/split/label/short);
  - budget profiles, `PROFILE_ROWS`, `LONGCTX_SLOTS` (32k/64k/90k=92160/128k);
  - `funnel_stages()`, `depth_for()`, sampling helpers, `_lc_basis()` (AGENT_LONGCTX_BASIS).
- `envspec.py`: parses `.env.example` (the documented settings list, three PARTs), `check_env()`, and the tables
  `CHOICES`, `SECRETS`, `LEGACY` (renamed settings), `EXTRA_DEFAULTS`, `INTERNAL`.
- `envfile.py`: writes `.env` (0600, `.env.bak`) and favourites in `configs/`.
- `status.py`: `run_status.json` (heartbeat for the page) and the rows file (`save_rows`, `load_rows`, `find_rows`).
- `pause.py`: `run_control.json` (pause requests from page/CLI), `run_<stamp>.pause.json`, `ThermalGuard`.

**Server / model facts**
- `client.py`: sync HTTP (`post_chat`, `is_outage`, `wait_ready`, `get_props`, `make_session`), backend detection,
  `select_models`, `list_models`, `get_ctx`.
- `modelinfo.py`: launch flags + /props + GGUF flattened into row fields.
- `gguf.py`: GGUF header reader, KV bytes/token.
- `gpubw.py`: GPU bandwidth table.
- `loadfail.py`: why a load failed.
- `locality.py`: whether llama-swap is on this machine.

**Measurement**
- `speed.py`: all speed/telemetry for ONE model (`bench_model`), `tokens_per_word`, `template_overhead`,
  `failed_long_prompt_tests` (v2.4.4: the row key `speed_failed`, JSON group `context`; a failed test counts 0 in
  `scoring.speed_factor`, a test switched off for the run is left out).
- `telemetry/gpu.py` (NVML, nvidia-smi fallback), `telemetry/host.py` (RAPL, Home Assistant, RAM, server process),
  `telemetry/hardware.py` (header text).

**Evaluation (`evals/`)**
- `datasets.py`: load/sample HF datasets, prompt builders, `build_items`, `download_datasets`.
- `lcb_exclude.py`: maintained LiveCodeBench skip list (interactive / multi-answer problems dropped after sampling).
- `runner.py`: `EvalPhase`, `ModelEval`, `DatasetRun` (async orchestration, retries, outage re-ask, aggregation;
  writes `eval_details_<stamp>.jsonl`). Start at `EvalPhase.run` and `_model_stage`.
- `transport.py`: aiohttp / thread chat.
- `streaming.py`: SSE, loop abort, thinking cap.
- `answers.py`: parse replies.
- `grading.py`: verdict per dataset.
- `mathcheck.py`.
- `toolcall.py`: grade calls.
- `toolcall_cases.py`: 96 built-in cases, APPEND ONLY.
- `longctx.py`: needle haystack, `run_longctx`, `borderline`.
- `sandbox.py` + `sandbox_runner.py`: run model-written code (Docker or restricted subprocess). `sandbox_runner.py`
  executes INSIDE the sandbox and is never imported by the tool.
  Subprocess mode: `unshare -rnpf --mount-proc --kill-child` when supported (else `unshare -rn`; required unless
  `EVAL_CODE_SANDBOX_ALLOW_NETWORK=true`); the runner is a child subreaper with RLIMIT_NPROC (own count under
  `unshare -r`); without a user namespace the limit is per user, so `run_in_sandbox` grades programs one at a time
  (`_SHARED_NPROC_LOCK`). Tests that need the opt-in use the `sandbox_network_opt_in` fixture (`selftests/conftest.py`,
  not autouse).
- `cache.py`: per-question `ResultCache`, `model_fingerprint`, `question_key`, `budget_free_key`, `fits_budget`,
  `GRADER_VERSION`, `SanityCheck`, `build_changes`. Per-dataset `DATASET_GRADER_VERSION` (LiveCodeBench 2.1.2).
  v2.4.5: the question / budget-free / response keys hold only what changes the REPLY; `grading_key` (grader version
  + `GRADING_SETTINGS`: code timeout, LCB tests, strict tool calls, per dataset) is stored in each record, and a hit
  whose grading key differs is re-graded locally (`runner.DatasetRun._regrade_hit`, `regrade_text`).
  v2.4.4: `cacheable` / `infra_failure` / `reask_worthy`: a record with an attempt that ended in an error, or a
  sandbox / grader / test-load failure, is an API error and is never stored or served.
- `funnel.py`: confidence-interval gates between nested stages (pure logic).

**Scoring**
- `scoring.py`: `FIELDS` (= CSV header), `blank`, `finalize()` and its helpers `_fill_agent_scores` ->
  `_fill_agent_scores_core` (tie-zone bar from fully judged models) + `_fill_rank_states`, `_apply_sq_basis`,
  `_fill_budget`, `_fill_sweet`, `speed_factor`. Display only (review F5): `one_miss_cost`, `_fill_ties`
  (`agent_miss_cost`, `agent_tie_with` = the next-lower model, pairwise and not transitive; finalize(ties=False) for
  the re-scored copies), `tie_lines` (log / `--rescore`).
- `agent.py` (pure logic): Agent composite, usable context, context curve, tool minimum, exclusion rules,
  `basis_labels`, `row_lengths`, `lc_value`, `lc_n`.

**Reporting (`reporting/`)**
- `dashboard.py` (`REPO_URL`, `copy_latest`) + `dashboard.html` (template with ALL dashboard JS; column help in
  `COLINFO`).
- `colours.py`: tiers, families; display only.
- `csv_out.py`.
- `json_out.py`: `results.json` layout, `_GROUPS`, `_model_entry`, `_clean`, `_atomic_write`.
- `markdown.py`.
- `margin.py`: 95% margin of error.
- `vendor/`: Chart.js 4.4.1 + licence.

**Tools on finished runs**
- `reload.py`: `--reload` (stored scores); also `rows_from_json`, `config_from_json`, `find_json`.
- `rescore.py`: `--rescore` (recompute with current scoring); `compare_table`.
- `compare.py`: `--compare` (pool runs into one ranking); `check()` = must-match / noted settings, reused by rundiff.
- `rundiff.py` (`--diff-runs`, v2.4.1): follows the same models across 2+ runs.
  - `resolve_runs` (stamps, files, folders, newest N);
  - `load_details` (verdicts only from `eval_details`);
  - statistics `mcnemar_p`, `agresti_caffo`, `kendall_tau`, `metric_verdict`;
  - `build_diff` (JSON-ready dict), `render_html` (self-contained page, CSP, no CDN), `diff_runs` (entry).
  - Never changes a score; `--diff-rescore` rescoring is in memory only.
- `forget.py`: `--forget-run`.
- `estimate.py`: `--estimate`, `observed_survival`.
- `batchprobe.py`.
- `diagnostics.py`: `--demo`, `--check`.

**Settings page (`ui/`)**
- `ui/server.py`: stdlib HTTP, token, `/api/*` routes in `do_GET` / `do_POST`, `DATASET_ROWS`, `/dashboard`, `/compare`,
  `/diff` (sandboxed with `DASH_CSP`), starts detached runs, `serve()`.
- `ui/settings.html`: page JS (includes `--compare` and `--diff-runs` controls using the server-listed runs).
- The page runs fixed commands only and takes no file paths.

## 6. Data flow: inputs and outputs

Inputs:

- `.env` (or `--env FILE`) over `.env.example` defaults; the shell environment wins over both.
- HTTP:
  - llama-swap: `/v1/models`, `/v1/chat/completions`, `/running`, `/logs`;
  - llama-server: `/props`, `/apply-template`, `/completion`.
- Local: NVML, RAPL, `/proc`, GGUF files (`GGUF_SEARCH_DIRS`).
- Datasets: Hugging Face, cached in `tests/`.

Outputs in `OUTPUT_DIR` (default `results/`, git-ignored):

| File | Written by | Notes |
| --- | --- | --- |
| `benchmark_<stamp>.csv/.json/.log`, `benchmark_dashboard_<stamp>.html` | `cli._write_outputs` | per run |
| `benchmark_history_v2.csv` | `csv_out` | append only, header fixed by `FIELDS` |
| `results.json`, `benchmark_report.md`, `benchmark_dashboard.html` (next to benchmark.py) | latest copies | demo never overwrites |
| `eval_details_<stamp>.jsonl` | `EvalPhase` | one line per question; NEVER publish with GPQA |
| `run_<stamp>.rows.json` | `status.save_rows` | resume checkpoint, internal keys, local paths |
| `run_status.json`, `.benchmark_run.json`, `run_control.json`, `run_<stamp>.pause.json` | `status`, `cli.run_lock`, `pause` | live state |
| `cache/` | `evals/cache.py` | per-question answers; never publish |
| `benchmark_dashboard_<id>_reload.html` | `--reload` | |
| `rescored_<id>.json`, `benchmark_dashboard_<id>_rescored.html` | `--rescore` | not named `benchmark_*.json` on purpose |
| `benchmark_compare_<stamp>.html` | `--compare` | also copied to `benchmark_compare.html` (repo root copy is git-ignored) |
| `run_diff_<stamp>.html`, `run_diff_<stamp>.json` | `--diff-runs` | aggregates and counts only |
| `batch_probe_<stamp>.json/.log`, `batch_probe_<stamp>_details.jsonl` | `--batch-probe` | details sensitive with GPQA |
| `demo/` | `--demo` | synthetic only |

`--forget-run STAMP` removes every file whose name carries that run's stamp. Diff and compare reports carry their own
stamps, so it leaves them.

## 7. Where to change X

| Task | Edit |
| --- | --- |
| New/renamed setting | `.env.example` line in the right PART; `config.py` (`Config` field + `load_config`); `envspec.py` tables (`EXTRA_DEFAULTS` / `LEGACY` for a rename / `INTERNAL` / `CHOICES` / `SECRETS`). `test_envspec.py` enforces this. |
| New dataset | `config.EVAL_SPECS`, `evals/datasets.py`, `evals/grading.py`, `selftests/fake_datasets.py`, `.env.example`, `ui/server.DATASET_ROWS`, README credits + licence. Bump `GRADER_VERSION`. Never vendor data. |
| Grading or prompt wording | `evals/answers.py`, `grading.py`, `datasets.py`; bump `evals/cache.GRADER_VERSION`. |
| Tool-calling cases | append to `evals/toolcall_cases.py`; never edit existing cases, `TOOLS` or `SYSTEM` (cache keys). |
| Speed / telemetry test | `speed.py`; sources in `telemetry/`. |
| Ranking / Agent score | `scoring.py` + `agent.py`. Show old vs new with `--rescore` / `--diff-runs --diff-rescore`; a weaker model must never rank higher by accident. |
| New result column | prefer a non-CSV row key (adding to `scoring.FIELDS` changes the CSV header); add it to a `json_out._GROUPS` group; show it via `dashboard.html` columns + `COLINFO`. |
| Dashboard look/columns | `reporting/dashboard.html`, `dashboard.py`, `colours.py`. |
| Run-diff report | `rundiff.py`: `METRICS` / `LAUNCH_KEYS` (what is compared), thresholds (`SCORE_TOL`, `VRAM_TOL`, `POWER_PCT`, `SPEED_PCT`), `render_html` (page), tests in `test_rundiff.py`. |
| Comparability rules (`--compare`, `--diff-runs`) | `compare.py` `_MUST_MATCH`, `_MUST_MATCH_CONFIG`, `_NOTE_LONGCTX`, `check()`. |
| CLI flag | `cli._parser()` and dispatch in `main()`; README usage; this file's section 3. |
| Settings page | `ui/server.py` and `ui/settings.html`. |
| Agent navigation | this file (`docs/PROJECT_STRUCTURE.md`); keep it in step with layout, flags and outputs. The agent rules (`AGENTS.md`, outside the repo) point here. |
| Release | bump `common.__version__` (only when asked), draft `RELEASE_NOTES_vX.md` locally (gitignored; used for the GitHub Release description, with older notes archived outside the repo), README credits, conventional commits (docs/licences in their own commit). |

## 8. Tests

Run with `python -m pytest selftests/`. It needs `pytest` + `aiohttp` and takes ~6 min. With Node on PATH, the JS
parse tests run too.

Mocks:

- `mock_server.py`: a fake llama-swap + llama-server over HTTP.
- `fake_datasets.py`: in-memory HF datasets.
- `gguf_writer.py`: tiny GGUF files.
- `run_factory.py`: synthetic finished runs written by the real JSON writer, with per-question details and planted
  changes.

Helpers other tests import: `test_pipeline.run_cli`, `test_concurrency_funnel.server`, `test_agent_scoring._row`/`cfg`, `test_ui._req`/`ui`.

| Changing | Look at |
| --- | --- |
| scoring, agent, depth, long-ctx basis | `test_units.py`, `test_agent_scoring.py`, `test_prefill_depth.py`, `test_rescore_cli.py`, `test_speed_lcb_retries.py` (failed speed tests), `test_agent_ties.py` (tie marker) |
| evals, streaming, cache, think budget, template fallback | `test_pipeline.py`, `test_streaming.py`, `test_think_budget.py`, `test_template_fallback.py`, `test_concurrency_funnel.py`, `test_gguf_modelinfo.py`, `test_runner_integrity.py`, `test_haystack_cache.py`, `test_longctx_retry_fixes.py`, `test_nothink_lcb_fixes.py`, `test_speed_lcb_retries.py`, `test_grading_key.py` |
| funnel, tool calling, accuracy charts | `test_funnel_hard_rules.py`, `test_tools_funnel_charts.py` |
| code sandbox (Docker flags, subprocess hardening), `wait_ready`, long-ctx resume | `test_outage_resume_docker.py`, `test_sandbox_hardening.py`, `test_units.py` |
| `--compare`, sanity check | `test_cache_compare.py` |
| `--rescore`, `--forget-run`, `--estimate` | `test_rescore_cli.py` |
| `--diff-runs` | `test_rundiff.py` |
| settings (`.env.example`, envspec, defaults) | `test_envspec.py`, `test_defaults.py` |
| secondary / multi-engine detection, non-GGUF quants | `test_secondary_engine.py` |
| review batch 3 (F6, F7, F10, per_layer_token_embd) | `test_review_batch3.py` |
| security hardening, `--redact`, Basalt sidecar/cache-hit, long-ctx early-skip, tie-zone | `test_hardening_and_basalt.py` |
| dashboard, settings page | `test_dashboard.py`, `test_ui.py` |
| resume, outage, status, lock, timing | `test_resume_outage.py` |
| pause, thermal guard | `test_pause.py` |

Also run `python benchmark.py --demo` before handing over.

Not testable here: GPU/NVML/RAPL, real llama-server restarts, Docker, Hugging Face downloads.

## 9. Invariants (do not break)

1. Keep scores honest: no change lets a weaker model rank higher by accident; state old vs new on real runs.
2. `scoring.FIELDS` is the CSV header: do not rename or reorder it (the history CSV is append-only). Never rename
   JSON/CSV fields.
3. Eval answers must be reproducible from the cache: a grading/prompt change means bumping `GRADER_VERSION`.
4. The sandbox is a security boundary: generated code never runs as root, and Docker has no network.
5. The benchmark cannot change llama-server launch flags (llama-swap owns them).
6. `--ui` and `--check-env` run before `load_config()`.
7. A run that fails must say so (status file, exit code); results measured so far survive errors and Ctrl+C.
8. Use `common.now()` for all timing, never `time.time()` differences.
9. Views never change scores: dashboard, `--reload`, `--compare` display, `--diff-runs` report.
10. Never commit or publish:
    - `.env`, `.env.bak`, `configs/*.env`;
    - `results/` (cache, `eval_details_*.jsonl`, `batch_probe_*_details.jsonl`, rows files);
    - `tests/` (dataset cache);
    - agent rules and maintainer notes from outside the repo (machine details).
11. Credits/licences: a new dataset, method or library needs its original authors, paper, licence and usage terms in
    the README "Credits, datasets and licences" section, in the same change. Say so when a licence is unclear.
12. Renamed settings keep working via `envspec.LEGACY`; tool cases are append-only.
13. When editing a file, return the full updated file with its exact path above the code block; only changed files.

## 10. Useful greps

```
grep -n "def \|^class " llmbench/<file>.py         # outline of one module
grep -rn "\"<key>\"" llmbench                       # where a result-row key is written/read
grep -rn "<ENV_NAME>" llmbench .env.example         # where a setting is used
grep -n "COLINFO" -A3 llmbench/reporting/dashboard.html | head -20
grep -n "add_argument" llmbench/cli.py              # every CLI flag
```
