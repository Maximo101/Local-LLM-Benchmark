# 🧰 Local-LLM-Benchmark v2.4.1: `--diff-runs`, what changed between runs

A report that follows the same models across finished runs and says which changes are real and which are noise. Nothing is benchmarked, and no score changes.

## ✨ What changes

### 🔍 `--diff-runs`
* `python benchmark.py --diff-runs` compares the two newest finished runs; `--diff-runs 4` the four newest; `--diff-runs A B [C ...]` these runs (a stamp, a `benchmark_<stamp>.json` / `rescored_<stamp>.json`, or a folder with `results.json`). The first run is the baseline.
* Per model: rank and Agent score in every run (with a trend line from three runs), the change in Agent quality, each dataset's accuracy, long context per length, generation, prefill, prefill at 64k and at depth, agent TTFT, seconds per question, load time, VRAM peak, GPU power and energy per token. Launch changes are listed (context, quant, KV type, `--n-cpu-moe`, ngl, batch sizes, flash attention, llama.cpp build, sampling), and so are the run settings that differ.
* **Noise first.** Every change from the baseline to the latest run is marked ↑ better, ↓ worse or ≈ within noise:
  * accuracy is **paired** when both runs' `eval_details_<stamp>.jsonl` are found (exact McNemar test on the questions that flipped; the result cache and seed give the same questions), otherwise an unpaired 95% Agresti-Caffo interval. A details file recorded under the server's path is also looked for next to the JSON, so a report built on the main PC over SMB still pairs;
  * tokens/s and seconds: at least 5%, or twice the larger run-to-run spread of the timed samples; power and energy 5%; VRAM 0.1 GB; Agent score and quality 0.5 points;
  * rank agreement between consecutive runs as Kendall's τ-b.
* **Honest about comparability.** Runs that asked or graded the questions differently (the checks `--compare` refuses on) get a "Not like-for-like" banner instead of a refusal. Runs scored by different versions are noted, and `--diff-rescore` scores every run with this version first (in memory; no file is written but the report). The report says that the Agent score and quality are relative to each run's best finalist.
* **Output:** `results/run_diff_<stamp>.html` (self-contained, no CDN, a Content-Security-Policy that blocks any network access; sortable tables, a model filter, an "only changes beyond noise" switch; light and dark), `results/run_diff_<stamp>.json` with every number, and a terminal summary with the biggest movers.
* The report reads verdicts and aggregates only. No question, reply or reference answer is read into it, so it is safe with GPQA enabled; it still lives in the git-ignored `results/` folder.
* `--forget-run` leaves diff reports alone (they belong to no single run).

### 🧪 Tests
* `selftests/run_factory.py` writes synthetic finished runs with the real JSON writer, plus matching per-question details, with planted changes.
* `selftests/test_v241_rundiff.py` (21 tests) covers:
  * the three statistical tests against known values;
  * that the planted changes are found and the 2-question wobble is not;
  * the unpaired fallback;
  * a run diffed against itself reports nothing;
  * three runs;
  * settings and version mismatches, `--diff-rescore`, and that no run file is touched;
  * run selection;
  * HTML escaping of model names, no question text in the report, the page script parsing under Node, and the table shape;
  * the command line;
  * an end-to-end diff of two evals-only runs against the mock llama-swap server.
* 360 selftests pass, 1 skipped.

## Housekeeping (2026-11-30, still v2.4.1)
No version change and no behaviour change for runs, scores or the cache.
* The dashboard footer link and `REPO_URL` (dataset links on the dashboard) point at the renamed repo, https://github.com/Maximo101/Local-LLM-Benchmark.
* The `tool.name` value in `benchmark_<stamp>.json` / `results.json` and in the `NOTIFY_URL` webhook body is now `Local-LLM-Benchmark`. It was `llama-swap-llm-benchmark` before. Nothing reads this value: `--reload`, `--rescore`, `--compare` and `--diff-runs` read only `tool.version`, so old and new JSON files mix freely. A webhook receiver that matched on the old name needs updating.
* `.gitignore`:
  * now lists `benchmark_compare.html`;
  * compiled `.pyc` files are no longer shipped in the project archive.
* `.env.example`: the `EVAL_TOOLCALL` comment now gives the current number of cases (96, at least 32 per stage). It said 32 before.
* Selftests no longer depend on the machine they run on (`selftests/conftest.py`):
  * every test starts with an empty settings file instead of the developer's real `.env`, which had changed the mocked runs (models skipped by `MIN_CTX`, extra datasets);
  * mocked runs no longer sample a real GPU or RAPL, whose live watts made two identical runs score differently;
  * `test_sandbox_selftest_all_pass` now skips, with the reason, when the host blocks unprivileged `unshare -rn` (Ubuntu/Kubuntu AppArmor), instead of failing.
  * Two tests that read `<folder>/.env` on purpose now say so (`config.ENV_FILE = None`). No tool code changed.
* Agent navigation moved from Cline (`.clinerules/`, `.clineignore`, both removed) to Google Antigravity. The navigation map is now `docs/PROJECT_STRUCTURE.md`; the agent rules are kept outside the repo.

## How old and new results compare
No scoring, grading, prompt or cache-key change: every run scores exactly as with v2.4.0. `GRADER_VERSION` is unchanged and the result cache stays valid.

## Credits
New methods credited in the README: McNemar (1947), Agresti and Caffo (2000), Kendall (1938, 1945). No dataset, library or third-party code was added.

## Not verified here
Real GPU, real llama-server, Docker and Hugging Face were not available. The report was checked with synthetic runs and the mock server, and looked at in headless Chrome (light and dark). It has not yet been run on real runs (`20261116_090118` vs `20261119_115908` is the obvious first test).
