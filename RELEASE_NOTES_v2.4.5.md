# 🧰 Local-LLM-Benchmark v2.4.5: a separate grading key, so grading changes never re-ask a model

## ✨ What changes

### 🗝️ Reply key and grading key
* Until now three settings that only affect **grading** were part of every question's cache key, for every dataset:
  `EVAL_CODE_TIMEOUT`, `EVAL_LCB_MAX_TESTS` and `EVAL_TOOLCALL_STRICT`. Changing the code timeout re-asked every
  MMLU-Pro, GPQA, GSM8K and MATH-500 question as well (about 17 hours on the author's server), and even for the code
  datasets the stored replies could not simply be graded again.
* The **question key** (and the budget-free and response keys) now hold only what can change the model's **reply**:
  the request body (prompt, `max_tokens`, temperature or seed, tools, `EVAL_EXTRA_BODY`), the thinking budget, and
  the loop-abort, salvage, retry, streaming, budget-forcing and No-Thinking-cap settings.
* A new per-dataset **grading key** holds what turns a reply into a verdict: the dataset's grader version plus its
  grading-only settings: `EVAL_CODE_TIMEOUT` (HumanEval, MBPP, LiveCodeBench), `EVAL_LCB_MAX_TESTS` (LiveCodeBench),
  `EVAL_TOOLCALL_STRICT` (tool calling). Other datasets have only the grader version.
* Each cached record stores its grading key. When a cached reply's grading key differs from the run's, it is
  **re-graded on this machine** and stored under the new key; the model is not asked:
  * code: from the extracted program (stored in full);
  * tool calling: from the full graded reply (now stored as `grade_text`);
  * multiple choice and math (only a grader-version change applies): from the stored response, or asked again when
    that response was cut at 4,000 characters and cannot be re-graded faithfully;
  * a reply that never reached the grader (stopped at the thinking cap or in a loop, N/A) keeps its verdict.
  * A re-grade the sandbox, grader or test data cannot finish is an API error for that run and is not stored.
* The one-off LiveCodeBench grader transitions (`lcb_210_to_211_action`, `lcb_prior_action`) are removed: the grading
  key does their job for every dataset and every future grader change.

## How old and new results compare

* **Scores:** no scoring or grading logic changed (`scoring.py`, `grading.py` and `sandbox_runner.py` are
  untouched). `--rescore` of `20261202_123323` and `20261203_110549` gives identical Agent scores.
* **Cache:** every question key changes, so **the first v2.4.5 run asks every question again** (a full re-baseline).
  This was planned together with the llama-swap / llama.cpp image update, which changes every model fingerprint and
  so invalidates the cache anyway. From then on, changing a grading-only setting re-grades locally.
* **Comparing runs:** `--compare` still refuses runs graded with different `EVAL_CODE_TIMEOUT`, `EVAL_LCB_MAX_TESTS`
  or `EVAL_TOOLCALL_STRICT`: those settings change verdicts, which is why the cache now re-grades for them.
* **CSV and JSON:** unchanged. Detail records add `grading`, `graded`, `regraded` and, for tool calling, `grade_text`.

## 🔧 Fixes
* None beyond the above.

## 🛡️ Security
* No change. `grade_text` is the model's reply, like `response`: the cache and `eval_details_*.jsonl` stay private
  (never publish them after a GPQA run).

## Not verified here
Real GPU, real llama-server / llama-swap, the Docker sandbox in a full run and Hugging Face downloads. Verified with
`pytest selftests/` and `benchmark.py --demo`.
