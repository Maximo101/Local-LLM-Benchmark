# 🧰 Local-LLM-Benchmark v2.4.4: honest speed credit, exact integer grading & no cached infrastructure failures

Fixes from a read-only review of the v2.4.2 / v2.4.3 server runs (`20261202_123323`, `20261203_110549`).

## ✨ What changes

### ⚖️ A failed speed test can no longer raise the Agent score
* The long-prompt speed tests (prefill at each `PREFILL_CTX_TESTS` length, prefill at depth, agent-prompt TTFT) catch
  their own errors so a failure never fails the model. Until now a failed test was simply **left out** of the speed
  factor and the rest re-weighted; with both prompt tests missing the factor fell back to a much more generous
  log-of-prefill formula. A test that **timed out** (the slowest possible result) therefore scored better than one that
  finished: on real numbers from `20261203_110549`, Ornith-1.5-35B Q4_K_M would have gone from **86.75 (#4) to
  92.59 (#2)** if its agent-TTFT and depth tests had timed out.
* Now a test that was due and failed (an HTTP error, a timeout, no prompt-cache reuse at depth, or the tests stopped
  part-way) counts **0** for its part. Tests switched off for the run, a length the loaded context does not fit and a
  length measured later by the long-context test are still left out, as before.
* The failed tests are recorded per model in the new row key `speed_failed` (JSON group `context`; not a CSV column).

### 🔢 LiveCodeBench: integers are compared exactly (grader 2.1.2)
* The output comparison used a relative tolerance for every number, integers included: `1000009` was accepted for an
  expected `1000000` (±10,000 for answers near 10⁹; since v2.0 at 1e-6, ten times wider since v2.4.3 at 1e-5).
* An integer expected value is now compared exactly, in both call mode (JSON) and stdin mode (text tokens): `1000005.0`
  is not `1000000`, and a float that lost precision is not the exact integer. Real floats keep the 1e-5 relative
  tolerance, so `3763` (`7/6` vs `1.16667`) still passes.
* LiveCodeBench grader version **2.1.1 → 2.1.2** (`DATASET_GRADER_VERSION`); every other dataset keeps its cache.
  Answers cached under 2.1.1 are carried over or re-graded **locally**, never asked again: passes with complete stored
  code are re-graded in the sandbox, passes whose stored code was cut off at 4,000 characters are carried over
  unchanged and tagged (`regrade_note`), failures are carried over (an exact comparison cannot turn a fail into a
  pass). Records still on 2.1.0 also get the 2.1.1 float widening.

### 🗄️ Infrastructure failures are never cached as answers
* A No-Thinking retry that failed (an outage) after a cut-off first attempt was graded from the cut-off reply and
  **cached** as a wrong answer that was never asked again. It is now an API error.
* Grading failures of this machine (`sandbox error`, `sandbox timeout`, `grader error`) were cached as wrong answers.
  They are now API errors too: never stored, never served from an older cache, and asked once more when the server
  answers (like an outage). The same rule applies to the LiveCodeBench local re-grade.
* Rule: a record is cached only if no attempt ended in an error and its grading did not fail.
* **Who failed, the model or the machine:** only real infrastructure failures are `sandbox error` (the Docker daemon
  not reachable, the container failing to start, no space left on device, image problems; recognised from Docker's
  exit codes 125-127 and its error messages), plus `sandbox timeout` (the sandbox's overall limit) and `grader error`.
  A program the kernel OOM-killed (Docker `State.OOMKilled`) is `memory limit exceeded`, and a program that kills its
  own sandbox runner is its own failure: both are wrong answers, cached as before, and never count towards
  `EVAL_MAX_CONSEC_ERRORS`. To read `State.OOMKilled` the sandbox container is no longer started with `--rm`; it is
  removed right after the program ends (and `cleanup_orphans()` still removes any left by a crash).

### 🧪 LiveCodeBench private tests
* When a problem's private tests could not be read or decoded, the item was silently graded on its public tests only
  (usually 1-3 tests: an easier test, and the pass was cached). Such an item now fails with `test load error`: not
  graded, not cached, counted as an API error (not re-asked: asking the model again cannot fix the data).
* Each LiveCodeBench record stores the number of tests its verdict rests on (`tests_n`).

### 🔧 Fixes
* The truncation summary blamed `NO_THINK_MAX_TOKENS` when the No-Thinking retry had ended in an error; the cause now
  comes from the attempt that was actually cut off.
* Removed a stray file from the working tree.

### 🛡️ Security
* No change to the sandbox boundary (same Docker isolation flags; `--rm` is replaced by an explicit removal after
  each program). The grader runner (`sandbox_runner.py`) only changed its number comparison.
* Open (not in this release, see the review): forging the HumanEval/MBPP end-of-program sentinel from inside the
  program, and the subprocess sandbox's limits (process escape with `setsid`, no process limit, network when
  `unshare` is blocked). Use `EVAL_CODE_SANDBOX=docker`.

## How old and new results compare

* **Scores of finished runs:** `--rescore` of `20261202_123323` and `20261203_110549` gives identical Agent scores
  (every model there completed its speed tests, and older JSON has no `speed_failed`).
* **LiveCodeBench:** re-graded locally from `eval_details_20261203_110549.jsonl` in the Docker sandbox (20 tests per
  problem, seed 42, 10 s): of 533 LiveCodeBench records, 444 passes and 89 failures. **418 passes re-graded: none
  flips** to a fail under 2.1.2, so no LiveCodeBench score of that run changes. 26 passes are carried over unchanged
  (stored code cut off at 4,000 characters), 89 failures carried over, 0 infrastructure failures.
  * Found while doing this and fixed in the same release: a stored response exactly at the 4,000-character cap whose
    code fences happen to balance was treated as complete. The real final code block can lie beyond the cut, and the
    stored part may only hold an earlier snippet (BigBang `3196`: a passing answer whose first 4,000 characters end
    with reasoning code that does not compile). Such a response now counts as cut off and is carried, never re-graded
    from the snippet (2 records in that run: BigBang `3196`, Qwen3.6-MTP `abc306_d`).
* **Cache:** no fingerprint and no question key of MMLU-Pro, HumanEval, MBPP, GPQA, GSM8K, MATH-500 or tool calling
  changes. The next run with the same models, settings and llama.cpp build reuses every answer; only LiveCodeBench
  answers are re-graded locally. No model is asked again.
* **CSV:** unchanged (`FIELDS` untouched). JSON adds `context.speed_failed`; LiveCodeBench detail records add
  `tests_n` (and `regraded_from` / `regrade_note` where they apply).

## Not verified here
Real GPU, real llama-server / llama-swap and Hugging Face downloads were not available. The LiveCodeBench re-grade
above ran in the local Docker sandbox (`python:3.11-slim`) against the server's dataset copy. Everything else was
verified with `pytest selftests/` and `benchmark.py --demo`.
