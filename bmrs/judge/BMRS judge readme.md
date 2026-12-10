# judge_v3

A standalone, Python 3.10+ text-only JEV Choice judge. It uses the older judge's
separate JSON evidence layout and the newer judge's original v9 Markdown prompts, request format and execution
rules. The runtime uses only the Python standard library; output locking uses
Linux/macOS `fcntl`. No API calls are made by preparation or tests.

## Files

| File | Purpose |
| --- | --- |
| `run_jev_eval.py` | CLI for offline preparation, dry runs, API execution, checkpoints and resume |
| `build_jev_request.py` | Loads JSON evidence and Markdown prompts once; assembles the exact v9 Choice payload |
| `export_judge_csv.py` | Exports saved verdicts to the existing `july/llm_data.csv` column layout |
| `configs/judge_task_registry.json` | Task metadata, explicit logical types, dimension, QA notes and verified alternatives; also retains registry-level metadata |
| `configs/judge_evidence/reference_answers_126_en.json` | References keyed by task ID |
| `configs/judge_evidence/examples_en.json` | Correct/incorrect example lists keyed by task ID |
| `configs/judge_prompts/general.md` | Original v9 general instructions |
| `configs/judge_prompts/logical/a_b.md`, `configs/judge_prompts/logical/a_not_a.md` | Original v9 logical-type instructions |
| `configs/judge_prompts/classes/*.md` | Original v9 dimension instructions |
| `configs/judge_prompts/choice_criteria/*.md` | One file per verdict: correct.md, incorrect.md, unknown.md; no silent fallback |
| `eval_data/provenance.json` | Original v9 package paths and source/conversion SHA256 hashes |
| `tests/test_judge.py` | Offline request-equivalence and mocked execution/resume tests |

The initial data comes from `experiment_inputs/merged_v9_old_examples`: the same
v9 prompts and old references/examples used for the recent temperature packages.
The embedded registry is split losslessly into separate sources, including its
historical overrides. It is not regenerated from guesses or the older repository's
current source files. No runtime dependency on the parent implementation exists.

## Input answers

Supply an existing JSON file with this structure:

```json
{
  "bb_m_01.png": {
    "answer-id": {
      "modelname": "TeoChat",
      "strategy": "direct",
      "left_answer": "smooth coastline",
      "right_answer": "jagged coastline",
      "evaluation": null
    }
  }
}
```

All original fields and manual labels are preserved. Identical nonempty left/right
texts become a single candidate string, as in v2; different fields remain assigned
to their sides. `evaluation` is never included in the API request. Model and
strategy are metadata, not evidence sent to JEV. No images are required.

## Offline preparation

Commands below run from `/mnt/storage/bong_bench/after_review`, which contains `bmrs/judge/`.
Change the answer path
to the dataset you want; no candidate dataset is implicitly selected.

```bash
python3 -m bmrs.judge.run_jev_eval evals_26_10.json --prepare-only bmrs/judge/prepared/full8540
```

This creates a NEW directory containing:

- `input.json`: full input snapshot, including original fields and labels.
- `registry.json`: assembled registry, suitable for use with v2.
- `prompts.json`: loaded prompt strings and criteria (a generated snapshot, not an input prompt file).
- `requests.json`: task ID → answer ID → exact request body.
- `request_hashes.json`: task ID → answer ID → v2-compatible SHA256.
- `manifest.json`: source paths, filters, model, endpoint, execution settings and artifact hashes.

No key or network access is needed. Existing preparation directories are rejected.
Request export includes ALL selected answers, even ones already completed or beyond
`--limit`. The full input and registry snapshots are retained even with filters.

To validate and print one pending request without writing any files:

```bash
python3 -m bmrs.judge.run_jev_eval evals_26_10.json --dry-run
```

Compare each exported request body with v2's corresponding request, matching task
and answer ID. The manifest/container layout differs from v2's experiment store;
the individual request bodies and hash algorithm are the same. Hashes include the
base URL and model, so use the same values on both sides. General, logical and
dimension strings are stripped and joined using the exact v2 section formatting;
Choice criteria are preserved. Matching requests does not guarantee identical
verdicts from separate remote executions.

The judge reads task metadata from `configs/judge_task_registry.json` and fetches reference answers and both sets of examples from the `nikos74/BMRS` test split, saving them in `configs/judge_evidence/`. To prepare requests entirely offline with local evidence and prompts, pass `--data-dir configs/judge_evidence --prompts-dir configs/judge_prompts`.

By default the judge fetches all 13 Markdown prompts from the BMRS dataset on Hugging Face and saves them in `configs/judge_prompts/`. Request preparation also refreshes the files. A dry run reuses saved evidence and prompts, downloading either set if missing. To reuse the saved prompts offline or supply your own, pass `--prompts-dir PATH`.

## API execution

With `TYPESAFE_API_KEY` already exported:

```bash
python3 -m bmrs.judge.run_jev_eval evals_26_10.json --output bmrs/judge/results/full8540_jev.json
```

Defaults: native `https://api.typesafe.ai`, requested model `jev-1.14.0`, four
workers, three attempts, 120-second request timeout, checkpoint every ten results.
These defaults reproduce the recent setup; they do not claim to be the latest
available model. Override with `--base-url`, `--model`, and `--api-key-env`.

Resume using the same command plus `--resume`. `--limit N` limits pending calls,
so repeated limited resumes advance. `--overwrite --resume` requests reevaluation
of selected results. Task/strategy filters are repeatable:

```bash
python3 -m bmrs.judge.run_jev_eval evals_26_10.json --output bmrs/judge/results/full8540_jev.json --resume --limit 100
```

Successful results are reused only if verdict and request hash match. Changes to
candidate text, applicable evidence, prompts, model or endpoint invalidate reuse.
Errors are retried on resume. Human-label changes alone do not require API calls.
Results outside selected filters may retain their previous configuration; use the
saved request hashes when comparing mixed or partially reevaluated outputs.

The runner retries HTTP 408/429/5xx and connection/timeouts with exponential backoff
and jitter. Other HTTP errors and invalid Choice responses become error records.
Atomic checkpoints protect the output file. A final checkpoint runs during Python
exception unwinding; forced process termination can lose work since the last
checkpoint. Each real execution saves its input/request bundle in
`<output_stem>_runs/<execution-id>/`, plus an execution status file. There is no
statistics engine or shared experiment index. The persistent `.lock` file protects
one output from simultaneous writers; the OS releases the lock on process exit.

## Results and CSV

Each answer gets `jev_evaluation` containing status, verdict, probabilities,
confidence, raw API response, request hash, requested model/provider and task type.
Errors get a separate error status. Manual `evaluation` remains unchanged.

```bash
python3 -m bmrs.judge.export_judge_csv bmrs/judge/results/full8540_jev.json
```

Columns: unnamed index, `model`, `strategy`, `prompt`, `run`, `task`, `correctness`.
Verdicts map to `True`, `False`, or `UNKNOWN`; failed/missing judgments map to
`ERROR`/`MISSING`. `--binary-only` excludes unresolved rows. Known model aliases are
normalized; unfamiliar names, including shuffled variants, are preserved. CSV
export rejects an existing destination. It does not aggregate or calculate accuracy.

## Verification

```bash
python3 -m unittest discover -s bmrs/judge/tests -v
```

When the sibling `bongard-sripts/new_judge` v2 checkout is available (or its path is
set through `JUDGE_V2_ROOT`), tests compare every registry task's
requests with its v9 builder. Other tests use mocked API responses to check
execution, limited resume, source/prompt invalidation, label preservation and CSV
export. No live judge is called. Human-subset extraction, threshold calibration,
statistics, `--fill-evaluation` and VLM judging are intentionally absent.

Initial offline verification also compared all 8,540 candidate requests in
`evals_26_10.json` (122 tasks) against v2 using the named v9 package. All request
objects and their serialized JSON text matched exactly. No live API was called.
