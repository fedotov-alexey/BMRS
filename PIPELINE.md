# Running the BMRS pipeline

Run from the repository root in a Python 3.12 virtual environment. Install the checkout requirements and converter dependency:

```sh
python -m pip install -r requirements.txt 'pydantic>=2,<3'
```

For the offline smoke test alone, the smaller install is sufficient:

```sh
python -m pip install 'pydantic>=2,<3' 'typeguard>=4,<5' tqdm
```

## Test all handoffs

```sh
python tests/pipeline_smoke.py all --runner bmrs
```

The test runs the direct benchmark strategy on two temporary task folders. A callback supplies distinct answer text for each task. The real converter writes an ungraded evaluation, and the judge builds one request per answer. An in-memory HTTP stub returns a fixed UNKNOWN Choice response. The test checks the outgoing candidate text, saved grades, empty manual labels, and exported CSV rows against the original task and run identities. A mismatch exits with an error. This exercises the file formats without model weights, a GPU, credentials, or API calls.

## Run the stages separately

Run these lines in the same shell. Each stage consumes the file produced by the preceding command. The temporary directory retains all four outputs for inspection.

```sh
demo=$(mktemp -d)

# Benchmark runner with arbitrary answer text
python tests/pipeline_smoke.py model "$demo/raw.json" --runner bmrs --answer 'Left has triangles. Right has circles.'

# Raw benchmark JSON to ungraded evaluation
python -m bmrs.converter.model_to_evaluation "$demo/raw.json" "$demo/evaluation.json"

# Judge execution with a simulated response
python tests/pipeline_smoke.py judge "$demo/evaluation.json" "$demo/judged.json"

# Saved judgments to CSV
python -m bmrs.judge.export_judge_csv "$demo/judged.json" --output "$demo/rows.csv"
cat "$demo/rows.csv"
```

To inspect the real judge requests before supplying any response, run the native offline preparation command on the evaluation file.

```sh
python -m bmrs.judge.run_jev_eval "$demo/evaluation.json" --prepare-only "$demo/requests"
```

You can substitute your own raw benchmark JSON at the converter step. Its problem IDs must match task names in the judge registry once the converter appends `.png`. The example uses `bb_m_01` and `bb_m_02`.

## Run with your own images and answers

Run from the repository root with the full dependencies installed. Choose a fresh output directory for each experiment.

```sh
run=$(mktemp -d)
echo "$run"
```

### 1. Collect model answers

For the direct strategy, put each task collage at `/absolute/path/to/tasks/<task-id>/collage.png`. For example, the folder `bb_m_01` maps to the judge task `bb_m_01.png`. Save this as `my-config.json`, replacing the dataset path with your own.

```json
{
  "dataset": "/absolute/path/to/tasks",
  "model": "Qwen3-VL-32B-Instruct",
  "strategies": [
    {"strategy": "direct", "prompts": ["Describe the concept on each side."]}
  ]
}
```

The CLI selects model weights with `--model`. The config's `model` field labels the saved results. Run inference in an environment configured for the selected model with PyTorch, Transformers, Accelerate and Pillow.

```sh
python -m bmrs.answers_collection.run_bench --model qwen --config my-config.json \
  --checkpoint-dir "$run/checkpoints" --output "$run/raw.json"
```

### 2. Convert final model results

```sh
python -m bmrs.converter.model_to_evaluation "$run/raw.json" "$run/evaluation.json"
```

If you already have model results, start here and substitute their path for `"$run/raw.json"`. You can also pass a directory containing only final raw result JSON files. The converter requires a new output filename.

### 3. Judge answers

For existing benchmark tasks, use the bundled evidence. First validate the requests offline. Then run grading with `TYPESAFE_API_KEY` set in your environment.

```sh
python -m bmrs.judge.run_jev_eval "$run/evaluation.json" --dry-run
python -m bmrs.judge.run_jev_eval "$run/evaluation.json" --output "$run/judged.json"
```

For new tasks or changed ground truth, supply `--data-dir /path/to/my-eval-data` to **both** commands. Use `judge/eval_data/` as the schema template. The loader expects `tasks.json`, `reference_answers_126_en.json`, and `examples_en.json`, all covering the same task IDs including the `.png` suffix. For custom grading instructions, also pass `--prompts-dir /path/to/my-judge-prompts`, using `configs/judge_prompts/` as the template.

### 4. Export judgments

```sh
python -m bmrs.judge.export_judge_csv "$run/judged.json" --output "$run/rows.csv"
```
