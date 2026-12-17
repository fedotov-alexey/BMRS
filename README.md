# BMRS: Bongard-Maximov problems for Remote Sensing.

[![Python](https://img.shields.io/badge/python-3.12%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/iitpvisionlab/BMRS/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/paper-preprints.org-orange)](https://www.preprints.org/manuscript/202606.1484)
[![Dataset](https://img.shields.io/badge/dataset-Hugging%20Face-yellow)](https://huggingface.co/datasets/nikos74/BMRS)

Official code for the BMRS benchmark paper.

## Table of contents

- [Installation](#installation)
- [Benchmark structure](#benchmark-structure)
- [Generating answers](#generating-answers)
  - [Asking model](#asking-model)
  - [Configuration and strategies](#configuration-and-strategies)
  - [Saving the results](#saving-the-results)
- [Answers evaluation](#answers-evaluation)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License](#license)

## Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/iitpvisionlab/BMRS.git
cd BMRS
pip install -r requirements.txt
```
## Benchmark structure
The benchmark has two stages: generating model answers and evaluating those answers. At the moment, this repository provides the code for the first stage only — inferencing model on our dataset and collecting model outputs.

## Generating answers

An example run is shown in `bmrs/answers_collection/demo.py`. You can run demo using:
```bash
python3 -m bmrs.answers_collection.demo
```


To use BMRS with you model, you need to build a benchmark config and provide two functions:

- `ask_model`: sends one prompt and one or more images to the model and returns the answer.

- `reload_context`: resets the model context between different problem classes so that each class is processed independently.

Communication with model and benchmark config are explained below. 
After you've defined them you can run inference on dataset and save results:

```python
from bmrs.answers_collection.benchmark import BenchmarkConfig, BenchmarkResult, BMRS
from bmrs.definitions import CONFIG_DIR, RESULTS_DIR

config = BenchmarkConfig.load(CONFIG_DIR / "your_config.json")
benchmark = BMRS(config)

results = benchmark.run(
    ask_model=ask_model,
    reload_context=reload_model,
    checkpoint_dir=RESULTS_DIR / "checkpoints",
)
results.save_as_json(RESULTS_DIR / "results.json")
```

The benchmark will:
- load the dataset directory,
- iterate over each problem folder,
- run the selected strategy for each problem,
- collect answers and skipped items,
- return a `BenchmarkResult`,
- save answers.

### Asking model

BMRS supports two model modes: single_image and multi_image. Some strategies work in both modes, while others are only available for multi-image models. For strategies that are shared between both modes, the results are the same regardless of which interface you use.

1. Single-image model

If your model only accepts one image at a time, you can use it with benchmark.run(...). In this case, your ask_model function should take a prompt and a single image, then return the model output:

```python
def ask_model(prompt: str, image: Path) -> str:
    ...
```

2. Multi-image model

If your model accepts a list of images, you can use it with benchmark.run_multiimage(...). In this case, your ask_model function should take a prompt and a list of images, then return the model output:

```python
def ask_model(prompt: str, images: List[Path]) -> str:
    ...
```

Multi-image models can use additional strategies that rely on comparing several images at once.

### Configuration and strategies

The benchmark is configured through a JSON file loaded with `BenchmarkConfig.load(...)`. Sample config can be found at `configs/sample_config.json`.

The config defines:
- which strategies to run,
- which prompts to use,
- where dataset is stored,
- how to name your model in results files.

To reproduce our results or to compare your model your model with others you can use our config at `configs/bmrs_config.json`.

Also you can create your own config. The expected structure is:
```json
{
    "dataset": "path to your dataset",
    "model": "model name to save results, does not affect anything else",
    "strategies": [
        {
            "strategy": "strategy name",
            "prompts": [
                "prompt for the model"
            ]
        }, 
        {
            "strategy": "one more strategy",
            "prompts": [
                "prompt for the model"
            ]
        }
    ]
}
```

Some ot the strategies can be used both for single-image and multi-image modes. For contrastive strategies there are also available multi-image versions, which send to the model two separate images instead of collage. For the compatibility with different modes check `Mode` column in the table below.

Each strategy require specific number of prompts. You can check this number using `PROMPTS_PER_STRATEGY` dictionary and `StrategyName` class:
```python
from bmrs.answers_collection.startegies import PROMPTS_PER_STRATEGY, StrategyName

PROMPTS_PER_STRATEGY[StrategyName.DIRECT]
```
For strategies explanation see section 3.3 of the original paper. For prompts explanation see `sample_config.json`.

You can use a subset of strategies listed in a config for benchmark run. In this case, specify them in `benchmark.run` or `benchmark.run_multiimage` using `StrategyName` class:
```python
from bmrs.answers_collection.strategies import StrategyName

results = benchmark.run(
    ask_model,
    reload_model,
    checkpoint_dir=RESULTS_DIR / "checkpoints",
    strategies=[
        StrategyName.CONTRASTIVE_ITERATIVE,
        StrategyName.CONTRASTIVE_DIRECT,
        ...
    ],
) 
```

List of available strategies:
| Strategy | Name in config | Usage in the code | Required number of prompts | Mode |
|---|---|---|---:|---|
| Direct | `direct` | `StrategyName.DIRECT` | 1 | both |
| Descriptive direct | `descriptive-direct` | `StrategyName.DESCRIPTIVE_DIRECT` | 2 | both |
| Descriptive iterative | `descriptive-iterative` | `StrategyName.DESCRIPTIVE_ITERATIVE` | 4 | both |
| Contrastive direct | `contrastive-direct` | `StrategyName.CONTRASTIVE_DIRECT` | 2 | both |
| Contrastive direct multiimage | `contrastive-direct-multiimage` | `StrategyName.CONTRASTIVE_DIRECT_MULTIIMAGE` | 2 | multi image |
| Contrastive iterative | `contrastive-iterative` | `StrategyName.CONTRASTIVE_ITERATIVE` | 3 | both |
| Contrastive iterative multiimage | `contrastive-iterative-multiimage` | `StrategyName.CONTRASTIVE_ITERATIVE_MULTIIMAGE` | 3 | multi image |


### Saving the results

You can save and reload benchmark outputs:

```python
results.save_as_json("results.json")

results_from_json = BenchmarkResult.load_from_json_file("results.json")
results_from_json.print_stats()
```

A saved result contains:
- strategy name,
- prompts used,
- answers,
- skipped problems.

## Converting answers for evaluation

Run the converter on the final JSON saved by the benchmark. Choose a new output filename.

```sh
python -m bmrs.converter.model_to_evaluation generated-answers.json ungraded-answers.json
```

To combine several runs, pass a directory of final result JSON files as the first argument. The converter reads them in sorted path order. Add `--recursive` to include subdirectories.

The output groups entries first by task image (for example, `bb_m_01.png`), then by a user ID built from the run end time, model name, and strategy. If the same pair occurs twice, the first answer wins. Each entry copies the model’s full answer into both `left_answer` and `right_answer`, sets `time` to zero, and leaves `evaluation` empty.

## Judging answers

By default, the judge is configured to use jev-1.14.0 with choise mode (https://typesafe.ai/)
API key should be configured in console as TYPESAFE_API_KEY
The judge matches each task image to its reference evidence and examples, then asks for a choice among `CORRECT`, `INCORRECT`, and `UNKNOWN`. Preview a request before running live grading.
```sh
python -m bmrs.judge.run_jev_eval ungraded-answers.json --dry-run
```

The judge reads task metadata from `configs/judge_task_registry.json`. It saves reference answers and correct and incorrect examples from the `nikos74/BMRS` test split in `configs/judge_evidence/`. The 13 Markdown grading prompts go in `configs/judge_prompts/`.

| Mode | Default behavior |
|---|---|
| `--dry-run` | Reuses saved evidence and prompts, downloads either set if missing, and prints the first pending request. |
| `--prepare-only DIRECTORY` | Refreshes evidence and prompts from Hugging Face and writes a request bundle for inspection. |
| Live grading | Refreshes evidence and prompts from Hugging Face and sends pending requests to the grading API. |

Downloads print the URL and attempt number. The judge tries up to three times for a transient connection error. To preview entirely offline, supply both local directories explicitly.

```sh
python -m bmrs.judge.run_jev_eval ungraded-answers.json --dry-run \
  --data-dir configs/judge_evidence --prompts-dir configs/judge_prompts
```

For custom tasks, pass `--task-registry PATH` for metadata and `--data-dir PATH` for `reference_answers_126_en.json` and `examples_en.json`. Each registered task needs entries in both files under its full ID, including the `.png` suffix. An existing `tasks.json` inside an explicit `--data-dir` also works when `--task-registry` is omitted. For custom grading instructions, pass `--prompts-dir PATH` pointing to a copy of the [judge prompt tree](configs/judge_prompts). Use the same overrides for preview and live grading.

With `TYPESAFE_API_KEY` set in your environment, grade the answers and export the results.

```sh
python -m bmrs.judge.run_jev_eval ungraded-answers.json --output judged-answers.json
python -m bmrs.judge.export_judge_csv judged-answers.json --output judged-answers.csv
```

Each successfully judged entry stores the verdict and class probabilities under `jev_evaluation`. The separate `evaluation` field holds the manual label.

### Resuming and limiting grading

To grade in batches, start with a new output file. This command processes up to 100 pending answers.

```sh
python -m bmrs.judge.run_jev_eval ungraded-answers.json --output batch-results.json --limit 100
```

Repeat the following command for each subsequent batch. The judge reuses successful judgments with matching request hashes and retries failed requests.

```sh
python -m bmrs.judge.run_jev_eval ungraded-answers.json --output batch-results.json --resume --limit 100
```

To finish all pending answers or continue an interrupted run, use the same input and output paths with `--resume`.

```sh
python -m bmrs.judge.run_jev_eval ungraded-answers.json --output batch-results.json --resume
```

Add `--overwrite` to a resume command to grade selected answers again, including previously successful ones.

## Troubleshooting

- Make sure your dataset path in config points to a valid dataset folder.

- Make sure each strategy is given the correct number of prompts.

- Make sure the benchmark is called with the correct single-image or multi-image function.

- If a problem is skipped, check the dataset folder structure and your strategy logic.

## Citation

If you use BMRS in your research, please cite the paper linked above.

```bibtex
@article{202606.1484,
    doi = {10.20944/preprints202606.1484.v1},
    url = {https://doi.org/10.20944/preprints202606.1484.v1},
    year = 2026,
    month = {June},
    publisher = {Preprints},
    author = {Nikita Firsov and Olga Terekhova and Nikita Odinets and Alexey Fedotov and Artem Muzyka and Anna Ukhanaeva and Anastasia Sarycheva and Sergei Gladilin and Dmitry Sidorchuk},
    title = {BMRS: Bongard–Maximov Problems for Remote Sensing},
    journal = {Preprints}
}
```

## License

This project is licensed under the MIT License.
