"""Exercise the Bongard pipeline offline. See PIPELINE.md for stage examples."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TASKS = ("bb_m_01", "bb_m_02")
MODEL = "smoke-model"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_stage(output, answer, runner="bmrs"):
    from bmrs.answers_collection.benchmark import BenchmarkConfig, BMRS as Benchmark

    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory() as tmp:
        dataset = Path(tmp) / "tasks"
        for task in TASKS:
            folder = dataset / task
            folder.mkdir(parents=True)
            (folder / "collage.png").touch()  # Only the path reaches the fake model.
        config = Path(tmp) / "config.json"
        config.write_text(json.dumps({
            "model": MODEL, "dataset": str(dataset),
            "strategies": [{"strategy": "direct", "prompts": ["Describe both sides."]}],
        }))
        bench = Benchmark(BenchmarkConfig.load(str(config)))
        result = bench.run(lambda prompt, image: f"{answer} ({image.parent.name})", lambda: None)
        result.save_as_json(output)


def judge_stage(source, output):
    from bmrs.judge import run_jev_eval as judge

    states = []

    def offline_response(request, timeout):
        states.append(json.loads(request.data)["state"])
        choice = {"type": "choice", "choice": "UNKNOWN", "confidence": 1,
                  "probabilities": {"CORRECT": 0, "INCORRECT": 0, "UNKNOWN": 1}}
        return io.BytesIO(json.dumps({"answers": {"verdict": choice}}).encode())

    with patch.object(judge, "urlopen", side_effect=offline_response), patch.dict(
        os.environ, {"SMOKE_TEST_KEY": "offline"}
    ):
        code = judge.main([str(source), "--output", str(output), "--workers", "1",
                           "--base-url", "https://offline.invalid", "--api-key-env", "SMOKE_TEST_KEY"])
    if code:
        raise SystemExit(code)
    return states


def run_pipeline(folder, answer, runner="bmrs"):
    raw, evaluation, judged, table = [folder / name for name in
                                      ("raw.json", "evaluation.json", "judged.json", "rows.csv")]
    model_stage(raw, answer, runner)
    subprocess.run([sys.executable, "-m", "bmrs.converter.model_to_evaluation", raw, evaluation], check=True, cwd=ROOT)
    states = judge_stage(evaluation, judged)
    subprocess.run([sys.executable, "-m", "bmrs.judge.export_judge_csv", judged, "--output", table], check=True, cwd=ROOT)

    check = TestCase()
    uid = read(raw)["end_time"] + MODEL + ", direct"
    entries, grades = read(evaluation), read(judged)
    expected = {task + ".png": f"{answer} ({task})" for task in TASKS}
    check.assertEqual(set(entries), set(expected))
    check.assertEqual(set(grades), set(expected))
    check.assertCountEqual([(s["task_id"], s["candidate_answer"]) for s in states], expected.items())
    for task, candidate in expected.items():
        check.assertEqual(set(entries[task]), {uid})
        row = entries[task][uid]
        check.assertEqual((row["left_answer"], row["right_answer"], row["evaluation"]), (candidate, candidate, ""))
        check.assertEqual(grades[task][uid]["evaluation"], "")
        check.assertEqual(grades[task][uid]["jev_evaluation"]["verdict"], "UNKNOWN")
    with table.open(encoding="utf-8-sig", newline="") as stream:
        check.assertCountEqual([(r["task"], r["run"], r["model"], r["strategy"], r["correctness"])
                                for r in csv.DictReader(stream)],
                               [(task, uid, MODEL, "direct", "UNKNOWN") for task in TASKS])
    print("PASS: two model answers survived conversion, request construction, judgment storage and CSV export.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    full = stages.add_parser("all")
    model = stages.add_parser("model")
    model.add_argument("output", type=Path)
    for command in (full, model):
        command.add_argument("--runner", choices=("bmrs",), default="bmrs")
        command.add_argument("--answer", default="Left has circles. Right has squares.")
    judge = stages.add_parser("judge")
    judge.add_argument("input", type=Path)
    judge.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "all":
        with TemporaryDirectory() as tmp:
            run_pipeline(Path(tmp), args.answer, args.runner)
    elif args.stage == "model":
        model_stage(args.output, args.answer, args.runner)
    else:
        judge_stage(args.input, args.output)
