"""Offline contract, execution, resume and export tests. Never call the API."""
import copy
import importlib.util
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import build_jev_request as builder
import run_jev_eval as runner
import export_judge_csv as exporter


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.registry, self.prompts = builder.load_sources()
        self.source = {'bb_m_01.png': {
            'one': {'left_answer': 'smooth coast', 'right_answer': 'jagged coast',
                    'evaluation': 'y', 'modelname': 'custom_model', 'strategy': 'direct'},
            'two': {'left_answer': 'LEFT: X; RIGHT: Y', 'right_answer': 'LEFT: X; RIGHT: Y',
                    'evaluation': None, 'modelname': 'custom_model', 'strategy': 'direct'}}}

    def test_v2_all_task_requests(self):
        parent = Path(os.environ.get('JUDGE_V2_ROOT', ROOT.parent / 'bongard-sripts/new_judge'))
        if not (parent / 'build_jev_request.py').exists():
            parent = ROOT.parent
        if not (parent / 'build_jev_request.py').exists():
            self.skipTest('v2 checkout not available; set JUDGE_V2_ROOT')
        spec = importlib.util.spec_from_file_location('v2_builder', parent / 'build_jev_request.py')
        v2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(v2)
        baseline = parent / 'experiment_inputs/merged_v9_old_examples'
        self.assertEqual(self.registry, builder.read_json(baseline / 'registry.json'))
        for task in self.registry['tasks']:
            for candidate in ['LEFT: A; RIGHT: B', {'left_answer': 'A', 'right_answer': None}]:
                actual = builder.build_request(task, candidate, self.registry, self.prompts)
                expected = v2.build_request(task, candidate, registry_path=baseline / 'registry.json',
                                            prompts_dir=baseline / 'prompts', model='jev-1.14.0')
                self.assertEqual(actual, expected, task)
                self.assertEqual(json.dumps(actual, ensure_ascii=False), json.dumps(expected, ensure_ascii=False))

    def test_prepare_and_execution_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            inp, out = tmp / 'answers.json', tmp / 'result.json'
            inp.write_text(json.dumps(self.source))
            command = [str(inp), '--output', str(out)]
            with patch.object(runner, 'call_jev', side_effect=AssertionError('Offline called API')):
                self.assertEqual(runner.main(command + ['--prepare-only', str(tmp / 'prepared')]), 0)
            self.assertFalse(out.exists())
            self.assertEqual(builder.read_json(tmp / 'prepared/registry.json'), self.registry)
            with patch.dict('os.environ', {'TYPESAFE_API_KEY': 'test-placeholder'}):
                with patch.object(runner, 'call_jev', return_value={'verdict': 'CORRECT',
                     'probabilities': {'CORRECT': .8, 'INCORRECT': .1, 'UNKNOWN': .1},
                     'confidence': .7, 'response': {}}) as api:
                    self.assertEqual(runner.main(command + ['--limit', '1']), 0)
                    self.assertEqual(api.call_count, 1)
                    self.assertEqual(runner.main(command + ['--resume', '--limit', '1']), 0)
                    self.assertEqual(api.call_count, 2)
                    self.assertEqual(runner.main(command + ['--resume']), 0)
                    self.assertEqual(api.call_count, 2)
                    data = builder.read_json(out)
                    for uid in self.source['bb_m_01.png']:
                        self.assertEqual(data['bb_m_01.png'][uid]['evaluation'], self.source['bb_m_01.png'][uid]['evaluation'])
                    # Source changes must invalidate the old result.
                    changed = copy.deepcopy(self.source)
                    changed['bb_m_01.png']['one']['left_answer'] = 'different coast'
                    inp.write_text(json.dumps(changed))
                    runner.main(command + ['--resume'])
                    self.assertEqual(api.call_count, 3)
            rows, counts = exporter.convert_rows(builder.read_json(out))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['model'], 'custom_model')
            self.assertEqual(counts['True'], 2)

    def test_prompt_change_invalidates_resume(self):
        args = runner.parse_args(['unused.json', '--resume'])
        _, jobs, _, _ = runner.prepare_jobs(self.source, {}, args, self.registry, self.prompts)
        previous = copy.deepcopy(self.source)
        for task, uid, payload, sha in jobs:
            previous[task][uid]['jev_evaluation'] = {'status': 'ok', 'verdict': 'CORRECT', 'request_sha256': sha}
        prompts = copy.deepcopy(self.prompts)
        prompts['general'] += '\nAdditional rule.'
        self.assertEqual(len(runner.prepare_jobs(self.source, previous, args, self.registry, prompts)[1]), 2)

    def test_markdown_directory_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom = Path(tmp) / 'prompts'
            shutil.copytree(builder.PROMPTS, custom)
            path = custom / 'general.md'
            path.write_text(path.read_text() + '\nA custom rule.\n')
            args = runner.parse_args(['unused.json', '--prompts-dir', str(custom)])
            registry, prompts = builder.load_sources(args.data_dir, args.prompts_dir)
            request = builder.build_request('bb_m_01.png', 'LEFT: A; RIGHT: B', registry, prompts)
            self.assertIn('A custom rule.', request['questions']['verdict']['instructions'])
            for label in builder.LABELS:
                criterion = custom / 'choice_criteria' / f'{label.lower()}.md'
                self.assertEqual(prompts['criteria'][label], criterion.read_text(encoding='utf-8').strip())
            (custom / 'choice_criteria' / 'unknown.md').unlink()
            with self.assertRaises(FileNotFoundError):
                builder.load_sources(args.data_dir, custom)

    def test_probabilities_and_unresolved_csv(self):
        response = {'answers': {'verdict': {'type': 'choice', 'choice': 'UNKNOWN',
                    'probabilities': {'CORRECT': .2, 'INCORRECT': .3, 'UNKNOWN': .5}}}}
        self.assertEqual(runner.extract_choice(response)['verdict'], 'UNKNOWN')
        response['answers']['verdict']['probabilities']['UNKNOWN'] = float('nan')
        with self.assertRaises(ValueError):
            runner.extract_choice(response)
        rows, _ = exporter.convert_rows(self.source)
        self.assertTrue(all(row['correctness'] == 'MISSING' for row in rows))

    def test_transport_retry_policy(self):
        payload = builder.build_request('bb_m_01.png', 'LEFT: A; RIGHT: B', self.registry, self.prompts)
        for status, expected_attempts in [(429, 3), (503, 3), (401, 1)]:
            with patch.object(runner, 'urlopen', side_effect=HTTPError('https://test.invalid', status, 'test', {}, None)) as http:
                with patch.object(runner.time, 'sleep'):
                    with self.assertRaises(RuntimeError):
                        runner.call_jev(payload, base_url='https://test.invalid', api_key='placeholder', retries=3, timeout=1)
            self.assertEqual(http.call_count, expected_attempts)

    def test_failed_calls_are_preserved_and_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp)/'input.json', Path(tmp)/'output.json'
            inp.write_text(json.dumps(self.source))
            command = [str(inp), '--output', str(out)]
            with patch.dict('os.environ', {'TYPESAFE_API_KEY': 'placeholder'}):
                with patch.object(runner, 'call_jev', side_effect=RuntimeError('failure')) as api:
                    self.assertEqual(runner.main(command), 1)
                    self.assertEqual(api.call_count, 2)
                    self.assertEqual(runner.main(command + ['--resume']), 1)
                    self.assertEqual(api.call_count, 4)
            rows, counts = exporter.convert_rows(builder.read_json(out))
            self.assertEqual(counts['ERROR'], 2)
            self.assertEqual(builder.read_json(inp), self.source)


if __name__ == '__main__':
    unittest.main()
