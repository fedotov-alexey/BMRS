#!/usr/bin/env python3
"""JEV Choice execution and offline preparation; no statistics or label editing."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import copy
import fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
if __package__:
    from .build_jev_request import DATA, PROMPTS, LABELS, registry_path, read_json, load_sources, build_candidate, build_request
else:
    from build_jev_request import DATA, PROMPTS, LABELS, registry_path, read_json, load_sources, build_candidate, build_request

def fingerprint(payload: dict, base_url: str) -> str:
    encoded = json.dumps([base_url.rstrip('/'), payload], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def extract_choice(response: dict) -> dict:
    answer = response['answers']['verdict']
    verdict = answer['choice']
    probabilities = answer['probabilities']
    if answer.get('type') != 'choice' or verdict not in LABELS or set(probabilities) != LABELS:
        raise ValueError('API returned an invalid Choice verdict or probability labels')
    for value in probabilities.values():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('API returned invalid Choice probabilities')
    if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=0.01):
        raise ValueError('Choice probabilities do not sum to 1')
    return {'verdict': verdict, 'probabilities': probabilities,
            'confidence': answer.get('confidence')}


def call_jev(payload: dict, *, base_url: str, api_key: str, retries: int, timeout: float, event_callback=None) -> dict:
    endpoint = '/v1/systemone'
    request = Request(base_url.rstrip('/') + endpoint,
                      data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                      headers={'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'},
                      method='POST')
    for attempt in range(retries):
        started = time.monotonic()
        if event_callback:
            event_callback({'event': 'api_attempt_started', 'attempt': attempt + 1})
        try:
            with urlopen(request, timeout=timeout) as result:
                response = json.load(result)
            parsed = extract_choice(response)
            result = {**parsed, 'response': response}
            if event_callback:
                event_callback({'event': 'api_attempt_succeeded', 'attempt': attempt + 1,
                                'elapsed_seconds': time.monotonic() - started, 'usage': response.get('usage')})
            return result
        except HTTPError as exc:
            if event_callback:
                event_callback({'event': 'api_attempt_failed', 'attempt': attempt + 1, 'http_status': exc.code})
            # Do not persist response bodies, which may echo credentials or inputs.
            if exc.code not in {408, 429} and not 500 <= exc.code < 600:
                raise RuntimeError(f'API HTTP {exc.code}: {exc.reason}') from None
            if attempt + 1 == retries:
                raise RuntimeError(f'API HTTP {exc.code} after {retries} attempts') from None
        except (URLError, TimeoutError):
            if event_callback:
                event_callback({'event': 'api_attempt_failed', 'attempt': attempt + 1, 'error_type': 'connection'})
            if attempt + 1 == retries:
                raise RuntimeError(f'API connection failed after {retries} attempts') from None
        time.sleep(min(30, 1.5 * 2 ** attempt) * random.uniform(0.85, 1.15))
    raise AssertionError('unreachable')


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Different experiments may update the shared index concurrently.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix=path.name + '.', suffix='.tmp', delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def progress_timing(completed: int, total: int, elapsed: float) -> str:
    """Wall-clock throughput of this execution, including retries and errors."""
    if completed <= 0 or elapsed <= 0:
        return 'speed: N/A | ETA: estimating'
    rate = completed / elapsed
    remaining = math.ceil(max(0, total - completed) / rate)
    hours, remainder = divmod(remaining, 3600)
    minutes, seconds = divmod(remainder, 60)
    return (f'speed: {rate * 60:.2f} completed/min | '
            f'ETA ~{hours:02d}:{minutes:02d}:{seconds:02d}')


def prepare_jobs(source, previous, args, registry, prompts):
    results = copy.deepcopy(source)
    jobs, requests, hashes = [], {}, {}
    if set(args.task) - set(source):
        raise ValueError('Unknown task filter')
    for task, records in results.items():
        if not isinstance(records, dict):
            raise ValueError(f'{task}: expected answer objects')
        for uid, record in records.items():
            if not isinstance(record, dict):
                raise ValueError(f'{task}/{uid}: expected an answer object')
            old_record = previous.get(task, {}).get(uid, {})
            if args.resume and {k:v for k,v in record.items() if k != 'jev_evaluation'} == {
                    k:v for k,v in old_record.items() if k != 'jev_evaluation'}:
                if 'jev_evaluation' in old_record:
                    record['jev_evaluation'] = old_record['jev_evaluation']
            if args.task and task not in args.task:
                continue
            if args.strategy and record.get('strategy') not in args.strategy:
                continue
            payload = build_request(task, build_candidate(record), registry, prompts, args.model)
            sha = fingerprint(payload, args.base_url)
            requests.setdefault(task, {})[uid] = payload
            hashes.setdefault(task, {})[uid] = sha
            old = old_record.get('jev_evaluation', {})
            if not args.overwrite and old.get('status') == 'ok' and old.get('request_sha256') == sha and old.get('verdict') in LABELS:
                record['jev_evaluation'] = old
            else:
                jobs.append((task, uid, payload, sha))
    return results, jobs if args.limit is None else jobs[:args.limit], requests, hashes


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--task-registry', type=Path, help='Task metadata JSON (default: configs/judge_task_registry.json, or tasks.json in an explicit --data-dir)')
    p.add_argument('--data-dir', type=Path, help='Use local references and examples; default downloads Hugging Face evidence to configs/judge_evidence/')
    p.add_argument('--prompts-dir', type=Path, help='Local Markdown prompt tree. By default fetch from Hugging Face and save in configs/judge_prompts/')
    p.add_argument('--output', type=Path)
    p.add_argument('--model', default='jev-1.14.0')
    p.add_argument('--base-url', default='https://api.typesafe.ai')
    p.add_argument('--api-key-env', default='TYPESAFE_API_KEY')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--retries', type=int, default=3)
    p.add_argument('--timeout', type=float, default=120)
    p.add_argument('--checkpoint-every', type=int, default=10)
    p.add_argument('--limit', type=int)
    p.add_argument('--task', action='append', default=[])
    p.add_argument('--strategy', action='append', default=[])
    p.add_argument('--resume', action='store_true')
    p.add_argument('--overwrite', action='store_true')
    offline = p.add_mutually_exclusive_group()
    offline.add_argument('--dry-run', action='store_true', help='Validate selected inputs and print one request without calling the grading API')
    offline.add_argument('--prepare-only', type=Path, metavar='DIRECTORY', help='Export registry, inputs, requests and hashes; no API')
    a = p.parse_args(argv)
    a.output = a.output or a.input.with_name(a.input.stem + '_jev.json')
    for name in ('workers', 'retries', 'timeout', 'checkpoint_every', 'limit'):
        v = getattr(a, name)
        if v is not None and (not math.isfinite(v) or v <= 0):
            p.error(f'{name} must be positive')
    if a.output.resolve() == a.input.resolve():
        p.error('Input and output paths must differ')
    if a.output.exists() and not (a.resume or a.dry_run or a.prepare_only):
        p.error('Output exists; use --resume or a different output')
    if not a.base_url.startswith(('https://', 'http://')):
        p.error('Base URL must use HTTP(S)')
    return a


def write_bundle(directory, source, registry, prompts, requests, hashes, args):
    """Exclusive directory creation keeps previous preparations immutable."""
    directory.mkdir(parents=True, exist_ok=False)
    artifacts = {'input.json': source, 'registry.json': registry, 'prompts.json': prompts,
                 'requests.json': requests, 'request_hashes.json': hashes}
    for name, value in artifacts.items():
        atomic_write_json(directory / name, value)
    manifest = {'model': args.model, 'base_url': args.base_url,
                'input_path': str(args.input.resolve()), 'data_dir': str((args.data_dir or DATA).resolve()),
                'task_registry': str(registry_path(args.data_dir, args.task_registry).resolve()),
                'evidence_source': 'nikos74/BMRS:test' if args.data_dir is None else 'local',
                'prompts_dir': str((args.prompts_dir or PROMPTS).resolve()),
                'filters': {'task': args.task, 'strategy': args.strategy},
                'scope': 'All selected answers, including completed and outside --limit',
                'execution': {'workers': args.workers, 'retries': args.retries,
                              'timeout': args.timeout, 'limit': args.limit},
                'sha256': {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in artifacts}}
    atomic_write_json(directory / 'manifest.json', manifest)


def execute(args):
    source = read_json(args.input)
    previous = read_json(args.output) if args.resume and args.output.exists() else source
    if not isinstance(source, dict) or not isinstance(previous, dict):
        raise ValueError('Input and resume files must be JSON objects')
    if args.dry_run:
        print('Preparing preview using saved evidence and prompts when available.', file=sys.stderr, flush=True)
    registry, prompts = load_sources(args.data_dir, args.prompts_dir, args.task_registry, prefer_saved=args.dry_run)
    results, jobs, requests, hashes = prepare_jobs(source, previous, args, registry, prompts)
    print(f'Pending API calls: {len(jobs)}; output: {args.output}', file=sys.stderr)
    if args.prepare_only:
        write_bundle(args.prepare_only, source, registry, prompts, requests, hashes, args)
        print(f'Prepared {args.prepare_only}; no API calls')
        return 0
    if args.dry_run:
        if jobs:
            print(json.dumps(jobs[0][2], ensure_ascii=False, indent=2))
        return 0
    key = os.environ.get(args.api_key_env)
    if jobs and not key:
        raise ValueError(f'Set {args.api_key_env}')
    # Save the exact inputs before execution; each resume gets its own snapshot.
    runs = args.output.parent / (args.output.stem + '_runs')
    runs.mkdir(parents=True, exist_ok=True)
    import uuid
    bundle = runs / (time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_' + uuid.uuid4().hex[:8])
    write_bundle(bundle, source, registry, prompts, requests, hashes, args)

    def worker(job):
        task, uid, payload, sha = job
        info = {'judge_model': args.model, 'judge_base_url': args.base_url,
                'request_sha256': sha, 'task_type': registry['tasks'][task]['dimension'],
                'judge_mode': 'jev'}
        try:
            result = call_jev(payload, base_url=args.base_url, api_key=key,
                              retries=args.retries, timeout=args.timeout)
            return task, uid, {**info, 'status': 'ok', **result}
        except Exception as exc:
            return task, uid, {**info, 'status': 'error', 'error': str(exc)}

    errors, completed = 0, 0
    started = time.monotonic()
    status = 'interrupted'
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(worker, job) for job in jobs]
            for future in as_completed(futures):
                task, uid, evaluation = future.result()
                results[task][uid]['jev_evaluation'] = evaluation
                completed += 1
                errors += evaluation['status'] == 'error'
                print(f'[{completed}/{len(jobs)}] {task}/{uid}: {evaluation.get("verdict", "ERROR")} | '
                      + progress_timing(completed, len(jobs), time.monotonic() - started), file=sys.stderr)
                if completed % args.checkpoint_every == 0:
                    atomic_write_json(args.output, results)
        status = 'complete_with_errors' if errors else 'complete'
    finally:
        atomic_write_json(args.output, results)
        atomic_write_json(bundle / 'execution.json', {'status': status, 'completed': completed, 'errors': errors})
    return 1 if errors else 0


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run or args.prepare_only:
        return execute(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # The lock file persists; the OS releases its lock when the process exits.
    with Path(str(args.output) + '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('This output is already in use') from None
        if args.output.exists() and not args.resume:
            raise ValueError('Output exists; use --resume')
        return execute(args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(2)
