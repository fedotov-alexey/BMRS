"""Load JSON evidence and Markdown prompts; build v9-compatible JEV requests."""
import copy
import json
import fcntl
import os
import ssl
import sys
import time
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
DATA = CONFIGS / 'judge_evidence'
PROMPTS = CONFIGS / 'judge_prompts'
TASK_REGISTRY = CONFIGS / 'judge_task_registry.json'
LABELS = {'CORRECT', 'INCORRECT', 'UNKNOWN'}
DIMENSIONS = {'presence', 'semantic', 'shape', 'spatial', 'number', 'size', 'same'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fetch_hub_file(url):
    for attempt in range(3):
        print(f"Downloading {url} (attempt {attempt + 1}/3)", file=sys.stderr, flush=True)
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code not in {408, 429} and not 500 <= exc.code < 600:
                raise
            failure = exc
        except (URLError, TimeoutError, ConnectionError, ssl.SSLEOFError, IncompleteRead) as exc:
            if isinstance(getattr(exc, 'reason', None), ssl.SSLCertVerificationError):
                raise
            failure = exc
        if attempt == 2:
            raise OSError(
                f'Hugging Face download failed after 3 attempts ({url}): {failure}. '
                'To use saved files, pass --data-dir configs/judge_evidence '
                '--prompts-dir configs/judge_prompts'
            ) from failure
        time.sleep(2 ** attempt)


def download_default_prompts():
    """Fetch one Hub revision, validate the complete tree, then publish its files."""
    repo = 'nikos74/BMRS'
    revision = json.loads(fetch_hub_file(f'https://huggingface.co/api/datasets/{repo}/revision/main'))['sha']
    base = f'https://huggingface.co/datasets/{repo}/resolve/{revision}/LLM-as-a-Judge'
    paths = ['general.md', 'logical/a_b.md', 'logical/a_not_a.md',
             *(f'classes/{key}.md' for key in sorted(DIMENSIONS)),
             *(f'choice_criteria/{label.lower()}.md' for label in sorted(LABELS))]
    PROMPTS.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PROMPTS.parent) as tmp:
        staged = Path(tmp)
        for name in paths:
            content = fetch_hub_file(f'{base}/{name}')
            if not content.decode('utf-8').strip():
                raise ValueError(f'Empty Hugging Face judge prompt: {name}')
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        prompts = read_prompts(staged)
        PROMPTS.mkdir(exist_ok=True)
        directory = os.open(PROMPTS, os.O_RDONLY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            for name in paths:
                target = PROMPTS / name
                target.parent.mkdir(parents=True, exist_ok=True)
                (staged / name).replace(target)
        finally:
            os.close(directory)
    return prompts


def answer_pair(text):
    if not isinstance(text, str) or text.count('|') != 1:
        raise ValueError(f'Expected a left | right answer from Hugging Face, got {text!r}')
    left, right = (part.strip() for part in text.split('|'))
    if not left or not right:
        raise ValueError(f'Incomplete Hugging Face answer: {text!r}')
    return {'left_answer': left, 'right_answer': right}


def download_evidence(task_ids):
    """Read the published test split without downloading its images."""
    endpoint = 'https://datasets-server.huggingface.co/rows?dataset=nikos74%2FBMRS&config=default&split=test'
    references, examples = {}, {}
    offset = 0
    total = None
    while total is None or offset < total:
        page = json.loads(fetch_hub_file(f'{endpoint}&offset={offset}&length=20'))
        if page['partial'] or not page['rows'] or (total is not None and total != page['num_rows_total']):
            raise ValueError(f'Incomplete or changing Hugging Face test split at row {offset}')
        total = page['num_rows_total']
        for item in page['rows']:
            row = item['row']
            key = row['task_id'] + '.png'
            fields = ('reference_answer', 'correct_examples', 'incorrect_examples')
            if item['row_idx'] != offset or key in references or set(fields).intersection(item['truncated_cells']):
                raise ValueError(f'Duplicate, out-of-order or truncated Hugging Face row: {key}')
            references[key] = answer_pair(row['reference_answer'])
            examples[key] = {}
            for field in fields[1:]:
                if not isinstance(row[field], list):
                    raise ValueError(f'Expected a list in {key}/{field}')
                examples[key][field] = [answer_pair(text) for text in row[field]]
            offset += 1
    if missing := set(task_ids) - references.keys():
        raise ValueError(f'Hugging Face is missing evidence for: {", ".join(sorted(missing))}')
    DATA.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DATA) as tmp:
        staged = Path(tmp)
        for name, records in [('reference_answers_126_en.json', references), ('examples_en.json', examples)]:
            (staged / name).write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        directory = os.open(DATA, os.O_RDONLY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            for path in staged.iterdir():
                path.replace(DATA / path.name)
        finally:
            os.close(directory)
    return references, examples


def registry_path(data_dir=None, task_registry=None):
    if task_registry is not None:
        return Path(task_registry)
    if data_dir is not None:
        legacy = Path(data_dir) / 'tasks.json'
        if legacy.is_file():
            return legacy
    return TASK_REGISTRY


def load_sources(data_dir=None, prompts_dir=None, task_registry=None, *, prefer_saved=False):
    """Join local task metadata with published or explicitly supplied evidence."""
    root = DATA if data_dir is None else Path(data_dir)
    registry = read_json(registry_path(data_dir, task_registry))
    use_saved_evidence = prefer_saved and all(
        (root / name).is_file() for name in ('reference_answers_126_en.json', 'examples_en.json')
    )
    if data_dir is None and not use_saved_evidence:
        references, examples = download_evidence(registry['tasks'])
    else:
        references = read_json(root / 'reference_answers_126_en.json')
        examples = read_json(root / 'examples_en.json')
        if missing := set(registry['tasks']) - (references.keys() & examples.keys()):
            raise ValueError(f'Missing local evidence for: {", ".join(sorted(missing))}')
    for key, task in registry['tasks'].items():
        if task['logical_type'] not in {'A_B', 'A_NOT_A'} or task['dimension'] not in DIMENSIONS:
            raise ValueError(f'Invalid task metadata: {key}')
        task['reference'] = references[key]
        task['correct_examples'] = examples[key]['correct_examples']
        task['incorrect_examples'] = examples[key]['incorrect_examples']
    if prompts_dir is not None:
        prompts = read_prompts(prompts_dir)
    elif prefer_saved:
        try:
            prompts = read_prompts(PROMPTS)
        except FileNotFoundError:
            prompts = download_default_prompts()
    else:
        prompts = download_default_prompts()
    for task in registry['tasks'].values():
        for value in (prompts['general'], prompts['logical'][task['logical_type']]['prompt'],
                      prompts['dimension'][task['dimension']]['prompt']):
            if not isinstance(value, str) or not value.strip():
                raise ValueError('Prompt text must be a nonempty string')
    return registry, prompts


def read_prompts(prompts_dir):
    prompts_dir = Path(prompts_dir)
    prompts = {
        'general': (prompts_dir / 'general.md').read_text(encoding='utf-8'),
        'logical': {key: {'prompt': (prompts_dir / 'logical' / filename).read_text(encoding='utf-8')}
                    for key, filename in {'A_B': 'a_b.md', 'A_NOT_A': 'a_not_a.md'}.items()},
        'dimension': {key: {'prompt': (prompts_dir / 'classes' / f'{key}.md').read_text(encoding='utf-8')}
                      for key in sorted(DIMENSIONS)},
        'criteria': {label: (prompts_dir / 'choice_criteria' / f'{label.lower()}.md').read_text(encoding='utf-8').strip()
                     for label in sorted(LABELS)},
    }
    if set(prompts['criteria']) != LABELS or any(not isinstance(v, str) or not v.strip() for v in prompts['criteria'].values()):
        raise ValueError('Choice criteria must explicitly define all three verdicts')
    return prompts


def build_candidate(record):
    left, right = record.get('left_answer'), record.get('right_answer')
    if isinstance(left, str) and isinstance(right, str) and left.strip() == right.strip() and left.strip():
        return left
    return {'left_answer': left, 'right_answer': right}


def build_request(task_id, candidate, registry, prompts, model='jev-1.14.0'):
    task = registry['tasks'][task_id]
    if isinstance(candidate, str):
        if not candidate.strip():
            raise ValueError('Candidate text cannot be empty')
    elif isinstance(candidate, dict):
        left = candidate.get('left_answer', candidate.get('left'))
        right = candidate.get('right_answer', candidate.get('right'))
        if left is None and right is None:
            raise ValueError('Candidate must contain left/right answers')
        if any(v is not None and not isinstance(v, str) for v in (left, right)):
            raise TypeError('Candidate sides must be text or null')
        candidate = {'left_answer': left, 'right_answer': right}
    else:
        raise TypeError('Candidate must be text or a left/right object')
    positives, negatives = [], []
    for alternative in task.get('verified_alternatives', []):
        if alternative.get('verified') is not True:
            continue
        verdict = str(alternative.get('verdict', '')).upper()
        if verdict not in {'CORRECT', 'INCORRECT'}:
            raise ValueError('Verified alternative requires a binary verdict')
        (positives if verdict == 'CORRECT' else negatives).append(alternative)
    sections = [('GENERAL', prompts['general']),
                ('LOGICAL TYPE', prompts['logical'][task['logical_type']]['prompt']),
                ('TASK DIMENSION', prompts['dimension'][task['dimension']]['prompt'])]
    return copy.deepcopy({
        'model': model,
        'state': {'task_id': task_id, 'logical_type': task['logical_type'],
                  'task_dimension': task['dimension'], 'reference': task['reference'],
                  'correct_examples': task.get('correct_examples', []),
                  'incorrect_examples': task.get('incorrect_examples', []),
                  'verified_correct_alternatives': positives,
                  'verified_incorrect_alternatives': negatives, 'candidate_answer': candidate},
        'questions': {'verdict': {'type': 'choice',
                      'instructions': '\n\n'.join(f'[{name}]\n{text.strip()}' for name, text in sections),
                      'criteria': prompts['criteria']}}})
