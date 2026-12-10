"""Load JSON evidence and Markdown prompts; build v9-compatible JEV requests."""
import copy
import json
import fcntl
import os
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'eval_data'
PROMPTS = Path(__file__).resolve().parents[1] / 'configs' / 'judge_prompts'
LABELS = {'CORRECT', 'INCORRECT', 'UNKNOWN'}
DIMENSIONS = {'presence', 'semantic', 'shape', 'spatial', 'number', 'size', 'same'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def download_default_prompts():
    """Fetch one Hub revision, validate the complete tree, then publish its files."""
    repo = 'nikos74/BMRS'
    with urlopen(f'https://huggingface.co/api/datasets/{repo}/revision/main', timeout=30) as response:
        revision = json.load(response)['sha']
    base = f'https://huggingface.co/datasets/{repo}/resolve/{revision}/LLM-as-a-Judge'
    paths = ['general.md', 'logical/a_b.md', 'logical/a_not_a.md',
             *(f'classes/{key}.md' for key in sorted(DIMENSIONS)),
             *(f'choice_criteria/{label.lower()}.md' for label in sorted(LABELS))]
    PROMPTS.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PROMPTS.parent) as tmp:
        staged = Path(tmp)
        for name in paths:
            with urlopen(f'{base}/{name}', timeout=30) as response:
                content = response.read()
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


def load_sources(data_dir=DATA, prompts_dir=None):
    """Load once; join evidence without inferring or modifying annotations."""
    data_dir = Path(data_dir)
    registry = read_json(data_dir / 'tasks.json')
    references = read_json(data_dir / 'reference_answers_126_en.json')
    examples = read_json(data_dir / 'examples_en.json')
    if set(registry['tasks']) != set(references) or set(references) != set(examples):
        raise ValueError('Task metadata, references and examples must have identical task IDs')
    for key, task in registry['tasks'].items():
        if task['logical_type'] not in {'A_B', 'A_NOT_A'} or task['dimension'] not in DIMENSIONS:
            raise ValueError(f'Invalid task metadata: {key}')
        task['reference'] = references[key]
        task['correct_examples'] = examples[key]['correct_examples']
        task['incorrect_examples'] = examples[key]['incorrect_examples']
    prompts = download_default_prompts() if prompts_dir is None else read_prompts(prompts_dir)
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
