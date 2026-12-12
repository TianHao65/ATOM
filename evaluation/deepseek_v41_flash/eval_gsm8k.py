#!/usr/bin/env python3
"""Run the pinned ATOM GSM8K evaluation and verify every sample and score."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata, resources
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


MODEL = 'DeepSeek-V4.1-Flash-1017-FP4PTPC'
PORT = 28657
CACHE = Path('gsm8k')
CONCURRENCY = 1
LM_EVAL_VERSION = '0.4.13'
TASK_SHA256 = '82eb1780b263bc040729032b3e076990c7933f42163c91e359f38820dd1d8833'
DATASET_REVISION = '740312add88f781978c0658806c59bc2815b9866'
PROMPTS_SHA256 = '8719d943ea963abc6c4c79a682989f04737a9c957082ffe0d2dc61e6cf6171ac'
DATASET = {
    'train': {'rows': 7473, 'sha256': 'ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d'},
    'test': {'rows': 1319, 'sha256': 'ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59'},
}
FEWSHOT = 3
MAX_TOKENS = 256
SEEDS = '0,1234,1234,1234'


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def configure_offline_cache(scratch):
    os.environ.update({
        'HF_HOME': str(scratch / 'hf'),
        'HF_HUB_CACHE': str(scratch / 'hf/hub'),
        'HF_DATASETS_CACHE': str(scratch / 'hf/datasets'),
        'HF_HUB_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1',
    })


def prepare_task(output, cache):
    import yaml
    from lm_eval.tasks import TaskManager

    version = metadata.version('lm_eval')
    if version != LM_EVAL_VERSION:
        raise ValueError(f'Expected lm_eval {LM_EVAL_VERSION}, found {version}')
    stock = resources.files('lm_eval.tasks').joinpath('gsm8k/gsm8k.yaml').read_bytes()
    if hashlib.sha256(stock).hexdigest() != TASK_SHA256:
        raise ValueError('Installed stock GSM8K task has a different SHA-256')

    data_files = {}
    for split, expected in DATASET.items():
        path = cache / f'{split}.parquet'
        if sha256(path) != expected['sha256']:
            raise ValueError(f'Pinned GSM8K {split} file has a different SHA-256')
        data_files[split] = str(path)

    # Keep the stock task text, few-shot sampler, stopping and scoring. Only
    # the data source changes from the Hub to its verified offline Parquet files.
    task = yaml.safe_load(stock)
    task['dataset_path'] = 'parquet'
    task.pop('dataset_name')
    task['dataset_kwargs'] = {'data_files': data_files}
    task_dir = output / 'task'
    task_dir.mkdir()
    task_file = task_dir / 'gsm8k.yaml'
    task_file.write_text(yaml.safe_dump(task, sort_keys=False), encoding='utf-8')
    manager = TaskManager(include_path=task_dir)
    loaded = manager.load(['gsm8k'])['tasks']['gsm8k'].dataset
    for split, expected in DATASET.items():
        if len(loaded[split]) != expected['rows'] or loaded[split].column_names != ['question', 'answer']:
            raise ValueError(f'Unexpected GSM8K {split} coverage or columns')
    return task, task_file, loaded['test']


def command(task_file, output, args, endpoint):
    model_args = (
        f'model={args.model},'
        f'tokenizer={args.tokenizer},'
        'tokenizer_backend=huggingface,'
        f'base_url={endpoint},'
        f'num_concurrent={args.concurrency},'
        'max_retries=3,'
        'tokenized_requests=False,'
        'trust_remote_code=True'
    )
    return [
        sys.executable, '-B', '-m', 'lm_eval',
        '--model', 'local-completions',
        '--model_args', model_args,
        '--tasks', 'gsm8k',
        '--include_path', str(task_file.parent),
        '--num_fewshot', str(FEWSHOT),
        '--batch_size', '1',
        '--seed', SEEDS,
        '--gen_kwargs', f'max_gen_toks={MAX_TOKENS}',
        '--log_samples',
        '--output_path', str(output),
    ]


def find_unique(output, pattern):
    files = sorted(output.rglob(pattern))
    if len(files) != 1:
        raise ValueError(f'Expected one {pattern}, found {len(files)}')
    return files[0]


def extract(pattern, index, fallback, text):
    matches = pattern.findall(text)
    if not matches:
        return fallback
    match = matches[index]
    if isinstance(match, tuple):
        match = next((part for part in match if part), fallback)
    return match.strip()


def normalize(text, ignore_patterns):
    for pattern in ignore_patterns:
        text = pattern.sub('', text)
    return text.lower()


def audit_results(output, task, test_rows):
    result_file = find_unique(output, 'results_*.json')
    sample_file = find_unique(output, 'samples_gsm8k_*.jsonl')
    results = json.loads(result_file.read_text(encoding='utf-8'))
    filters = {item['name']: item['filter'][0] for item in task['filter_list']}
    compiled = {
        name: (re.compile(rule['regex_pattern']), rule.get('group_select', 0), rule.get('fallback', '[invalid]'))
        for name, rule in filters.items()
    }
    ignore_patterns = [re.compile(pattern) for pattern in task['metric_list'][0]['regexes_to_ignore']]
    answers = {name: {} for name in filters}
    correct = dict.fromkeys(filters, 0)

    with sample_file.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            doc_id, name = row['doc_id'], row['filter']
            if type(doc_id) is not int or not 0 <= doc_id < len(test_rows) or doc_id in answers[name]:
                raise ValueError(f'Missing or repeated GSM8K sample identity: {name}, {doc_id}')
            if row['doc'] != test_rows[doc_id] or row['target'] != row['doc']['answer']:
                raise ValueError(f'GSM8K sample {doc_id} does not match the pinned dataset row')
            [[text]] = row['resps']
            if not isinstance(text, str):
                raise ValueError(f'No completion text for GSM8K sample {doc_id}')
            filtered = extract(*compiled[name], text)
            match = int(normalize(filtered, ignore_patterns) == normalize(row['target'], ignore_patterns))
            if row['filtered_resps'] != [filtered] or row['exact_match'] != match:
                raise ValueError(f'Independent filter/score mismatch on GSM8K sample {doc_id}, {name}')
            answers[name][doc_id] = (row['prompt_hash'], text)
            correct[name] += match

    expected = set(range(len(test_rows)))
    if any(answer.keys() != expected for answer in answers.values()):
        raise ValueError('lm_eval sample output does not contain all 1,319 test IDs per filter')
    strict, flexible = answers['strict-match'], answers['flexible-extract']
    if strict != flexible:
        raise ValueError('lm_eval filters did not receive identical prompts and completion strings')
    metrics = {}
    for name, count in correct.items():
        key = f'exact_match,{name}'
        score = count / len(test_rows)
        if not math.isclose(float(results['results']['gsm8k'][key]), score, abs_tol=1e-12, rel_tol=0):
            raise ValueError(f'Aggregate {key} does not match the independent sample score')
        metrics[key] = {'correct': count, 'total': len(test_rows), 'accuracy': score}
    prompt_digest = hashlib.sha256(json.dumps([strict[doc_id][0] for doc_id in sorted(strict)]).encode()).hexdigest()
    if prompt_digest != PROMPTS_SHA256:
        raise ValueError('GSM8K prompts differ from the verified 3-shot prompts')
    return {
        'results': {'path': str(result_file.relative_to(output)), 'sha256': sha256(result_file)},
        'samples': {'path': str(sample_file.relative_to(output)), 'sha256': sha256(sample_file),
                    'unique_test_ids': len(test_rows), 'logged_rows': len(test_rows) * len(filters),
                    'prompt_hashes_sha256': prompt_digest},
        'metrics': metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--tokenizer', type=Path)
    parser.add_argument('--port', type=int, default=PORT)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--concurrency', type=int, default=CONCURRENCY)
    parser.add_argument('--preflight', action='store_true', help='Validate frozen data and task on CPU without calling ATOM')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.concurrency < 1:
        parser.error('Use a valid TCP port and a positive concurrency')
    args.tokenizer = (args.tokenizer or (Path('/models') / args.model)).resolve()
    if ',' in args.model or ',' in str(args.tokenizer):
        parser.error('Model and tokenizer arguments cannot contain commas')
    endpoint = f'http://127.0.0.1:{args.port}/v1/completions'
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='hatian-gsm8k-eval-') as scratch:
        configure_offline_cache(Path(scratch))
        task, task_file, test_rows = prepare_task(output, args.cache.resolve())
        argv = command(task_file, output, args, endpoint)
        generation = task['generation_kwargs']
        write_json(output / 'EVAL_PROTOCOL.json', {
            'dataset': 'openai/gsm8k', 'dataset_name': 'main', 'revision': DATASET_REVISION,
            'dataset_files': DATASET, 'dataset_access': 'offline verified Parquet',
            'stock_task_sha256': TASK_SHA256, 'task_sha256': sha256(task_file),
            'lm_eval_version': LM_EVAL_VERSION, 'datasets_version': metadata.version('datasets'),
            'model': args.model, 'tokenizer': str(args.tokenizer), 'endpoint': endpoint,
            'fewshot': FEWSHOT, 'num_concurrent': args.concurrency, 'max_generated_tokens': MAX_TOKENS,
            'temperature': generation['temperature'], 'do_sample': generation['do_sample'],
            'stop': generation['until'], 'expected_prompt_hashes_sha256': PROMPTS_SHA256,
            'seeds': [int(seed) for seed in SEEDS.split(',')], 'argv': argv,
        })
        if args.preflight:
            print(f'Offline GSM8K loader and pinned {LM_EVAL_VERSION} task verified for all {len(test_rows)} test IDs.')
            return 0

        started_utc, started = utc_now(), time.monotonic()
        log_file = output / 'lm_eval.log'
        print(f'Running lm_eval, see {log_file}', flush=True)
        with log_file.open('xb') as log:
            client = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
        status = {'started_utc': started_utc, 'finished_utc': utc_now(),
                  'elapsed_seconds': time.monotonic() - started, 'client_exit_code': client.returncode}
        if client.returncode:
            write_json(output / 'EVAL_STATUS.json', dict(status, status='client_failed'))
            return client.returncode if client.returncode > 0 else 128 - client.returncode
        try:
            audit = audit_results(output, task, test_rows)
        except (OSError, ValueError, KeyError, TypeError) as error:
            write_json(output / 'EVAL_STATUS.json', dict(status, status='audit_failed', error=str(error)))
            print(f'GSM8K audit failed: {error}', file=sys.stderr)
            return 1
        write_json(output / 'EVAL_STATUS.json', dict(status, status='complete', **audit))
        print(json.dumps(audit['metrics'], indent=2), flush=True)
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
