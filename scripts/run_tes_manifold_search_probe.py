"""Retrain manifold TES and evaluate frozen center discovery on OfficeHome."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'output/officehome/tes_score_and_manifold_seed2022'
BASE = ROOT / 'configs-reproduce/exp-re/officehome/OPDA/officehome_AC_10-5-50_tes_manifold_seed2022.yaml'


def run_task(task, code):
    config = yaml.safe_load(BASE.read_text())
    config['dataset']['task'] = task
    config['exp_name'] = f'officehome_{task}_tes_manifold_shared_stage1_seed2022'
    config['control']['search_only'] = True
    config['method_args']['TES']['manifold']['shared_source_only'] = True
    config['method_args']['TESCICO']['enabled'] = False
    config_path = OUTPUT / f'{task}_stage1.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f'{task}: start 1000 TES steps, then frozen Stage 1', flush=True)
    with (OUTPUT / f'{task}_stage1.console.log').open('w') as stream:
        subprocess.run([sys.executable, '-u', 'train_sapphire.py', '--cfg', str(config_path),
                        '--gpu', '0', '--seed', '2022'], cwd=code, stdout=stream, stderr=subprocess.STDOUT,
                       env={**os.environ, 'NO_ALBUMENTATIONS_UPDATE': '1', 'OMP_NUM_THREADS': '2',
                            'MKL_NUM_THREADS': '2'}, check=True)
    run = max((ROOT / 'output/officehome').glob(f"runs_*_TASC_{config['exp_name']}"),
              key=lambda path: path.stat().st_mtime)
    search = json.loads((run / 'tes_manifold_search.json').read_text())
    metrics = json.loads((run / 'metrics/metric_0_0.json').read_text())
    anchors = json.loads((run / 'tes_manifold_anchors.json').read_text())
    return {'task': task, 'run': str(run), 'matched_AMI': search['matched_ami'],
            'AUROC': metrics['Unknown_binary']['AUROC'], 'H_score': metrics['UniDA']['H-score'],
            'centers': search['num_clusters'], 'source_centers': search['estimated_shared'],
            'novel_nouns': search['num_target_nouns'],
            'distillation_source_classes': anchors['distillation_source_classes']}


def write_report(results, failures):
    rows = ['# Manifold TES retraining and frozen Stage 1', '',
            'Seed 2022, 1,000 TES steps per direction; no Stage-2 optimizer updates.',
            'The Stage-0 shared mask comes from visual-only gated WordNet nouns and TASC source retention.',
            'All target views receive manifold loss, and source-class distillation is restricted to that mask.', '',
            '| Task | Matched AMI | Image AUROC | H-score | K | Retained source | TES nouns |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for r in results.values():
        rows.append(f"| {r['task']} | {r['matched_AMI']:.2f} | {r['AUROC']:.2f} | {r['H_score']:.2f} | "
                    f"{r['centers']} | {r['source_centers']} | {r['novel_nouns']} |")
    for task, error in failures.items():
        rows.append(f'\n{task} failed: {error}. See `{task}_stage1.console.log`.')
    (OUTPUT / 'stage1_results.md').write_text('\n'.join(rows) + '\n')
    (OUTPUT / 'stage1_results.json').write_text(json.dumps({'results': results, 'failures': failures}, indent=2))


def main(args):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    code = OUTPUT / 'stage1_code'
    code.mkdir(exist_ok=True)
    for filename in ('train_sapphire.py', 'train_sapphire_TASC.py', 'train_sapphire_TASCBase.py',
                     'train_sapphire_CLIPLoRABase.py'):
        shutil.copy2(ROOT / filename, code / filename)
    shutil.copytree(ROOT / 'sapphire', code / 'sapphire', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__'))
    for dirname in ('data', 'output'):
        if not (code / dirname).exists():
            (code / dirname).symlink_to(ROOT / dirname, target_is_directory=True)
    results_file = OUTPUT / 'stage1_results.json'
    results = json.loads(results_file.read_text())['results'] if results_file.exists() else {}
    failures = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(run_task, task, code): task for task in args.tasks if task not in results}
        for future in as_completed(futures):
            task = futures[future]
            try:
                results[task] = future.result()
                print(json.dumps(results[task]), flush=True)
            except Exception as exc:
                failures[task] = str(exc)
                print(f'{task} failed: {exc}', flush=True)
            write_report(results, failures)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', choices=('CA', 'AC', 'AP'), default=['CA', 'AC', 'AP'])
    parser.add_argument('--jobs', type=int, default=2)
    main(parser.parse_args())
