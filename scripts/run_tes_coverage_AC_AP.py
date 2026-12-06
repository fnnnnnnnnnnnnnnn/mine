"""Compare historical TES, coverage protection, and reassignment on AC/AP."""

import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from datetime import datetime

import yaml


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'output/officehome/tes_coverage_AC_AP_seed2022'
CONFIGS = ROOT / 'configs-reproduce/exp-re/officehome/OPDA/tes_coverage_AC_AP'
CODE = BATCH / 'code'
PYTHON = '/home/fnn/.conda/envs/tascn/bin/python'
TASKS = ('AC', 'AP')
VARIANTS = ('control', 'A', 'B')
FIELDS = ('task', 'variant', 'phase', 'status', 'iteration', 'H-score',
          'OS*', 'UNK', 'AUROC', 'best_H', 'best_iteration',
          'unknown_samples', 'unknown_centers', 'keyboard_retained', 'run_dir')


def update_reports(state):
    for row in state['runs'].values():
        matches = list((ROOT / 'output/officehome').glob(
            f"runs_*_officehome_{row['task']}_10-5-50_TASC_{row['exp_name']}"))
        if not matches:
            continue
        run = max(matches, key=lambda p: p.stat().st_mtime)
        row['run_dir'] = str(run)
        metrics = []
        for path in (run / 'metrics').glob('metric_0_*.json'):
            try:
                data = json.loads(path.read_text())
                metrics.append((int(path.stem.rsplit('_', 1)[1]), data))
            except json.JSONDecodeError:
                continue
        if metrics:
            iteration, data = max(metrics, key=lambda item: item[0])
            row.update(iteration=iteration,
                       **{'H-score': data['UniDA']['H-score'],
                          'OS*': data['Open-set']['OS*'],
                          'UNK': data['Open-set']['UNK'],
                          'AUROC': data['Unknown_binary']['AUROC']})
            best = max(metrics, key=lambda item: item[1]['UniDA']['H-score'])
            row['best_H'] = best[1]['UniDA']['H-score']
            row['best_iteration'] = best[0]
        search_path = run / 'tes_semantic_search.json'
        if search_path.exists():
            try:
                search = json.loads(search_path.read_text())
            except json.JSONDecodeError:
                continue
            row['unknown_samples'] = search['unknown_samples']
            row['unknown_centers'] = len(search['selected_names']) - sum(
                item['retained'] for item in search['source'])
            row['keyboard_retained'] = 'computer keyboard' in search['selected_names']
    temporary = BATCH / 'progress.json.tmp'
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(BATCH / 'progress.json')
    with (BATCH / 'results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(state['runs'].values())
    lines = ['# TES visual coverage AC/AP', '',
             'Same task-specific TES checkpoint and seed 2022 in all groups.', '',
             '| Task | Variant | Phase | Status | Iteration | H-score | OS* | UNK | AUROC | Unknown centers |',
             '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    for row in state['runs'].values():
        keys = ('task', 'variant', 'phase', 'status', 'iteration',
                'H-score', 'OS*', 'UNK', 'AUROC', 'unknown_centers')
        values = [f'{row[key]:.2f}' if isinstance(row.get(key), float)
                  else str(row.get(key, '')) for key in keys]
        lines.append('| ' + ' | '.join(values) + ' |')
    (BATCH / 'results.md').write_text('\n'.join(lines) + '\n')


def verify_searches(state):
    for task in TASKS:
        reports = []
        for variant in VARIANTS:
            run = Path(state['runs'][f'probe_{task}_{variant}']['run_dir'])
            reports.append(json.loads((run / 'tes_semantic_search.json').read_text()))
        reference = reports[0]
        for candidate in reports[1:]:
            assert reference['unknown_samples'] == candidate['unknown_samples']
            assert reference['source'] == candidate['source']
            assert [(x['name'], x['votes']) for x in reference['candidate_pool']] == [
                (x['name'], x['votes']) for x in candidate['candidate_pool']]


def main():
    BATCH.mkdir(exist_ok=True)
    lock = (BATCH / 'runner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = BATCH / 'progress.json'
    state = json.loads(path.read_text()) if path.exists() else {'runs': {}}
    probe_configs = BATCH / 'probe_configs'
    probe_configs.mkdir(exist_ok=True)
    for phase in ('probe', 'full'):
        for task in TASKS:
            for variant in VARIANTS:
                key = f'{phase}_{task}_{variant}'
                if state['runs'].get(key, {}).get('status') == 'complete':
                    continue
                config_path = CONFIGS / f'officehome_{task}_coverage_{variant}_seed2022.yaml'
                config = yaml.safe_load(config_path.read_text())
                if phase == 'probe':
                    config['control']['max_iter'] = 1
                    config['exp_name'] += '_probe'
                    config_path = probe_configs / f'{task}_{variant}.yaml'
                    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
                row = {'task': task, 'variant': variant, 'phase': phase,
                       'status': 'running', 'exp_name': config['exp_name'],
                       'started': datetime.now().isoformat(timespec='seconds')}
                state['runs'][key] = row
                command = [PYTHON, '-u', 'train_sapphire.py', '--cfg', str(config_path),
                           '--gpu', '0', '--seed', '2022']
                with (BATCH / f'{key}.console.log').open('a') as output:
                    process = subprocess.Popen(command, cwd=CODE, stdout=output,
                                               stderr=subprocess.STDOUT,
                                               env={**os.environ, 'PYTHONUNBUFFERED': '1'},
                                               start_new_session=True)
                    row['pid'] = process.pid
                    try:
                        while process.poll() is None:
                            update_reports(state)
                            try:
                                process.wait(timeout=30)
                            except subprocess.TimeoutExpired:
                                pass
                    except BaseException:
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait()
                        row['status'] = 'interrupted'
                        update_reports(state)
                        raise
                row['exit_code'] = process.returncode
                update_reports(state)
                run = Path(row['run_dir']) if 'run_dir' in row else None
                row['status'] = ('complete' if process.returncode == 0 and run is not None
                                 and 'Done!' in (run / 'log.out').read_text() else 'failed')
                row['ended'] = datetime.now().isoformat(timespec='seconds')
                update_reports(state)
                print(key, row['status'], row.get('H-score'), flush=True)
                if row['status'] != 'complete':
                    sys.exit(f'Experiment failed; see {BATCH / (key + ".console.log")}')
        if phase == 'probe':
            verify_searches(state)
            print('Verified identical source selection, voter count and candidate pools.', flush=True)


if __name__ == '__main__':
    main()
