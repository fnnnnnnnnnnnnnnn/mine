"""Paired CA/AC/AP: fixed original WordNet TASC versus frozen TES consistency.

Three independent TES preparations, six two-step pair audits, then six 10k runs.
Full baseline/auxiliary pairs run concurrently only after preceding jobs finish.
"""

import argparse
import copy
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'output/officehome/tes_aux_fixedwordnet_CA_AC_AP_seed2022'
CONFIGS = ROOT / 'configs-reproduce/exp-re/officehome/OPDA/tes_aux_fixedwordnet'
CODE = BATCH / 'code'
PYTHON = '/home/fnn/.conda/envs/tascn/bin/python'
TASKS = ('CA', 'AC', 'AP')
VARIANTS = ('baseline', 'tes_aux')
PROCESSES = []


def run_dir(exp_name):
    paths = list((ROOT / 'output/officehome').glob(f'runs_*_TASC_{exp_name}'))
    return max(paths, key=lambda path: path.stat().st_mtime) if paths else None


def atomic_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def refresh(state):
    for row in state['runs'].values():
        path = run_dir(row['exp_name'])
        if path is None:
            continue
        row['run_dir'] = str(path)
        records = []
        for metric in (path / 'metrics').glob('metric_0_*.json'):
            try:
                records.append((int(metric.stem.rsplit('_', 1)[1]), json.loads(metric.read_text())))
            except (OSError, json.JSONDecodeError):
                pass
        if records:
            iteration, data = max(records, key=lambda pair: pair[0])
            row.update(iteration=iteration, H_score=data['UniDA']['H-score'],
                       OS_star=data['Open-set']['OS*'], UNK=data['Open-set']['UNK'],
                       AUROC=data['Unknown_binary']['AUROC'])
    atomic_json(BATCH / 'progress.json', state)
    rows = list(state['runs'].values())
    fields = ('task', 'variant', 'phase', 'status', 'iteration', 'H_score', 'OS_star', 'UNK', 'AUROC', 'run_dir')
    with (BATCH / 'results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Fixed WordNet TASC / frozen TES auxiliary', '',
             'Same seed 2022, WordNet vocabulary/metadata, initialization, input order and original UniMS.',
             'TES is retrained per direction: target source-class distillation=0; source distill temperature=1.',
             'Frozen weak-view teacher cache -> strong-view student KL; temperature=.1, weight=.05, warmup=1000.',
             'No labels are used for teacher predictions, consistency or training choices.', '',
             '| Task | Variant | Phase | Status | Iteration | H-score | OS* | UNK | AUROC |',
             '|---|---|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        vals = [f'{row[key]:.2f}' if isinstance(row.get(key), float) else str(row.get(key, ''))
                for key in fields[:-1]]
        lines.append('| ' + ' | '.join(vals) + ' |')
    lines += ['', '## Full-run paired changes', '',
              '| Task | Baseline final H | TES auxiliary final H | Delta H | Delta AUROC |',
              '|---|---:|---:|---:|---:|']
    for task in TASKS:
        base, aux = (state['runs'].get(f'full_{task}_{variant}', {}) for variant in VARIANTS)
        if base.get('iteration') == 9999 and aux.get('iteration') == 9999:
            lines.append(f"| {task} | {base['H_score']:.2f} | {aux['H_score']:.2f} | "
                         f"{aux['H_score'] - base['H_score']:+.2f} | {aux['AUROC'] - base['AUROC']:+.2f} |")
    (BATCH / 'results.md').write_text('\n'.join(lines) + '\n')


def snapshot():
    if CODE.exists():
        return
    CODE.mkdir(parents=True)
    shutil.copytree(ROOT / 'sapphire', CODE / 'sapphire', ignore=shutil.ignore_patterns('__pycache__'))
    for filename in ('train_sapphire.py', 'train_sapphire_CLIPLoRABase.py',
                     'train_sapphire_TASC.py', 'train_sapphire_TASCBase.py'):
        shutil.copy2(ROOT / filename, CODE / filename)
    (CODE / 'data').symlink_to(ROOT / 'data', target_is_directory=True)
    (CODE / 'output').symlink_to(ROOT / 'output', target_is_directory=True)
    shutil.copy2(__file__, BATCH / Path(__file__).name)


def base_config(task):
    base = yaml.safe_load((ROOT / 'configs-reproduce/exp-re/officehome/OPDA/officehome_CA_10-5-50.yaml').read_text())
    base['dataset'].update(task=task, data_root=str(ROOT / 'data_complete_officehome'))
    base['gpu'] = '0'
    base['control']['seed'] = {'flag': True, 'seed': 2022}
    fixed = BATCH / 'inputs' / f'officehome_{task}_seed2022_target_classnames.txt'
    original = Path('/media/disk1/fnn/TASC-TES-CICO/cache') / fixed.name
    fixed.parent.mkdir(exist_ok=True)
    for suffix in ('', '.json'):
        if not Path(str(fixed) + suffix).exists():
            shutil.copy2(Path(str(original) + suffix), Path(str(fixed) + suffix))
    base['method_args']['TASC']['precomputed_classnames'] = str(fixed)
    base['method_args']['TASC']['search_mode'] = 'fixed'
    base['method_args']['TES'] = {
        'enabled': False, 'checkpoint': None, 'steps': 1000, 'num_words': 7,
        'word_dropout': .2, 'lr': .001, 'momentum': .9, 'weight_decay': .0005,
        'align_temperature': .07, 'temperature': .02, 'top_k': 20,
        'confidence_floor': .1, 'pseudo_confidence': .8, 'pseudo_min_weight': .2,
        'source_loss_weight': 1., 'target_loss_weight': 0., 'distill_temperature': 1.,
        'log_interval': 100}
    base['method_args']['TESAux'] = {
        'enabled': False, 'cache': None, 'temperature': .1,
        'weight': .05, 'warmup_iterations': 1000, 'audit': True}
    return base


def launch(state, task, variant, phase, config):
    key = f'{phase}_{task}_{variant}'
    path = CONFIGS / f'{key}_seed2022.yaml'
    config['exp_name'] = f'officehome_{task}_fixedwordnet_{variant}_{phase}_seed2022'
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    command = [PYTHON, 'train_sapphire.py', '--cfg', str(path), '--gpu', '0', '--seed', '2022']
    output = (BATCH / f'{key}.console.log').open('a')
    process = subprocess.Popen(command, cwd=CODE, stdout=output, stderr=subprocess.STDOUT,
                               start_new_session=True, env={**os.environ, 'PYTHONUNBUFFERED': '1'})
    PROCESSES.append(process)
    state['runs'][key] = {'task': task, 'variant': variant, 'phase': phase, 'status': 'running',
                          'exp_name': config['exp_name'], 'config': str(path), 'command': command,
                          'pid': process.pid, 'started_at': datetime.now().isoformat(timespec='seconds')}
    refresh(state)
    print(f'Start {key}: PID {process.pid}', flush=True)
    return key, process, output


def wait_jobs(state, jobs):
    pending = list(jobs)
    last_iterations = {}
    while pending:
        for key, process, output in list(pending):
            code = process.poll()
            if code is None:
                continue
            output.close()
            row = state['runs'][key]
            row.update(exit_code=code, ended_at=datetime.now().isoformat(timespec='seconds'))
            row['status'] = 'complete' if code == 0 else 'failed'
            pending.remove((key, process, output))
            refresh(state)
            print(f'End {key}: {code}', flush=True)
            if code:
                raise RuntimeError(f'{key} failed; inspect {BATCH / (key + ".console.log")}')
        refresh(state)
        for key, _, _ in pending:
            row = state['runs'][key]
            if row.get('iteration') != last_iterations.get(key):
                last_iterations[key] = row.get('iteration')
                print(key, 'iteration', row.get('iteration'), 'H', row.get('H_score'), flush=True)
        if pending:
            time.sleep(15)


def audit_pair(state, task, phase):
    paths = [Path(state['runs'][f'{phase}_{task}_{variant}']['run_dir']) / 'paired_audit.json'
             for variant in VARIANTS]
    first, second = (json.loads(path.read_text()) for path in paths)
    if first != second:
        raise RuntimeError(f'{task}/{phase}: initialization, vocabulary or sampled images differ')
    if len(first['batches']) < 2:
        raise RuntimeError('Pair audit has too few sampled iterations')
    state.setdefault('pair_audits', {})[f'{phase}_{task}'] = {'passed': True, 'files': list(map(str, paths))}
    refresh(state)
    print(f'Paired audit PASSED: {task}/{phase}', flush=True)


def main(prepare_and_probe_only=False):
    BATCH.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)
    lock = (BATCH / 'runner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = json.loads((BATCH / 'progress.json').read_text()) if (BATCH / 'progress.json').exists() else {'runs': {}}
    snapshot()
    try:
        for task in TASKS:
            base = base_config(task)
            prep_key = f'prepare_{task}_teacher'
            if state['runs'].get(prep_key, {}).get('status') != 'complete':
                prep = copy.deepcopy(base)
                prep['control']['prepare_tes_aux_only'] = True
                prep['method_args']['TES']['enabled'] = True
                prep['method_args']['TESAux']['audit'] = False
                wait_jobs(state, [launch(state, task, 'teacher', 'prepare', prep)])
            teacher_dir = Path(state['runs'][prep_key]['run_dir'])
            base['method_args']['TES']['checkpoint'] = str(teacher_dir / 'tes_unida.pt')
            base['method_args']['TESAux']['cache'] = str(teacher_dir / 'tes_teacher_cache.pt')
            for variant in VARIANTS:
                key = f'probe_{task}_{variant}'
                if state['runs'].get(key, {}).get('status') == 'complete':
                    continue
                config = copy.deepcopy(base)
                config['control']['max_iter'] = 2
                config['method_args']['TESAux']['enabled'] = variant == 'tes_aux'
                wait_jobs(state, [launch(state, task, variant, 'probe', config)])
            audit_pair(state, task, 'probe')
        if prepare_and_probe_only:
            return
        # Let previously authorized experiments finish; do not stop their processes.
        while True:
            result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, check=True)
            if not result.stdout.strip():
                break
            state['waiting_for_gpu'] = result.stdout.strip().splitlines()
            refresh(state)
            time.sleep(30)
        state.pop('waiting_for_gpu', None)
        for task in TASKS:
            base = base_config(task)
            teacher_dir = Path(state['runs'][f'prepare_{task}_teacher']['run_dir'])
            base['method_args']['TES']['checkpoint'] = str(teacher_dir / 'tes_unida.pt')
            base['method_args']['TESAux']['cache'] = str(teacher_dir / 'tes_teacher_cache.pt')
            jobs = []
            for variant in VARIANTS:
                key = f'full_{task}_{variant}'
                if state['runs'].get(key, {}).get('status') == 'complete':
                    continue
                config = copy.deepcopy(base)
                config['method_args']['TESAux']['enabled'] = variant == 'tes_aux'
                jobs.append(launch(state, task, variant, 'full', config))
            wait_jobs(state, jobs)
            audit_pair(state, task, 'full')
        print('All six 10,000-iteration runs completed.', flush=True)
    except BaseException:
        for process in PROCESSES:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for row in state['runs'].values():
            if row['status'] == 'running':
                row['status'] = 'interrupted'
        refresh(state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-and-probe-only', action='store_true')
    main(parser.parse_args().prepare_and_probe_only)
