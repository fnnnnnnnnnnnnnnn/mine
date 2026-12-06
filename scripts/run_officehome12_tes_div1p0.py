"""Run all 12 OfficeHome OPDA directions with task-specific TES training."""

import csv
import fcntl
import json
import os
import re
import statistics
import subprocess
from datetime import datetime
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / (
    'configs-reproduce/exp-re/officehome/OPDA/'
    'officehome_CA_10-5-50_tes_resume_seed2022_div1p0.yaml'
)
BATCH_DIR = ROOT / 'output/officehome/tes_div1p0_12domains_seed2022'
TASKS = ('AC', 'AP', 'AR', 'CA', 'CP', 'CR',
         'PA', 'PC', 'PR', 'RA', 'RC', 'RP')
PYTHON = '/home/fnn/.conda/envs/tascn/bin/python'
METRICS = ('OS*', 'UNK', 'OS', 'NMI', 'H-score', 'H3-score', 'UCR')


def read_validation(log_text):
    rows = []
    pattern = r'\(val\) iter: (\d+),([\s\S]*?)(?=\n\(train\)|\nTime:|\Z)'
    for match in re.finditer(pattern, log_text):
        block = match.group(2)
        metrics = {}
        for key in METRICS:
            found = re.search(rf'{re.escape(key)}: ([0-9.]+)', block)
            if found is None:
                break
            metrics[key] = float(found.group(1))
        if len(metrics) == len(METRICS):
            rows.append({'iteration': int(match.group(1)), **metrics})
    return rows


def write_reports(progress, batch_dir=BATCH_DIR, experiment_tag='div1p0', tasks=TASKS):
    batch_dir.mkdir(parents=True, exist_ok=True)
    temporary = batch_dir / 'progress.json.tmp'
    temporary.write_text(json.dumps(progress, indent=2, ensure_ascii=False))
    temporary.replace(batch_dir / 'progress.json')

    columns = ('task', 'status', 'iteration', *METRICS,
               'best_H_score', 'best_H_iteration', 'source_centers',
               'unknown_centers', 'run_dir')
    with (batch_dir / 'results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for task in tasks:
            row = progress['tasks'].get(task, {})
            writer.writerow({'task': task, **{key: row.get(key, '') for key in columns[1:]}})

    completed = [progress['tasks'].get(task, {}) for task in tasks]
    completed = [row for row in completed if row.get('status') == 'complete']
    lines = [f'# OfficeHome {len(tasks)}-direction TES {experiment_tag} results', '',
             'Each direction retrains TES with seed 2022, then runs 10,000 TASC iterations.',
             '', '| Task | Status | Final iter | OS* | UNK | OS | NMI | H-score | Best H-score |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for task in tasks:
        row = progress['tasks'].get(task, {})
        values = [task, row.get('status', 'pending'), row.get('iteration', ''),
                  *(row.get(key, '') for key in ('OS*', 'UNK', 'OS', 'NMI', 'H-score')),
                  row.get('best_H_score', '')]
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')
    if completed:
        lines.extend(['', f"Completed: {len(completed)}/{len(tasks)}",
                      f"Mean final H-score: {statistics.mean(row['H-score'] for row in completed):.2f}"])
    (batch_dir / 'results.md').write_text('\n'.join(lines) + '\n')


def task_run_dir(task, experiment_name):
    pattern = f'runs_*_officehome_{task}_10-5-50_TASC_{experiment_name}'
    matches = list((ROOT / 'output/officehome').glob(pattern))
    return max(matches, key=lambda path: path.stat().st_mtime) if matches else None


def main(base_config=BASE_CONFIG, batch_dir=BATCH_DIR, config_dir=None,
         experiment_tag='div1p0', tasks=TASKS, workdir=ROOT):
    base_config = Path(base_config)
    batch_dir = Path(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    lock = (batch_dir / 'runner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    configs = Path(config_dir) if config_dir is not None else batch_dir / 'configs'
    configs.mkdir(parents=True, exist_ok=True)
    progress_path = batch_dir / 'progress.json'
    progress = (json.loads(progress_path.read_text()) if progress_path.exists()
                else {'base_config': str(base_config), 'tasks': {}})
    base = yaml.safe_load(base_config.read_text())
    expected_mode = 'continuous' if experiment_tag == 'continuous' else 'tes'
    assert base['method_args']['TASC']['search_mode'] == expected_mode
    assert base['control']['max_iter'] == 10000
    if experiment_tag == 'div1p0':
        assert base['method_args']['TASC']['tes_search']['diversity_weight'] == 1.0
    elif experiment_tag == 'cycle':
        assert base['method_args']['TASC']['tes_search']['unknown_center_selection'] == 'cycle'
    elif experiment_tag == 'continuous':
        assert base['method_args']['TES']['distill_temperature'] == 0.07
    else:
        raise ValueError(f'Unknown experiment tag: {experiment_tag}')

    for task in tasks:
        if progress['tasks'].get(task, {}).get('status') == 'complete':
            continue
        experiment_name = f'officehome_{task}_tes_{experiment_tag}_retrain_seed2022'
        config_path = configs / f'officehome_{task}_10-5-50_tes_{experiment_tag}_seed2022.yaml'
        if config_dir is None:
            config = yaml.safe_load(base_config.read_text())
            config['dataset']['task'] = task
            config['exp_name'] = experiment_name
            config['method_args']['TES']['enabled'] = True
            config['method_args']['TES']['checkpoint'] = None
            config['control']['seed'] = {'flag': True, 'seed': 2022}
            config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        else:
            config = yaml.safe_load(config_path.read_text())
            assert config['dataset']['task'] == task
            assert config['exp_name'] == experiment_name
            assert config['method_args']['TES']['enabled'] is True
            assert config['method_args']['TES']['checkpoint'] is None
            if experiment_tag == 'continuous':
                assert config['method_args']['TASC']['search_mode'] == 'continuous'
                assert config['method_args']['TES']['distill_temperature'] == 0.07
            else:
                assert config['method_args']['TASC']['tes_search']['unknown_center_selection'] == 'cycle'
            assert Path(config['dataset']['data_root']).is_dir()

        command = [PYTHON, 'train_sapphire.py', '--cfg', str(config_path),
                   '--gpu', '0', '--seed', '2022']
        row = {'status': 'running', 'started_at': datetime.now().isoformat(timespec='seconds'),
               'config': str(config_path), 'command': command}
        progress['tasks'][task] = row
        write_reports(progress, batch_dir, experiment_tag, tasks)
        with (batch_dir / f'{task}.console.log').open('a') as output:
            output.write(f'\nStarting {task}: {command}\n')
            output.flush()
            process = subprocess.Popen(command, cwd=workdir, stdout=output,
                                       stderr=subprocess.STDOUT, env={**os.environ,
                                       'PYTHONUNBUFFERED': '1'})
            row['pid'] = process.pid
            write_reports(progress, batch_dir, experiment_tag, tasks)
            return_code = process.wait()

        row['ended_at'] = datetime.now().isoformat(timespec='seconds')
        row['exit_code'] = return_code
        run_dir = task_run_dir(task, experiment_name)
        if run_dir is not None:
            row['run_dir'] = str(run_dir)
            log_file = run_dir / 'log.out'
            if log_file.exists():
                text = log_file.read_text(errors='replace')
                validations = read_validation(text)
                if validations:
                    final = validations[-1]
                    row.update(final)
                    best = max(validations, key=lambda item: item['H-score'])
                    row['best_H_score'] = best['H-score']
                    row['best_H_iteration'] = best['iteration']
                report = run_dir / ('tes_continuous_search.json' if experiment_tag == 'continuous'
                                    else 'tes_semantic_search.json')
                if report.exists():
                    search = json.loads(report.read_text())
                    row['source_centers'] = sum(item['retained'] for item in search['source'])
                    row['unknown_centers'] = len(search['selected_names']) - row['source_centers']
                row['status'] = 'complete' if return_code == 0 and 'Done!' in text else 'failed'
            else:
                row['status'] = 'failed'
        else:
            row['status'] = 'failed'
        write_reports(progress, batch_dir, experiment_tag, tasks)
        print(f"{task}: {row['status']}, H-score={row.get('H-score')}", flush=True)


if __name__ == '__main__':
    main()
