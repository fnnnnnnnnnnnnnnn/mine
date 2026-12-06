"""Stage-zero diagnostics; target labels are used only to score frozen features.

D1 uses the requested oracle K=60 for diagnosis, never for model selection.
D2 holds visual KMeans memberships fixed while changing prototype representation.
D3 derives shared/private center labels from assigned images, not word names.
No training, center filtering, threshold fitting, or checkpoint selection occurs.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score, roc_auc_score
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def auc(labels, scores, weights=None):
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores, sample_weight=weights) * 100)


def entropy_to_source(centers, source, temperature):
    probabilities = (centers.float() @ source.float().T / temperature).softmax(-1)
    return -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1) / math.log(len(source))


def clustering_metrics(labels, assignments):
    return {'AMI': float(100 * adjusted_mutual_info_score(labels, assignments)),
            'NMI': float(100 * normalized_mutual_info_score(labels, assignments))}


def center_diagnostics(labels, assignments, entropy, names, unknown_id=15):
    """Higher entropy must indicate private; never flip an AUROC after seeing GT."""
    labels, assignments, entropy = map(np.asarray, (labels, assignments, entropy))
    rows = []
    for index, value in enumerate(entropy):
        members = labels[assignments == index]
        if not len(members):
            rows.append({'index': index, 'name': names[index], 'samples': 0,
                         't2s_ent': float(value), 'private_fraction': None,
                         'private_majority': None, 'class_purity': None})
            continue
        fraction = float(np.mean(members >= unknown_id))
        counts = np.bincount(members.astype(int))
        rows.append({'index': index, 'name': names[index], 'samples': len(members),
                     't2s_ent': float(value), 'private_fraction': fraction,
                     'private_majority': int(fraction > .5),
                     'binary_tie': fraction == .5,
                     'class_purity': float(counts.max() / len(members)),
                     'dominant_class': int(counts.argmax())})
    # Exclude empty centers and exact 50/50 ties from center-level AUROC.
    active = [row for row in rows if row['samples'] and not row['binary_tie']]
    y = np.array([row['private_majority'] for row in active])
    scores = np.array([row['t2s_ent'] for row in active])
    weights = np.array([row['samples'] for row in active])
    pure = [row for row in active if row['private_fraction'] <= .2 or row['private_fraction'] >= .8]
    occupied = [row for row in rows if row['samples']]
    fractions = [row['private_fraction'] for row in occupied]
    entropies = [row['t2s_ent'] for row in occupied]
    correlation = None
    if len(set(fractions)) > 1 and len(set(entropies)) > 1:
        correlation = float(spearmanr(fractions, entropies).statistic)
    result = {
        'center_AUROC': auc(y, scores),
        'center_size_weighted_AUROC': auc(y, scores, weights),
        'pure80_center_AUROC': auc([row['private_majority'] for row in pure],
                                 [row['t2s_ent'] for row in pure]),
        'sample_assigned_entropy_AUROC': auc(labels >= unknown_id, entropy[assignments]),
        'private_fraction_entropy_spearman': correlation,
        'occupied_centers': len(occupied), 'empty_centers': len(rows) - len(occupied),
        'shared_majority_centers': int(np.sum(y == 0)),
        'private_majority_centers': int(np.sum(y == 1)),
        'mean_entropy': float(np.mean(entropy)),
        'shared_mean_entropy': float(scores[y == 0].mean()) if np.any(y == 0) else None,
        'private_mean_entropy': float(scores[y == 1].mean()) if np.any(y == 1) else None,
    }
    return result, rows


def mean_centers(features, assignments, count):
    return F.normalize(torch.stack([features[assignments == index].mean(0)
                                   for index in range(count)]), dim=-1)


def historical_matched(log_path):
    text = log_path.read_text(errors='replace') if log_path.exists() else ''
    match = re.search(r'Matched performance:\s*AMI:\s*([\d.]+)', text)
    return float(match[1]) if match else None


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_report(output, reports):
    clustering, entropy_rows, overview = [], [], []
    for task, report in reports.items():
        methods = report['methods']
        reference_name = ('WordNet_CA_historical7632' if task == 'CA' else 'WordNet_fixedcache')
        reference = methods[reference_name]
        d1_values = [row['AMI'] for row in report['D1_seeds']]
        d1 = methods['D1_visual_kmeans60']
        token = methods['D2_TES_token_mean60']
        feature = methods['D2_TES_feature_mean60']
        overview.append({'task': task, 'WordNet_reference': reference_name,
                         'WordNet_AMI': reference['clustering']['AMI'],
                         'D1_AMI_seed2022': d1['clustering']['AMI'],
                         'D1_AMI_mean_3seeds': float(np.mean(d1_values)),
                         'D1_AMI_population_std': float(np.std(d1_values)),
                         'D2_token_AMI': token['clustering']['AMI'],
                         'D2_token_minus_D1_AMI': token['clustering']['AMI'] - d1['clustering']['AMI'],
                         'D2_feature_AMI': feature['clustering']['AMI'],
                         'D3_token_center_AUROC': token['D3']['center_AUROC'],
                         'D3_WordNet_center_AUROC': reference['D3']['center_AUROC'],
                         'token_UniMS_sample_AUROC': token['sample_UniMS_AUROC'],
                         'WordNet_UniMS_sample_AUROC': reference['sample_UniMS_AUROC'],
                         'TES_target_loss_weight': report['TES_config']['target_loss_weight'],
                         'TES_distill_temperature': report['TES_config'].get('distill_temperature', 1.0)})
        for name, entry in report['methods'].items():
            clustering.append({'task': task, 'method': name, 'centers': entry['centers'],
                               **entry['clustering'], 'D3_center_AUROC': entry['D3']['center_AUROC'],
                               'sample_UniMS_AUROC': entry['sample_UniMS_AUROC']})
            entropy_rows.append({'task': task, 'method': name, **entry['D3']})
    write_csv(output / 'clustering.csv', clustering)
    write_csv(output / 'entropy.csv', entropy_rows)
    write_csv(output / 'overview.csv', overview)
    lines = ['# Frozen CLIP / TES diagnostics', '',
             'All scores are percentages. No Stage-2 updates or GMM fitting are performed.',
             'K=60 is an oracle diagnostic setting, not an unsupervised estimate.', '',
             '| Task | Method | K | AMI | NMI | Center entropy AUROC | UniMS sample AUROC |',
             '|---|---|---:|---:|---:|---:|---:|']
    fmt = lambda value: 'NA' if value is None else f'{value:.2f}'
    for row in clustering:
        lines.append('| ' + ' | '.join([row['task'], row['method'], str(row['centers']),
                     fmt(row['AMI']), fmt(row['NMI']), fmt(row['D3_center_AUROC']),
                     fmt(row['sample_UniMS_AUROC'])]) + ' |')
    lines += ['', 'Center labels: majority true shared/private status of assigned images;',
              'empty centers and exact 50/50 ties are excluded from center-level AUROC.',
              'Private is the positive class; scores are never reversed using labels.',
              'See entropy.csv for size-weighted AUROC, purity checks and entropy statistics.',
              'See each task JSON for checkpoint configuration, seeds and input provenance.', '']
    lines += ['## D1 stability and controlled D2', '',
              '| Task | D1 AMI mean +/- population std | D2 token AMI (seed 2022 partition) | WordNet AMI | TES target weight / distill temperature |',
              '|---|---:|---:|---:|---|']
    for row in overview:
        lines.append(f"| {row['task']} | {row['D1_AMI_mean_3seeds']:.2f} +/- {row['D1_AMI_population_std']:.2f} | "
                     f"{row['D2_token_AMI']:.2f} | {row['WordNet_AMI']:.2f} | "
                     f"{row['TES_target_loss_weight']} / {row['TES_distill_temperature']} |")
    lines += ['', 'D1 seeds vary clustering initialization only; they are not independent TES training seeds.',
              'CA reuses the existing cycle TES checkpoint; AC/AP reuse current continuous TES checkpoints.',
              'Their TES training settings differ, so cross-direction differences cannot identify the effect of temperature or target distillation.',
              'Actual continuous centers are separately evaluated above without forcing K=60.', '']
    (output / 'results.md').write_text('\n'.join(lines))


def resolve_run(task):
    if task == 'CA':
        matches = sorted((ROOT / 'output/officehome').glob('*officehome_CA_tes_cycle_retrain_seed2022'))
    else:
        matches = sorted((ROOT / 'output/officehome').glob(f'*officehome_{task}_tes_continuous_retrain_seed2022'))
    if not matches or not (matches[-1] / 'tes_unida.pt').exists():
        raise FileNotFoundError(f'No completed TES checkpoint for {task}')
    return matches[-1]


@torch.no_grad()
def main(args):
    import clip
    import yaml
    from PIL import Image
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    from sapphire.templates import get_templates
    from sapphire.train.tes_unida import load_tes_features
    from sapphire.train.tes_continuous import encode_cluster_tokens

    class ImageList(Dataset):
        def __init__(self, root, domain, transform):
            self.transform = transform
            lines = (root / 'txt/officehome' / f'{domain}.txt').read_text().splitlines()
            parsed = [(line.rsplit(' ', 1)[0], int(line.rsplit(' ', 1)[1])) for line in lines if line.strip()]
            self.classnames = {label: path.split('/')[1].replace('_', ' ') for path, label in parsed}
            self.rows = [(root / 'officehome' / path, label) for path, label in parsed
                         if label < 10 or label >= 15]

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            path, label = self.rows[index]
            with Image.open(path) as image:
                return self.transform(image.convert('RGB')), label

    class TextEncoder(nn.Module):
        # Matches train_sapphire_CLIPLoRABase.TextEncoder before LoRA updates.
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.positional_embedding = model.positional_embedding

        def forward(self, embedded, tokens):
            x = embedded + self.model.positional_embedding
            x = self.model.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
            x = self.model.ln_final(x)
            return x[torch.arange(len(x), device=x.device), tokens.argmax(-1)] @ self.model.text_projection

    device = torch.device(args.device)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, output / 'diagnose_tes_d1_d3.py')
    torch.set_num_threads(args.threads)
    random.seed(2022)
    np.random.seed(2022)
    torch.manual_seed(2022)
    model_path = ROOT / 'data/models/clip/ViT-B-16.pt'
    model, preprocess = clip.load(str(model_path), device=device, jit=False)
    model = model.float().eval().requires_grad_(False)
    adapter = SimpleNamespace(device=device, backbone=model.visual, text_encoder=TextEncoder(model),
                              feature_dim=512, clip_model_token_embedding=model.token_embedding)
    templates = get_templates('officehome', 'ensemble')
    text_cache = {}

    def text_features(names):
        for name in names:
            if name in text_cache:
                continue
            tokens = clip.tokenize([template.format(name.replace('_', ' ')) for template in templates],
                                   truncate=True).to(device)
            chunks = [F.normalize(model.encode_text(batch).float(), dim=-1)
                      for batch in tokens.split(args.batch_size)]
            text_cache[name] = F.normalize(torch.cat(chunks).mean(0), dim=0)
        return torch.stack([text_cache[name] for name in names])

    reports = {}
    for task in args.tasks:
        run = resolve_run(task)
        config = yaml.safe_load((run / 'config/conf.yaml').read_text())
        data_root = Path(config['dataset'].get('data_root', ROOT / 'data_complete_officehome'))
        if not data_root.is_absolute():
            data_root = ROOT / data_root
        domain = {'A': 'Art', 'C': 'Clipart', 'P': 'Product', 'R': 'Real'}[task[1]]
        dataset = ImageList(data_root, domain, preprocess)
        source_names = [dataset.classnames[index] for index in range(15)]
        adapter.classnames_split = {'source': source_names}
        print(f'{task}: extract frozen CLIP for {len(dataset)} {domain} images', flush=True)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        features, labels = [], []
        for index, (images, target) in enumerate(loader):
            features.append(F.normalize(model.encode_image(images.to(device)).float(), dim=-1))
            labels.append(target)
            if index % 25 == 0:
                print(f'{task}: image batch {index}/{len(loader)}', flush=True)
        visual = torch.cat(features)
        labels = torch.cat(labels).numpy()
        pseudo, state = load_tes_features(adapter, str(run / 'tes_unida.pt'), visual,
                                          batch_size=args.batch_size)
        source = text_features(source_names)
        checkpoint_cfg = config['method_args']['TES']
        report = {'task': task, 'stage': 'frozen_before_stage2', 'TES_run': str(run),
                  'TES_config': checkpoint_cfg, 'target_images': len(labels),
                  'target_classes': len(np.unique(labels)), 'unknown_images': int((labels >= 15).sum()),
                  'label_use': 'evaluation only; K=60 is diagnostic oracle supplied by user',
                  'text_temperature': .02, 'methods': {}, 'D1_seeds': [],
                  'feature_dtype': 'float32', 'templates': len(templates),
                  'image_manifest_sha256': hashlib.sha256('\n'.join(
                      f'{path} {label}' for path, label in dataset.rows).encode()).hexdigest()}
        centers_to_save, assignments_to_save = {}, {}

        def evaluate(name, centers, scores=None, names=None, membership=None):
            centers = F.normalize(centers.float(), dim=-1)
            visual_similarity = visual @ centers.T
            assignments = (visual_similarity if scores is None else scores).argmax(-1).cpu().numpy()
            if membership is not None:
                assignments = np.asarray(membership)
            names = names or [f'{name}_{index}' for index in range(len(centers))]
            entropy = entropy_to_source(centers, source, .02)
            d3, rows = center_diagnostics(labels, assignments, entropy.cpu().numpy(), names)
            s2t = entropy_to_source(source, centers, .02)
            unims = (visual_similarity * entropy).max(-1).values - ((visual @ source.T) * (1 - s2t)).max(-1).values
            entry = {'centers': len(centers), 'clustering': clustering_metrics(labels, assignments),
                     'D3': d3, 'sample_UniMS_AUROC': auc(labels >= 15, unims.cpu().numpy())}
            report['methods'][name] = entry
            write_csv(output / f'{task}_{name}_centers.csv', rows)
            centers_to_save[name] = centers.cpu()
            assignments_to_save[name] = torch.as_tensor(assignments)
            print(task, name, json.dumps(entry), flush=True)

        print(f'{task}: D1 KMeans K=60 n_init=10 seeds={args.seeds}', flush=True)
        for seed in args.seeds:
            with threadpool_limits(limits=args.threads):
                fitted = KMeans(n_clusters=60, n_init=10, random_state=seed).fit(visual.cpu().numpy())
            report['D1_seeds'].append({'seed': seed, **clustering_metrics(labels, fitted.labels_)})
            if seed == args.seeds[0]:
                base_assignments = torch.as_tensor(fitted.labels_, device=device)
                visual_centers = F.normalize(torch.tensor(fitted.cluster_centers_, device=device), dim=-1)
        evaluate('D1_visual_kmeans60', visual_centers, membership=base_assignments.cpu().numpy())
        evaluate('visual_cosine60', visual_centers)
        # Identical memberships for all three representations: no GT involved.
        pseudo_centers = mean_centers(pseudo, base_assignments, 60)
        raw_visual_mean = torch.stack([visual[base_assignments == i].mean(0) for i in range(60)])
        projector = state['projector']
        tokens = F.linear(raw_visual_mean, projector['weight'].to(device), projector['bias'].to(device))
        tokens = tokens.view(60, state['num_words'], -1)
        token_centers = encode_cluster_tokens(adapter, tokens)
        evaluate('D2_TES_feature_mean60', pseudo_centers)
        evaluate('D2_TES_token_mean60', token_centers)
        evaluate('D2_TES_self_assignment60', pseudo_centers, scores=pseudo @ pseudo_centers.T)
        evaluate('D2_TES_fused_assignment60', pseudo_centers,
                 scores=.6 * visual @ pseudo_centers.T + .4 * pseudo @ pseudo_centers.T)
        for name, centers in [('visual', visual_centers), ('TES_feature', pseudo_centers), ('TES_token', token_centers)]:
            entropy = entropy_to_source(centers, source, .02).cpu().numpy()
            fixed_d3, rows = center_diagnostics(labels, base_assignments.cpu().numpy(), entropy,
                                                [f'cluster_{i}' for i in range(60)])
            report.setdefault('D3_fixed_visual_memberships', {})[name] = fixed_d3
            write_csv(output / f'{task}_fixed_membership_{name}_centers.csv', rows)

        references = {'WordNet_fixedcache': Path('/media/disk1/fnn/TASC-TES-CICO/cache') /
                       f'officehome_{task}_seed2022_target_classnames.txt'}
        if task == 'CA':
            references['WordNet_CA_historical7632'] = ROOT / ('output/officehome/'
                'runs_2026_1127_122501_officehome_CA_10-5-50_TASC_exp-tasc20_final-0811_OPDA_full/target_classnames.txt')
        for name, path in references.items():
            names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
            evaluate(name, text_features(names), names=names)
            report['methods'][name]['reference_file'] = str(path)
            report['methods'][name]['historical_matched_AMI'] = historical_matched(path.parent / 'log.out')
        continuous = run / 'continuous_centers.pt'
        if continuous.exists():
            saved = torch.load(continuous, map_location='cpu')
            centers = saved['initial_centers'].to(device)
            recomputed = torch.cat((source[saved['retained_source_indices'].to(device)],
                                    encode_cluster_tokens(adapter, saved['cluster_tokens'].to(device))))
            report['continuous_center_reencoding_max_error'] = float((centers - recomputed).abs().max())
            evaluate('actual_continuous_centers', centers, names=saved['names'])
            report['methods']['actual_continuous_centers']['historical_matched_AMI'] = historical_matched(run / 'log.out')
        else:
            path = run / 'target_classnames.txt'
            names = [line.strip() for line in path.read_text().splitlines() if line.strip()]
            evaluate('actual_TES_cycle_words', text_features(names), names=names)
        torch.save({'visual': visual.cpu(), 'pseudo': pseudo.cpu(), 'labels': torch.tensor(labels),
                    'source': source.cpu(), 'centers': centers_to_save,
                    'assignments': assignments_to_save, 'D1_tokens': tokens.cpu()}, output / f'{task}_features.pt')
        (output / f'{task}.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        reports[task] = report
        write_report(output, reports)
        print(f'{task}: saved diagnostics to {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', default=['CA', 'AC', 'AP'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[2022, 2023, 2024])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output', default=str(ROOT / 'output/officehome/tes_diagnostics_D1_D3'))
    main(parser.parse_args())
