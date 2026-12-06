"""Frozen-feature P0 score diagnosis/calibration and P1 WordNet-initialized TES refinement.

Target labels are used only after each update to calculate metrics. Iteration 3
is predeclared for P1's pass criterion; all intermediate results are reported.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_tes_d1_d3 import (
    auc, center_diagnostics, clustering_metrics, entropy_to_source, write_csv,
)


def zscore_centers(similarities, eps=1e-6):
    """Population statistics across all target images, never by GT subset."""
    return ((similarities - similarities.mean(0)) /
            similarities.std(0, unbiased=False).clamp_min(eps))


def shift_soft_centers(centers, real_text_mask, visual_mean, wordnet_mean):
    shifted = centers.clone()
    shifted[~real_text_mask] = F.normalize(
        centers[~real_text_mask] - (visual_mean - wordnet_mean), dim=-1)
    return shifted


def score_components(visual, source, centers, calibration='raw', temperature=.02):
    target_cosine = visual @ centers.T
    source_cosine = visual @ source.T
    t2s_ent = entropy_to_source(centers, source, temperature)
    s2t_ent = entropy_to_source(source, centers, temperature)
    target_scores, source_scores = target_cosine, source_cosine
    if calibration in ('target_zscore', 'both_zscore'):
        target_scores = zscore_centers(target_scores)
    if calibration == 'both_zscore':
        source_scores = zscore_centers(source_scores)
    scores = {'MS-s': -source_scores.max(-1).values,
              'MS-t': target_scores.max(-1).values,
              'MS-s-w/ent': -(source_scores * (1 - s2t_ent)).max(-1).values,
              'MS-t-w/ent': (target_scores * t2s_ent).max(-1).values}
    scores['UniMS'] = scores['MS-t-w/ent'] + scores['MS-s-w/ent']
    return scores, target_scores, target_cosine, t2s_ent, s2t_ent


def winner_statistics(scores, raw_cosine, real_text_mask, unknown):
    assignments = scores.argmax(-1)
    raw_winner = raw_cosine.gather(1, assignments[:, None]).squeeze(1)
    rows = []
    for group_name, group in [('known', ~unknown), ('unknown', unknown)]:
        real = real_text_mask[assignments[group]]
        selected_cosine = raw_winner[group]
        row = {'group': group_name, 'images': int(group.sum()),
               'real_text_top1_percent': float(real.float().mean() * 100),
               'soft_top1_percent': float((~real).float().mean() * 100),
               'winning_raw_cosine_mean': float(selected_cosine.mean())}
        for name, mask in [('real_text', real_text_mask), ('soft', ~real_text_mask)]:
            row[f'{name}_max_raw_cosine_mean'] = (
                float(raw_cosine[group][:, mask].max(-1).values.mean()) if mask.any() else None)
            winner_type = real if name == 'real_text' else ~real
            row[f'{name}_winning_raw_cosine_mean'] = (
                float(selected_cosine[winner_type].mean()) if winner_type.any() else None)
        rows.append(row)
    return rows


def token_means(visual, assignments, previous_tokens, projector, num_words):
    """KMeans-style update with frozen membership; preserve empty centers."""
    tokens = previous_tokens.clone()
    empty = []
    for index in range(len(tokens)):
        members = assignments == index
        if not members.any():
            empty.append(index)
            continue
        mean = visual[members].mean(0)
        tokens[index] = F.linear(mean, projector['weight'], projector['bias']).view(num_words, -1)
    return tokens, empty


def format_value(value):
    return 'NA' if value is None else f'{value:.2f}'


def write_report(output, reports):
    scores, winners, scales, p1_rows = [], [], [], []
    for task, report in reports.items():
        for name, entry in report['P0'].items():
            scores.append({'task': task, 'method': name, **entry['AUROC'],
                           'delta_UniMS_vs_WordNet': entry['delta_UniMS_vs_WordNet'],
                           'passes_within_1point': entry['passes_within_1point']})
            winners.extend({'task': task, 'method': name, **row} for row in entry['winners'])
            scales.extend({'task': task, 'method': name, **row} for row in entry['scales'])
        p1_rows.extend({'task': task, **entry} for entry in report['P1'])
    write_csv(output / 'P0_scores.csv', scores)
    write_csv(output / 'P0_top1_types.csv', winners)
    write_csv(output / 'P0_similarity_scales.csv', scales)
    write_csv(output / 'P1_iterations.csv', p1_rows)
    lines = ['# TES P0 / P1 frozen-feature experiments', '',
             'No Stage-2 training, target-label-based updates, GMM fitting or parameter selection.',
             'All AUROCs use target-private as positive and preserve score direction.', '',
             '## P0 component AUROC', '',
             '| Task | Method | MS-s | MS-t | MS-s-w/ent | MS-t-w/ent | UniMS | Delta vs WordNet |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in scores:
        values = [row['task'], row['method']] + [format_value(row[key]) for key in
                  ['MS-s', 'MS-t', 'MS-s-w/ent', 'MS-t-w/ent', 'UniMS', 'delta_UniMS_vs_WordNet']]
        lines.append('| ' + ' | '.join(values) + ' |')
    lines += ['', '## P1 WordNet-initialized refinement', '',
              '| Task | Iteration | AMI | Delta vs WordNet | Changed assignments % | Empty retained | UniMS AUROC |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for row in p1_rows:
        lines.append('| ' + ' | '.join([row['task'], str(row['iteration']), format_value(row['AMI']),
                     format_value(row['delta_AMI_vs_WordNet']), format_value(row['changed_percent']),
                     str(row['empty_centers']), format_value(row['UniMS_AUROC'])]) + ' |')
    passed = sum(report['P1'][-1]['delta_AMI_vs_WordNet'] > 0 for report in reports.values())
    ap_delta = reports.get('AP', {}).get('P1', [{}])[-1].get('delta_AMI_vs_WordNet')
    complete = set(reports) == {'CA', 'AC', 'AP'}
    summary = {'P1_predeclared_iteration': 3, 'P1_improving_directions': passed,
               'P1_AP_delta_AMI': ap_delta,
               'P1_passes_requested_criterion': bool(complete and passed >= 2 and ap_delta is not None and ap_delta >= -.5),
               'P1_all_directions_non_degrading': bool(complete and all(
                   report['P1'][-1]['delta_AMI_vs_WordNet'] >= 0 for report in reports.values())),
               'P0_controlled_mixed_both_zscore_pass_by_direction': {
                   task: report['P0']['controlled_mixed_both_zscore']['passes_within_1point']
                   for task, report in reports.items()},
               'P0_actual_continuous_both_zscore_pass_by_direction': {
                   task: report['P0']['actual_continuous_both_zscore']['passes_within_1point']
                   for task, report in reports.items() if 'actual_continuous_both_zscore' in report['P0']},
               'separate_scoring_is_identity_control': True}
    (output / 'criteria.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    lines += ['', f'P1 predeclared iteration 3: {passed} directions improve.',
              f'AP delta: {format_value(ap_delta)}. Complete three-direction criterion passed: '
              f'{complete and passed >= 2 and ap_delta is not None and ap_delta >= -.5}.', '',
              '## Definitions', '',
              '- Primary CA reference is the historical WordNet run with AMI 76.32; AC/AP use original fixed-cache WordNet.',
              '- controlled_mixed: retains source-name text anchors and replaces other WordNet anchors by TES token means of their original assigned images.',
              '- actual_continuous: saved current continuous centers (available for AC/AP); source anchors are real text, remaining anchors are soft.',
              '- target_zscore: each target-center cosine column is standardized using all target images; both_zscore also standardizes source columns.',
              '- gap_shift: subtract mean(target image features) - mean(WordNet target anchors) from soft centers only, normalize, and recompute both relation entropies.',
              '- separate_scoring: clustering may use TES centers, but UniMS uses original WordNet anchors and entropies. Equality to WordNet is by construction, not an improvement claim.',
              '- P1 updates all nonempty cluster centers with mean TES tokens, encodes and normalizes, and reassigns using visual cosine for exactly 3 iterations. Empty centers preserve their preceding representation.',
              '- Center counts and initial memberships are inherited from WordNet; no K=60 assumption is used.',
              '- P0 pass: UniMS AUROC no more than 1 point below WordNet. P1 pass: iteration 3 improves at least two directions and AP drops no more than 0.5 AMI.',
              '- P0 scales/top-1 shares and individual center diagnostics are saved as CSV; tensors and per-task provenance are also saved.',
              '- CA TES checkpoint uses target distillation weight 1 and temperature 1; AC/AP use weight 0 and temperature 0.07. Comparisons are paired within each direction.', '']
    (output / 'results.md').write_text('\n'.join(lines))


class FrozenTextEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, embedded, tokens):
        x = embedded + self.model.positional_embedding
        x = self.model.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.model.ln_final(x)
        return x[torch.arange(len(x), device=x.device), tokens.argmax(-1)] @ self.model.text_projection


@torch.no_grad()
def main(args):
    import clip
    from sapphire.train.tes_continuous import encode_cluster_tokens

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    inputs, output = Path(args.inputs), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, output / Path(__file__).name)
    model, _ = clip.load(str(ROOT / 'data/models/clip/ViT-B-16.pt'), device=device, jit=False)
    model = model.float().eval().requires_grad_(False)
    adapter = SimpleNamespace(clip_model_token_embedding=model.token_embedding,
                              text_encoder=FrozenTextEncoder(model), feature_dim=512)
    reports = {}
    for task in args.tasks:
        info = json.loads((inputs / f'{task}.json').read_text())
        cached = torch.load(inputs / f'{task}_features.pt', map_location='cpu')
        checkpoint_path = Path(info['TES_run']) / 'tes_unida.pt'
        state = torch.load(checkpoint_path, map_location='cpu')
        projector = {key: value.to(device) for key, value in state['projector'].items()}
        visual, source = cached['visual'].to(device), cached['source'].to(device)
        labels = cached['labels'].numpy()
        unknown = torch.tensor(labels >= 15, device=device)
        reference_name = 'WordNet_CA_historical7632' if task == 'CA' else 'WordNet_fixedcache'
        original = cached['centers'][reference_name].to(device)
        initial = cached['assignments'][reference_name].to(device)
        wordnet_path = Path(info['methods'][reference_name]['reference_file'])
        wordnet_names = wordnet_path.read_text().splitlines()
        normalized_source = {name.lower().replace('_', ' ') for name in state['source_classnames']}
        real_text_mask = torch.tensor([name.lower().replace('_', ' ') in normalized_source
                                       for name in wordnet_names], device=device)
        count, words = len(original), state['num_words']
        tokens = visual.new_zeros(count, words, model.token_embedding.embedding_dim)
        first_tokens, initial_empty = token_means(visual, initial, tokens, projector, words)
        if initial_empty:
            raise ValueError('Initial WordNet has empty centers: handle explicitly before replacing centers')
        first_soft = encode_cluster_tokens(adapter, first_tokens)
        controlled_mixed = torch.where(real_text_mask[:, None], original, first_soft)
        baseline_scores = score_components(visual, source, original)[0]
        reference_auc = auc(labels >= 15, baseline_scores['UniMS'].cpu().numpy())
        expected_auc = info['methods'][reference_name]['sample_UniMS_AUROC']
        if abs(reference_auc - expected_auc) > .01:
            raise AssertionError(f'WordNet UniMS reproduction failed: {reference_auc} vs {expected_auc}')
        report = {'task': task, 'stage': 'frozen_before_stage2', 'TES_checkpoint': str(checkpoint_path),
                  'TES_config': info['TES_config'], 'WordNet_reference': str(wordnet_path),
                  'WordNet_AMI': clustering_metrics(labels, initial.cpu().numpy())['AMI'],
                  'WordNet_UniMS_AUROC': reference_auc, 'initial_centers': count,
                  'label_use': 'evaluation only; no model/threshold selection', 'P0': {}, 'P1': []}
        saved_centers, saved_assignments = {}, {}

        def evaluate_p0(name, centers, real_mask, calibration='raw'):
            scores, target_scores, cosine, t2s, s2t = score_components(
                visual, source, centers, calibration=calibration)
            metrics = {key: auc(labels >= 15, value.cpu().numpy()) for key, value in scores.items()}
            scales = []
            for kind, mask in [('real_text', real_mask), ('soft', ~real_mask)]:
                if mask.any():
                    scales.append({'type': kind, 'centers': int(mask.sum()),
                                   'mean_cosine_over_images_centers': float(cosine[:, mask].mean()),
                                   'mean_center_cosine_std': float(cosine[:, mask].std(0, unbiased=False).mean()),
                                   'mean_t2s_ent': float(t2s[mask].mean())})
            assignment = target_scores.argmax(-1)
            d3, center_rows = center_diagnostics(labels, assignment.cpu().numpy(), t2s.cpu().numpy(),
                                                [f'{name}_{i}' for i in range(len(centers))])
            for index, row in enumerate(center_rows):
                row.update({'type': 'real_text' if bool(real_mask[index]) else 'soft',
                            'cosine_mean_all_images': float(cosine[:, index].mean()),
                            'cosine_std_all_images': float(cosine[:, index].std(unbiased=False))})
            write_csv(output / f'{task}_{name}_centers.csv', center_rows)
            delta = metrics['UniMS'] - reference_auc
            report['P0'][name] = {'AUROC': metrics, 'delta_UniMS_vs_WordNet': delta,
                                  'passes_within_1point': delta >= -1,
                                  'winners': winner_statistics(target_scores, cosine, real_mask, unknown),
                                  'scales': scales, 'D3': d3,
                                  's2t_ent': s2t.cpu().tolist(), 't2s_ent': t2s.cpu().tolist()}
            print(task, 'P0', name, metrics, flush=True)
            return metrics

        evaluate_p0('WordNet_raw', original, torch.ones(count, dtype=torch.bool, device=device))
        sets = {'controlled_mixed': (controlled_mixed, real_text_mask),
                'controlled_all_soft': (first_soft, torch.zeros_like(real_text_mask))}
        if 'actual_continuous_centers' in cached['centers']:
            actual = cached['centers']['actual_continuous_centers'].to(device)
            saved = torch.load(Path(info['TES_run']) / 'continuous_centers.pt', map_location='cpu')
            mask = torch.arange(len(actual), device=device) < len(saved['retained_source_indices'])
            sets['actual_continuous'] = (actual, mask)
        for name, (centers, real_mask) in sets.items():
            evaluate_p0(name + '_raw', centers, real_mask)
            evaluate_p0(name + '_target_zscore', centers, real_mask, 'target_zscore')
            evaluate_p0(name + '_both_zscore', centers, real_mask, 'both_zscore')
            shifted = shift_soft_centers(centers, real_mask, visual.mean(0), original.mean(0))
            evaluate_p0(name + '_gap_shift', shifted, real_mask)
        # P0(c): this intentionally preserves the exact original scoring path.
        report['P0']['separate_scoring'] = {
            **report['P0']['WordNet_raw'], 'note': 'Uses original WordNet anchors for scoring; equality by construction.'}
        assignments, preceding_centers, preceding_tokens = initial.clone(), original.clone(), tokens
        for iteration in range(1, 4):
            updated_tokens, empty = token_means(visual, assignments, preceding_tokens, projector, words)
            centers = encode_cluster_tokens(adapter, updated_tokens)
            if empty:
                centers[empty] = preceding_centers[empty]
            next_assignments = (visual @ centers.T).argmax(-1)
            components = score_components(visual, source, centers)[0]
            metrics = clustering_metrics(labels, next_assignments.cpu().numpy())
            row = {'iteration': iteration, **metrics,
                   'delta_AMI_vs_WordNet': metrics['AMI'] - report['WordNet_AMI'],
                   'changed_percent': float((assignments != next_assignments).float().mean() * 100),
                   'empty_centers': len(empty),
                   'UniMS_AUROC': auc(labels >= 15, components['UniMS'].cpu().numpy()),
                   'separate_scoring_UniMS_AUROC': reference_auc}
            report['P1'].append(row)
            saved_centers[f'iteration_{iteration}'] = centers.cpu()
            saved_assignments[f'iteration_{iteration}'] = next_assignments.cpu()
            print(task, 'P1', row, flush=True)
            assignments, preceding_tokens, preceding_centers = next_assignments, updated_tokens, centers
        reports[task] = report
        (output / f'{task}.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        torch.save({'centers': saved_centers, 'assignments': saved_assignments,
                    'final_tokens': preceding_tokens.cpu(), 'initial_WordNet_assignments': initial.cpu()},
                   output / f'{task}_refinement.pt')
        write_report(output, reports)
    print(f'Results: {output / "results.md"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', default=str(ROOT / 'output/officehome/tes_diagnostics_D1_D3'))
    parser.add_argument('--output', default=str(ROOT / 'output/officehome/tes_experiments_P0_P1'))
    parser.add_argument('--tasks', nargs='+', default=['CA', 'AC', 'AP'])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    main(parser.parse_args())
