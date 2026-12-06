"""Score-only comparison on the same initial centers and images as P0."""

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_tes_d1_d3 import auc, write_csv
from scripts.experiment_tes_p0_p1 import score_components, zscore_centers


def minmax_entropy(entropy):
    span = entropy.max() - entropy.min()
    if span <= 1e-8:
        return entropy
    return (entropy - entropy.min()) / span


def calibration_scores(visual, source, centers, temperature=.02):
    raw, _, cosine, t2s, s2t = score_components(visual, source, centers, temperature=temperature)
    source_cosine = visual @ source.T
    return {
        'UniMS_raw': raw['UniMS'],
        'zscore_UniMS': ((zscore_centers(cosine) * t2s).amax(1)
                       - (zscore_centers(source_cosine) * (1 - s2t)).amax(1)),
        'S1_expected_unknown_mass': (cosine / temperature).softmax(1) @ t2s,
        'S2_zscore_minmax_entropy': ((zscore_centers(cosine) * minmax_entropy(t2s)).amax(1)
                                    - (zscore_centers(source_cosine) * (1 - minmax_entropy(s2t))).amax(1)),
    }


def main():
    torch.set_num_threads(4)
    output = ROOT / 'output/officehome/tes_score_and_manifold_seed2022'
    output.mkdir(parents=True, exist_ok=True)
    diagnostics = ROOT / 'output/officehome/tes_diagnostics_D1_D3'
    p0 = ROOT / 'output/officehome/tes_experiments_P0_P1'
    rows = []
    for task in ('CA', 'AC', 'AP'):
        data = torch.load(diagnostics / f'{task}_features.pt', map_location='cpu')
        old = json.loads((p0 / f'{task}.json').read_text())
        wordnet_key = 'WordNet_CA_historical7632' if task == 'CA' else 'WordNet_fixedcache'
        if task == 'CA':
            refinement = torch.load(p0 / 'CA_refinement.pt', map_location='cpu')
            info = json.loads((diagnostics / 'CA.json').read_text())
            checkpoint = torch.load(Path(info['TES_run']) / 'tes_unida.pt', map_location='cpu')
            source_names = {name.lower().replace('_', ' ') for name in checkpoint['source_classnames']}
            names = Path(old['WordNet_reference']).read_text().splitlines()
            real = torch.tensor([name.lower().replace('_', ' ') in source_names for name in names])
            mixed = torch.where(real[:, None], data['centers'][wordnet_key], refinement['centers']['iteration_1'])
            key = 'controlled_mixed'
        else:
            mixed = data['centers']['actual_continuous_centers']
            key = 'actual_continuous'
        positive = data['labels'].numpy() >= len(data['source'])
        for variant, centers in ((key, mixed), ('WordNet', data['centers'][wordnet_key])):
            scores = {name: auc(positive, value.numpy()) for name, value in
                      calibration_scores(data['visual'], data['source'], centers).items()}
            if variant == 'WordNet':
                reference = old['WordNet_UniMS_AUROC']
                assert abs(scores['UniMS_raw'] - reference) < .02
            else:
                reference = old['P0'][key + '_both_zscore']['AUROC']['UniMS']
                assert abs(scores['zscore_UniMS'] - reference) < .02, (task, scores, reference)
            rows.append({'task': task, 'centers': variant, **scores})
    write_csv(output / 'score_calibration.csv', rows)
    header = ('| Direction | Centers | Original UniMS | Z-score UniMS | S1 | S2 |\n'
              '|---|---|---:|---:|---:|---:|\n')
    table = '\n'.join(f"| {r['task']} | {r['centers']} | {r['UniMS_raw']:.2f} | {r['zscore_UniMS']:.2f} | "
                      f"{r['S1_expected_unknown_mass']:.2f} | {r['S2_zscore_minmax_entropy']:.2f} |" for r in rows)
    (output / 'score_calibration.md').write_text(
        '# Zero-training score calibration\n\n' + header + table + '\n\n'
        'S1 computes the softmax-weighted expectation of target-to-source entropy using raw cosine at temperature .02.\n'
        'S2 standardizes source and target cosine columns over all target images, and separately min-max normalizes '
        'the two relation entropy vectors before applying UniMS. Constant entropy vectors retain their original weights.\n'
        'AUROC uses the private class as positive. Target labels enter evaluation only.\n')
    print(header + table)


if __name__ == '__main__':
    main()
