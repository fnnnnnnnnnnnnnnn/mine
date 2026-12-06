import unittest
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import json
import numpy as np

import torch

from easydict import EasyDict
from sapphire.train.tes_semantic_search import (
    select_source_centers, select_unknown_centers_cycle,
    select_unknown_voters, tes_semantic_search,
)


class TestTesSourceSelection(unittest.TestCase):
    def test_top1_votes_do_not_count_one_image_for_every_similar_class(self):
        sources = torch.eye(3)
        images = torch.tensor(
            [[1.0, 0.7, 0.7]] * 4
            + [[0.7, 1.0, 0.7]] * 3
            + [[0.7, 0.7, 1.0]] * 2
            + [[1.0, 1.0, 1.0]]
        )
        images = torch.nn.functional.normalize(images, dim=1)
        cfg = {
            'source_softmax_temperature': 0.02,
            'source_max_normalized_entropy': 0.6,
            'source_min_top1_probability': 0.5,
            'source_min_samples': 1,
            'source_min_fraction': 0,
        }

        retained, report = select_source_centers(
            images, sources, torch.tensor([0.9, 0.75, 0.1]), cfg)

        self.assertEqual(report['valid_top1_votes'], [4, 3, 2])
        self.assertEqual(report['valid_images'], 9)
        self.assertEqual(report['total_votes'], 9)
        self.assertEqual(retained.tolist(), [True, True, False])

    def test_transferability_breaks_equal_vote_counts(self):
        sources = torch.eye(2)
        images = torch.tensor([[1.0, 0.0], [1.0, 0.0],
                               [0.0, 1.0], [0.0, 1.0]])
        cfg = {
            'source_softmax_temperature': 0.02,
            'source_max_normalized_entropy': 0.6,
            'source_min_top1_probability': 0.5,
            'source_min_samples': 1,
            'source_min_fraction': 0,
        }

        retained, report = select_source_centers(
            images, sources, torch.tensor([0.1, 0.9]), cfg)

        self.assertEqual(report['valid_top1_votes'], [2, 2])
        self.assertEqual(retained.tolist(), [False, True])

    def test_unknown_voting_uses_fused_entropy_over_retained_sources(self):
        sources = torch.eye(2)
        images = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        pseudo = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        cfg = {
            'unknown_entropy_temperature': 0.02,
            'unknown_entropy_threshold': 0.30,
            'unknown_image_weight': 0.50,
        }

        unknown, report = select_unknown_voters(images, pseudo, sources, cfg)

        self.assertEqual(unknown.tolist(), [False, True])
        self.assertEqual(report['retained_source_count'], 2)
        self.assertAlmostEqual(report['entropy']['max'], 1.0)
        self.assertFalse(report['fallback_all_images'])

    def test_unknown_voting_handles_fewer_than_two_source_centers(self):
        images = torch.eye(2)
        for sources in (torch.empty((0, 2)), torch.tensor([[1.0, 0.0]])):
            unknown, report = select_unknown_voters(images, images, sources, {})
            self.assertEqual(unknown.tolist(), [True, True])
            self.assertTrue(report['fallback_all_images'])
            self.assertIsNone(report['entropy'])

    def test_cycle_selection_requires_top1_support(self):
        sources = torch.tensor([[1.0, 0.0, 0.0]])
        candidates = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        images = torch.stack([candidates[0]] * 4 + [candidates[1]] * 2)

        retained, report = select_unknown_centers_cycle(
            images, images, sources, candidates, {}, total_images=1000)

        self.assertEqual(report['minimum_support'], 3)
        self.assertEqual([row['support'] for row in report['candidates']], [4, 2])
        self.assertEqual(retained.tolist(), [True, False])
        self.assertEqual(report['candidates'][1]['reason'], 'low_support')

    def test_cycle_selection_rejects_cross_modal_mismatch(self):
        sources = torch.tensor([[1.0, 0.0]])
        candidates = torch.tensor([[0.0, 1.0]])
        images = sources.repeat(3, 1)
        pseudo = torch.tensor([[-0.4, math.sqrt(0.84)]]).repeat(3, 1)

        retained, report = select_unknown_centers_cycle(
            images, pseudo, sources, candidates, {}, total_images=1000)

        self.assertEqual(report['candidates'][0]['support'], 3)
        self.assertEqual(report['candidates'][0]['visual_top1_index'], 0)
        self.assertEqual(report['candidates'][0]['pseudo_top1_index'], 1)
        self.assertEqual(report['candidates'][0]['reason'], 'prototype_mismatch')
        self.assertEqual(retained.tolist(), [False])

    def test_cycle_selection_rejects_high_prototype_entropy(self):
        sources = torch.tensor([[1.0, 0.0]])
        candidates = torch.tensor([[math.cos(0.01), math.sin(0.01)]])
        images = candidates.repeat(3, 1)

        retained, report = select_unknown_centers_cycle(
            images, images, sources, candidates, {}, total_images=1000)

        self.assertEqual(report['candidates'][0]['support'], 3)
        self.assertEqual(report['candidates'][0]['visual_top1_index'], 1)
        self.assertEqual(report['candidates'][0]['reason'], 'high_prototype_entropy')
        self.assertEqual(retained.tolist(), [False])

    def test_search_records_source_decisions_and_uses_them_for_unknown_voting(self):
        sources = torch.eye(3)
        pseudo = torch.nn.functional.normalize(torch.tensor(
            [[1.0, 0.7, 0.7]] * 4
            + [[0.7, 1.0, 0.7]] * 3
            + [[0.7, 0.7, 1.0]] * 2), dim=1)
        nouns = torch.nn.functional.normalize(torch.tensor([[0.0, 0.0, 1.0]]), dim=1)
        cfg = EasyDict({
            'source_softmax_temperature': 0.02,
            'source_max_normalized_entropy': 0.6,
            'source_min_top1_probability': 0.5,
            'source_min_samples': 1,
            'source_min_fraction': 0,
            'unknown_entropy_temperature': 0.02,
            'unknown_entropy_threshold': 0.30,
            'unknown_image_weight': 0.50,
            'votes_per_image': 1,
            'candidate_pool': 1,
            'feature_batch_size': 4,
            'min_wordnet_depth': 0,
            'text_nms_similarity': 0.85,
            'max_metric_samples': 9,
            'pseudo_metric_weight': 0.5,
        })
        with TemporaryDirectory() as directory, patch(
            'sapphire.train.tes_semantic_search.prune_wordnet_candidates',
            return_value=[0],
        ):
            tes_semantic_search(
                pseudo, pseudo, sources, ['a', 'b', 'c'], nouns,
                np.array(['novel']), cfg,
                {'loss_t_im_ent': 1.0, 'loss_t_im_div': 0.6},
                metric_temp=0.01, log_dir=directory,
                source_transferability=torch.tensor([0.9, 0.75, 0.1]),
            )
            report = json.loads(Path(directory, 'tes_semantic_search.json').read_text())
            cfg.unknown_center_selection = 'cycle'
            cfg.cycle_min_samples = 2
            cfg.cycle_min_fraction = 0
            cfg.cycle_max_normalized_entropy = 1.0
            tes_semantic_search(
                pseudo, pseudo, sources, ['a', 'b', 'c'], nouns,
                np.array(['novel']), cfg,
                {'loss_t_im_ent': 1.0, 'loss_t_im_div': 0.6},
                metric_temp=0.01, log_dir=directory,
                source_transferability=torch.tensor([0.9, 0.75, 0.1]),
            )
            cycle_report = json.loads(Path(directory, 'tes_semantic_search.json').read_text())
        self.assertEqual(report['source_selection']['total_votes'], 9)
        self.assertEqual([row['retained'] for row in report['source']],
                         [True, True, False])
        self.assertEqual([row['valid_top1_votes'] for row in report['source']],
                         [4, 3, 2])
        self.assertEqual(report['unknown_samples'], 2)
        self.assertEqual(report['unknown_selection']['retained_source_count'], 2)
        self.assertEqual(report['candidate_pool'][0]['votes'], 2)
        self.assertEqual(cycle_report['unknown_center_selection']['method'], 'top1_cycle')
        self.assertEqual(cycle_report['unknown_center_selection']['candidates'][0]['support'], 2)
        self.assertIn('novel', cycle_report['selected_names'])


if __name__ == '__main__':
    unittest.main()
