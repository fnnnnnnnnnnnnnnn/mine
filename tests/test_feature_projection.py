import unittest

import torch
from torch import nn

from sapphire.models.feature_projection import FeatureProjectionBank, visual_features_with_patches


class TinyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Identity()
        self.ln_post = nn.Identity()
        self.proj = torch.eye(2)

    def forward(self, images):
        # A CLIP-like sequence: CLS followed by three image patches.
        tokens = torch.cat((images.mean(1, keepdim=True), images), dim=1)
        return self.transformer(tokens.transpose(0, 1))[0]


class FeatureProjectionTests(unittest.TestCase):
    def test_matching_class_reconstructs_better(self):
        bank = FeatureProjectionBank(ridge=0.1).fit({
            0: torch.tensor([[1., 0.], [1., 0.]]),
            1: torch.tensor([[0., 1.], [0., 1.]]),
        })
        scores = bank.score(torch.tensor([[[1., 0.]], [[0., 1.]]]), num_classes=2)
        self.assertEqual(scores.argmax(-1).tolist(), [0, 1])
        self.assertTrue(torch.isfinite(scores).all())

    def test_low_rank_score_matches_ridge_solution(self):
        support = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
        query = torch.tensor([[[1., 1., 1.]]])
        ridge = 0.5
        bank = FeatureProjectionBank(ridge=ridge).fit({0: support})
        normalized_query = torch.nn.functional.normalize(query, dim=-1)
        coefficient = normalized_query @ support.T
        gram = support @ support.T + ridge * torch.eye(2)
        expected_reconstruction = torch.linalg.solve(gram, coefficient.transpose(1, 2))
        expected_reconstruction = expected_reconstruction.transpose(1, 2) @ support
        expected = -(normalized_query - expected_reconstruction).square().sum(-1).mean(-1)
        self.assertTrue(torch.allclose(bank.score(query, 1)[:, 0], expected))

    def test_hook_captures_patches_and_is_removed(self):
        visual = TinyVisual()
        images = torch.tensor([[[1., 0.], [0., 1.], [1., 0.]]])
        global_features, patches = visual_features_with_patches(visual, images, 2)
        self.assertEqual(global_features.shape, (1, 2))
        self.assertEqual(patches.shape, (1, 2, 2))
        self.assertEqual(len(visual.transformer._forward_hooks), 0)

    def test_invalid_support_is_rejected(self):
        with self.assertRaises(ValueError):
            FeatureProjectionBank(ridge=0)
        with self.assertRaises(ValueError):
            FeatureProjectionBank().fit({})


if __name__ == '__main__':
    unittest.main()
