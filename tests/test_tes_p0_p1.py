import unittest
import torch
import torch.nn.functional as F

from scripts.experiment_tes_p0_p1 import shift_soft_centers, token_means, zscore_centers


class P0P1Tests(unittest.TestCase):
    def test_standardization_uses_all_rows_and_handles_constant_center(self):
        values = torch.tensor([[1., 4.], [2., 4.], [3., 4.]])
        result = zscore_centers(values)
        self.assertTrue(torch.allclose(result.mean(0), torch.zeros(2)))
        self.assertAlmostEqual(float(result[:, 0].std(unbiased=False)), 1., places=6)
        self.assertTrue(torch.equal(result[:, 1], torch.zeros(3)))

    def test_shift_preserves_real_text_anchors(self):
        centers = torch.eye(2)
        result = shift_soft_centers(centers, torch.tensor([True, False]),
                                   torch.tensor([.2, .4]), torch.tensor([.1, .1]))
        self.assertTrue(torch.equal(result[0], centers[0]))
        self.assertTrue(torch.allclose(result[1], F.normalize(torch.tensor([-.1, .7]), dim=0)))

    def test_empty_cluster_keeps_previous_tokens_without_labels(self):
        visual = torch.tensor([[1., 0.], [0., 1.]])
        previous = torch.tensor([[[9., 9.]], [[8., 8.]]])
        projector = {'weight': torch.eye(2), 'bias': torch.zeros(2)}
        tokens, empty = token_means(visual, torch.tensor([0, 0]), previous, projector, 1)
        self.assertEqual(empty, [1])
        self.assertTrue(torch.equal(tokens[0], torch.tensor([[.5, .5]])))
        self.assertTrue(torch.equal(tokens[1], previous[1]))


if __name__ == '__main__':
    unittest.main()
