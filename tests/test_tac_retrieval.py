import unittest

import torch

from sapphire.train.tac_retrieval import retrieve_tac_nouns, reverse_assign_nouns


class TacRetrievalTests(unittest.TestCase):
    def test_reverse_assignment_favors_cluster_specific_names_over_hubs(self):
        prototypes = torch.eye(3)[:2]
        nouns = torch.tensor([[.8, .6, 0.], [.6, -.3, .74162], [0., 1., 0.]])
        chosen = reverse_assign_nouns(prototypes, nouns, top_per_cluster=1)
        self.assertEqual([indices for indices, _ in chosen], [[1], [2]])

    def test_retrieval_excludes_source_names_and_repeated_spellings(self):
        visual = torch.eye(2).repeat(4, 1)
        nouns = torch.tensor([[1., 0.], [1., .01], [1., .02], [0., 1.]])
        expected = {'water bottle', 'table'}
        features, names, report = retrieve_tac_nouns(
            visual, nouns, ['known_class', 'water bottle', 'Water_Bottle', 'table'],
            ['Known Class'], cluster_count=2, top_per_cluster=3, seed=2022, n_init=1)
        self.assertEqual(set(names), expected)
        self.assertEqual(features.shape, (2, 2))
        self.assertEqual(sum(row['size'] for row in report), len(visual))


if __name__ == '__main__':
    unittest.main()
