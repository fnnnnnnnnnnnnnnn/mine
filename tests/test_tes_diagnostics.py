import unittest
import numpy as np
from scripts.diagnose_tes_d1_d3 import center_diagnostics


class EntropyDiagnosticTests(unittest.TestCase):
    def test_empty_centers_and_mixed_ties_are_not_labeled_shared(self):
        labels = np.array([0, 0, 15, 16, 0, 15])
        assignments = np.array([0, 0, 1, 1, 2, 2])
        result, rows = center_diagnostics(labels, assignments, [.1, .9, .5, .4],
                                          ['shared', 'private', 'tie', 'empty'])
        self.assertEqual(result['center_AUROC'], 100)
        self.assertEqual(result['empty_centers'], 1)
        self.assertEqual(result['shared_majority_centers'], 1)
        self.assertEqual(result['private_majority_centers'], 1)
        self.assertTrue(rows[2]['binary_tie'])
        self.assertIsNone(rows[3]['private_majority'])

    def test_bad_entropy_direction_is_not_reversed(self):
        result, _ = center_diagnostics(np.array([0, 15]), np.array([0, 1]),
                                        [.9, .1], ['shared', 'private'])
        self.assertEqual(result['center_AUROC'], 0)
        self.assertEqual(result['sample_assigned_entropy_AUROC'], 0)


if __name__ == '__main__':
    unittest.main()
