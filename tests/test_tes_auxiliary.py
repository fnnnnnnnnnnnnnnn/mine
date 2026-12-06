import unittest
import torch
from torch import nn

from sapphire.train.tes_auxiliary import fixed_teacher_kl, validate_cache, warmup_weight


class TesAuxiliaryTests(unittest.TestCase):
    def test_student_updates_while_teacher_and_anchors_receive_no_gradient(self):
        student = nn.Linear(2, 2, bias=False)
        anchors = torch.eye(2, requires_grad=True)
        teacher = torch.tensor([[.9, .1], [.2, .8]], requires_grad=True)
        inputs = torch.tensor([[1., .2], [.3, 1.]])
        before = teacher.detach().clone()
        loss = fixed_teacher_kl(student(inputs), anchors, teacher, .1)
        loss.backward()
        self.assertGreater(float(student.weight.grad.abs().sum()), 0)
        self.assertIsNone(teacher.grad)
        self.assertIsNone(anchors.grad)
        self.assertTrue(torch.equal(before, teacher.detach()))

    def test_teacher_cache_rejects_wrong_image_order(self):
        cache = {'classnames': ['a', 'b'], 'image_paths': ['x', 'y'],
                 'temperature': .1, 'probabilities': torch.tensor([[.8, .2], [.2, .8]])}
        validate_cache(cache, ['a', 'b'], ['x', 'y'], .1)
        with self.assertRaisesRegex(ValueError, 'image order'):
            validate_cache(cache, ['a', 'b'], ['y', 'x'], .1)

    def test_consistency_warmup_does_not_change_initial_update(self):
        self.assertEqual(warmup_weight(0, .05, 1000), 0)
        self.assertEqual(warmup_weight(500, .05, 1000), .025)
        self.assertEqual(warmup_weight(1000, .05, 1000), .05)
        self.assertEqual(warmup_weight(9999, .05, 1000), .05)


if __name__ == '__main__':
    unittest.main()
