import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from easydict import EasyDict
import torch
from torch import nn
import torch.nn.functional as F

from sapphire.train.tes_continuous import build_continuous_centers, encode_cluster_tokens
from sapphire.train.tes_unida import weighted_distillation


class TinyTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_projection = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.lora_projection.weight.copy_(torch.eye(2))

    def forward(self, embedded, tokens):
        return self.lora_projection(embedded[:, 1])


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_dim = 2
        self.clip_model_token_embedding = nn.Embedding(49408, 2)
        self.text_encoder = TinyTextEncoder()


class ContinuousTesTests(unittest.TestCase):
    def test_temperature_applies_only_to_distillation_ce(self):
        pseudo = torch.tensor([[1., 0.]])
        centers = torch.eye(2)
        labels = torch.tensor([1])
        result = weighted_distillation(pseudo, centers, labels, torch.ones(1), temperature=.07)
        expected = F.cross_entropy(pseudo @ centers.T / .07, labels) + 2
        self.assertTrue(torch.allclose(result, expected))

    def test_fixed_tokens_send_gradient_to_text_encoder(self):
        model = TinyModel()
        prompts = torch.tensor([[[1., .5]]])
        result = encode_cluster_tokens(model, prompts)
        result[:, 0].sum().backward()
        self.assertIsNotNone(model.text_encoder.lora_projection.weight.grad)
        self.assertGreater(float(model.text_encoder.lora_projection.weight.grad.abs().sum()), 0)
        self.assertFalse(prompts.requires_grad)

    def test_empty_soft_prompt_batch_is_supported(self):
        features = encode_cluster_tokens(TinyModel(), torch.empty(0, 1, 2))
        self.assertEqual(features.shape, (0, 2))

    def test_continuous_search_saves_centers_without_nouns(self):
        model = TinyModel()
        image = F.normalize(torch.tensor([[1., .02], [1., -.02], [.02, 1.], [-.02, 1.]]), dim=-1)
        state = {'class_weights': torch.tensor([0.]), 'num_words': 1,
                 'projector': {'weight': torch.eye(2), 'bias': torch.zeros(2)}}
        cfg = EasyDict(source_min_weight=.5, merge_min_similarity=.99, seed=2022)
        with TemporaryDirectory() as directory:
            names, centers, shared, tokens = build_continuous_centers(
                model, image, torch.tensor([[1., 0.]]), ['source'], image,
                state, cfg, initial_count=2, log_dir=directory)
            report = json.loads(Path(directory, 'tes_continuous_search.json').read_text())
            saved = torch.load(Path(directory, 'continuous_centers.pt'))
        self.assertEqual(len(names), 2)
        self.assertEqual(len(shared), 0)
        self.assertEqual(report['unknown_samples'], 4)
        self.assertEqual(sum(report['cluster_sizes']), 4)
        self.assertTrue(all(name.startswith('continuous_cluster_') for name in names))
        self.assertTrue(torch.allclose(centers, encode_cluster_tokens(model, tokens)))
        self.assertTrue(torch.equal(tokens.cpu(), saved['cluster_tokens']))


if __name__ == '__main__':
    unittest.main()
