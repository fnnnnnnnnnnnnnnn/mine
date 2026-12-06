import unittest
from types import SimpleNamespace

import clip
import torch
from torch import nn
import torch.nn.functional as F

from sapphire.train.tes_manifold import centered_noun_scores, cross_modal_kl, gate_centers
from sapphire.train.tes_unida import TextEmbeddingSynthesizer
from train_sapphire_TASC import select_tasc_source_centers


class RecordingEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.zeros(77, 4))

    def forward(self, embeddings, tokens):
        self.embeddings, self.tokens = embeddings.detach(), tokens
        return embeddings.sum(1)


class ManifoldTests(unittest.TestCase):
    def test_template_uses_real_prefix_and_suffix_and_normalizes_soft_slots(self):
        model = SimpleNamespace(clip_model_token_embedding=nn.Embedding(49408, 4),
                                text_encoder=RecordingEncoder(), feature_dim=4)
        tes = TextEmbeddingSynthesizer(model, 3, word_dropout=0, prompt_prefix='a photo of a')
        features = torch.randn(2, 4)
        tes(features).sum().backward()
        encoder = model.text_encoder
        prefix_length = int(clip.tokenize('a photo of a')[0].argmax())
        prefix = clip.tokenize('a photo of a')[0, :prefix_length].long()
        suffix = clip.tokenize('.')[0, 1:3].long()
        self.assertTrue(torch.equal(encoder.tokens[0, :prefix_length], prefix))
        self.assertTrue(torch.equal(encoder.tokens[0, prefix_length + 3:prefix_length + 5], suffix))
        soft_norms = encoder.embeddings[:, prefix_length:prefix_length + 3].norm(dim=-1)
        torch.testing.assert_close(soft_norms, tes.token_norm.expand_as(soft_norms))
        self.assertGreater(tes.projector.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(model.clip_model_token_embedding.weight.grad)

    def test_chunked_centering_matches_column_mean_subtraction(self):
        queries, nouns = torch.randn(7, 4), torch.randn(13, 4)
        raw = queries @ nouns.T
        torch.testing.assert_close(torch.cat(list(centered_noun_scores(queries, nouns, 3))), raw - raw.mean(0))

    @torch.no_grad()
    def test_gate_fits_inside_no_grad_search_and_retains_supported_centers(self):
        logits = torch.tensor([[12., -8., -12.], [-8., 12., -12.]]).repeat(8, 1)
        cfg = SimpleNamespace(gate_lr=.03, gate_steps=100, gate_sparsity_scale=100,
                              gate_sparsity=.15, gate_binarization=.02, gate_threshold=.5,
                              gate_coverage=.25)
        keep, probabilities, fallback = gate_centers(logits, cfg, .6)
        self.assertEqual(keep.tolist(), [True, True, False])
        self.assertFalse(fallback)
        self.assertTrue(torch.isfinite(probabilities).all())

    def test_cico_gradients_are_only_visual(self):
        visual = torch.randn(3, 8, requires_grad=True)
        pseudo = torch.randn(3, 8, requires_grad=True)
        anchors = torch.randn(5, 8, requires_grad=True)
        cross_modal_kl(visual, pseudo, anchors, .7).backward()
        self.assertGreater(visual.grad.abs().sum().item(), 0)
        self.assertIsNone(pseudo.grad)
        self.assertIsNone(anchors.grad)

    def test_tasc_source_rule_protects_low_entropy_and_only_edits_source_slots(self):
        visual = torch.eye(3).repeat(10, 1)
        ambiguous = F.normalize(torch.ones(1, 3), dim=-1)
        centers = torch.cat((visual[:1], ambiguous, torch.eye(3)[1:]))
        keep, decisions, passes = select_tasc_source_centers(
            visual, centers, 2, {'loss_t_im_ent': 1., 'loss_t_im_div': .6},
            metric_temp=.2, ent_temp=.01, ent_thr=.3, max_passes=3)
        self.assertEqual(keep.tolist(), [True, False, True, True])
        self.assertTrue(decisions[0]['entropy_protected'])
        self.assertFalse(decisions[1]['entropy_protected'])
        self.assertGreater(passes, 0)


if __name__ == '__main__':
    unittest.main()
