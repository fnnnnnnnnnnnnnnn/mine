"""Source-supported feature projection for TASC's CLIP visual encoder.

The FPL paper uses local visual features as class support and scores a query
by its ridge-regression reconstruction error. This implementation samples a
bounded number of patches so the method remains usable during TASC's repeated
validation passes.
"""

import torch
import torch.nn.functional as F


@torch.no_grad()
def visual_features_with_patches(backbone, images, max_patches):
    """Return CLIP global features and final ViT patches or ResNet layer4 cells."""
    if hasattr(backbone, 'transformer'):
        module = backbone.transformer
        kind = 'vit'
    elif hasattr(backbone, 'layer4'):
        module = backbone.layer4
        kind = 'resnet'
    else:
        raise TypeError('FPL requires a CLIP ViT or ModifiedResNet visual encoder')
    captured = []
    handle = module.register_forward_hook(lambda _module, _input, output: captured.append(output))
    try:
        global_features = backbone(images)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError('FPL could not capture visual feature maps')
    if kind == 'vit':
        # CLIP's transformer is sequence-first; the first token is the CLS token.
        patches = captured[0][1:].permute(1, 0, 2)
        patches = backbone.ln_post(patches)
        if backbone.proj is not None:
            patches = patches @ backbone.proj
    else:
        patches = captured[0].flatten(2).transpose(1, 2)
    positions = torch.linspace(0, patches.shape[1] - 1,
                               min(max_patches, patches.shape[1]),
                               device=patches.device).round().long()
    patches = F.normalize(patches[:, positions].float(), dim=-1)
    return F.normalize(global_features.float(), dim=-1), patches


class FeatureProjectionBank:
    """Per-class low-rank ridge decoders made from source image patches."""

    def __init__(self, ridge=1.0):
        if ridge <= 0:
            raise ValueError('FPL ridge must be positive')
        self.ridge = float(ridge)
        self.supports = None
        self.decoders = None
        self.class_ids = None

    @torch.no_grad()
    def fit(self, class_patches):
        if not class_patches:
            raise ValueError('FPL support is empty')
        supports = []
        decoders = []
        class_ids = []
        feature_dim = None
        for class_id in sorted(class_patches):
            support = class_patches[class_id].float()
            if support.ndim != 2 or support.shape[0] == 0:
                raise ValueError('Each FPL class needs a nonempty [patches, channels] tensor')
            if feature_dim is not None and support.shape[1] != feature_dim:
                raise ValueError('FPL support feature dimensions do not match')
            feature_dim = support.shape[1]
            support = F.normalize(support, dim=-1)
            gram = support @ support.T
            gram.diagonal().add_(self.ridge)
            factor = torch.linalg.cholesky(gram)
            decoder = torch.cholesky_solve(support, factor)
            supports.append(support)
            decoders.append(decoder)
            class_ids.append(int(class_id))
        self.supports = supports
        self.decoders = decoders
        self.class_ids = class_ids
        return self

    @torch.no_grad()
    def score(self, query_patches, num_classes):
        if self.supports is None:
            raise RuntimeError('FPL bank has not been fitted')
        query = F.normalize(query_patches.float(), dim=-1)
        if query.ndim != 3 or query.shape[-1] != self.supports[0].shape[-1]:
            raise ValueError('FPL query shape does not match support')
        scores = query.new_full((query.shape[0], num_classes), -float('inf'))
        for class_id, support, decoder in zip(self.class_ids, self.supports, self.decoders):
            if class_id < 0 or class_id >= num_classes:
                raise ValueError('FPL support class is outside the source classifier')
            reconstructed = (query @ support.T) @ decoder
            scores[:, class_id] = -(query - reconstructed).square().sum(-1).mean(-1)
        return scores
