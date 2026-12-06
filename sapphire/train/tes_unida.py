"""GET TES stage one adapted to TASC's CLIP and UniDA data loaders."""

import os
import json
from pathlib import Path

import clip
import torch
from torch import nn
import torch.nn.functional as F

from .tes_manifold import manifold_anchors


DEFAULT_PROMPTS = (
    "a photo of a {}.",
    "an image of a {}.",
    "a sketch of a {}.",
    "an art painting of a {}.",
    "a clipart of a {}.",
)


@torch.no_grad()
def ensemble_text_features(model, classnames, prompts=DEFAULT_PROMPTS):
    """Average normalized CLIP text features across domain agnostic prompts."""
    features = []
    for name in classnames:
        tokens = clip.tokenize([p.format(name.replace("_", " ")) for p in prompts],
                               truncate=True).to(model.device)
        embeddings = model.clip_model_token_embedding(tokens)
        text = F.normalize(model.text_encoder(embeddings, tokens).float(), dim=-1)
        features.append(F.normalize(text.mean(dim=0), dim=0))
    return torch.stack(features)


@torch.no_grad()
def estimate_transferability(model, target_loader, text_features, top_k, temperature,
                             confidence_floor):
    """Top-K target support per source class, with no target labels involved."""
    if top_k < 1:
        raise ValueError("TES top_k must be positive")
    top_probs = text_features.new_empty((0, text_features.shape[0]))
    for batch in target_loader:
        images = batch['img'].to(model.device)
        image_features = F.normalize(model.backbone(images).float(), dim=-1)
        probabilities = F.softmax(image_features @ text_features.T / temperature, dim=-1)
        top_probs = torch.cat((top_probs, probabilities), dim=0).topk(
            min(top_k, top_probs.shape[0] + probabilities.shape[0]), dim=0).values
    if top_probs.shape[0] == 0:
        raise ValueError("TES requires a nonempty target domain")
    support = top_probs.mean(dim=0)
    return ((support - confidence_floor) / (1.0 - confidence_floor)).clamp(0, 1)


def select_target_pseudo_labels(image_features, text_features, class_weights,
                                temperature, confidence, min_weight):
    """Select confident target images assigned to transferable source classes."""
    with torch.no_grad():
        probabilities = F.softmax(image_features @ text_features.T / temperature, dim=-1)
        scores, labels = probabilities.max(dim=-1)
        selected = (scores >= confidence) & (class_weights[labels] >= min_weight)
    return labels, selected


def weighted_distillation(pseudo_features, text_features, labels, weights, temperature=0.07):
    """GET's class contrastive CE and text-feature MSE, weighted per sample."""
    if labels.numel() == 0:
        return pseudo_features.sum() * 0
    if temperature <= 0:
        raise ValueError('Distillation temperature must be positive')
    pseudo_features = F.normalize(pseudo_features.float(), dim=-1)
    logits = pseudo_features @ text_features.T / temperature
    ce = F.cross_entropy(logits, labels, reduction='none')
    mse = (pseudo_features - text_features[labels]).square().sum(dim=-1)
    return ((ce + mse) * weights).mean()


class TextEmbeddingSynthesizer(nn.Module):
    """GET's image-to-text-token projector using TASC's frozen CLIP encoders."""

    def __init__(self, model, num_words=7, word_dropout=0.2, prompt_prefix=None):
        super().__init__()
        self.model = model
        self.num_words = num_words
        self.word_dropout = word_dropout
        self.prompt_prefix = prompt_prefix
        width = model.clip_model_token_embedding.embedding_dim
        self.projector = nn.Linear(model.feature_dim, num_words * width)
        self.context_length = model.text_encoder.positional_embedding.shape[0]
        if num_words < 1 or num_words + 2 > self.context_length:
            raise ValueError("TES num_words must fit the CLIP text context")
        empty = clip.tokenize("")[0]
        self.register_buffer('sot_id', empty[0].long())
        self.register_buffer('eot_id', empty[1].long())
        if prompt_prefix is not None:
            prefix = clip.tokenize(prompt_prefix)[0]
            prefix = prefix[:int(prefix.argmax())].long()
            suffix = clip.tokenize('.')[0]
            suffix = suffix[1:int(suffix.argmax()) + 1].long()
            if num_words + len(prefix) + len(suffix) > self.context_length:
                raise ValueError('TES template and pseudo tokens exceed the CLIP context')
            self.register_buffer('prefix_ids', prefix)
            self.register_buffer('suffix_ids', suffix)
            with torch.no_grad():
                real_tokens = model.clip_model_token_embedding.weight[:int(self.sot_id)]
                self.register_buffer('token_norm', real_tokens.float().norm(dim=-1).mean())

    def forward(self, image_features):
        batch_size = image_features.shape[0]
        words = self.projector(image_features.float()).view(batch_size, self.num_words, -1)
        if self.training and self.word_dropout > 0:
            valid = torch.rand(batch_size, self.num_words, device=words.device) >= self.word_dropout
            empty = ~valid.any(dim=1)
            valid[empty, 0] = True
            order = (~valid).to(torch.int64).argsort(dim=1, stable=True)
            words = words.gather(1, order.unsqueeze(-1).expand_as(words))
            lengths = valid.sum(dim=1)
        else:
            lengths = torch.full((batch_size,), self.num_words, device=words.device, dtype=torch.long)
        if self.prompt_prefix is not None:
            words = F.normalize(words, dim=-1) * self.token_norm
            prefix_length = len(self.prefix_ids)
            tokens = torch.zeros(batch_size, self.context_length, device=words.device, dtype=torch.long)
            tokens[:, :prefix_length] = self.prefix_ids
            suffix_positions = prefix_length + lengths[:, None] + torch.arange(len(self.suffix_ids), device=words.device)
            tokens.scatter_(1, suffix_positions, self.suffix_ids.expand(batch_size, -1))
            embeddings = self.model.clip_model_token_embedding(tokens).detach()
            slots = torch.arange(self.num_words, device=words.device)[None, :] < lengths[:, None]
            stop = prefix_length + self.num_words
            content = torch.where(slots.unsqueeze(-1), words, embeddings[:, prefix_length:stop])
            embeddings = torch.cat((embeddings[:, :prefix_length], content, embeddings[:, stop:]), dim=1)
            return F.normalize(self.model.text_encoder(embeddings, tokens).float(), dim=-1)
        tokens = torch.zeros(batch_size, self.context_length, device=words.device, dtype=torch.long)
        tokens[:, 0] = self.sot_id
        tokens.scatter_(1, (lengths + 1).unsqueeze(1), self.eot_id.expand(batch_size, 1))
        embeddings = self.model.clip_model_token_embedding(tokens).detach()
        slots = torch.arange(self.num_words, device=words.device).unsqueeze(0) < lengths.unsqueeze(1)
        word_embeddings = torch.where(slots.unsqueeze(-1), words, embeddings[:, 1:self.num_words + 1])
        embeddings = torch.cat((embeddings[:, :1], word_embeddings,
                                embeddings[:, self.num_words + 1:]), dim=1)
        return F.normalize(self.model.text_encoder(embeddings, tokens).float(), dim=-1)


def train_tes_unida(trainer):
    """Train and checkpoint TES before TASC's discrete optimization."""
    cfg = trainer.info.conf.method_args.TES
    if not cfg.enabled:
        return
    model = trainer.model.to('cuda')
    model.device = torch.device('cuda')
    if not model.require_source or not model.require_target:
        raise ValueError("TES requires both source and target loaders")
    if (cfg.steps < 1 or cfg.log_interval < 1 or cfg.top_k < 1 or not 0 <= cfg.confidence_floor < 1
            or not 0 < cfg.temperature or not 0 < cfg.align_temperature
            or not 0 <= cfg.pseudo_confidence <= 1
            or not 0 <= cfg.pseudo_min_weight <= 1
            or not 0 <= cfg.word_dropout < 1):
        raise ValueError("Invalid TES training configuration")
    source_loader, target_loader = trainer.loaders['train']
    model.backbone.eval()
    model.text_encoder.eval()
    source_names = model.classnames_split['source']
    manifold = cfg.get('manifold', {})
    anchored = bool(manifold.get('enabled', False))
    anchors, prompt_prefix = None, None
    shared_source_mask = None
    if anchored:
        if not 2 <= cfg.num_words <= 4 or float(manifold.loss_weight) <= 0:
            raise ValueError('Manifold TES requires 2–4 soft words and a positive anchoring weight')
        if cfg.target_loss_weight != 0:
            raise ValueError('Manifold TES supervises target images with WordNet anchors; set target_loss_weight=0')
        prompt_prefix = manifold.get('prompt_prefix', 'a photo of a')
        train_paths = trainer.datasets['train'][1].imgs
        eval_paths = trainer.datasets['test'][0].imgs
        if list(train_paths) != list(eval_paths):
            raise ValueError('Target train/reference image indices must point to the same images')
        model.loaders = trainer.loaders
        visual, _ = model.init_memory(trainer.loaders['test'][0])
        text_features = model.embed_classnames(source_names, need_token=False,
                                              templates_type=model.method_args.templates_type)
        top_probs = (visual.float() @ text_features.float().T / cfg.temperature).softmax(1)
        support = top_probs.topk(min(cfg.top_k, len(visual)), dim=0).values.mean(0)
        class_weights = ((support - cfg.confidence_floor) / (1 - cfg.confidence_floor)).clamp(0, 1)
        noun_features = model.get_all_nouns_features()
        if len(noun_features) != len(model.nouns_np):
            raise ValueError('WordNet feature cache and vocabulary size differ')
        if manifold.get('shared_source_only', False):
            shared_source_mask = model.estimate_tes_shared_source(visual, text_features, noun_features)
            class_weights = class_weights * shared_source_mask
            trainer.info.logger.info('Stage 0 shared-source distillation: %s',
                                      [name for name, keep in zip(source_names, shared_source_mask.tolist()) if keep])
        anchors, noun_ids = manifold_anchors(visual, noun_features, int(manifold.top_m),
                                             float(manifold.temperature), int(manifold.batch_size))
        Path(trainer.info.log_dir, 'tes_manifold_anchors.json').write_text(json.dumps({
            'target_images': len(anchors), 'wordnet_size': len(noun_features),
            'top_m': noun_ids.size(1), 'distinct_nouns': int(noun_ids.unique().numel()),
            'teacher_source_templates': model.method_args.templates_type,
            'distillation_source_classes': (source_names if shared_source_mask is None else
                                            [name for name, keep in zip(source_names, shared_source_mask.tolist()) if keep]),
        }, indent=2))
        del noun_features, visual, noun_ids, top_probs
    else:
        text_features = ensemble_text_features(model, source_names)
        class_weights = estimate_transferability(
            model, trainer.loaders['test'][0], text_features, cfg.top_k,
            cfg.temperature, cfg.confidence_floor)
    trainer.info.logger.info("TES transferability: %s", class_weights.detach().cpu().tolist())

    tes = TextEmbeddingSynthesizer(model, cfg.num_words, cfg.word_dropout, prompt_prefix).to(model.device)
    optimizer = torch.optim.SGD(tes.projector.parameters(), lr=cfg.lr,
                                momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    # The TASC optimizer owns LoRA parameters; TES updates its projector alone.
    encoder_params = list(model.backbone.parameters()) + list(model.text_encoder.parameters())
    requires_grad = [parameter.requires_grad for parameter in encoder_params]
    for parameter in encoder_params:
        parameter.requires_grad_(False)
    try:
        source_iter, target_iter = iter(source_loader), iter(target_loader)
        for step in range(cfg.steps):
            try:
                source = next(source_iter)
            except StopIteration:
                source_iter = iter(source_loader)
                source = next(source_iter)
            try:
                target = next(target_iter)
            except StopIteration:
                target_iter = iter(target_loader)
                target = next(target_iter)
            source_weak = source['img'].to(model.device)
            target_weak = target['img'].to(model.device)
            source_strong = source['aug'][0].to(model.device)
            target_strong = target['aug'][0].to(model.device)
            images = torch.cat((source_weak, target_weak, source_strong, target_strong))
            with torch.no_grad():
                image_features = F.normalize(model.backbone(images).float(), dim=-1)
            tes.projector.train()
            pseudo_features = tes(image_features)
            count_source, count_target = source_weak.shape[0], target_weak.shape[0]
            source_positions = torch.cat((
                torch.arange(count_source, device=model.device),
                torch.arange(count_source + count_target,
                             2 * count_source + count_target, device=model.device)))
            target_positions = torch.cat((
                torch.arange(count_source, count_source + count_target, device=model.device),
                torch.arange(2 * count_source + count_target, images.shape[0], device=model.device)))
            source_labels = source['gt_label'].to(model.device).long().repeat(2)
            align_logits = image_features @ pseudo_features.T / cfg.align_temperature
            ids = torch.arange(images.shape[0], device=model.device)
            align_loss = F.cross_entropy(align_logits, ids) + F.cross_entropy(align_logits.T, ids)
            source_loss = weighted_distillation(
                pseudo_features[source_positions], text_features, source_labels,
                class_weights[source_labels], cfg.get('distill_temperature', 0.07))
            target_loss = source_loss.new_zeros(())
            target_selected = 0
            if not anchored:
                target_labels, target_mask = select_target_pseudo_labels(
                    image_features[count_source:count_source + count_target], text_features,
                    class_weights, cfg.temperature, cfg.pseudo_confidence, cfg.pseudo_min_weight)
                target_selected = int(target_mask.sum())
                target_labels, target_mask = target_labels.repeat(2), target_mask.repeat(2)
                target_loss = weighted_distillation(
                    pseudo_features[target_positions][target_mask], text_features,
                    target_labels[target_mask], class_weights[target_labels[target_mask]],
                    cfg.get('distill_temperature', 0.07))
            loss = align_loss + cfg.source_loss_weight * source_loss + \
                cfg.target_loss_weight * target_loss
            manifold_loss = source_loss.new_zeros(())
            if anchors is not None:
                indices = target['data_info']['image_ind'].to(model.device).repeat(2)
                manifold_loss = (pseudo_features[target_positions] - anchors[indices]).square().sum(1).mean()
                loss = loss + float(manifold.loss_weight) * manifold_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % cfg.log_interval == 0 or step + 1 == cfg.steps:
                trainer.info.logger.info(
                    "TES step %d/%d: align %.4f, source %.4f, target %.4f, manifold %.4f, target selected %d/%d",
                    step + 1, cfg.steps, align_loss.item(), source_loss.item(),
                    target_loss.item(), manifold_loss.item(), target_selected, count_target)
    finally:
        for parameter, original in zip(encoder_params, requires_grad):
            parameter.requires_grad_(original)

    checkpoint = os.path.join(trainer.info.log_dir, 'tes_unida.pt')
    torch.save({'projector': tes.projector.state_dict(), 'class_weights': class_weights.cpu(),
                'source_classnames': source_names, 'num_words': cfg.num_words,
                'prompts': model.method_args.templates_type if anchored else DEFAULT_PROMPTS,
                'steps': cfg.steps, 'prompt_prefix': prompt_prefix,
                'shared_source_mask': None if shared_source_mask is None else shared_source_mask.cpu(),
                'dataset': trainer.info.dataset_name, 'task': trainer.info.task,
                'distill_temperature': cfg.get('distill_temperature', 0.07)}, checkpoint)
    trainer.info.logger.info("Saved TES stage-one checkpoint to %s", checkpoint)
    return checkpoint


@torch.no_grad()
def load_tes_features(model, checkpoint, image_features, batch_size=128):
    """Generate target pseudo text from a saved TES projector and cached images."""
    state = torch.load(checkpoint, map_location='cpu')
    if list(state['source_classnames']) != list(model.classnames_split['source']):
        raise ValueError("TES checkpoint source classes differ from this TASC task")
    if state.get('prompt_prefix') is not None and hasattr(model, 'info'):
        if (state.get('dataset'), state.get('task')) != (model.info.dataset_name, model.info.task):
            raise ValueError('Manifold TES checkpoint belongs to a different dataset or transfer direction')
    tes = TextEmbeddingSynthesizer(model, state['num_words'], word_dropout=0,
                                   prompt_prefix=state.get('prompt_prefix')).to(model.device)
    tes.projector.load_state_dict(state['projector'])
    tes.eval()
    outputs = []
    for features in image_features.split(batch_size):
        outputs.append(tes(features.to(model.device)).detach())
    return torch.cat(outputs), state
