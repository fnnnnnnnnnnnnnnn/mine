"""Build continuous target centers from TES tokens without noun retrieval."""

import json
import math
from pathlib import Path

import clip
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def encode_cluster_tokens(model, cluster_tokens):
    """Encode fixed soft prompts while retaining gradients to text LoRA."""
    count, words, _ = cluster_tokens.shape
    if count == 0:
        return cluster_tokens.new_empty((0, model.feature_dim))
    empty = clip.tokenize('').to(cluster_tokens.device)
    tokens = torch.zeros((count, empty.shape[1]), dtype=torch.long,
                         device=cluster_tokens.device)
    tokens[:, 0] = empty[0, 0]
    tokens[:, words + 1] = empty[0, 1]
    embedded = model.clip_model_token_embedding(tokens).detach()
    embedded = torch.cat((embedded[:, :1], cluster_tokens.to(embedded.dtype),
                          embedded[:, words + 1:]), dim=1)
    return F.normalize(model.text_encoder(embedded, tokens).float(), dim=-1)


def normalized_entropy(probabilities):
    if probabilities.shape[-1] < 2:
        return probabilities.new_zeros(probabilities.shape[:-1])
    return -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1) / math.log(
        probabilities.shape[-1])


def im_score(logits, diversity_weight):
    probabilities = logits.softmax(-1)
    return (-normalized_entropy(probabilities).mean()
            + diversity_weight * normalized_entropy(probabilities.mean(0)))


@torch.no_grad()
def build_continuous_centers(model, image_features, source_features, source_names,
                             pseudo_features, tes_state, cfg, initial_count, log_dir):
    image = F.normalize(image_features.float(), dim=-1)
    pseudo = F.normalize(pseudo_features.float(), dim=-1)
    source = F.normalize(source_features.float(), dim=-1)
    alpha = float(cfg.get('pseudo_weight', 0.4))
    temperature = float(cfg.get('temperature', 0.02))
    minimum_weight = float(cfg.get('source_min_weight', 0.5))
    entropy_threshold = float(cfg.get('source_entropy_threshold', 0.3))
    source_temperature = float(cfg.get('source_entropy_temperature', 0.01))
    known_probability = float(cfg.get('known_min_probability', 0.9))
    known_similarity = float(cfg.get('known_min_similarity', 0.35))
    diversity_weight = float(cfg.get('diversity_weight', 0.6))
    merge_candidates = int(cfg.get('merge_candidates', 8))
    min_merge_similarity = float(cfg.get('merge_min_similarity', 0.85))
    scalars = (alpha, temperature, source_temperature, minimum_weight, entropy_threshold, known_probability,
               known_similarity, diversity_weight, min_merge_similarity)
    if (not all(math.isfinite(value) for value in scalars)
            or not 0 <= alpha <= 1 or temperature <= 0 or source_temperature <= 0
            or not 0 <= minimum_weight <= 1
            or not 0 <= entropy_threshold <= 1 or not 0 <= known_probability <= 1
            or not -1 <= known_similarity <= 1 or diversity_weight < 0
            or merge_candidates < 1 or initial_count < 2
            or not -1 <= min_merge_similarity <= 1):
        raise ValueError('Invalid continuous TES configuration')
    if image.shape != pseudo.shape or len(image) == 0:
        raise ValueError('Continuous search requires aligned, nonempty target features')
    weights = tes_state['class_weights'].to(source.device)
    if weights.numel() != len(source):
        raise ValueError('TES transferability weights do not match source classes')
    if not torch.isfinite(weights).all():
        raise ValueError('TES transferability weights must be finite')

    fused = F.normalize((1 - alpha) * image + alpha * pseudo, dim=-1)
    assignments = (pseudo @ source.T).argmax(1)
    counts = torch.bincount(assignments, minlength=len(source))
    with threadpool_limits(limits=4):
        initial_labels = KMeans(n_clusters=min(initial_count, len(image)), n_init=10,
                                random_state=int(cfg.get('seed', 2022))).fit_predict(
                                    fused.cpu().numpy())
    initial_labels = torch.as_tensor(initial_labels, device=image.device)
    prototypes = torch.stack([F.normalize(image[initial_labels == label].mean(0), dim=0)
                              for label in initial_labels.unique(sorted=True)])
    # Original TASC's source-text -> target-prototype entropy check, combined
    # with a reciprocal prototype match and the TES transferability weight.
    source_to_prototype = (source @ prototypes.T / source_temperature).softmax(-1)
    prototype_entropy = normalized_entropy(source_to_prototype)
    prototype_source = (prototypes @ source.T).argmax(1)
    reciprocal = prototype_source[source_to_prototype.argmax(1)] == torch.arange(
        len(source), device=source.device)
    minimum_support = max(3, math.ceil(0.001 * len(image)))
    transfer_scores = weights + counts.float() / len(image)
    transfer_threshold = transfer_scores.mean()
    # Entropy protects compact shared clusters; independent TES support also
    # protects source classes split across several fine-grained target clusters.
    retained = (((prototype_entropy < entropy_threshold)
                 | (transfer_scores > transfer_threshold)) & reciprocal
                & (weights >= minimum_weight) & (counts >= minimum_support))
    retained_indices = retained.nonzero(as_tuple=True)[0]
    shared = source[retained]
    if len(shared):
        similarity = ((1 - alpha) * (image @ shared.T) + alpha * (pseudo @ shared.T))
        probability = (similarity / temperature).softmax(-1)
        known = ((probability.max(1).values >= known_probability)
                 & (normalized_entropy(probability) < entropy_threshold)
                 & (similarity.max(1).values >= known_similarity))
    else:
        known = torch.zeros(len(image), dtype=torch.bool, device=image.device)
    unknown = ~known
    initial_unknown_count = min(max(1, initial_count - len(shared)), int(unknown.sum()))
    width = model.clip_model_token_embedding.embedding_dim
    num_words = int(tes_state['num_words'])
    empty_tokens = image.new_empty((0, num_words, width))
    merge_events = []
    selected_tokens = empty_tokens
    centers = shared
    final_sizes = []
    if initial_unknown_count:
        data = fused[unknown].cpu().numpy()
        with threadpool_limits(limits=4):
            labels = KMeans(n_clusters=initial_unknown_count, n_init=10,
                            random_state=int(cfg.get('seed', 2022))).fit_predict(data)
        labels = torch.as_tensor(labels, device=image.device)
        # The projector is linear, so its mean output equals projecting the
        # unnormalized mean image embedding of each cluster.
        state = tes_state['projector']
        token_rows, fused_rows, sizes = [], [], []
        for label in labels.unique(sorted=True):
            members = labels == label
            visual_mean = image[unknown][members].mean(0)
            token_rows.append(F.linear(visual_mean, state['weight'].to(image.device),
                                       state['bias'].to(image.device)).view(num_words, width))
            fused_rows.append(fused[unknown][members].sum(0))
            sizes.append(int(members.sum()))
        selected_tokens = torch.stack(token_rows)
        fused_prototypes = torch.stack(fused_rows)
        unknown_centers = encode_cluster_tokens(model, selected_tokens)
        sizes = torch.tensor(sizes, device=image.device)
        scoring_image, scoring_pseudo = image[unknown], pseudo[unknown]

        def objective(candidate_centers):
            return ((1 - alpha) * im_score(scoring_image @ candidate_centers.T / temperature,
                                          diversity_weight)
                    + alpha * im_score(scoring_pseudo @ candidate_centers.T / temperature,
                                       diversity_weight))

        score = objective(unknown_centers)
        while len(selected_tokens) > 2:
            normalized_prototypes = F.normalize(fused_prototypes, dim=-1)
            similarities = normalized_prototypes @ normalized_prototypes.T
            # Only the lower triangle represents unique pairs.
            similarities.masked_fill_(torch.triu(torch.ones_like(similarities, dtype=torch.bool)),
                                      -float('inf'))
            values, flat = similarities.flatten().topk(
                min(merge_candidates, similarities.numel()))
            pairs = [(int(i // len(sizes)), int(i % len(sizes)))
                     for v, i in zip(values, flat) if float(v) >= min_merge_similarity]
            if not pairs:
                break
            proposals = torch.stack([(selected_tokens[i] * sizes[i] + selected_tokens[j] * sizes[j])
                                      / (sizes[i] + sizes[j]) for i, j in pairs])
            proposed_centers = encode_cluster_tokens(model, proposals)
            best = None
            for proposal, (i, j) in enumerate(pairs):
                keep = torch.ones(len(sizes), dtype=torch.bool, device=image.device)
                keep[i] = keep[j] = False
                trial = torch.cat((unknown_centers[keep], proposed_centers[proposal:proposal + 1]))
                trial_score = objective(trial)
                if float(trial_score) > float(score) + 1e-5 and (
                        best is None or float(trial_score) > best[0]):
                    best = (float(trial_score), proposal, i, j, keep)
            if best is None:
                break
            value, proposal, i, j, keep = best
            merge_events.append({'clusters_before': len(sizes), 'left_size': int(sizes[i]),
                                 'right_size': int(sizes[j]), 'score_before': float(score),
                                 'score_after': value})
            merged_fused = fused_prototypes[i] + fused_prototypes[j]
            selected_tokens = torch.cat((selected_tokens[keep], proposals[proposal:proposal + 1]))
            fused_prototypes = torch.cat((fused_prototypes[keep], merged_fused.unsqueeze(0)))
            sizes = torch.cat((sizes[keep], (sizes[i] + sizes[j]).view(1)))
            unknown_centers = torch.cat((unknown_centers[keep], proposed_centers[proposal:proposal + 1]))
            score = image.new_tensor(value)
        final_sizes = sizes.cpu().tolist()
        centers = torch.cat((shared, unknown_centers))
    if len(centers) == 0:
        raise ValueError('Continuous search found no source or unknown centers')
    names = ([str(source_names[i]) for i in retained_indices.tolist()]
             + [f'continuous_cluster_{i:03d}' for i in range(len(selected_tokens))])
    report = {
        'method': 'continuous_tes_tokens', 'target_images': len(image),
        'known_samples': int(known.sum()), 'unknown_samples': int(unknown.sum()),
        'source': [{'name': str(name), 'support': int(counts[i]),
                    'transferability_weight': float(weights[i]),
                    'prototype_entropy': float(prototype_entropy[i]),
                    'transfer_score': float(transfer_scores[i]),
                    'reciprocal': bool(reciprocal[i]), 'retained': bool(retained[i])}
                   for i, name in enumerate(source_names)],
        'initial_unknown_clusters': initial_unknown_count,
        'source_prototype_count': len(prototypes),
        'source_transfer_score_threshold': float(transfer_threshold),
        'final_unknown_clusters': len(selected_tokens), 'cluster_sizes': final_sizes,
        'num_clusters': len(centers), 'estimated_shared': len(shared),
        'merge_events': merge_events, 'selected_names': names,
        'config': dict(cfg),
    }
    with (Path(log_dir) / 'tes_continuous_search.json').open('w') as file:
        json.dump(report, file, indent=2, allow_nan=False)
    torch.save({'cluster_tokens': selected_tokens.cpu(),
                'retained_source_indices': retained_indices.cpu(),
                'initial_centers': centers.cpu(), 'names': names},
               Path(log_dir) / 'continuous_centers.pt')
    return names, centers, retained_indices, selected_tokens
