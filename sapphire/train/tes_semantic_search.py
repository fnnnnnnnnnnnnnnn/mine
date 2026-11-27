"""TES-guided discrete semantic-center search for TASC."""

import json
import math
import os

from nltk.corpus import wordnet
import numpy as np
import torch
import torch.nn.functional as F


def _wordnet_synset(name):
    synsets = wordnet.synsets(str(name).replace(' ', '_'), pos=wordnet.NOUN)
    return synsets[0] if synsets else None


def _ancestors(synset):
    return set().union(*map(set, synset.hypernym_paths()))


def prune_wordnet_candidates(indices, nouns, noun_features, source_names,
                             source_features, min_depth, text_threshold):
    """Remove source synonyms, hypernym duplicates and near-identical text."""
    source_normalized = {str(name).replace('_', ' ').lower() for name in source_names}
    source_synsets = {_wordnet_synset(name) for name in source_names}
    kept = []
    kept_synsets = []
    for index in indices:
        index = int(index)
        name = str(nouns[index])
        if name.lower() in source_normalized:
            continue
        synset = _wordnet_synset(name)
        if synset is not None and (synset in source_synsets or synset.min_depth() < min_depth):
            continue
        feature = noun_features[index]
        if source_features.numel() and (feature @ source_features.T).max().item() >= text_threshold:
            continue
        # Candidate indices arrive in vote order. Synonyms retain the higher vote.
        if synset is not None and synset in kept_synsets:
            continue
        ancestors = _ancestors(synset) if synset is not None else set()
        # An already selected parent is coarser, so discard this child.
        if any(previous in ancestors for previous in kept_synsets if previous is not None):
            continue
        # A new parent replaces its selected children, provided it has sufficient depth.
        to_remove = []
        if synset is not None:
            for position, previous in enumerate(kept_synsets):
                if previous is not None and synset in _ancestors(previous):
                    to_remove.append(position)
        surviving = [position for position in range(len(kept)) if position not in to_remove]
        if surviving and (feature @ noun_features[[kept[p] for p in surviving]].T).max().item() >= text_threshold:
            continue
        for position in reversed(to_remove):
            del kept[position]
            del kept_synsets[position]
        kept.append(index)
        kept_synsets.append(synset)
    return kept


def _score(logits, mask, loss_weights):
    if int(mask.sum()) < 2:
        return float('-inf')
    probabilities = F.softmax(logits[:, mask], dim=-1)
    mean_probability = probabilities.mean(dim=0)
    normalizer = math.log(probabilities.shape[1])
    entropy = -(probabilities * (probabilities + 1e-5).log()).sum(dim=-1).mean() / normalizer
    diversity = -(mean_probability * (mean_probability + 1e-5).log()).sum() / normalizer
    return (-loss_weights['loss_t_im_ent'] * entropy +
            loss_weights['loss_t_im_div'] * diversity).item()


@torch.no_grad()
def tes_semantic_search(image_features, pseudo_features, source_features,
                        source_names, noun_features, nouns, cfg, lambda_dict,
                        metric_temp, log_dir):
    """Vote, prune, and make one greedy pass over the candidate switch vector."""
    if (cfg.votes_per_image < 1 or cfg.candidate_pool < 1 or cfg.feature_batch_size < 1
            or cfg.max_metric_samples < 1 or not 0 <= cfg.pseudo_metric_weight <= 1
            or not -1 <= cfg.source_similarity <= 1
            or not -1 <= cfg.unknown_similarity <= 1
            or not -1 <= cfg.text_nms_similarity <= 1
            or cfg.source_min_samples < 0 or not 0 <= cfg.source_min_fraction <= 1
            or cfg.min_wordnet_depth < 0 or metric_temp <= 0):
        raise ValueError("Invalid TASC TES search configuration")
    if image_features.shape != pseudo_features.shape:
        raise ValueError("TES pseudo text and target image features must have the same shape")
    source_features = F.normalize(source_features.float(), dim=-1)
    noun_features = F.normalize(noun_features.float(), dim=-1)
    image_features = F.normalize(image_features.float(), dim=-1)
    pseudo_features = F.normalize(pseudo_features.float(), dim=-1)
    if len(source_names) != source_features.shape[0] or len(nouns) != noun_features.shape[0]:
        raise ValueError("Semantic-center names and features are misaligned")

    # Source centers remain in the pool. Only classes supported by enough target
    # pseudo text features have r=1; no source-private ground truth is consulted.
    similarities = pseudo_features @ source_features.T
    source_hits = (similarities >= cfg.source_similarity).sum(dim=0)
    minimum_hits = max(cfg.source_min_samples,
                       math.ceil(cfg.source_min_fraction * image_features.shape[0]))
    source_retained = source_hits >= minimum_hits
    retained_sources = source_features[source_retained]
    if retained_sources.numel():
        unknown = (pseudo_features @ retained_sources.T).max(dim=1).values < cfg.unknown_similarity
    else:
        unknown = torch.ones(image_features.shape[0], dtype=torch.bool,
                             device=image_features.device)

    # Each unknown target pseudo text casts votes for its nearest WordNet nouns.
    votes = torch.zeros(noun_features.shape[0], device=image_features.device)
    affinity = torch.zeros_like(votes)
    for batch in pseudo_features[unknown].split(cfg.feature_batch_size):
        similarities = batch @ noun_features.T
        values, indices = similarities.topk(min(cfg.votes_per_image, len(nouns)), dim=1)
        votes.scatter_add_(0, indices.flatten(), torch.ones_like(values).flatten())
        affinity.scatter_add_(0, indices.flatten(), values.clamp_min(0).flatten())
    if int(unknown.sum()) > 0:
        order = torch.argsort(votes * 1000 + affinity, descending=True).cpu().tolist()
        pool = [index for index in order if votes[index].item() > 0][:cfg.candidate_pool]
    else:
        pool = []
    selected = prune_wordnet_candidates(pool, nouns, noun_features, source_names,
                                        retained_sources, cfg.min_wordnet_depth,
                                        cfg.text_nms_similarity)
    if not selected and int(unknown.sum()) > 0:
        source_normalized = {str(name).replace('_', ' ').lower() for name in source_names}
        selected = [index for index in order if votes[index].item() > 0
                    and str(nouns[index]).lower() not in source_normalized][:1]

    candidate_names = [str(nouns[index]) for index in selected]
    all_names = np.asarray([str(name) for name in source_names] + candidate_names, dtype=object)
    centers = torch.cat((source_features, noun_features[selected]), dim=0)
    active = torch.cat((source_retained, torch.ones(len(selected), dtype=torch.bool,
                                                  device=image_features.device)))
    if not active.any():
        raise ValueError("TES search found no supported source or target semantic center")

    # One pass over candidate r values using TASC's information-maximization loss.
    subset_size = min(cfg.max_metric_samples, image_features.shape[0])
    subset = torch.linspace(0, image_features.shape[0] - 1, subset_size,
                            device=image_features.device).long()
    image_logits = image_features[subset] @ centers.T / metric_temp
    pseudo_logits = pseudo_features[subset] @ centers.T / metric_temp
    alpha = cfg.pseudo_metric_weight

    def joint_score(mask):
        if int(mask.sum()) < 2:
            return float('-inf')
        return ((1 - alpha) * _score(image_logits, mask, lambda_dict) +
                alpha * _score(pseudo_logits, mask, lambda_dict))

    score = joint_score(active)
    for index in range(len(source_names), len(all_names)):
        trial = active.clone()
        trial[index] = False
        trial_score = joint_score(trial)
        if trial_score > score:
            active = trial
            score = trial_score

    report = {
        'source': [{'name': str(name), 'target_hits': int(source_hits[i]),
                    'retained': bool(source_retained[i])}
                   for i, name in enumerate(source_names)],
        'unknown_samples': int(unknown.sum()),
        'candidate_pool': [{'name': str(nouns[i]), 'votes': int(votes[i]),
                            'similarity_sum': float(affinity[i])} for i in pool],
        'pruned_candidates': candidate_names,
        'r': active.cpu().tolist(),
        'selected_names': all_names[active.cpu().numpy()].tolist(),
        'joint_score': score if math.isfinite(score) else None,
    }
    with open(os.path.join(log_dir, 'tes_semantic_search.json'), 'w') as file:
        json.dump(report, file, indent=2)
    return all_names, centers, active, int(active.sum()), int(source_retained.sum())
