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
def select_source_centers(pseudo_features, source_features, class_weights, cfg):
    """Give each confident target image one source vote, then split class scores."""
    num_images, num_sources = pseudo_features.shape[0], source_features.shape[0]
    if num_images == 0 or num_sources == 0:
        raise ValueError("TES source selection requires target images and source classes")
    if class_weights is None or class_weights.numel() != num_sources:
        raise ValueError("TES checkpoint must contain one transferability weight per source class")
    if not torch.isfinite(class_weights).all():
        raise ValueError("TES transferability weights must be finite")

    temperature = float(cfg.get('source_softmax_temperature', 0.02))
    max_entropy = float(cfg.get('source_max_normalized_entropy', 0.6))
    min_probability = float(cfg.get('source_min_top1_probability', 0.5))
    if (temperature <= 0 or not 0 <= max_entropy <= 1
            or not 0 <= min_probability <= 1):
        raise ValueError("Invalid TES source voting configuration")

    logits = pseudo_features @ source_features.T / temperature
    probabilities = F.softmax(logits, dim=1)
    top_probability, top_class = probabilities.max(dim=1)
    if num_sources == 1:
        normalized_entropy = torch.zeros_like(top_probability)
    else:
        normalized_entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=1)
        normalized_entropy /= math.log(num_sources)
    valid = (normalized_entropy < max_entropy) | (top_probability >= min_probability)
    top1_votes = torch.bincount(top_class, minlength=num_sources)
    valid_votes = torch.bincount(top_class[valid], minlength=num_sources)
    vote_rate = valid_votes.to(pseudo_features.dtype) / num_images
    weights = class_weights.to(device=pseudo_features.device, dtype=pseudo_features.dtype)
    scores = weights + vote_rate
    score_threshold = scores.mean()
    minimum_votes = max(int(cfg.get('source_min_samples', 0)),
                        math.ceil(float(cfg.get('source_min_fraction', 0)) * num_images))
    retained = (scores > score_threshold) & (valid_votes >= minimum_votes)
    fallback = False
    if not retained.any() and valid.any():
        eligible = valid_votes > 0
        best = scores.masked_fill(~eligible, -float('inf')).argmax()
        retained[best] = True
        fallback = True

    return retained, {
        'split_method': 'mean',
        'temperature': temperature,
        'max_normalized_entropy': max_entropy,
        'min_top1_probability': min_probability,
        'minimum_votes': minimum_votes,
        'valid_images': int(valid.sum()),
        'vote_rate_denominator': num_images,
        'total_votes': int(valid_votes.sum()),
        'score_threshold': float(score_threshold),
        'fallback_to_best_source': fallback,
        'top1_votes': top1_votes.cpu().tolist(),
        'valid_top1_votes': valid_votes.cpu().tolist(),
        'transferability_weights': weights.cpu().tolist(),
        'vote_rates': vote_rate.cpu().tolist(),
        'scores': scores.cpu().tolist(),
    }


@torch.no_grad()
def select_unknown_voters(image_features, pseudo_features, retained_sources, cfg):
    """Select uncertain target images by entropy over retained source centers."""
    temperature = float(cfg.get('unknown_entropy_temperature', 0.02))
    threshold = float(cfg.get('unknown_entropy_threshold', 0.30))
    image_weight = float(cfg.get('unknown_image_weight', 0.5))
    if (not math.isfinite(temperature) or temperature <= 0
            or not math.isfinite(threshold) or not 0 <= threshold <= 1
            or not math.isfinite(image_weight) or not 0 <= image_weight <= 1):
        raise ValueError("Invalid TES unknown voting configuration")

    num_sources = retained_sources.shape[0]
    if num_sources < 2:
        # log(M) is zero for M=1; without a source center there is no
        # distribution either. Keep all images eligible for noun voting.
        unknown = torch.ones(image_features.shape[0], dtype=torch.bool,
                             device=image_features.device)
        entropy_summary = None
    else:
        similarities = (image_weight * (image_features @ retained_sources.T)
                        + (1 - image_weight) * (pseudo_features @ retained_sources.T))
        probabilities = F.softmax(similarities / temperature, dim=1)
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=1)
        entropy = (entropy / math.log(num_sources)).clamp(0, 1)
        unknown = entropy >= threshold
        entropy_summary = {
            'min': float(entropy.min()),
            'mean': float(entropy.mean()),
            'max': float(entropy.max()),
        }

    return unknown, {
        'temperature': temperature,
        'normalized_entropy_threshold': threshold,
        'image_weight': image_weight,
        'pseudo_weight': 1 - image_weight,
        'retained_source_count': num_sources,
        'entropy': entropy_summary,
        'fallback_all_images': num_sources < 2,
    }


@torch.no_grad()
def select_unknown_centers_cycle(image_features, pseudo_features, source_features,
                                 candidate_features, cfg, total_images):
    """Keep candidate nouns with enough Top-1 support and a matching prototype."""
    image_weight = float(cfg.get('cycle_image_weight', 0.5))
    temperature = float(cfg.get('cycle_temperature', 0.02))
    max_entropy = float(cfg.get('cycle_max_normalized_entropy', 0.9))
    min_samples = int(cfg.get('cycle_min_samples', 3))
    min_fraction = float(cfg.get('cycle_min_fraction', 0.003))
    if (not 0 <= image_weight <= 1 or not math.isfinite(image_weight)
            or temperature <= 0 or not math.isfinite(temperature)
            or not 0 <= max_entropy <= 1 or not math.isfinite(max_entropy)
            or min_samples < 1 or not 0 <= min_fraction <= 1
            or not math.isfinite(min_fraction) or total_images < 1):
        raise ValueError("Invalid TES cycle selection configuration")
    if image_features.shape != pseudo_features.shape:
        raise ValueError("Cycle selection requires aligned image and TES features")

    num_sources = source_features.shape[0]
    num_candidates = candidate_features.shape[0]
    minimum_support = max(min_samples, math.ceil(min_fraction * total_images))
    retained = torch.zeros(num_candidates, dtype=torch.bool, device=image_features.device)
    centers = torch.cat((source_features, candidate_features), dim=0)
    supports = torch.zeros(num_candidates, dtype=torch.long, device=image_features.device)
    rows = []
    source_assignments = 0
    if image_features.shape[0] and num_candidates:
        fused = (image_weight * image_features
                 + (1 - image_weight) * pseudo_features)
        # Since each input feature and center is normalized, this dot product
        # is the requested weighted average of the two cosine similarities.
        winners = (fused @ centers.T).argmax(dim=1)
        source_assignments = int((winners < num_sources).sum())
        candidate_winners = winners[winners >= num_sources] - num_sources
        supports = torch.bincount(candidate_winners, minlength=num_candidates)
        for index in range(num_candidates):
            support = int(supports[index])
            row = {'support': support, 'visual_top1_index': None,
                   'pseudo_top1_index': None, 'visual_entropy': None,
                   'pseudo_entropy': None, 'reason': 'low_support'}
            if support >= minimum_support:
                members = winners == num_sources + index
                visual = image_features[members].mean(dim=0)
                pseudo = pseudo_features[members].mean(dim=0)
                if float(visual.norm()) > 1e-12 and float(pseudo.norm()) > 1e-12:
                    for label, prototype in (('visual', visual), ('pseudo', pseudo)):
                        similarities = F.normalize(prototype, dim=0) @ centers.T
                        row[f'{label}_top1_index'] = int(similarities.argmax())
                        probabilities = F.softmax(similarities / temperature, dim=0)
                        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
                        if centers.shape[0] > 1:
                            entropy /= math.log(centers.shape[0])
                        row[f'{label}_entropy'] = float(entropy)
                    if (row['visual_top1_index'] != num_sources + index
                            or row['pseudo_top1_index'] != num_sources + index):
                        row['reason'] = 'prototype_mismatch'
                    elif (row['visual_entropy'] > max_entropy
                          or row['pseudo_entropy'] > max_entropy):
                        row['reason'] = 'high_prototype_entropy'
                    else:
                        retained[index] = True
                        row['reason'] = 'retained'
                else:
                    row['reason'] = 'zero_prototype'
            rows.append(row)
    else:
        rows = [{'support': 0, 'visual_top1_index': None,
                 'pseudo_top1_index': None, 'visual_entropy': None,
                 'pseudo_entropy': None, 'reason': 'low_support'}
                for _ in range(num_candidates)]

    return retained, {
        'method': 'top1_cycle',
        'image_weight': image_weight,
        'pseudo_weight': 1 - image_weight,
        'temperature': temperature,
        'max_normalized_entropy': max_entropy,
        'minimum_support': minimum_support,
        'support_denominator': total_images,
        'unknown_images': image_features.shape[0],
        'source_assignments': source_assignments,
        'candidate_assignments': int(supports.sum()),
        'candidates': rows,
    }


@torch.no_grad()
def tes_semantic_search(image_features, pseudo_features, source_features,
                        source_names, noun_features, nouns, cfg, lambda_dict,
                        metric_temp, log_dir, *, source_transferability):
    """Vote, prune, and select target noun centers before Stage 2 training."""
    if (cfg.votes_per_image < 1 or cfg.candidate_pool < 1 or cfg.feature_batch_size < 1
            or cfg.max_metric_samples < 1 or not 0 <= cfg.pseudo_metric_weight <= 1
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

    # Top-1 competition limits each image to one source vote. The confidence
    # gate and TES transferability weights separate supported source classes.
    source_retained, source_selection = select_source_centers(
        pseudo_features, source_features, source_transferability, cfg)
    retained_sources = source_features[source_retained]
    unknown, unknown_selection = select_unknown_voters(
        image_features, pseudo_features, retained_sources, cfg)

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
    selection_method = cfg.get('unknown_center_selection', 'metric')
    if selection_method == 'cycle':
        candidate_active, center_selection = select_unknown_centers_cycle(
            image_features[unknown], pseudo_features[unknown], retained_sources,
            noun_features[selected], cfg, image_features.shape[0])
        active = torch.cat((source_retained, candidate_active))
        score = None
    elif selection_method == 'metric':
        active = torch.cat((source_retained, torch.ones(len(selected), dtype=torch.bool,
                                                      device=image_features.device)))
        subset_size = min(cfg.max_metric_samples, image_features.shape[0])
        subset = torch.linspace(0, image_features.shape[0] - 1, subset_size,
                                device=image_features.device).long()
        image_logits = image_features[subset] @ centers.T / metric_temp
        pseudo_logits = pseudo_features[subset] @ centers.T / metric_temp
        alpha = cfg.pseudo_metric_weight
        search_weights = dict(lambda_dict)
        search_weights['loss_t_im_div'] = float(
            cfg.get('diversity_weight', lambda_dict['loss_t_im_div']))

        def joint_score(mask):
            if int(mask.sum()) < 2:
                return float('-inf')
            return ((1 - alpha) * _score(image_logits, mask, search_weights) +
                    alpha * _score(pseudo_logits, mask, search_weights))

        score = joint_score(active)
        for index in range(len(source_names), len(all_names)):
            trial = active.clone()
            trial[index] = False
            trial_score = joint_score(trial)
            if trial_score > score:
                active = trial
                score = trial_score
        center_selection = {
            'method': 'metric',
            'scoring_images': subset_size,
            'image_weight': 1 - alpha,
            'pseudo_weight': alpha,
            'diversity_weight': search_weights['loss_t_im_div'],
        }
    else:
        raise ValueError(f"Unknown TES center selection method: {selection_method}")
    if not active.any():
        raise ValueError("TES search found no supported source or target semantic center")
    if selection_method == 'cycle':
        competition_names = ([str(source_names[index]) for index in range(len(source_names))
                              if bool(source_retained[index])] + candidate_names)
        center_selection['candidates'] = [
            {**row,
             'name': candidate_names[index],
             'visual_top1_name': (None if row['visual_top1_index'] is None
                                  else competition_names[row['visual_top1_index']]),
             'pseudo_top1_name': (None if row['pseudo_top1_index'] is None
                                  else competition_names[row['pseudo_top1_index']])}
            for index, row in enumerate(center_selection['candidates'])
        ]

    report = {
        'source_selection': {key: value for key, value in source_selection.items()
                             if not isinstance(value, list)},
        'source': [{'name': str(name),
                    'top1_votes': source_selection['top1_votes'][i],
                    'valid_top1_votes': source_selection['valid_top1_votes'][i],
                    'transferability_weight': source_selection['transferability_weights'][i],
                    'vote_rate': source_selection['vote_rates'][i],
                    'score': source_selection['scores'][i],
                    'retained': bool(source_retained[i])}
                   for i, name in enumerate(source_names)],
        'unknown_samples': int(unknown.sum()),
        'unknown_center_selection': center_selection,
        'unknown_selection': unknown_selection,
        'candidate_pool': [{'name': str(nouns[i]), 'votes': int(votes[i]),
                            'similarity_sum': float(affinity[i])} for i in pool],
        'pruned_candidates': candidate_names,
        'r': active.cpu().tolist(),
        'selected_names': all_names[active.cpu().numpy()].tolist(),
        'joint_score': score if score is not None and math.isfinite(score) else None,
    }
    with open(os.path.join(log_dir, 'tes_semantic_search.json'), 'w') as file:
        json.dump(report, file, indent=2)
    return all_names, centers, active, int(active.sum()), int(source_retained.sum())
