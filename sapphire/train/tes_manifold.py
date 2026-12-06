"""Open-vocabulary anchoring and discrete center discovery for UniDA-TES."""

import math

import numpy as np
import torch
import torch.nn.functional as F


def centered_noun_scores(queries, nouns, batch_size):
    """Column-centered cosine: subtract each noun's mean over target images.

    Computing that mean in feature space avoids storing the full image/noun matrix.
    Queries may be convex combinations of individually normalized modalities.
    """
    centered = queries - queries.mean(0, keepdim=True)
    for rows in centered.split(batch_size):
        yield rows @ nouns.T


@torch.no_grad()
def manifold_anchors(visual, nouns, top_m, temperature, batch_size):
    nouns = F.normalize(nouns.float(), dim=-1)
    visual = F.normalize(visual.float(), dim=-1)
    if min(top_m, batch_size, temperature, len(nouns), len(visual)) <= 0:
        raise ValueError('Manifold anchoring requires nonempty inputs and positive retrieval settings')
    indices, embeddings = [], []
    for scores in centered_noun_scores(visual, nouns, batch_size):
        top = scores.topk(min(top_m, len(nouns)), dim=1)
        weights = (top.values / temperature).softmax(1)
        embeddings.append(F.normalize((nouns[top.indices] * weights.unsqueeze(-1)).sum(1), dim=-1))
        indices.append(top.indices)
    return torch.cat(embeddings), torch.cat(indices)


@torch.no_grad()
def recall_candidates(queries, nouns, limit, votes_per_image, batch_size):
    """Rank frequent centered top matches first, then fill by peak centered score."""
    hits = torch.zeros(len(nouns), dtype=torch.long, device=nouns.device)
    peak = nouns.new_full((len(nouns),), -float('inf'))
    for scores in centered_noun_scores(queries, nouns, batch_size):
        top = scores.topk(min(votes_per_image, len(nouns)), dim=1)
        hits += torch.bincount(top.indices.flatten(), minlength=len(nouns))
        peak = torch.maximum(peak, scores.amax(0))
    order = peak.argsort(descending=True, stable=True)
    order = order[hits[order].argsort(descending=True, stable=True)]
    return order[:limit]


@torch.enable_grad()
def gate_centers(logits, cfg, diversity_weight):
    """Fit one sigmoid gate per real text center using label-free IM and sparsity."""
    count = logits.shape[1]
    votes = torch.bincount(logits.argmax(1), minlength=count).float()
    initial = ((votes + 0.5).log() - math.log(len(logits) / count + 0.5)).clamp(-3, 3)
    gates = initial.requires_grad_()
    optimizer = torch.optim.Adam([gates], lr=float(cfg.gate_lr))
    log_count = np.log(count)
    # The conditional softmax cannot see a uniform decrease in all gates. Keep
    # a penalty on the original probability mass lost by switching gates off.
    reference_p = logits.softmax(dim=1)
    for _ in range(int(cfg.gate_steps)):
        gate_probs = gates.sigmoid()
        log_p = (logits + F.logsigmoid(gates)).log_softmax(dim=1)
        p = log_p.exp()
        occupancy = p.mean(0)
        entropy = -(p * log_p).sum(1).mean()
        diversity = -(occupancy * occupancy.clamp_min(1e-12).log()).sum()
        sparsity = gate_probs.sum() / min(count, int(cfg.gate_sparsity_scale))
        binary_penalty = (gate_probs * (1 - gate_probs)).mean()
        coverage_loss = -(reference_p @ gate_probs).clamp_min(1e-8).log().mean()
        loss = ((entropy - diversity_weight * diversity) / log_count
                + float(cfg.gate_coverage) * coverage_loss
                + float(cfg.gate_sparsity) * sparsity
                + float(cfg.gate_binarization) * binary_penalty)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        probs = gates.sigmoid()
        keep = probs >= float(cfg.gate_threshold)
        fallback = int(keep.sum()) < 2
        if fallback:
            keep[probs.topk(2).indices] = True
    return keep, probs, fallback


@torch.no_grad()
def discover_manifold_nouns(visual, pseudo, source_names, nouns, noun_names, cfg,
                            diversity_weight):
    """Retrieve and gate unknown WordNet nouns independently of source selection."""
    alpha = float(cfg.pseudo_weight)
    if (not 0 <= alpha <= 1 or not 0 < float(cfg.gate_threshold) < 1
            or min(cfg.candidate_pool, cfg.votes_per_image, cfg.retrieval_batch_size,
                   cfg.gate_steps, cfg.gate_lr, cfg.gate_temperature, cfg.gate_sparsity_scale,
                   cfg.gate_coverage) <= 0
            or min(cfg.gate_sparsity, cfg.gate_binarization, diversity_weight) < 0):
        raise ValueError('Invalid manifold search configuration')
    visual, pseudo, nouns = (F.normalize(x.float(), dim=-1) for x in (visual, pseudo, nouns))
    if visual.shape != pseudo.shape or len(visual) == 0:
        raise ValueError('Manifold search requires matched nonempty visual and TES features')

    def canonical(name):
        return ' '.join(str(name).replace('_', ' ').casefold().split())

    seen = {canonical(name) for name in source_names}
    eligible = []
    for index, name in enumerate(noun_names):
        key = canonical(name)
        if key not in seen:
            eligible.append(index)
            seen.add(key)
    eligible = torch.as_tensor(eligible, device=nouns.device, dtype=torch.long)
    if min(len(eligible), cfg.candidate_pool) < 2:
        raise ValueError('Manifold search requires at least two eligible target nouns')
    joint = (1 - alpha) * visual + alpha * pseudo
    recalled = recall_candidates(joint, nouns[eligible], int(cfg.candidate_pool),
                                 int(cfg.votes_per_image), int(cfg.retrieval_batch_size))
    candidates = eligible[recalled]
    centers = nouns[candidates]
    names = np.asarray([str(noun_names[i]) for i in candidates.tolist()], dtype=object)
    # CSLS-style centering is for retrieval only. IM scores genuine text centers
    # in the same cosine geometry that Stage 2 and UniMS consume.
    logits = joint @ centers.T / float(cfg.gate_temperature)
    keep, gates, fallback = gate_centers(logits.detach(), cfg, diversity_weight)
    report = {'candidate_nouns': len(candidates), 'used_minimum_center_fallback': fallback,
              'gates': [{'name': name, 'gate': value, 'retained': retained}
                        for name, value, retained in zip(names, gates.tolist(), keep.tolist())]}
    return names[keep.cpu().numpy()], centers[keep], report


def cross_modal_kl(visual, pseudo, centers, temperature, standardize=True):
    """Use a shared set of real text anchors and stop gradients into the teacher."""
    with torch.autocast(device_type=visual.device.type, enabled=False):
        anchors = F.normalize(centers.detach().float(), dim=-1)
        student = F.normalize(visual.float(), dim=-1) @ anchors.T
        teacher = F.normalize(pseudo.detach().float(), dim=-1) @ anchors.T
        if standardize:
            def standardize_rows(x):
                return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True, unbiased=False).clamp_min(1e-6)
            student, teacher = standardize_rows(student), standardize_rows(teacher)
        return F.kl_div((student / temperature).log_softmax(1),
                        (teacher / temperature).softmax(1), reduction='batchmean')
