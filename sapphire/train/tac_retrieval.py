"""Retrieve a discrete WordNet candidate vocabulary by TAC-style reverse assignment."""

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F


@torch.no_grad()
def reverse_assign_nouns(prototypes, noun_features, top_per_cluster):
    """Assign each noun to its best cluster, then rank its cluster specificity."""
    similarities = F.normalize(prototypes.float(), dim=1) @ F.normalize(noun_features.float(), dim=1).T
    confidence, assignments = similarities.softmax(dim=0).max(dim=0)
    selected = []
    for cluster in range(len(prototypes)):
        indices = torch.where(assignments == cluster)[0]
        order = confidence[indices].argsort(descending=True, stable=True)
        indices = indices[order[:top_per_cluster]]
        selected.append((indices.tolist(), confidence[indices].tolist()))
    return selected


@torch.no_grad()
def retrieve_tac_nouns(visual, noun_features, names, source_names, cluster_count,
                       top_per_cluster, seed, n_init=10):
    if min(len(visual), cluster_count, top_per_cluster, n_init) < 1:
        raise ValueError('TAC requires nonempty features and positive clustering settings')
    if len(names) != len(noun_features):
        raise ValueError('WordNet names and embeddings have different lengths')

    def canonical(name):
        return ' '.join(str(name).replace('_', ' ').casefold().split())

    seen = {canonical(name) for name in source_names}
    eligible = []
    for index, name in enumerate(names):
        key = canonical(name)
        if key not in seen:
            eligible.append(index)
            seen.add(key)
    if not eligible:
        raise ValueError('No WordNet candidates remain after excluding exact source names')
    visual = F.normalize(visual.float(), dim=1)
    with threadpool_limits(limits=4):
        labels = KMeans(n_clusters=min(cluster_count, len(visual)), n_init=n_init,
                        random_state=seed).fit_predict(visual.cpu().numpy())
    labels = torch.as_tensor(labels, device=visual.device)
    _, groups, sizes = torch.unique(labels, sorted=True, return_inverse=True, return_counts=True)
    prototypes = visual.new_zeros((len(sizes), visual.shape[1])).index_add_(0, groups, visual)
    candidates = reverse_assign_nouns(prototypes, noun_features[eligible], top_per_cluster)
    selected = [eligible[index] for indices, _ in candidates for index in indices]
    report = [{'size': size, 'candidates': [
        {'word': str(names[eligible[index]]), 'cluster_probability': score}
        for index, score in zip(indices, scores)]}
        for size, (indices, scores) in zip(sizes.tolist(), candidates)]
    return noun_features[selected], np.asarray(names, dtype=object)[selected], report
