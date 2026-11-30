"""Deterministic clustering in weighted SAC feature space."""

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def fit_clusters(matrix, config):
    requested = config["clusters"]
    unique = len(np.unique(matrix, axis=0))
    max_k = min(11, unique, len(matrix) - 1)
    ks = range(2, max_k + 1) if requested is None else [requested] if requested <= max_k else []
    if not ks:
        return None
    total = np.square(matrix - matrix.mean(axis=0)).sum()
    with threadpool_limits(limits=1):
        models = {k: KMeans(n_clusters=k, n_init=10, random_state=config["seed"]).fit(matrix) for k in ks}
    scores = {k: float(model.inertia_ / total + 0.02 * k) for k, model in models.items()}
    k = min(scores, key=scores.get)
    return models[k].labels_ + 1, k, scores
