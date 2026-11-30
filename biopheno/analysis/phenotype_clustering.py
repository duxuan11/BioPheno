"""Sparse PCA-neighbor graph, Leiden memberships, and UMAP layout."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import triu
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class GraphConfig:
    pca_components: int = 20
    knn_neighbors: int = 30
    leiden_resolution: float = 0.6
    umap_min_dist: float = 0.3
    distance_metric: str = "euclidean"
    seed: int = 42

    def __post_init__(self):
        for name in ("pca_components", "knn_neighbors", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"Invalid {name}")
        if self.seed >= 2**31:
            raise ValueError("seed must be smaller than 2**31")
        if not np.isfinite(self.leiden_resolution) or self.leiden_resolution <= 0:
            raise ValueError("leiden_resolution must be positive")
        if not 0 <= self.umap_min_dist <= 1:
            raise ValueError("umap_min_dist must be in [0, 1]")
        if self.distance_metric not in ("euclidean", "manhattan", "cosine"):
            raise ValueError("distance_metric must be euclidean, manhattan or cosine")


def _neighbors(coords, k, metric, seed):
    n = len(coords)
    # Exact search on moderate inputs. NN-descent avoids quadratic work on larger data.
    if n <= 5000:
        distances, indices = NearestNeighbors(n_neighbors=k, metric=metric, n_jobs=1).fit(coords).kneighbors()
        backend = "sklearn_exact"
    else:
        from pynndescent import NNDescent

        index = NNDescent(coords, n_neighbors=k + 1, metric=metric, random_state=seed, n_jobs=1)
        raw_indices, raw_distances = index.neighbor_graph
        indices = np.empty((n, k), dtype=np.int32)
        distances = np.empty((n, k), dtype=np.float32)
        missing = []
        for row, candidates in enumerate(raw_indices):
            valid = (candidates >= 0) & (candidates != row)
            if valid.sum() < k:
                missing.append(row)
            else:
                indices[row] = candidates[valid][:k]
                distances[row] = raw_distances[row, valid][:k]
        if missing:
            exact = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=1).fit(coords)
            batch_dist, batch_ind = exact.kneighbors(coords[missing])
            for row, candidates, dist in zip(missing, batch_ind, batch_dist, strict=True):
                keep = candidates != row
                indices[row], distances[row] = candidates[keep][:k], dist[keep][:k]
        backend = "pynndescent"
    # UMAP expects self in the first position.
    return np.column_stack((np.arange(n), indices)).astype(np.int32), np.column_stack(
        (np.zeros(n), distances),
    ).astype(np.float32), backend


def cluster_phenotypes(matrix, config=GraphConfig(), *, progress=lambda _: None):
    """Return PCA, Leiden membership and UMAP for a single shared feature matrix."""
    import igraph
    import leidenalg
    from umap import UMAP
    from umap.umap_ import fuzzy_simplicial_set

    if matrix.ndim != 2 or len(matrix) < 3 or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Graph analysis requires at least three eligible instances and a finite feature matrix")
    n, d = matrix.shape
    components = min(config.pca_components, n - 1, d)
    neighbors = min(config.knn_neighbors, n - 2, 256)
    if not np.any(np.ptp(matrix, axis=0)):
        raise ValueError("Eligible instances have no variation after feature filtering")
    progress("PCA")
    with threadpool_limits(limits=1):
        pca = PCA(n_components=components, svd_solver="full")
        coords = pca.fit_transform(matrix)
        progress("KNN graph")
        indices, distances, backend = _neighbors(coords, neighbors, config.distance_metric, config.seed)
        graph, _, _ = fuzzy_simplicial_set(
            coords, neighbors + 1, np.random.RandomState(config.seed), config.distance_metric,
            knn_indices=indices, knn_dists=distances,
        )
        edge = triu(graph, k=1, format="coo")
        progress("Leiden")
        network = igraph.Graph(n=n, edges=np.column_stack((edge.row, edge.col)), directed=False)
        partition = leidenalg.find_partition(
            network, leidenalg.RBConfigurationVertexPartition, weights=edge.data.astype(float),
            resolution_parameter=config.leiden_resolution, seed=config.seed,
        )
        labels = np.asarray(partition.membership, dtype=int) + 1
        progress("UMAP")
        embedding = UMAP(
            n_neighbors=neighbors + 1, min_dist=config.umap_min_dist, metric=config.distance_metric,
            random_state=config.seed, n_jobs=1, init="random", force_approximation_algorithm=True,
            precomputed_knn=(indices, distances, None),
        ).fit_transform(coords)
    return coords, labels, embedding, {
        "pca_components": components, "knn_neighbors": neighbors, "neighbor_backend": backend,
        "undirected_graph_edges": int(edge.nnz), "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    }
