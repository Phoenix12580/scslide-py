"""Diffusion maps with destiny's local kernel and spectral ordering."""

import numpy as np
from anndata import AnnData
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from ._core import dense, features_for, matrix, positive


def _kernel(x, metric, distance, k, chunk):
    n = len(x) if distance is None else distance.shape[0]
    if distance is None:
        if metric in ("cosine", "rankcor"):
            if metric == "rankcor":
                x = rankdata(x, axis=1)
            # knn.covertree computes cosine on centered observations.
            x = x - x.mean(axis=1, keepdims=True)
            if np.any(np.linalg.norm(x, axis=1) == 0):
                raise ValueError("Undefined correlation for constant observations")
            metric = "cosine"
        elif metric in ("euclidean", "l2"):
            metric = "euclidean"
        else:
            raise ValueError("Expected cosine, rankcor or euclidean")
    else:
        distance = dense(distance)
        if (
            distance.shape != (n, n)
            or not np.allclose(distance, distance.T)
            or np.any(distance < 0)
        ):
            raise ValueError("Expected a symmetric nonnegative distance matrix")
        if not np.allclose(distance.diagonal(), 0):
            raise ValueError("Distance matrix must have a zero diagonal")
    sig = np.empty(n)
    blocks = []
    local = np.arange(min(k, 7) - min(k, 3), min(k, 7))
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        d = cdist(x[sl], x, metric) if distance is None else distance[sl].copy()
        d[np.arange(len(d)), np.arange(i, i + len(d))] = np.inf
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        near = np.take_along_axis(d, idx, axis=1)
        sig[sl] = np.sort(near, axis=1)[:, local].mean(1) / 2
        if distance is not None:
            blocks.append(sparse.csr_matrix(distance[sl]))
        else:
            blocks.append(
                sparse.csr_matrix(
                    (near.ravel(), idx.ravel(), np.arange(len(d) + 1) * k),
                    shape=d.shape,
                )
            )
    if not np.all(np.isfinite(sig)) or np.any(sig <= 0):
        raise ValueError(
            "Zero or invalid local bandwidth, check duplicate observations"
        )
    graph = sparse.vstack(blocks, format="csr")
    graph = graph.maximum(graph.T).tocoo()
    a, b = sig[graph.row], sig[graph.col]
    width = a * a + b * b
    graph.data = np.sqrt(2 * a * b / width) * np.exp(-(graph.data**2) / width)
    d = 1 + np.asarray(graph.sum(1)).ravel()
    graph.data /= d[graph.row] * d[graph.col]
    norm = np.asarray(graph.sum(1)).ravel()
    if np.any(norm <= 0):
        raise ValueError("Disconnected observations in diffusion graph")
    graph.data /= np.sqrt(norm[graph.row] * norm[graph.col])
    return graph.tocsr()


def RunDiffusionMap(
    object=None,
    *,
    assay=None,
    features=None,
    layer=None,
    metric="cosine",
    distance_matrix=None,
    ncomp=20,
    reduction_name="DiffMap",
    weight_by_var=True,
    seed_use=101,
    k=None,
    chunk_size=512,
):
    """Return embeddings and eigenvalues or save them on AnnData."""
    ad = isinstance(object, AnnData)
    if distance_matrix is None:
        if object is None:
            raise ValueError("Supply data or distance_matrix")
        if ad and layer is None:
            layer = next(
                (key for key in ("scale.data", "scaled") if key in object.layers),
                "data",
            )
        x = dense(matrix(object, layer, assay))
        if ad:
            x = x[:, features_for(object, features)]
        n = len(x)
    else:
        x = None
        n = distance_matrix.shape[0]
        if object is not None and object.shape[0] != n:
            raise ValueError("Wrong distance matrix dimension")
    if n < 3:
        raise ValueError("Need at least three observations")
    num = min(n - 2, positive(ncomp, "ncomp"))
    if k is None:
        m = n - 1
        k = (
            m
            if m <= 1000
            else 100
            if m >= 10000
            else round(100 + (m - 100) * (1 + np.cos((m - 1000) * np.pi / 9000)) / 2)
        )
    if positive(k, "k", 2) >= n:
        raise ValueError("k must be smaller than n")
    graph = _kernel(x, metric, distance_matrix, k, positive(chunk_size, "chunk_size"))
    if n <= 512:
        vals, vecs = np.linalg.eigh(graph.toarray())
    else:
        vals, vecs = eigsh(
            graph,
            k=num + 1,
            which="LM",
            v0=np.random.default_rng(seed_use).normal(size=n),
        )
    top = np.argsort(-abs(vals))[: num + 1]
    top = top[np.argsort(-vals[top])][1:]
    vals, vecs = vals[top], vecs[:, top]
    if weight_by_var:
        vecs *= np.sqrt(np.maximum(vals, 0))
    if ad:
        object.obsm["X_" + reduction_name] = vecs
        object.uns[reduction_name] = {"eigenvalues": vals}
        return object
    return {"embeddings": vecs, "eigenvalues": vals}
