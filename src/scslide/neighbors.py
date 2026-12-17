"""Asymmetric cell-to-landmark neighbor search."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax

from ._core import embedding, indices, positive


def _landmarks(a, assay):
    if isinstance(assay, str):
        if assay not in a.uns.get("scslide_sketches", {}):
            raise ValueError(f"Unknown landmark sketch {assay!r}")
        assay = a.uns["scslide_sketches"][assay]
    return indices(a.obs_names, assay, "landmarks")


def _store(a, name, landmarks, ix, dist, weights=None):
    a.obsm[name + "_indices"] = ix.astype(np.int32)
    a.obsm[name + "_distances"] = dist
    a.uns.setdefault("scslide_graphs", {})[name] = np.asarray(
        a.obs_names[landmarks], dtype=str
    )
    if weights is not None:
        a.obsm[name + "_weights"] = weights
    return a


def _graph(a, name, k, sketch=None):
    graphs = a.uns.get("scslide_graphs", {})
    if name is None:
        candidates = [x for x in ("weighted.nn", "single.nn") if x in graphs]
        if len(candidates) != 1:
            raise ValueError(
                "Specify nn_name when there are zero or multiple default graphs"
            )
        name = candidates[0]
    if name not in graphs:
        raise ValueError(f"Missing neighbor graph {name}")
    labels = graphs[name]
    if sketch is not None and not np.array_equal(
        a.obs_names[_landmarks(a, sketch)], labels
    ):
        raise ValueError("Sketch does not match the stored graph")
    ix = a.obsm[name + "_indices"]
    if positive(k, "k_nn") > ix.shape[1]:
        raise ValueError(f"k_nn exceeds the stored {ix.shape[1]} neighbors")
    return name, labels, ix[:, :k], a.obsm[name + "_distances"][:, :k]


def _space(a, r, dims, l2):
    x = embedding(a, r, dims)
    if l2:
        lengths = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.where(lengths == 0, 1, lengths)
    return x


class _Search:
    """One reusable index for all query blocks."""

    def __init__(self, x, method):
        self.method = method
        if method == "exact":
            self.tree = cKDTree(x)
        elif method == "annoy":
            from annoy import AnnoyIndex

            self.tree = AnnoyIndex(x.shape[1], "euclidean")
            for i, row in enumerate(x):
                self.tree.add_item(i, row)
            self.tree.build(50, n_jobs=1)
        else:
            raise ValueError("nn_method must be exact or annoy")

    def query(self, x, k, workers):
        if self.method == "exact":
            return self.tree.query(x, k=k, workers=workers)
        ix = np.empty((len(x), k), dtype=np.int32)
        d = np.empty((len(x), k))
        for i, row in enumerate(x):
            ix[i], d[i] = self.tree.get_nns_by_vector(row, k, include_distances=True)
        return d, ix


def FindsmNN(
    object,
    sketch_assay="LANDMARK",
    reduction="pls",
    dims=None,
    *,
    k_nn=20,
    l2_norm=True,
    nn_name="single.nn",
    max_core=1,
    nn_method="exact",
):
    """Store nearest landmarks in one reduction, including self matches."""
    lm = _landmarks(object, sketch_assay)
    if positive(k_nn, "k_nn", 3) > len(lm):
        raise ValueError("Too few landmarks")
    x = _space(object, reduction, dims, l2_norm)
    dist, ix = _Search(x[lm], nn_method).query(x, k=k_nn, workers=max_core)
    return _store(object, nn_name, lm, ix, dist)


def _modality_weights(spaces, k, fixed, workers, sd_scale, smooth, nn_method):
    n, m = len(spaces[0]), len(spaces)
    sigmas = []
    nearest = []
    nn = []
    for x in spaces:
        d, j = _Search(x, nn_method).query(x, k=k, workers=workers)
        if nn_method == "annoy":
            # RcppAnnoy uses single-precision accumulation. Recompute the
            # two bandwidth endpoints so FMA build flags don't change WNN.
            single = x.astype(np.float32)
            for rank in (1, -1):
                delta = single - single[j[:, rank]]
                d[:, rank] = np.sqrt(np.cumsum(delta * delta, axis=1)[:, -1])
        nearest.append(d[:, 1])
        sigmas.append(np.maximum((d[:, -1] - d[:, 1]) * sd_scale, 1e-12))
        if fixed is None:
            nn.append(j[:, 1:])
    if fixed is not None:
        fixed = np.asarray(fixed, float)
        if fixed.shape != (m,) or np.any(fixed < 0) or not np.isclose(fixed.sum(), 1):
            raise ValueError("Provide nonnegative modality weights summing to one")
        weights = np.tile(fixed, (n, 1))
    else:
        exps = []
        for r, x in enumerate(spaces):

            def kernel(j, x=x, r=r):
                pred = np.zeros_like(x)
                for col in j.T:
                    pred += x[col]
                residual = np.linalg.norm(x - pred / j.shape[1], axis=1)
                return np.exp(-np.maximum(0, residual - nearest[r]) / sigmas[r])

            within = kernel(nn[r])
            ratios = np.stack(
                [
                    np.minimum(200, within / (kernel(j) + 1e-4))
                    for s, j in enumerate(nn)
                    if r != s
                ],
                axis=1,
            )
            if smooth:
                ratios = ratios[nn[r]].mean(1)
            exps.append(np.log(np.exp(ratios).sum(1)))
        weights = softmax(np.stack(exps, axis=1), axis=1)
    return weights, nearest, sigmas


def FindmmNN(
    object,
    sketch_assay="LANDMARK",
    reduction_list=("pca", "pls"),
    dims_list=None,
    *,
    k_nn=20,
    knn_range=200,
    l2_norm=True,
    fix_wnn_weights=None,
    nn_name="weighted.nn",
    max_core=1,
    sd_scale=1.0,
    smooth=False,
    kernel_power=1.0,
    chunk_size=256,
    nn_method="exact",
):
    """Seurat-compatible WNN with either fixed or cross-predicted modality weights.

    As in the compatible Seurat branch, candidate rank one is removed per
    modality before union, including for queries outside the landmark set.
    """
    lm = _landmarks(object, sketch_assay)
    positive(k_nn, "k_nn", 3)
    k_search = min(len(lm), positive(knn_range, "knn_range"))
    if k_search <= k_nn:
        raise ValueError("knn_range and landmark count must both exceed k_nn")
    m = len(reduction_list)
    if dims_list is None:
        dims_list = [None] * m
    if m < 2 or len(dims_list) != m or sd_scale <= 0 or kernel_power <= 0:
        raise ValueError("Check modalities, dimensions and kernel parameters")
    spaces = [
        _space(object, r, d, l2_norm)
        for r, d in zip(reduction_list, dims_list, strict=False)
    ]
    k = min(max(20, k_nn), k_search - 1)
    n = object.n_obs
    weights, nearest, sigmas = _modality_weights(
        spaces,
        min(n, max(20, k_nn)),
        fix_wnn_weights,
        max_core,
        sd_scale,
        smooth,
        nn_method,
    )
    references = [x[lm] for x in spaces]
    trees = [_Search(x, nn_method) for x in references]
    ix = np.empty((n, k), dtype=np.int32)
    dist = np.empty((n, k))
    for i in range(0, n, positive(chunk_size, "chunk_size")):
        sl = slice(i, min(i + chunk_size, n))
        cand = np.hstack(
            [
                t.query(x[sl], k=k_search, workers=max_core)[1][:, 1:]
                for t, x in zip(trees, spaces, strict=False)
            ]
        )
        # Mark repeated candidates while retaining deterministic modality order.
        order = np.argsort(cand, axis=1, kind="stable")
        dup = np.diff(np.take_along_axis(cand, order, axis=1), axis=1) == 0
        score = np.zeros(cand.shape)
        for r, (x, ref) in enumerate(zip(spaces, references, strict=False)):
            d = np.linalg.norm(x[sl, None, :] - ref[cand], axis=2)
            scaled = np.maximum(d - nearest[r][sl, None], 0) / sigmas[r][sl, None]
            score += weights[sl, r, None] * np.exp(-(scaled**kernel_power))
        u, v = np.where(dup)
        score[u, order[u, v + 1]] = -np.inf
        best = np.argsort(-score, axis=1, kind="stable")[:, :k]
        ix[sl] = np.take_along_axis(cand, best, axis=1)
        dist[sl] = np.sqrt(
            np.clip((1 - np.take_along_axis(score, best, axis=1)) / 2, 0, 1)
        )
    return _store(object, nn_name, lm, ix, dist, weights)
