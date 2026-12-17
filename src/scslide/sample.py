"""Group-balanced sketching, response screening and sample aggregation."""

import warnings

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import linalg, sparse
from sklearn.utils.extmath import randomized_svd

from ._core import (
    NormalizeChiSquared,
    dense,
    design,
    embedding,
    features_for,
    indices,
    log_normalize,
    matrix,
    positive,
    rows,
    subset,
)
from .neighbors import FindmmNN, FindsmNN, _graph
from .pls import RunPLS


def _uniform(seed, size):
    # R's Mersenne Twister initialization and 32-bit uniforms.
    if seed is None:
        return np.random.default_rng().random(size)
    state = []
    cur = int(seed)
    for i in range(675):
        cur = (69069 * cur + 1) & 0xFFFFFFFF
        if i >= 51:
            state.append(cur)
    rng = np.random.RandomState(0)
    rng.set_state(("MT19937", np.array(state, dtype=np.uint32), 624, 0, 0.0))
    return rng.randint(0, 2**32, size, dtype=np.uint32) / 2**32


def _draw(i, w, size, seed):
    if size >= len(i):
        return i
    if np.sum(w > 0) < size:
        raise ValueError("Not enough positive sketch weights")
    # R's descending sort cycles the first item to the end for equal weights.
    order = (
        np.roll(np.arange(len(i)), -1)
        if np.ptp(w) == 0
        else np.argsort(-w, kind="stable")
    )
    probs = w[order].astype(float)
    probs /= probs.sum()
    # Fenwick tree for weighted sampling without replacement.
    n = len(order)
    tree = np.r_[0.0, probs]
    for j in range(1, n + 1):
        parent = j + (j & -j)
        if parent <= n:
            tree[parent] += tree[j]
    selected = []
    total = 1.0
    for u in _uniform(seed, size):
        x = u * total
        pos = 0
        step = 1 << (n.bit_length() - 1)
        while step:
            trial = pos + step
            if trial <= n and tree[trial] < x:
                x -= tree[trial]
                pos = trial
            step //= 2
        selected.append(i[order[pos]])
        total -= probs[pos]
        j = pos + 1
        while j <= n:
            tree[j] -= probs[pos]
            j += j & -j
    return selected


def _leverage(x, seed, nsketch):
    n, p = x.shape
    rank = min(50, n, p)
    if n < 1.5 * nsketch or p >= n / 1.1 or p > 5000:
        if n * p < 5_000_000:
            u = linalg.svd(dense(x), full_matrices=False)[0][:, :rank]
        else:
            u = randomized_svd(x, n_components=rank, random_state=seed, n_iter=7)[0]
        return (u * u).sum(1)
    rng = np.random.default_rng(seed)
    m = max(nsketch, int(np.ceil(p * 1.1)))
    S = sparse.csr_matrix(
        (rng.choice([-1.0, 1.0], n), (rng.integers(m, size=n), np.arange(n))),
        shape=(m, n),
    )
    R = linalg.qr(dense(S @ x), mode="r")[0][:p]
    d = min(p, int(np.ceil(32 * np.log(n))))
    jl = rng.normal(size=(p, d)) / np.sqrt(d)
    try:
        transform = linalg.solve_triangular(R, jl)
    except linalg.LinAlgError:
        transform = linalg.pinv(R) @ jl
    result = np.empty(n)
    for j in range(0, n, 4096):
        b = x[j : j + 4096] @ transform
        result[j : j + 4096] = np.einsum("ij,ij->i", b, b)
    return result


def SketchDataByGroup(
    object,
    group_by=None,
    ncells=1000,
    *,
    assay=None,
    sketched_assay="sketch",
    method="Uniform",
    var_name="leverage.score",
    cells=None,
    over_write=False,
    seed=123,
    features=None,
    min_cells_per_group=10,
    nsketch=5000,
    layer="data",
):
    """Save a named sketch as ordered cell identifiers in uns['scslide_sketches']."""
    a = object
    if sketched_assay in (assay, "RNA", "X") or sketched_assay in a.layers:
        raise ValueError("Cannot overwrite the source assay")
    ix = rows(a, assay)
    if cells is not None:
        choice = indices(a.obs_names, cells, "cells")
        if not np.isin(choice, ix).all():
            raise ValueError("Cells outside the source assay")
    else:
        groups = (
            a.obs[group_by].iloc[ix] if group_by else pd.Series(np.zeros(len(ix), int))
        )
        labels = groups.dropna().unique()
        if method == "LeverageScore":
            x = subset(
                matrix(a, layer, assay),
                ix,
                None if features is None else features_for(a, features),
            )
            w = _leverage(x, seed, positive(nsketch, "nsketch"))
        elif method == "Uniform":
            w = np.ones(len(ix))
        else:
            raise ValueError("method must be Uniform or LeverageScore")
        col = var_name
        suffix = 0
        while not over_write and col in a.obs:
            suffix += 1
            col = f"{var_name}.{suffix}"
        a.obs[col] = pd.Series(w, index=a.obs_names[ix])
        if isinstance(ncells, dict):
            sizes = [ncells.get(g, next(iter(ncells.values()))) for g in labels]
        else:
            sizes = np.broadcast_to(ncells, (len(labels),))
        choice = []
        for j, (g, size) in enumerate(zip(labels, sizes, strict=False)):
            members = np.flatnonzero((groups == g).fillna(False).to_numpy(dtype=bool))
            if group_by and len(members) < min_cells_per_group:
                choice.extend(ix[members])
            else:
                rs = seed + j + 2 if seed is not None and group_by else seed
                choice.extend(
                    _draw(ix[members], w[members], positive(size, "ncells"), rs)
                )
    if not len(choice):
        raise ValueError("No cells sampled")
    a.uns.setdefault("scslide_sketches", {})[sketched_assay] = np.asarray(
        a.obs_names[np.sort(choice)], dtype=str
    )
    return a


def QuickCorTest(
    object,
    Y,
    *,
    assay=None,
    layer="data",
    group_by=None,
    cor_cutoff=None,
    top_prop=0.01,
    min_pct=0.1,
    min_cells=100,
    unlist=True,
):
    """Screen genes by absolute within-group Pearson correlations."""
    a = object
    if top_prop is None and cor_cutoff is None:
        raise ValueError("Provide top_prop or cor_cutoff")
    if top_prop is not None and not 0 < top_prop <= 1:
        raise ValueError("top_prop must be in (0,1]")
    if isinstance(Y, (list, tuple)) and len(Y) > 1 and isinstance(Y[0], str):
        raise ValueError("QuickCorTest requires a single outcome")
    ix = rows(a, assay)
    vals = a.obs[group_by].iloc[ix] if group_by else pd.Series(["all"] * len(ix))
    y, _ = design(Y, a.n_obs, a.obs)
    result = {}
    for g in vals.dropna().unique():
        result[g] = []
        idx = ix[(vals == g).fillna(False).to_numpy(dtype=bool)]
        if len(idx) < min_cells:
            continue
        yc = y[idx] - y[idx].mean(0)
        yc = yc[:, np.any(yc != 0, axis=0)]
        if not yc.size:
            continue
        x = subset(matrix(a, layer, assay), idx).astype(float)
        mask = np.asarray((x > 0).sum(0)).ravel() >= min_pct * len(idx)
        x = x[:, mask]
        if x.shape[1] == 0:
            continue
        sums = np.asarray(x.sum(0)).ravel()
        ss = (
            np.asarray(x.multiply(x).sum(0)).ravel()
            if sparse.issparse(x)
            else (x * x).sum(0)
        )
        denom = np.sqrt(np.maximum(ss - sums**2 / len(idx), 0))[
            :, None
        ] * np.linalg.norm(yc, axis=0)
        cor = np.divide(
            abs(x.T @ yc), denom, out=np.full(denom.shape, -np.inf), where=denom > 0
        )
        num = int(np.ceil((top_prop or 1.0) * len(cor)))
        sel = []
        for v in cor.T:
            ids = np.argsort(-v, kind="stable")[:num]
            sel.extend(ids[v[ids] >= (cor_cutoff or 0.0)])
        if sel:
            result[g] = a.var_names[mask][
                np.unique(sel) if cor.shape[1] > 1 else sel
            ].tolist()
    return (
        list(dict.fromkeys(x for genes in result.values() for x in genes))
        if unlist
        else result
    )


def PrepareSampleObject(
    object,
    Y,
    *,
    assay=None,
    add_hvg=True,
    group_by_cor_test=None,
    sketch_training=True,
    group_by_sketch=None,
    ncells_per_group=1000,
    training_assay_name="TRAINING",
    training_sketch_method="Uniform",
    ncells_landmark=2000,
    landmark_assay_name="LANDMARK",
    landmark_sketch_method="LeverageScore",
    ncomp=10,
    pls_function="plsr",
    pls_reduction_name="pls",
    modality="multi",
    k_nn=5,
    knn_range=200,
    l2_norm=True,
    name_reduction_1="pca",
    dims_reduction_1=None,
    nn_name=None,
    fix_wnn_weights=(0.5, 0.5),
    rm_training_assay=False,
    max_core=1,
    seed=123,
    features=None,
    chunk_size=4096,
    landmark_cells=None,
    training_cells=None,
    nn_method="exact",
):
    """Train on a sketch, project all cells and construct an asymmetric graph."""
    a = object
    if modality not in ("multi", "single"):
        raise ValueError("Expected multi or single modality")
    if modality == "multi":
        first = embedding(a, name_reduction_1)
        if dims_reduction_1 is None:
            dims_reduction_1 = np.arange(min(first.shape[1], 30))
    base = a.var_names[features_for(a, features)].tolist()
    train = assay
    if sketch_training:
        train = training_assay_name
        SketchDataByGroup(
            a,
            group_by_sketch,
            ncells_per_group,
            assay=assay,
            sketched_assay=train,
            method=training_sketch_method,
            seed=seed,
            features=features,
            cells=training_cells,
        )
    use = base
    if add_hvg:
        extra = QuickCorTest(a, Y, group_by=group_by_cor_test, assay=train)
        use = list(dict.fromkeys(base + extra))
    if landmark_cells is None and ncells_landmark >= len(rows(a, train)):
        warnings.warn(
            "All training cells are landmarks. Landmarks are excluded from counts.",
            stacklevel=2,
        )
    SketchDataByGroup(
        a,
        None,
        ncells_landmark,
        assay=train,
        sketched_assay=landmark_assay_name,
        method=landmark_sketch_method,
        features=base,
        seed=seed,
        cells=landmark_cells,
    )
    target = Y
    if not isinstance(Y, str) and not (
        isinstance(Y, (list, tuple)) and isinstance(Y[0], str)
    ):
        target = design(Y, a.n_obs, a.obs)[0][rows(a, train)]
    key = pls_reduction_name
    RunPLS(
        a,
        target,
        ncomp,
        features=use,
        layer="data",
        assay=train,
        reduction_name=key,
        scale=True,
        pls_function=pls_function,
        threads=max_core,
        chunk_size=chunk_size,
    )
    if sketch_training:
        fit = a.uns[key]
        j = indices(a.var_names, fit["features"])
        coef = a.varm[key][j] / fit["feature_sd"][:, None]
        shift = fit["feature_mean"] @ coef
        data = matrix(a, "data", assay)
        proj = np.empty((len(a), coef.shape[1]))
        for i in range(0, len(a), chunk_size):
            block = slice(i, i + chunk_size)
            proj[block] = subset(data, block, j) @ coef - shift
        key = "proj." + key
        a.obsm["X_" + key] = proj
        if rm_training_assay:
            del a.uns["scslide_sketches"][train]
    if modality == "single":
        return FindsmNN(
            a,
            landmark_assay_name,
            key,
            k_nn=k_nn,
            l2_norm=l2_norm,
            nn_name=nn_name or "single.nn",
            max_core=max_core,
            nn_method=nn_method,
        )
    return FindmmNN(
        a,
        landmark_assay_name,
        [name_reduction_1, key],
        [dims_reduction_1, None],
        k_nn=k_nn,
        knn_range=knn_range,
        l2_norm=l2_norm,
        fix_wnn_weights=fix_wnn_weights,
        nn_name=nn_name or "weighted.nn",
        max_core=max_core,
        nn_method=nn_method,
    )


def GenerateSampleObject(
    object,
    group_by="ident",
    *,
    nn_name=None,
    k_nn=5,
    sketch_assay=None,
    return_anndata=True,
    new_assay_name="LMC",
    normalization_method="ChiSquared",
    scale_factor=10000,
    rename_group_by=None,
    add_meta_data=True,
    cells_use=None,
):
    """Return sample × landmark AnnData (or counts DataFrame) omitting landmark cells."""
    a = object
    if normalization_method not in ("ChiSquared", "LogNormalize"):
        raise ValueError("Expected ChiSquared or LogNormalize")
    if not isinstance(group_by, str):
        if len(group_by) != 1:
            raise ValueError("Specify one grouping column")
        group_by = group_by[0]
    name, lm, ix, _ = _graph(a, nn_name, k_nn, sketch_assay)
    samples = a.obs[group_by]
    groups = pd.Categorical(samples).remove_unused_categories()
    if len(groups.categories) < 2:
        raise ValueError("Need at least two samples")
    keep = (groups.codes >= 0) & ~a.obs_names.isin(lm)
    if cells_use is not None:
        mask = a.obs_names.isin(cells_use)
        if not mask.any():
            raise ValueError("No matching cells")
        keep &= mask
    data = np.ones(keep.sum() * k_nn, dtype=np.int64)
    mat = sparse.csr_matrix(
        (data, (np.repeat(groups.codes[keep], k_nn), ix[keep].ravel())),
        shape=(len(groups.categories), len(lm)),
    )
    labels = lm
    if rename_group_by is not None:
        keys = [k for k in np.atleast_1d(rename_group_by) if k in a.obs]
        if keys:
            labels = a.obs.loc[lm, keys[0]].astype(str)
        else:
            warnings.warn("Unknown rename column. Using landmark IDs", stacklevel=2)
    names = pd.Index([f"{'_'.join(x.split())}_LM{i + 1}" for i, x in enumerate(labels)])
    obs = pd.DataFrame(index=groups.categories)
    if add_meta_data:
        by = a.obs.groupby(group_by, observed=True)
        for col in a.obs.columns:
            if col == group_by:
                obs[col] = obs.index
            elif (by[col].nunique(dropna=False) <= 1).all():
                obs[col] = by[col].first().reindex(obs.index)
    obs.index = obs.index.astype(str)
    if not obs.index.is_unique:
        raise ValueError("Sample labels collide after string conversion")
    if not return_anndata:
        return pd.DataFrame(mat.toarray(), index=obs.index, columns=names)
    var = pd.DataFrame({"landmark_id": lm}, index=names)
    norm = (
        NormalizeChiSquared(mat)
        if normalization_method == "ChiSquared"
        else log_normalize(mat, scale_factor)
    )
    return AnnData(
        X=norm,
        obs=obs,
        var=var,
        layers={"counts": mat},
        uns={
            "assay": new_assay_name,
            "nn_name": name,
            "normalization": normalization_method,
        },
    )
