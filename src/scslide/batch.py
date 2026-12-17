"""Control-based ComBat shrinkage and CellANOVA batch correction."""

import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import linalg

from ._core import dense, embedding, indices, matrix, positive, subset

_EPS = np.finfo(float).eps


def _posterior(z, par):
    n = len(z)
    gamma = z.mean(0) * np.sqrt(n)
    delta = z.var(0, ddof=1) if n > 1 else np.ones_like(gamma)
    if not par:
        # Only the posterior location enters the reference correction.
        star = gamma.copy()
        for i, d in enumerate(delta):
            if d > 0:
                w = np.exp(-0.5 * n * (gamma[i] - gamma) ** 2 / d)
                star[i] = w @ gamma / w.sum()
        return star
    gbar, t2 = gamma.mean(), gamma.var(ddof=1)
    m, v = delta.mean(), delta.var(ddof=1)
    a = 1002 if v < _EPS else 2 + m * m / v
    b = m * (a - 1)
    g, d = gamma, delta
    for _ in range(5000):
        den = t2 * n + d
        gn = np.divide(t2 * n * gamma + d * gbar, den, out=gamma.copy(), where=den > 0)
        dn = (0.5 * ((z - gn) ** 2).sum(0) + b) / (0.5 * n + a - 1)
        change = max(
            np.max(abs(gn - g) / np.maximum(abs(g), 1e-10)),
            np.max(abs(dn - d) / np.maximum(abs(d), 1e-10)),
        )
        g, d = gn, dn
        if change <= 1e-4:
            return g
    warnings.warn("ComBat posterior reached iteration limit", stacklevel=2)
    return g


def CorrectSampleComBat(
    object,
    batch_key,
    condition_key,
    control_label,
    *,
    assay=None,
    layer="data",
    par_prior=True,
    method="regression",
    correct_attenuation=False,
    floor_beta=None,
    output_layer=None,
):
    """Correct sample-level measurements and store each sample's beta in obs."""
    a = object
    if method not in ("regression", "subtraction"):
        raise ValueError("Unknown correction method")
    x = dense(matrix(a, layer, assay))
    if x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("At least two finite features required")
    batches = a.obs[batch_key]
    if batches.isna().any():
        raise ValueError("Missing batch labels")
    ctrl = a.obs[condition_key].isin(np.atleast_1d(control_label)).to_numpy()
    masks = [(b, (batches == b).to_numpy(dtype=bool)) for b in batches.unique()]
    observed = [x[m & ctrl] for _, m in masks if np.any(m & ctrl)]
    if len(observed) < 2:
        raise ValueError("Need controls in at least two batches")
    mu = x[ctrl].mean(0)
    df = int(ctrl.sum()) - len(observed)
    var = (
        sum(((g - g.mean(0)) ** 2).sum(0) for g in observed) / df
        if df
        else x[ctrl].var(0, ddof=1)
    )
    sd = np.sqrt(
        np.where(var > 0, var, np.median(var[var > 0]) if np.any(var > 0) else 1.0)
    )
    result = np.empty_like(x)
    beta = np.ones(len(x))
    for b, m in masks:
        z = x[m & ctrl]
        if len(z):
            center = mu + _posterior((z - mu) / sd, par_prior) * sd / np.sqrt(len(z))
        else:
            warnings.warn(
                f"No controls in {b}, using global control mean", stacklevel=2
            )
            center = mu
        if method == "regression":
            c = center - center.mean()
            den = c @ c
            if correct_attenuation and np.any(var > 0):
                den = max(0.5 * den, den - sd @ sd / max(len(z), 1))
            beta[m] = (
                (x[m] - x[m].mean(1, keepdims=True)) @ c / den if den >= _EPS else 0.0
            )
            if floor_beta is not None:
                beta[m] = np.maximum(beta[m], floor_beta)
        result[m] = x[m] - beta[m, None] * center
    if output_layer is None:
        output_layer = assay if assay in a.layers else layer
    if output_layer in ("X", "data"):
        a.X = result
    if output_layer not in ("X", "data") or output_layer in a.layers:
        a.layers[output_layer] = result
    a.obs["combat_beta"] = beta
    return a


def cellanova_calc_BE(
    object,
    integrate_key,
    control_dict,
    reduction,
    *,
    assay=None,
    layer="scale.data",
    features=None,
    var_cutoff=0.9,
    k_max=1500,
    k_select=None,
    new_assay_name="CORRECTED",
    max_core=1,
    store_diagnostics=False,
    output_path=None,
    chunk_size=4096,
):
    """Estimate a control residual subspace. Optionally stream output to a new .npy."""
    a = object
    x = matrix(a, layer, assay)
    j = None if features is None else indices(a.var_names, features, "features")
    L = embedding(a, reduction)
    L = L[:, np.any(abs(L) > _EPS, axis=0)]
    if not 0 < var_cutoff <= 1 or L.shape[1] == 0:
        raise ValueError("Check variance cutoff and embedding")
    batches = a.obs[integrate_key]
    if batches.isna().any():
        raise ValueError("Missing integration units")
    groups = (
        list(control_dict.values())
        if isinstance(control_dict, dict)
        else [control_dict]
    )
    if not groups or any(len(g) == 0 or not set(g) <= set(batches) for g in groups):
        raise ValueError("Missing control batches")

    def regress(b):
        ix = np.flatnonzero(batches == b)
        if np.linalg.matrix_rank(L[ix]) != L.shape[1]:
            raise ValueError(f"Too few cells or rank-deficient embedding in {b}")
        return linalg.lstsq(L[ix], dense(subset(x, ix, j)))[0]

    labels = batches.unique()
    with ThreadPoolExecutor(max_workers=positive(max_core, "max_core")) as pool:
        coefs = dict(zip(labels, pool.map(regress, labels), strict=False))
    overall = np.mean(list(coefs.values()), axis=0)
    centered = []
    for group in groups:
        block = np.stack([coefs[b] for b in group])
        centered.extend(block - block.mean(0))
    residual = np.vstack(centered)
    if not residual.any():
        raise ValueError("No variation between control batches")
    cap = min(residual.shape) - 1
    if cap < 1:
        raise ValueError("Need at least two control dimensions and features")
    bound = min(positive(k_max if k_select is None else k_select, "components"), cap)
    _, s, vh = linalg.svd(residual, full_matrices=False)
    k = bound
    if k_select is None:
        k = min(
            bound, 1 + np.searchsorted(np.cumsum(s * s) / np.sum(s * s), var_cutoff)
        )
    v = vh[:k].T
    if output_path is None:
        corrected = np.empty(x.shape)
    else:
        with open(output_path, "xb"):
            pass
        corrected = np.lib.format.open_memmap(
            output_path, mode="w+", dtype=float, shape=x.shape
        )
    for i in range(0, len(a), positive(chunk_size, "chunk_size")):
        sl = slice(i, i + chunk_size)
        b = dense(x[sl, :])
        selected = b if j is None else b[:, j]
        corr = (selected - L[sl] @ overall) @ v @ v.T
        corrected[sl] = b
        if j is None:
            corrected[sl] -= corr
        else:
            corrected[sl, j] -= corr
    if output_path is not None:
        corrected.flush()
    a.layers[new_assay_name] = corrected
    if store_diagnostics:
        a.uns[new_assay_name] = {"M_overall": overall.T, "DD1": s[:k], "VV1T": v}
    return a
