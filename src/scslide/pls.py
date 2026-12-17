"""Partial least squares with deflation represented by low-rank factors."""

import warnings
from contextlib import nullcontext

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import linalg, sparse
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from ._core import dense, design, features_for, indices, matrix, positive, rows, subset


class _Blocks:
    """Products with a centered matrix, including HDF5 / backed sparse datasets."""

    def __init__(self, x, center, chunk_size):
        self.x = x
        self.n, self.p = x.shape
        self.chunk = positive(chunk_size, "chunk_size")
        sx = np.zeros(self.p)
        ss = np.zeros(self.p)
        for _, b in self.blocks():
            sx += np.asarray(b.sum(0)).ravel()
            ss += (
                np.asarray(b.multiply(b).sum(0)).ravel()
                if sparse.issparse(b)
                else np.einsum("ij,ij->j", b, b)
            )
        if not np.isfinite(ss).all():
            raise ValueError("X contains non-finite entries")
        self.mean = sx / self.n if center else np.zeros(self.p)
        self.ss = np.maximum(ss - self.n * self.mean**2, 0)

    def blocks(self):
        for i in range(0, self.n, self.chunk):
            sl = slice(i, i + self.chunk)
            yield sl, self.x[sl, :].astype(float, copy=False)

    def right(self, m):
        shift = self.mean @ m
        return np.concatenate([b @ m - shift for _, b in self.blocks()])

    def left(self, m):
        ans = np.zeros((self.p,) + m.shape[1:])
        for sl, b in self.blocks():
            ans += b.T @ m[sl]
        return ans - np.multiply.outer(self.mean, m.sum(axis=0))


def _basis(a):
    q, r, piv = linalg.qr(a, mode="economic", pivoting=True)
    if not r[0, 0]:
        raise ValueError("Zero-rank canonical variate")
    tol = np.finfo(float).eps * 2 ** np.floor(np.log2(abs(r[0, 0]))) * max(a.shape)
    rank = np.count_nonzero(np.abs(r.diagonal()) > tol)
    return q[:, :rank], r[:rank, :rank], piv[:rank]


def _fit(
    x,
    y,
    ncomp,
    *,
    canonical=False,
    y_add=None,
    center=True,
    stripped=False,
    threads=1,
    chunk_size=4096,
    w_tol=0.0,
    x_tol=1e-12,
    strict=True,
):
    x = matrix(x)
    n, p = x.shape
    k = positive(ncomp, "ncomp")
    positive(threads, "threads", 0)
    if k > min(n - 1, p - int(strict)):
        raise ValueError(
            "ncomp must be less than min(n, p)" if strict else "Too many components"
        )
    y, labels = design(y, n)
    ym = y.mean(0) if center else np.zeros(y.shape[1])
    if canonical:
        target = y if y_add is None else np.column_stack((y, design(y_add, n)[0]))
        qy, _, _ = _basis(y)
    else:
        target = y - ym
    q = y.shape[1]
    W = np.zeros((p, k))
    P = np.zeros_like(W)
    T = np.zeros((n, k))
    U = np.zeros_like(T)
    Q = np.zeros((q, k))
    B = np.empty((p, q, k))
    A = np.zeros((target.shape[1], k))
    cc = np.zeros(k)
    norms = np.zeros(k)
    with (
        threadpool_limits(limits=threads, user_api="blas") if threads else nullcontext()
    ):
        X = _Blocks(x, center, chunk_size)
        cross = X.left(target)
        remaining = X.ss.copy()
        for j in range(k):
            prev = T[:, :j]
            loads = P[:, :j]
            if canonical:
                cross[remaining < x_tol**2] = 0
                Z = X.right(cross) - prev @ (loads.T @ cross)
                qx, rx, piv = _basis(Z)
                left, s, _ = linalg.svd(qx.T @ qy, full_matrices=False)
                A[piv, j] = linalg.solve_triangular(rx, left[:, 0]) * np.sqrt(n - 1)
                cc[j] = min(1.0, s[0]) ** 2
                w = cross @ A[:, j]
                w[np.abs(w) < w_tol] = 0
            elif q == 1:
                w = cross[:, 0].copy()
            else:
                w = linalg.svd(cross, full_matrices=False)[0][:, 0]
            length = linalg.norm(w)
            if length <= np.finfo(float).tiny or not np.isfinite(length):
                raise ValueError(f"Response exhausted before component {j + 1}")
            w /= length
            t = X.right(w) - prev @ (loads.T @ w)
            norm = t @ t
            if norm <= np.finfo(float).eps ** 2 * X.ss.sum():
                raise ValueError(f"Insufficient predictor rank for component {j + 1}")
            loading = (X.left(t) - loads @ (prev.T @ t)) / norm
            qj = target[:, :q].T @ t / norm
            cross -= np.outer(loading, t @ target)
            remaining = np.maximum(remaining - norm * loading**2, 0)
            W[:, j], T[:, j], P[:, j], Q[:, j], norms[j] = w, t, loading, qj, norm
            h = j + 1
            proj = linalg.solve((P[:, :h].T @ W[:, :h]).T, W[:, :h].T).T
            B[:, :, j] = proj @ Q[:, :h].T
            if not stripped and qj @ qj > 0:
                u = target[:, :q] @ qj / (qj @ qj)
                U[:, j] = u - prev @ ((prev.T @ u) / norms[:j])
    result = dict(coefficients=B, Xmeans=X.mean, Ymeans=ym, response_names=labels)
    if canonical:
        result.update(
            gammas=np.full(k, 0.5),
            A=A,
            canonical_correlations=cc,
            smallNorm=np.flatnonzero(remaining < x_tol**2),
        )
    if not stripped:
        fitted = np.cumsum(T[:, None, :] * Q[None, :, :], axis=2) + ym[None, :, None]
        err = y[:, :, None] - fitted
        sst = np.sum((y - y.mean(0)) ** 2, axis=0)
        sse = np.column_stack([sst, (err**2).sum(0)]).T
        with np.errstate(invalid="ignore", divide="ignore"):
            r2 = 1 - sse / sst
        r2[0] = 0
        result.update(
            scores=T,
            loadings=P,
            loading_weights=W,
            projection=proj,
            Yscores=U,
            Yloadings=Q,
            Xvar=(P * P).sum(0) * norms,
            Xtotvar=float(X.ss.sum()),
            fitted_values=fitted,
            residuals=err,
            R2=r2,
            RMSEP=np.sqrt(sse / n),
        )
    return result


def kernelpls(X, Y, ncomp, *, center=True, stripped=False, threads=1, chunk_size=4096):
    """Kernel PLS on observation-by-feature matrices, streamed along observations."""
    return _fit(
        X,
        Y,
        ncomp,
        center=center,
        stripped=stripped,
        threads=threads,
        chunk_size=chunk_size,
    )


def cppls_ondisk(
    X,
    Y,
    ncomp,
    *,
    Y_add=None,
    center=True,
    stripped=False,
    threads=1,
    w_tol=0.0,
    x_tol=1e-12,
    chunk_size=4096,
):
    """Canonical PLS (power 0.5), optional auxiliary responses, chunked I/O."""
    return _fit(
        X,
        Y,
        ncomp,
        canonical=True,
        y_add=Y_add,
        center=center,
        stripped=stripped,
        threads=threads,
        chunk_size=chunk_size,
        w_tol=w_tol,
        x_tol=x_tol,
    )


def _direction(z, eta, kappa, eps, maxstep):
    def soft(v):
        return np.sign(v) * np.maximum(np.abs(v) - eta * np.max(np.abs(v)), 0)

    if z.shape[1] == 1:
        return soft(z[:, 0])
    z = z / (np.median(abs(z)) or 1.0)
    v = np.full(z.shape[0], 10.0)
    if kappa < 0.5:
        left, s, _ = linalg.svd(z, full_matrices=False)
        factor = (1 - kappa) / (1 - 2 * kappa)
    for _ in range(maxstep):
        if kappa == 0.5:
            a = z @ (z.T @ v)
            a /= linalg.norm(a) or 1.0
        else:

            def alpha(r, v=v):
                return (s * s / (s * s + r)) * (left.T @ v)

            while linalg.norm(alpha(eps)) * factor <= 1:
                if linalg.norm(alpha(eps)) == 0:
                    raise ValueError("Degenerate sparse PLS direction")
                v *= 2
            root = brentq(
                lambda r: linalg.norm(alpha(r)) * factor - 1, eps, 1e30, maxiter=250
            )
            a = factor * left @ alpha(root)
        new = soft(z @ (z.T @ a))
        if np.max(abs(new - v)) < eps:
            break
        v = new
    return new


def _sparse_fit(
    x,
    y,
    k,
    eta,
    *,
    kappa=0.5,
    scale_x=True,
    scale_y=False,
    select="pls2",
    eps=1e-4,
    maxstep=100,
    threads=1,
):
    if not 0 <= eta < 1 or not 0 < kappa <= 0.5 or select not in ("pls2", "simpls"):
        raise ValueError("Require 0 <= eta < 1, 0 < kappa <= .5 and pls2 or simpls")
    raw = dense(x)
    x = raw - raw.mean(0)
    y = y - y.mean(0)
    for m, scale in [(x, scale_x), (y, scale_y)]:
        if scale:
            sd = m.std(0, ddof=1)
            if np.any(sd == 0):
                raise ValueError("Cannot scale constant columns")
            m /= sd
    a, b = x, y
    beta = np.zeros((x.shape[1], y.shape[1]))
    for j in range(1, k + 1):
        v = _direction(a.T @ b, eta, kappa, eps, maxstep)
        active = np.flatnonzero((v != 0) | (beta[:, 0] != 0))
        if not active.size:
            raise ValueError("No features selected by sparse PLS")
        fit = _fit(x[:, active], y, min(j, len(active)), strict=False, threads=threads)
        beta.fill(0)
        beta[active] = fit["coefficients"][:, :, -1]
        if select == "pls2":
            b = y - x @ beta
        else:
            r = fit["projection"]
            a = x.copy()
            a[:, active] -= x[:, active] @ r @ linalg.pinv(r)
    return dict(
        scores=raw[:, active] @ fit["projection"],
        projection=fit["projection"],
        active=active,
        Xvar=np.empty(0),
    )


def RunPLS(
    object,
    Y,
    ncomp=20,
    *,
    Y_add=None,
    pls_function="plsr",
    features=None,
    layer=None,
    assay=None,
    reduction_name="pls",
    eta=0.5,
    save_model=False,
    threads=1,
    chunk_size=4096,
    scale=None,
    **kwargs,
):
    """Fit PLS. Matrix inputs return a dict. AnnData receives scores, loadings and diagnostics.

    AnnData uses scale.data or scaled when available. Otherwise its normalized data
    are standardized with training means and sample SDs (positive scores capped at 10).
    Pass scale=False for already prepared X. Array inputs are used as given.
    """
    a = object
    ad = isinstance(a, AnnData)
    if pls_function not in {"plsr", "cppls", "spls"}:
        raise ValueError("Unknown pls_function")
    if ad:
        i = rows(a, assay)
        f = features_for(a, features)
        if layer is None:
            layer = next(
                (key for key in ("scale.data", "scaled") if key in a.layers), "data"
            )
        obs = a.obs.iloc[i]
        names = a.var_names[f]
        x = subset(matrix(a, layer, assay), i, f)
        if scale is None:
            scale = layer == "data"
    else:
        x = matrix(a)
        obs = None
        names = a.columns if isinstance(a, pd.DataFrame) else None
    n = x.shape[0]
    y, labels = design(Y, n, obs)
    if Y_add is not None:
        if pls_function != "cppls":
            warnings.warn("Y_add only applies to cppls", stacklevel=2)
        else:
            Y_add = design(Y_add, n, obs)[0]
    if scale:
        x = dense(x)
        mu, sd = x.mean(0), x.std(0, ddof=1)
        good = sd > 0
        if names is not None:
            names = names[good]
        if ad:
            f = f[good]
        mu, sd = mu[good], sd[good]
        x = np.minimum((x[:, good] - mu) / sd, 10)
    elif ad and save_model and layer in ("scale.data", "scaled"):
        data = dense(subset(matrix(a, "data", assay), i, f))
        mu, sd = data.mean(0), data.std(0, ddof=1)
        sd[sd == 0] = 1
    k = min(positive(ncomp, "ncomp"), n - 1, x.shape[1])
    if not k:
        raise ValueError("Insufficient observations or features")
    if pls_function == "spls":
        fit = _sparse_fit(x, y, k, eta, threads=threads, **kwargs)
        if save_model:
            warnings.warn("Sparse PLS has no PredictPLS model", stacklevel=2)
            save_model = False
        if names is not None:
            names = names[fit["active"]]
        if ad:
            f = f[fit["active"]]
    else:
        fit = _fit(
            x,
            y,
            k,
            canonical=pls_function == "cppls",
            y_add=Y_add,
            threads=threads,
            chunk_size=chunk_size,
            strict=False,
            **kwargs,
        )
    if names is not None:
        fit["features"] = np.asarray(names, dtype=str)
    fit["response_names"] = labels
    if scale or (ad and save_model and layer in ("scale.data", "scaled")):
        if pls_function == "spls":
            mu, sd = mu[fit["active"]], sd[fit["active"]]
        fit.update(feature_mean=mu, feature_sd=sd)
    if not ad:
        return fit
    key = "X_" + reduction_name
    scores = np.full((a.n_obs, fit["scores"].shape[1]), np.nan)
    scores[i] = fit["scores"]
    projection = np.zeros((a.n_vars, scores.shape[1]))
    projection[f] = fit["projection"]
    a.obsm[key] = scores
    a.varm[reduction_name] = projection
    fields = [
        "features",
        "response_names",
        "Xvar",
        "R2",
        "RMSEP",
        "feature_mean",
        "feature_sd",
        "canonical_correlations",
    ]
    if save_model:
        fields += ["coefficients", "Xmeans", "Ymeans"]
    a.uns[reduction_name] = {k: fit[k] for k in fields if k in fit}
    a.uns[reduction_name]["method"] = pls_function
    return a


def PredictPLS(
    object,
    newdata,
    ncomp=None,
    *,
    reduction="pls",
    layer="data",
    assay=None,
    chunk_size=4096,
):
    """Return (n, q) or (n, q, len(ncomp)) cumulative predictions."""
    fit = object.uns[reduction] if isinstance(object, AnnData) else object
    if "coefficients" not in fit:
        raise ValueError("No saved PLS model. Use save_model=True")
    x = matrix(newdata, layer, assay)
    cols = (
        newdata.var_names
        if isinstance(newdata, AnnData)
        else getattr(newdata, "columns", None)
    )
    ix = (
        indices(cols, fit["features"], "features")
        if cols is not None and "features" in fit
        else None
    )
    p, q, k = fit["coefficients"].shape
    if (x.shape[1] if ix is None else len(ix)) != p:
        raise ValueError("Wrong number of input features")
    requested = np.atleast_1d(k if ncomp is None else ncomp)
    if (
        requested.dtype.kind not in "iu"
        or not len(requested)
        or np.any((requested < 1) | (requested > k))
    ):
        raise ValueError(f"ncomp must be between 1 and {k}")
    B = fit["coefficients"][:, :, requested - 1].reshape(p, -1)
    offset = np.repeat(fit["Ymeans"], len(requested)) - fit["Xmeans"] @ B
    if "feature_sd" in fit and layer not in ("scale.data", "scaled"):
        B = B / fit["feature_sd"][:, None]
        offset -= fit["feature_mean"] @ B
    result = np.empty((x.shape[0], B.shape[1]))
    for i in range(0, len(result), positive(chunk_size, "chunk_size")):
        sl = slice(i, i + chunk_size)
        result[sl] = subset(x, sl, ix) @ B + offset
    return result if len(requested) == 1 else result.reshape(len(result), q, -1)
