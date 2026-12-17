"""Negative-binomial trajectory tests with empirical Bayes quasi-likelihood."""

import subprocess
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import interpolate, optimize, special, stats

from ._core import dense, design, indices, log_normalize, matrix, subset


def _irls(y, x, phi):
    beta = np.linalg.lstsq(x, np.log1p(y), rcond=None)[0]
    for _ in range(150):
        mu = np.exp(np.clip(x @ beta, -32, 32))
        den = 1 + phi * mu
        h = np.einsum("ni,nj,ng->gij", x, x, mu / den, optimize=True)
        score = x.T @ ((y - mu) / den)
        step = np.linalg.solve(h + np.eye(x.shape[1]) * 1e-12, score.T[:, :, None])[
            :, :, 0
        ].T
        beta += step / np.maximum(1, np.max(np.abs(x @ step), axis=0) / 3)
        if np.max(abs(step)) < 1e-8:
            break
    else:
        warnings.warn(
            "Fisher scoring reached its iteration limit, check for separation",
            stacklevel=2,
        )
    return beta, np.exp(np.clip(x @ beta, -32, 32))


def _dispersion(y, mu, x):
    # Cox-Reid adjustment via the determinant of the information matrix.
    def objective(logphi):
        phi = np.exp(logphi)
        size = 1 / phi
        z = mu * phi
        ll = (
            special.gammaln(y + size)
            - special.gammaln(size)
            + y * np.log(z)
            - (size + y) * np.log1p(z)
        )
        info = x.T @ ((mu / (1 + z))[:, None] * x)
        return 0.5 * np.linalg.slogdet(info)[1] - ll.sum()

    optimum = optimize.minimize_scalar(objective, bounds=(-15.0, 8.0), method="bounded")
    return np.exp(optimum.x) if optimum.x > -14.9 else 0.0


def _trend(y, means):
    n = len(y)
    h = int(min(n, max(n * 0.1, 100)) // 2)

    def median(values, w, linear):
        idx = np.argsort(values)
        weights = w[idx]
        if linear:
            return np.interp(
                0.5 * weights.sum(), weights.cumsum() - 0.5 * weights, values[idx]
            )
        return values[idx[np.searchsorted(weights.cumsum(), 0.5 * weights.sum())]]

    if n <= 2 * h:
        return np.full(n, median(y, stats.norm.pdf(np.linspace(-3, 3, n)), True))
    ix = np.argsort(means, kind="stable")
    vals = y[ix]
    w = stats.norm.pdf(np.linspace(-3, 3, 2 * h + 1))
    center = [median(vals[j - h : j + h + 1], w, False) for j in range(h, n - h)]
    return np.pad(center, h, mode="edge")[ix.argsort()]


def _shrink(ql, df, means):
    if np.allclose(ql, 1):
        return ql, np.inf
    A = np.ones((len(ql), 1))
    if len(ql) >= 100 and np.all(means > 0) and np.ptp(means) > 0:
        v = np.log(means)
        knots = np.linspace(v.min(), v.max(), 4)
        A = interpolate.CubicSpline(knots, np.eye(4), bc_type="natural")(v)

    def loss(b):
        log_scale = A @ b[:-1]
        v = np.exp(b[-1])
        return np.sum(log_scale - stats.f.logpdf(ql * np.exp(-log_scale), df, v))

    init = np.r_[np.linalg.lstsq(A, np.log(ql), rcond=None)[0], 0.0]
    fit = optimize.minimize(
        loss,
        init,
        method="L-BFGS-B",
        bounds=[(-30, 30)] * (len(init) - 1) + [(-10, 16)],
    )
    if not fit.success:
        fit = optimize.minimize(
            loss, init, method="Nelder-Mead", options={"maxiter": 5000}
        )
    if not fit.success:
        warnings.warn("Quasi-likelihood prior did not converge", stacklevel=2)
    df0 = np.exp(fit.x[-1])
    prior = np.exp(A @ fit.x[:-1])
    return (df * ql + df0 * prior) / (df + df0), df + df0


def _native(y, x):
    df = len(x) - x.shape[1]
    mean = y.mean(0)
    init = np.maximum((y.var(0, ddof=1) - mean) / mean**2, 0.0)
    _, mu = _irls(y, x, init)
    means = mu.mean(0)
    disp = np.array([_dispersion(v, m, x) for v, m in zip(y.T, mu.T, strict=False)])
    phi = _trend(disp, means)
    ql, df2 = _shrink((1 + means * disp) / (1 + means * phi), df, means)
    beta, full = _irls(y, x, phi)
    _, reduced = _irls(y, np.delete(x, 1, axis=1), phi)
    inv = 1 / np.maximum(phi, 1e-10)
    delta = (
        y * np.log(full / reduced)
        - (y + inv) * np.log1p((full - reduced) / (reduced + inv))
    ).sum(0)
    f = np.maximum(0, 2 * delta / ql)
    p = stats.f.sf(f, 1, df2) if np.isfinite(df2) else stats.chi2.sf(f, 1)
    return pd.DataFrame(
        dict(
            p_Traj=p,
            adj_pval=stats.false_discovery_control(p),
            f_statistic=f,
            df1=1,
            df2=df2,
            lfc=np.clip(beta[1] / np.log(2), -10, 10),
        )
    ), beta.T


def _reference(y, x):
    with TemporaryDirectory() as td:
        for name, m in (("counts", y), ("design", x)):
            np.savetxt(Path(td) / name, m, delimiter="\t")
        subprocess.run(
            ["Rscript", "--vanilla", str(Path(__file__).with_name("_glm.R").resolve())],
            cwd=td,
            check=True,
        )
        return (
            pd.read_csv(Path(td) / "tests", sep="\t"),
            np.loadtxt(Path(td) / "beta", ndmin=2),
        )


def TrajDETest(
    object,
    traj_var,
    latent_vars=None,
    *,
    assay=None,
    layer="counts",
    samples=None,
    features=None,
    logfc_threshold=0.0,
    prob_break_point=(1 / 3, 2 / 3),
    min_pct=0.1,
    min_count=10,
    pseudocount_use=1.0,
    complete_results=False,
    backend="python",
    fc_results=None,
):
    """Test a continuous trajectory, adjusting for latent variables without size factors.

    AnnData expects pseudobulk counts in layers['counts'] and log-normalized values
    in X. Raw matrices use the unfiltered matrix method. Set backend='glmGamPoi'
    to call the reference GLM implementation through Rscript.
    """
    a = object
    ad = isinstance(a, AnnData)
    src = matrix(a, layer, assay)
    obs = a.obs if ad else None
    names = (
        a.var_names
        if ad
        else getattr(a, "columns", pd.Index([f"g{i + 1}" for i in range(src.shape[1])]))
    )
    ids = a.obs_names if ad else getattr(a, "index", pd.RangeIndex(src.shape[0]))
    i = np.arange(src.shape[0]) if samples is None else indices(ids, samples, "samples")
    j = (
        np.arange(src.shape[1])
        if features is None
        else indices(names, features, "features")
    )
    if isinstance(traj_var, str):
        traj_var = a.obs[traj_var]
    if isinstance(traj_var, pd.Series) and obs is not None:
        traj_var = traj_var.reindex(obs.index)
    tr = np.asarray(traj_var, float).reshape(-1)
    if len(tr) != src.shape[0]:
        raise ValueError("Provide one trajectory value per observation")
    tr = tr[i]
    x = np.column_stack([np.ones(len(i)), tr])
    cols = ["beta_(Intercept)", "beta_Traj"]
    if latent_vars is not None:
        z, zn = design(latent_vars, src.shape[0], obs, intercept=True)
        x = np.column_stack([x, z[i]])
        cols.extend("beta_" + s for s in zn)
    if (
        not np.isfinite(x).all()
        or len(i) <= x.shape[1]
        or np.linalg.matrix_rank(x) != x.shape[1]
    ):
        raise ValueError(
            "Need a finite, full-rank design with residual degrees of freedom"
        )
    y = dense(subset(src, i, j))
    if np.any(y < 0) or not np.isfinite(y).all():
        raise ValueError("Counts must be finite and nonnegative")
    genes = names[j]
    keep = y.sum(0) > 0
    if ad:
        lib = y.sum(1)
        if np.any(lib == 0):
            raise ValueError("Empty sample libraries")
        n = min(len(i), 10) + max(0, len(i) - 10) * min_pct
        keep = (
            (y / lib[:, None] >= min_count / np.median(lib)).sum(0) >= n - 1e-14
        ) & (y.sum(0) >= 15)
        if (
            len(prob_break_point) != 2
            or not 0 <= prob_break_point[0] < prob_break_point[1] <= 1
        ):
            raise ValueError("Specify two ordered quantiles")
        lo, hi = np.quantile(tr, prob_break_point)
        high, low = tr > hi, tr <= lo
        if not high.any() or not low.any():
            raise ValueError("Empty trajectory tail")
        data = matrix(a, "data", assay)
        norm = dense(subset(data, i, j)) if data is not src else log_normalize(y)

        def fold(mask):
            return np.log2((np.expm1(norm[mask]).sum(0) + pseudocount_use) / mask.sum())

        fc = fold(high) - fold(low)
        fc_results = pd.DataFrame(
            {
                "avg_log2FC": fc,
                "pct.1": (norm[high] > 0).mean(0).round(3),
                "pct.2": (norm[low] > 0).mean(0).round(3),
            },
            index=genes,
        )
        keep &= np.abs(fc) >= logfc_threshold
    if not keep.any():
        raise ValueError("No genes passed expression and fold-change thresholds")
    if backend not in ("python", "glmGamPoi"):
        raise ValueError("Expected python or glmGamPoi backend")
    res, beta = (_native if backend == "python" else _reference)(y[:, keep], x)
    res = pd.concat([pd.DataFrame(beta, columns=cols), res], axis=1)
    res["gene_ID"] = res["name"] = genes[keep]
    res.index = genes[keep]
    if fc_results is not None:
        res = res.join(fc_results)
    if ad:
        res = res.sort_values("p_Traj")
        if not complete_results:
            res = res[
                [
                    "gene_ID",
                    "beta_Traj",
                    "p_Traj",
                    "adj_pval",
                    "avg_log2FC",
                    "pct.1",
                    "pct.2",
                ]
            ]
    return res
