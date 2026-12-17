"""Landmark correlation panels and projection from a precomputed graph."""

import subprocess
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from ._core import dense, embedding, indices, log_normalize, positive
from .neighbors import _graph, _store


def _layout(ix, dist, lm, project, seed, min_dist, backend, **kwargs):
    n, k = ix.shape
    if k < 2 or k >= len(lm):
        raise ValueError("UMAP requires 2 <= k_nn < number of landmarks")
    if backend == "uwot":
        if kwargs:
            raise ValueError("Extra umap-learn parameters require the python backend")
        with TemporaryDirectory() as td:
            np.savetxt(Path(td) / "indices", ix + 1, fmt="%d")
            np.savetxt(Path(td) / "dist", dist)
            np.savetxt(Path(td) / "rows", lm + 1, fmt="%d")
            subprocess.run(
                [
                    "Rscript",
                    "--vanilla",
                    str(Path(__file__).with_name("_uwot.R").resolve()),
                    str(int(seed)),
                    str(float(min_dist)),
                    str(int(project)),
                ],
                cwd=td,
                check=True,
            )
            return np.loadtxt(Path(td) / "embedding"), np.loadtxt(
                Path(td) / "projection"
            ) if project else None
    if backend != "python":
        raise ValueError("Unknown UMAP backend")
    from umap import UMAP

    graph = sparse.csr_matrix(
        (dist.astype(np.float32).ravel(), ix.ravel(), np.arange(n + 1) * k),
        shape=(n, len(lm)),
    )
    square = graph[lm]
    square = square.maximum(square.T)
    square.setdiag(0.0)
    kwargs.setdefault("init", "random" if len(lm) < 5 else "spectral")
    model = UMAP(
        n_neighbors=k,
        metric="precomputed",
        min_dist=min_dist,
        random_state=seed,
        transform_seed=seed,
        n_jobs=1,
        precomputed_knn=(ix[lm].astype(np.int32), dist[lm].astype(np.float32)),
        **kwargs,
    )
    with warnings.catch_warnings():
        # Distances for queries are provided explicitly, so a search index isn't needed.
        warnings.filterwarnings(
            "ignore",
            message="precomputed_knn.*|using precomputed metric.*|Transforming new data with precomputed.*",
        )
        coords = model.fit_transform(square)
        projected = model.transform(graph) if project else None
    return coords, projected


def RunAndProjectUMAP(
    object,
    nn_name=None,
    k_nn=5,
    *,
    landmark_assay_name=None,
    reduction_name="sketched.umap",
    seed=42,
    min_dist=0.3,
    backend="python",
    **kwargs,
):
    """Fit landmark UMAP and transform all cells with their stored neighbor distances."""
    a = object
    _, labels, ix, dist = _graph(a, nn_name, k_nn, landmark_assay_name)
    lm = indices(a.obs_names, labels, "landmarks")
    coords, proj = _layout(ix, dist, lm, True, seed, min_dist, backend, **kwargs)
    raw = np.full((len(a), coords.shape[1]), np.nan)
    raw[lm] = coords
    a.obsm["X_" + reduction_name] = raw
    a.obsm["X_proj." + reduction_name] = proj
    a.uns[reduction_name] = {
        "landmarks": np.asarray(labels, dtype=str),
        "seed": seed,
        "k_nn": k_nn,
    }
    return a


def BuildLandmarkObject(
    object,
    sample_obj,
    *,
    rename_sample=None,
    nn_name=None,
    landmark_assay_name=None,
    features_to_test=None,
    k_nn=20,
    min_dist=0.3,
    scale_factor=1e4,
    seed=42,
    backend="python",
    **kwargs,
):
    """Return landmark × sample AnnData with layout and phenotype correlations."""
    a, s = object, sample_obj
    name, labels, ix, dist = _graph(
        a, nn_name or s.uns.get("nn_name"), k_nn, landmark_assay_name
    )
    lm = indices(a.obs_names, labels, "landmarks")
    j = indices(pd.Index(s.var["landmark_id"]), labels, "landmarks")
    norm = dense(log_normalize(s.layers["counts"][:, j], scale_factor))
    obs = a.obs.loc[labels].copy()
    obs.index = s.var_names[j]
    obs["landmark_id"] = labels
    if features_to_test is not None:
        for feature in np.atleast_1d(features_to_test):
            if feature in s.obs:
                y = s.obs[feature].to_numpy(dtype=float)
            elif feature in s.var_names:
                y = norm[:, s.var_names[j].get_loc(feature)]
            else:
                raise KeyError(f"Missing sample feature {feature}")
            valid = np.isfinite(y)
            if valid.sum() < 3:
                raise ValueError("At least three finite sample values required")
            y = y[valid] - y[valid].mean()
            x = norm[valid] - norm[valid].mean(0)
            den = np.linalg.norm(x, axis=0) * np.linalg.norm(y)
            obs["cor.coef_" + feature] = np.divide(
                x.T @ y, den, out=np.zeros(len(lm)), where=den > 0
            )
    var = s.obs.copy()
    if rename_sample is not None:
        var.index = pd.Index(rename_sample, dtype=str)
        if not var.index.is_unique:
            raise ValueError("Duplicate sample names")
    out = AnnData(norm.T, obs=obs, var=var)
    _store(out, name, np.arange(len(lm)), ix[lm], dist[lm])
    out.obsm["X_wnn.umap"] = _layout(
        ix, dist, lm, False, seed, min_dist, backend, **kwargs
    )[0]
    return out


def PlotLandmarkObject(
    landmark_obj,
    *,
    order=True,
    pt_size=0.5,
    alpha=0.8,
    plot_featureplot=False,
    ncol=None,
    seed=42,
):
    """Return Matplotlib figures p1 (correlations) and optionally p2 (sample densities)."""
    import matplotlib.pyplot as plt

    a = landmark_obj
    xy = embedding(a, "wnn.umap")
    cor = a.obs.filter(regex="^cor[.]coef_")
    if not cor.shape[1]:
        raise ValueError("Supply features_to_test to BuildLandmarkObject")

    def panels(frame, cols, diverging):
        rows = int(np.ceil(frame.shape[1] / cols))
        fig, axes = plt.subplots(
            rows,
            cols,
            squeeze=False,
            figsize=(3.6 * cols + 0.8, 3.6 * rows),
            layout="constrained",
        )
        rng = np.random.default_rng(seed)
        for ax, (label, v) in zip(axes.flat, frame.items(), strict=False):
            v = v.to_numpy()
            perm = np.argsort(abs(v)) if order else rng.permutation(len(v))
            opts = (
                dict(cmap="RdBu_r", vmin=-1, vmax=1)
                if diverging
                else dict(cmap="viridis", vmin=0)
            )
            dots = ax.scatter(
                *xy[perm, :2].T,
                s=(pt_size * 9) ** 2,
                c=v[perm],
                alpha=alpha,
                linewidths=0,
                **opts,
            )
            ax.set(
                title=str(label).removeprefix("cor.coef_"),
                xlabel="wnnUMAP 1",
                ylabel="wnnUMAP 2",
                xticks=[],
                yticks=[],
                aspect="equal",
            )
            if not diverging:
                fig.colorbar(dots, ax=ax, shrink=0.6)
        for ax in list(axes.flat)[frame.shape[1] :]:
            ax.set_visible(False)
        if diverging:
            fig.colorbar(
                dots,
                ax=axes.ravel().tolist(),
                label="Pearson r",
                shrink=0.75,
                ticks=[-1, -0.5, 0, 0.5, 1],
            )
        return fig

    p1 = panels(
        cor, min(4, cor.shape[1]) if ncol is None else positive(ncol, "ncol"), True
    )
    p2 = (
        panels(a.to_df(), int(np.ceil(np.sqrt(a.n_vars))), False)
        if plot_featureplot
        else None
    )
    return {"p1": p1, "p2": p2}


def SampleLevelDimPlot(
    object,
    sample_obj,
    *,
    return_object=True,
    order=True,
    pt_size=0.5,
    alpha=0.8,
    plot_featureplot=False,
    ncol=None,
    **kwargs,
):
    """Build and plot landmark associations in one call."""
    a = BuildLandmarkObject(object, sample_obj, **kwargs)
    out = PlotLandmarkObject(
        a,
        order=order,
        pt_size=pt_size,
        alpha=alpha,
        ncol=ncol,
        plot_featureplot=plot_featureplot,
    )
    if return_object:
        out["landmark_obj"] = a
    return out
