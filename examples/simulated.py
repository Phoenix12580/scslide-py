"""Synthetic multisample example. Run from a directory with write access."""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA

import scslide as sl


def simulate(n, seed=73):
    rng = np.random.default_rng(seed)
    ids = np.repeat(np.arange(40), n // 40)
    t = ids / 39
    kind = rng.integers(0, 3, n)
    counts = rng.poisson(0.3, size=(n, 300))
    for cell_type in range(3):
        keep = kind == cell_type
        counts[keep, 30 * cell_type : 30 * cell_type + 30] += rng.poisson(
            1.8, (keep.sum(), 30)
        )
    counts[:, 90:105] += rng.poisson(0.1 + 1.4 * t[:, None], (n, 15))
    norm = np.log1p(counts * 10000 / counts.sum(1, keepdims=True))
    obs = pd.DataFrame(
        {
            "donor": [f"donor_{j:02d}" for j in ids],
            "cell_type": [f"type_{j}" for j in kind],
            "outcome": t,
        },
        index=[f"cell_{j}" for j in range(n)],
    )
    a = ad.AnnData(
        sparse.csr_matrix(norm), obs=obs, layers={"counts": sparse.csr_matrix(counts)}
    )
    a.var_names = [f"gene_{j}" for j in range(a.n_vars)]
    a.var["highly_variable"] = np.arange(a.n_vars) < 240
    a.obsm["X_pca"] = PCA(n_components=12, random_state=seed).fit_transform(norm)
    return a


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=int, default=2000)
    parser.add_argument("--nn-method", choices=["annoy", "exact"], default="exact")
    parser.add_argument("--out", type=Path, default=Path("demo"))
    opt = parser.parse_args()
    if opt.cells < 800 or opt.cells % 40:
        parser.error("Use a multiple of 40, at least 800")
    opt.out.mkdir(parents=True, exist_ok=False)
    a = simulate(opt.cells)
    sl.PrepareSampleObject(
        a,
        Y="outcome",
        group_by_sketch="donor",
        group_by_cor_test="cell_type",
        ncells_per_group=opt.cells // 50,
        ncells_landmark=400,
        ncomp=6,
        nn_method=opt.nn_method,
        knn_range=80,
    )
    s = sl.GenerateSampleObject(a, group_by="donor", rename_group_by="cell_type")
    assert s.shape == (40, 400)
    assert s.layers["counts"].sum() == 5 * (opt.cells - 400)
    x = s.X
    s.layers["scale.data"] = (x - x.mean(0)) / np.where(
        x.std(0, ddof=1) > 0, x.std(0, ddof=1), 1
    )
    sl.RunDiffusionMap(s, ncomp=5)
    assert np.isfinite(s.obsm["X_DiffMap"]).all()
    s.write_h5ad(opt.out / "samples.h5ad")
    assert ad.read_h5ad(opt.out / "samples.h5ad").shape == s.shape
    summary = {
        "cells": len(a),
        "genes": a.n_vars,
        "training": len(a.uns["scslide_sketches"]["TRAINING"]),
        "samples": s.n_obs,
        "landmarks": s.n_vars,
        "total_counts": int(s.layers["counts"].sum()),
        "nn_method": opt.nn_method,
        "eigenvalues": s.uns["DiffMap"]["eigenvalues"].tolist(),
    }
    (opt.out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(summary)
