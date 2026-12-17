"""Shared AnnData conventions. Rows always denote observations."""

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse


def dense(x):
    if hasattr(x, "to_memory"):
        x = x.to_memory()
    return np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=float)


def positive(x, name, minimum=1):
    if (
        isinstance(x, (bool, np.bool_))
        or not isinstance(x, (int, np.integer))
        or x < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(x)


def matrix(a, layer="data", assay=None):
    if not isinstance(a, AnnData):
        return a.to_numpy() if isinstance(a, pd.DataFrame) else a
    if not a.obs_names.is_unique or not a.var_names.is_unique:
        raise ValueError("Unique observation and feature names required")
    if (
        assay
        and assay not in {"RNA", a.uns.get("assay", "RNA"), "X"}
        and assay not in a.uns.get("scslide_sketches", {})
    ):
        if assay in a.layers:
            return a.layers[assay]
        raise KeyError(f"Unknown assay {assay}")
    if layer in (None, "X"):
        return a.X
    if layer in a.layers:
        return a.layers[layer]
    if layer == "data":
        return a.X
    if layer == "scale.data" and "scaled" in a.layers:
        return a.layers["scaled"]
    raise ValueError(f"Missing layer {layer!r}")


def indices(index, labels, name="labels"):
    labels = np.atleast_1d(labels)
    if labels.dtype.kind == "b":
        if len(labels) != len(index):
            raise ValueError(f"Wrong number of {name}")
        return np.flatnonzero(labels)
    ix = index.get_indexer(labels)
    if (ix < 0).any():
        raise ValueError(f"Missing {name}: {labels[ix < 0][:5].tolist()}")
    if np.unique(ix).size != len(ix):
        raise ValueError(f"Duplicated {name}")
    return ix


def rows(a, assay=None):
    if assay and assay in a.uns.get("scslide_sketches", {}):
        return indices(a.obs_names, a.uns["scslide_sketches"][assay], "cells")
    return np.arange(a.n_obs)


def features_for(a, features=None):
    if features is not None:
        return indices(a.var_names, features, "features")
    if "highly_variable" in a.var and a.var.highly_variable.any():
        return np.flatnonzero(a.var.highly_variable.to_numpy())
    return np.arange(a.n_vars)


def design(y, n, obs=None, *, intercept=False):
    if y is None:
        raise ValueError("Y is required")
    if obs is not None and (
        isinstance(y, str)
        or (isinstance(y, (tuple, list)) and all(isinstance(c, str) for c in y))
    ):
        y = obs.loc[:, np.atleast_1d(y)]
    if isinstance(y, pd.Series):
        y = y.to_frame()
    if (
        isinstance(y, pd.DataFrame)
        and obs is not None
        and not isinstance(y.index, pd.RangeIndex)
    ):
        y = y.loc[obs.index]
    df = pd.DataFrame(y)
    if len(df) != n or not df.shape[1] or df.isna().any().any():
        raise ValueError(f"Expected {n} complete responses")
    blocks = []
    drop = intercept
    for col, v in df.items():
        if pd.api.types.is_numeric_dtype(v) and not pd.api.types.is_bool_dtype(v):
            blocks.append(v.astype(float).to_frame())
        else:
            blocks.append(
                pd.get_dummies(
                    v, prefix=str(col), prefix_sep="", drop_first=drop, dtype=float
                )
            )
            drop = True
    Y = pd.concat(blocks, axis=1)
    if not np.isfinite(Y.to_numpy()).all():
        raise ValueError("Non-finite response")
    return Y.to_numpy(), np.asarray(Y.columns.astype(str), dtype=str)


def subset(x, i, j=None):
    if isinstance(x, pd.DataFrame):
        x = x.to_numpy()
    if not (sparse.issparse(x) or isinstance(x, np.ndarray)) and not isinstance(
        i, slice
    ):
        # Backed arrays can require increasing row indices.
        ix, inv = np.unique(i, return_inverse=True)
        block = x[ix, :][inv, :]
    else:
        block = x[i, :]
    return block if j is None else block[:, j]


def embedding(a, name, dims=None):
    key = name if name in a.obsm else "X_" + name
    if key not in a.obsm:
        raise ValueError(f"Missing reduction {name!r}")
    x = dense(a.obsm[key])
    if dims is not None:
        idx = np.atleast_1d(dims)
        if (
            idx.dtype.kind not in "iu"
            or not len(idx)
            or idx.min() < 0
            or idx.max() >= x.shape[1]
        ):
            raise ValueError("dims must be valid zero-based component indices")
        x = x[:, idx]
    if not np.isfinite(x).all():
        raise ValueError(
            "Incomplete embedding. Use the projected reduction for all cells"
        )
    return x


def log_normalize(x, scale_factor=1e4):
    if scale_factor <= 0:
        raise ValueError("scale_factor must be positive")
    size = np.asarray(x.sum(axis=1)).ravel()
    norm = scale_factor / np.where(size > 0, size, 1)
    if sparse.issparse(x):
        out = x.multiply(norm[:, None]).tocsr()
        out.data = np.log1p(out.data)
        return out
    return np.log1p(x * norm[:, None])


def NormalizeChiSquared(object, *, assay=None, layer="counts", save="data"):
    """Pearson residuals of an independence model. Empty margins map to zero."""
    a = object
    x = dense(matrix(a, layer, assay))
    if x.ndim != 2 or not np.isfinite(x).all() or np.any(x < 0):
        raise ValueError("Expected a finite nonnegative count matrix")
    total = x.sum()
    expected = np.outer(x.sum(1), x.sum(0)) / (total if total else 1)
    result = np.divide(
        x - expected, np.sqrt(expected), where=expected > 0, out=np.zeros_like(x)
    )
    if isinstance(a, AnnData):
        if save == "data":
            a.X = result
        if save != "data" or "data" in a.layers:
            a.layers[save] = result
        return a
    if isinstance(a, pd.DataFrame):
        return pd.DataFrame(result, index=a.index, columns=a.columns)
    return result
