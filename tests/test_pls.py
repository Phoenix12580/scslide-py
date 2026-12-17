import h5py
import numpy as np
import pandas as pd
import pytest
from anndata import read_h5ad
from numpy.testing import assert_allclose
from scipy import sparse

import scslide as sl


@pytest.mark.parametrize("fn", [sl.kernelpls, sl.cppls_ondisk])
@pytest.mark.parametrize("q", [1, 3])
@pytest.mark.parametrize("center", [True, False])
def test_pls_backends(tmp_path, fn, q, center):
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(100, 18)) + 1
    y = rng.normal(size=(len(x), q))
    opts = {"center": center}
    if fn == sl.cppls_ondisk:
        opts["Y_add"] = rng.normal(size=(len(x), 2))
    ref = fn(x, y, 8, **opts)
    assert ref["scores"].shape == (len(x), 8)
    assert_allclose(ref["scores"], (x - ref["Xmeans"]) @ ref["projection"], atol=1e-8)
    assert_allclose(
        ref["residuals"] + ref["fitted_values"],
        np.repeat(y[:, :, None], 8, axis=2),
        atol=1e-9,
    )
    assert_allclose(
        sl.PredictPLS(ref, x, ncomp=[1, 5, 8]),
        ref["fitted_values"][:, :, [0, 4, 7]],
        atol=1e-9,
    )
    with h5py.File(tmp_path / "x.h5", "w") as f:
        for arr in [sparse.csr_matrix(x), f.create_dataset("x", data=x)]:
            other = fn(arr, y, 8, stripped=True, threads=2, chunk_size=17, **opts)
            assert "scores" not in other
            assert_allclose(other["coefficients"], ref["coefficients"], atol=1e-8)
            assert_allclose(
                sl.PredictPLS(other, arr, chunk_size=21),
                ref["fitted_values"][:, :, -1],
                atol=1e-8,
            )


@pytest.mark.parametrize("k", [0, -2, 2.5, 5, True])
def test_invalid_components(k):
    with pytest.raises(ValueError):
        sl.kernelpls(np.eye(5), np.arange(5), k)


def test_input_validation(cells):
    x = cells.X
    with pytest.raises(ValueError):
        sl.kernelpls(x, np.ones(len(cells) - 1), 3)
    with pytest.raises(ValueError):
        sl.cppls_ondisk(x, np.arange(len(cells)), 3, threads=-1)
    with pytest.raises(ValueError):
        sl.RunPLS(x, np.arange(len(cells)), 3, pls_function="unknown")
    with pytest.raises(ValueError):
        sl.RunPLS(cells, cells.obs[["y"]].assign(y=np.nan), 3)


def test_model_and_feature_order(cells, tmp_path):
    a = cells
    sl.RunPLS(
        a,
        a.obs[["class", "y"]].iloc[::-1],
        4,
        Y_add="batch",
        pls_function="cppls",
        save_model=True,
    )
    assert a.obsm["X_pls"].shape == (180, 4)
    pred = sl.PredictPLS(a, a)
    assert pred.shape == (180, 3)
    a.write_h5ad(tmp_path / "fit.h5ad")
    model = read_h5ad(tmp_path / "fit.h5ad")
    assert_allclose(sl.PredictPLS(model, a[:, ::-1]), pred)
    assert_allclose(sl.PredictPLS(model, a, layer="scale.data"), pred, atol=1e-8)
    with pytest.raises(ValueError, match="Missing features"):
        sl.PredictPLS(a, a[:, 2:])
    with pytest.raises(ValueError):
        sl.PredictPLS(a, a, ncomp=5)


def test_frame_input_and_categorical_y(cells):
    x = cells.to_df()
    y = cells.obs["class"].values
    fit = sl.RunPLS(x, y, 4)
    assert fit["Ymeans"].shape == (2,)
    assert_allclose(
        sl.PredictPLS(fit, x.iloc[:, ::-1]), fit["fitted_values"][:, :, -1], atol=1e-8
    )
    with pytest.raises(ValueError):
        sl.PredictPLS(fit, pd.DataFrame(index=x.index))


def test_spls(cells):
    sl.RunPLS(cells, "y", 4, pls_function="spls", eta=0.8)
    assert cells.obsm["X_pls"].shape == (180, 4)
    assert 0 < len(cells.uns["pls"]["features"]) < cells.n_vars
    with pytest.raises(ValueError):
        sl.PredictPLS(cells, cells)
