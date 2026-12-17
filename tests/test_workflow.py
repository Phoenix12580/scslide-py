import numpy as np
import pytest
from anndata import read_h5ad
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import cdist

import scslide as sl


def test_public_api():
    assert len(sl.__all__) == 19
    assert all(callable(getattr(sl, name)) for name in sl.__all__)


def test_chi():
    x = np.array([[3, 1, 0], [1, 3, 0], [0, 0, 0]])
    assert_allclose(
        sl.NormalizeChiSquared(x),
        np.array([[1, -1, 0], [-1, 1, 0], [0, 0, 0]]) / np.sqrt(2),
    )
    assert not sl.NormalizeChiSquared(np.zeros_like(x)).any()
    with pytest.raises(ValueError):
        sl.NormalizeChiSquared(-x)


@pytest.mark.parametrize("method", ["Uniform", "LeverageScore"])
def test_sketch(cells, method):
    sl.SketchDataByGroup(cells, "id", {"s_00": 5, "s_01": 7}, method=method)
    ix = cells.uns["scslide_sketches"]["sketch"]
    assert len(ix) == 62 and len(set(ix)) == len(ix)
    assert (cells.obs.loc[ix, "id"] == "s_01").sum() == 7
    sl.SketchDataByGroup(cells, cells=ix[::-1], sketched_assay="custom")
    assert_array_equal(ix, cells.uns["scslide_sketches"]["custom"])


def test_correlation(cells):
    assert "g0" in sl.QuickCorTest(cells, "y", top_prop=0.1)
    assert sl.QuickCorTest(cells, "y", min_cells=200) == []
    by = sl.QuickCorTest(cells, "class", group_by="state", min_cells=20, unlist=False)
    assert len(by) == 3
    assert sl.QuickCorTest(cells, "y", top_prop=None, cor_cutoff=1) == []


@pytest.mark.parametrize("modality", ["single", "multi"])
@pytest.mark.parametrize("sketch", [False, True])
def test_pipeline(cells, modality, sketch, tmp_path):
    a = sl.PrepareSampleObject(
        cells,
        "y",
        group_by_sketch="id",
        ncells_per_group=12,
        ncells_landmark=40,
        ncomp=4,
        modality=modality,
        sketch_training=sketch,
        rm_training_assay=True,
    )
    assert "TRAINING" not in a.uns["scslide_sketches"]
    lm = a.uns["scslide_sketches"]["LANDMARK"]
    s = sl.GenerateSampleObject(a, "id", rename_group_by=["state", "batch"])
    assert s.shape == (12, 40)
    assert s.layers["counts"].sum() == (len(a) - 40) * 5
    assert "y" in s.obs and "state" not in s.obs
    assert_array_equal(s.var["landmark_id"], lm)
    assert_allclose(s.X, sl.NormalizeChiSquared(s.layers["counts"]))
    assert (
        sl.GenerateSampleObject(
            a, "id", cells_use=lm, return_anndata=False
        ).values.sum()
        == 0
    )
    one = a.obs_names[~a.obs_names.isin(lm)][0]
    s1 = sl.GenerateSampleObject(
        a, "id", cells_use=[one], k_nn=1, normalization_method="LogNormalize"
    )
    assert s1.layers["counts"].sum() == 1
    assert_allclose(s1.X.sum(), np.log1p(1e4))
    a.write_h5ad(tmp_path / "cells.h5ad")
    s.write_h5ad(tmp_path / "sample.h5ad")
    s2 = sl.GenerateSampleObject(read_h5ad(tmp_path / "cells.h5ad"), "id")
    assert_allclose(s2.X, s.X)


def test_neighbors_and_errors(cells):
    a = cells
    sl.SketchDataByGroup(a, cells=a.obs_names[:32], sketched_assay="LANDMARK")
    with pytest.raises(ValueError):
        sl.GenerateSampleObject(a, "id")
    sl.FindsmNN(a, reduction="pca", k_nn=4, l2_norm=False)
    d = cdist(a.obsm["X_pca"], a.obsm["X_pca"][:32])
    assert_array_equal(a.obsm["single.nn_indices"], np.argsort(d)[:, :4])
    a.obsm["X_other"] = a.obsm["X_pca"][:, 2:]
    sl.FindmmNN(a, reduction_list=["pca", "other"], k_nn=4)
    assert_allclose(a.obsm["weighted.nn_weights"].sum(1), 1)
    for kw in [
        {},
        {"nn_name": "bad"},
        {"nn_name": "single.nn", "k_nn": 7},
        {"nn_name": "weighted.nn", "cells_use": ["absent"]},
    ]:
        with pytest.raises(ValueError):
            sl.GenerateSampleObject(a, "id", **kw)
    with pytest.raises(ValueError):
        sl.GenerateSampleObject(a, ["id", "y"])
    a.obs["all"] = 1
    with pytest.raises(ValueError):
        sl.GenerateSampleObject(a, "all", nn_name="weighted.nn")
    with pytest.raises(ValueError):
        sl.FindsmNN(a, reduction="pca", k_nn=2)
    with pytest.raises(ValueError):
        sl.FindmmNN(a, reduction_list=["pca", "other"], fix_wnn_weights=[1, 1])


def test_diffusion(cells):
    x = cells.obsm["X_pca"][:50]
    a = sl.RunDiffusionMap(x, ncomp=5, metric="euclidean")
    b = sl.RunDiffusionMap(distance_matrix=cdist(x, x), ncomp=5)
    assert_allclose(a["eigenvalues"], b["eigenvalues"])
    assert_allclose(abs(a["embeddings"]), abs(b["embeddings"]), atol=1e-8)
    sl.RunDiffusionMap(cells, ncomp=4, weight_by_var=False)
    y = cells.obsm["X_DiffMap"]
    assert_allclose(y.T @ y, np.eye(4), atol=1e-8)


def test_batch(cells, tmp_path):
    a = cells
    for method in ["subtraction", "regression"]:
        sl.CorrectSampleComBat(
            a,
            "batch",
            "control",
            True,
            method=method,
            output_layer="corrected",
            floor_beta=0.3,
        )
        assert np.isfinite(a.layers["corrected"]).all()
        assert (a.obs.combat_beta >= 0.3).all()
    sl.cellanova_calc_BE(
        a,
        "batch",
        ["a", "b"],
        "pca",
        max_core=2,
        store_diagnostics=True,
        output_path=tmp_path / "matrix.npy",
        chunk_size=17,
    )
    assert_allclose(np.load(tmp_path / "matrix.npy"), a.layers["CORRECTED"])
    diag = a.uns["CORRECTED"]
    residual = a.layers["CORRECTED"] - a.obsm["X_pca"] @ diag["M_overall"].T
    assert_allclose(residual @ diag["VV1T"], 0, atol=1e-8)
    with pytest.raises(ValueError):
        sl.cellanova_calc_BE(a, "batch", ["a", "no"], "pca")


def test_trajectory(cells):
    a = cells
    result = sl.TrajDETest(a, "y", latent_vars="state", min_count=1)
    assert result.iloc[0].gene_ID == "g0"
    assert result.iloc[0].beta_Traj > 0
    assert result.p_Traj.is_monotonic_increasing
    assert np.all(result.adj_pval >= result.p_Traj)
    assert result.adj_pval.max() <= 1
    with pytest.raises(ValueError):
        sl.TrajDETest(a, "y", latent_vars="y", min_count=1)


def test_plots(cells, tmp_path):
    import matplotlib.pyplot as plt

    a = sl.PrepareSampleObject(
        cells, "class", ncells_landmark=45, ncomp=4, sketch_training=False
    )
    sample = sl.GenerateSampleObject(a, "id")
    out = sl.SampleLevelDimPlot(
        a, sample, features_to_test="y", plot_featureplot=True, n_epochs=30
    )
    for key in ("p1", "p2"):
        out[key].savefig(tmp_path / (key + ".png"))
        plt.close(out[key])
    assert out["landmark_obj"].shape == (45, 12)
    sl.RunAndProjectUMAP(a, k_nn=10, n_epochs=30)
    assert np.isfinite(a.obsm["X_proj.sketched.umap"]).all()
