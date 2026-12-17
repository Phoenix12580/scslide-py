"""Compare an installed Python build against reference.R outputs."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr

import scslide as sl

args = argparse.ArgumentParser()
args.add_argument("reference", type=Path)
args.add_argument("--out", type=Path, default=Path("comparison.json"))
args.add_argument("--with-r", action="store_true")
args.add_argument("--with-annoy", action="store_true")
args.add_argument("--plot", type=Path)
opt = args.parse_args()
metrics = {}


def read(name, dtype=float):
    return np.loadtxt(opt.reference / (name + ".tsv"), dtype=dtype)


def check(name, value, ref=None, tol=1e-8, sign=False):
    ref = read(name) if ref is None else ref
    value = np.asarray(value)
    assert value.shape == ref.shape, (name, value.shape, ref.shape)
    if sign:
        s = np.sign((value * ref).sum(0))
        value = value * np.where(s == 0, 1, s)
    err = np.max(abs(value - ref))
    metrics[name + "_max_abs"] = float(err)
    if err > tol or not np.isfinite(err):
        raise AssertionError(f"{name}: maximum error {err:g} > {tol:g}")


def overlap(a, b):
    return float(
        np.mean([len(set(i) & set(j)) / len(i) for i, j in zip(a, b, strict=True)])
    )


def corr(name, a, b, lower):
    val = float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])
    metrics[name] = val
    assert val >= lower, (name, val)


x, y, ya = map(read, ["x", "y", "ya"])
for method in ("plsr", "cppls", "spls"):
    fit = sl.RunPLS(
        x, y, 5, Y_add=ya if method == "cppls" else None, pls_function=method
    )
    check(method + "_scores", fit["scores"], sign=True)
    check(method + "_proj", fit["projection"], sign=True)
    if method == "spls":
        np.testing.assert_array_equal(
            ["g" + str(i + 1) for i in fit["active"]], read("spls_genes", str)
        )
    else:
        check(method + "_xvar", fit["Xvar"])
        check(method + "_coef", fit["coefficients"].reshape(x.shape[1], -1, order="F"))
        check(
            method + "_pred",
            sl.PredictPLS(fit, x[:20], range(1, 6)).reshape(20, -1, order="F"),
        )
        with TemporaryDirectory() as tmp:
            disk = np.memmap(
                Path(tmp) / "matrix.bin", dtype=float, mode="w+", shape=x.shape
            )
            disk[:] = x
            low = (
                sl.kernelpls(disk, y, 5, chunk_size=37)
                if method == "plsr"
                else sl.cppls_ondisk(disk, y, 5, Y_add=ya, chunk_size=37)
            )
            check(method + "_stream", low["coefficients"], fit["coefficients"])
            del disk
pb = read("pbmc")
fit = sl.RunPLS(pb, read("pbmc_y"), 5)
check("pbmc_scores", fit["scores"], sign=True)
check("pbmc_pred", sl.PredictPLS(fit, pb))
metrics["pbmc_shape"] = list(pb.shape)

for metric in ("cosine", "euclidean", "rankcor", "custom"):
    dist = cdist(x[:48], x[:48]) if metric == "custom" else None
    fit = sl.RunDiffusionMap(x[:48], ncomp=5, metric=metric, distance_matrix=dist)
    check("eig_" + metric, fit["eigenvalues"])
    check("dm_" + metric, fit["embeddings"], sign=True)
raw = read("counts")
check("chi", sl.NormalizeChiSquared(raw))
a = ad.AnnData(sparse.csr_matrix(np.log1p(1e4 * raw / raw.sum(1, keepdims=True))))
a.obs_names = [f"c{i + 1}" for i in range(len(a))]
a.var_names = [f"g{i + 1}" for i in range(a.n_vars)]
a.var["highly_variable"] = np.arange(a.n_vars) < 72
a.obs["donor"] = [f"s{i // 16 + 1:02d}" for i in range(len(a))]
a.obs["outcome"] = y[:, 0]
a.obs["grp"] = np.tile(["A", "B"], 192)
a.obs["batch"] = np.repeat(["batch1", "batch2", "batch3", "batch4"], 96)
a.obs["condition"] = np.tile(np.repeat(["ctrl", "case"], 8), 24)
a.obsm["X_pca"] = read("pc")
a.layers["scale.data"] = x
for outcome, group, key in [("outcome", "grp", "cor"), ("batch", None, "cor2")]:
    genes = sl.QuickCorTest(a, outcome, group_by=group, top_prop=0.1)
    np.testing.assert_array_equal(genes, read(key, str))
    metrics[key + "_matched"] = len(genes)

sl.cellanova_calc_BE(
    a, "batch", {"g": ["batch1", "batch2", "batch3"]}, "pca", k_select=5
)
check("anova", a.layers["CORRECTED"])
for par in (True, False):
    for method in ("regression", "subtraction"):
        sl.CorrectSampleComBat(
            a,
            "batch",
            "condition",
            "ctrl",
            par_prior=par,
            method=method,
            correct_attenuation=method == "regression",
            floor_beta=0.15,
            output_layer="bc",
        )
        check("combat_" + str(par).upper() + "_" + method, a.layers["bc"])

for method in ("Uniform", "LeverageScore"):
    sl.SketchDataByGroup(a, "donor", 12, method=method, over_write=True)
    labels = a.uns["scslide_sketches"]["sketch"]
    np.testing.assert_array_equal(labels, read("sketch_" + method, str))
    metrics[method + "_matched"] = len(labels)
    check("weight_" + method, a.obs["leverage.score"], tol=1e-3)

sl.PrepareSampleObject(
    a,
    "outcome",
    group_by_sketch="donor",
    ncells_per_group=12,
    ncells_landmark=64,
    ncomp=5,
    knn_range=52,
)
for tag in ("TRAINING", "LANDMARK"):
    labels = a.uns["scslide_sketches"][tag]
    np.testing.assert_array_equal(
        labels, read("training" if tag == "TRAINING" else "landmarks", str)
    )
    metrics[tag + "_matched"] = len(labels)
check("projection", a.obsm["X_proj.pls"], sign=True)
sl.FindsmNN(a, reduction="proj.pls", k_nn=5)
sing = sl.GenerateSampleObject(a, "donor", nn_name="single.nn", return_anndata=False)
check("exact", a.obsm["single.nn_indices"] + 1, tol=0)
check("exact_counts", sing, tol=0)
metrics["annoy_top5_overlap"] = overlap(a.obsm["single.nn_indices"] + 1, read("single"))
corr("annoy_count_correlation", sing, read("single_counts"), 0.97)

for name in ("fixed", "learned"):
    if name == "learned":
        sl.FindmmNN(
            a, reduction_list=["pca", "proj.pls"], knn_range=52, k_nn=5, nn_name=name
        )
    key = "weighted.nn" if name == "fixed" else name
    sample = sl.GenerateSampleObject(a, "donor", nn_name=key)
    if name == "fixed":
        fixed = sample
    metrics[name + "_top5_overlap"] = overlap(
        a.obsm[key + "_indices"][:, :5] + 1, read(name)[:, :5]
    )
    check(name + "_counts", sample.layers["counts"].toarray(), tol=0)
    check(name + "_chi", sample.X)
    metrics[name + "_top20_overlap"] = overlap(a.obsm[key + "_indices"] + 1, read(name))
    check(name + "_exact", a.obsm[key + "_indices"] + 1, tol=0)
    check(name + "_exact_dist", a.obsm[key + "_distances"], tol=1e-7)
    metrics[name + "_exact_vs_annoy_max_abs"] = float(
        np.max(abs(a.obsm[key + "_distances"] - read(name + "_dist")))
    )

if opt.with_annoy:
    sl.FindsmNN(a, reduction="proj.pls", k_nn=5, nn_method="annoy")
    check("single", a.obsm["single.nn_indices"] + 1, tol=0)
    check(
        "single_counts",
        sl.GenerateSampleObject(a, "donor", nn_name="single.nn", return_anndata=False),
        tol=0,
    )
    for name in ("fixed", "learned"):
        key = "weighted.nn" if name == "fixed" else "learned"
        sl.FindmmNN(
            a,
            reduction_list=["pca", "proj.pls"],
            knn_range=52,
            k_nn=5,
            nn_name=key,
            fix_wnn_weights=(0.5, 0.5) if name == "fixed" else None,
            nn_method="annoy",
        )
        check(name, a.obsm[key + "_indices"] + 1, tol=0)
        check(name + "_dist", a.obsm[key + "_distances"], tol=1e-7)
        check(
            name + "_annoy_counts",
            sl.GenerateSampleObject(a, "donor", nn_name=key, return_anndata=False),
            read(name + "_counts"),
            tol=0,
        )

bulk = ad.AnnData(
    np.log1p(1e4 * read("bulk") / read("bulk").sum(1, keepdims=True)),
    layers={"counts": read("bulk")},
)
bulk.var_names = a.var_names
bulk.obs["tr"], bulk.obs["lat"] = read("latent").T
ref = pd.read_csv(opt.reference / "de.tsv", sep="\t").set_index("gene_ID")
for backend in ["python", "glmGamPoi"] if opt.with_r else ["python"]:
    de = sl.TrajDETest(bulk, "tr", "lat", backend=backend, complete_results=True).loc[
        ref.index
    ]
    for col in ["beta_Traj", "avg_log2FC", "pct.1", "pct.2", "p_Traj", "adj_pval"]:
        check(
            backend + "_" + col,
            de[col],
            ref[col].values,
            tol=1e-8 if backend != "python" else 0.001,
        )
    metrics[backend + "_p_spearman"] = float(spearmanr(de.p_Traj, ref.p_Traj).statistic)
    metrics[backend + "_fdr05_calls"] = int((de.adj_pval < 0.05).sum())
    np.testing.assert_array_equal(de.adj_pval < 0.05, ref.adj_pval < 0.05)

for backend in ["python", "uwot"] if opt.with_r else ["python"]:
    lm = sl.BuildLandmarkObject(a, fixed, features_to_test="outcome", backend=backend)
    check(backend + "_landmark_cor", lm.obs["cor.coef_outcome"], read("lmcor"))
    if opt.plot and backend == "python":
        sl.PlotLandmarkObject(lm)["p1"].savefig(opt.plot, dpi=150, bbox_inches="tight")
    sl.RunAndProjectUMAP(a, nn_name="weighted.nn", k_nn=10, backend=backend)
    for key, coords in (
        ("lmumap", lm.obsm["X_wnn.umap"]),
        ("umap", a.obsm["X_proj.sketched.umap"]),
    ):
        assert (
            coords.shape == read(key).shape
            and np.isfinite(coords).all()
            and np.linalg.matrix_rank(coords) == 2
        )
        metrics[backend + "_" + key + "_distance_spearman"] = float(
            spearmanr(pdist(coords), pdist(read(key))).statistic
        )

if opt.with_r:
    # Separate the layout backend from floating-point variation upstream.
    locked = a.copy()
    locked.obsm["weighted.nn_indices"] = read("fixed").astype(np.int32) - 1
    locked.obsm["weighted.nn_distances"] = read("fixed_dist")
    ref_lm = sl.BuildLandmarkObject(
        locked, fixed, features_to_test="outcome", backend="uwot"
    )
    sl.RunAndProjectUMAP(locked, nn_name="weighted.nn", k_nn=10, backend="uwot")
    check(
        "uwot_same_graph_landmarks", ref_lm.obsm["X_wnn.umap"], read("lmumap"), tol=1e-6
    )
    check(
        "uwot_same_graph_projection",
        locked.obsm["X_proj.sketched.umap"],
        read("umap"),
        tol=1e-6,
    )

data = {
    "upstream": "9bb7ce48aca5c6a448f294aa31fdee707ba5d9ee",
    "versions": {
        p: version(p)
        for p in (
            "numpy",
            "pandas",
            "scipy",
            "scikit-learn",
            "anndata",
            "umap-learn",
            "scslide-py",
        )
    },
    "metrics": metrics,
}
opt.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
print(json.dumps(data, indent=2))
