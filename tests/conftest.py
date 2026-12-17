import matplotlib
import numpy as np
import pytest
from anndata import AnnData
from scipy import sparse

matplotlib.use("Agg")


@pytest.fixture
def cells():
    rng = np.random.default_rng(17)
    counts = rng.poisson(1.8, size=(180, 32))
    groups = np.repeat(np.arange(12), 15)
    counts[:, 0] += groups
    x = np.log1p(1e4 * counts / counts.sum(1, keepdims=True))
    a = AnnData(sparse.csr_matrix(x), layers={"counts": sparse.csr_matrix(counts)})
    a.obs_names = [f"c{i}" for i in range(len(a))]
    a.var_names = [f"g{i}" for i in range(a.n_vars)]
    a.obs["id"] = [f"s_{i:02d}" for i in groups]
    a.obs["y"] = groups / 11
    a.obs["class"] = np.where(groups < 6, "early", "late")
    a.obs["batch"] = np.repeat(["a", "b", "c"], 60)
    a.obs["state"] = np.tile(["red", "blue", "pink"], 60)
    a.obs["control"] = np.arange(len(a)) % 2 == 0
    a.obsm["X_pca"] = rng.normal(size=(len(a), 6))
    a.layers["scale.data"] = (x - x.mean(0)) / x.std(0, ddof=1)
    a.var["highly_variable"] = np.arange(a.n_vars) < 24
    return a
