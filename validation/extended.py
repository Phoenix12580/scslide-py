"""Additional trajectory regression benchmark with categorical batch covariates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.stats import spearmanr

from scslide import TrajDETest

args = argparse.ArgumentParser()
args.add_argument("data", type=Path)
args.add_argument("--out", type=Path, default=Path("extended.json"))
opt = args.parse_args()
x = np.loadtxt(opt.data / "bulk_large.tsv")
a = AnnData(np.log1p(x * 1e4 / x.sum(1, keepdims=True)), layers={"counts": x})
a.obs["tr"] = np.loadtxt(opt.data / "tr_large.tsv")
a.obs["batch"] = np.tile(["A", "B", "C"], 16)
a.var_names = [f"g{i + 1}" for i in range(a.n_vars)]
ref = pd.read_csv(opt.data / "de_large.tsv", sep="\t").set_index("gene_ID")
res = TrajDETest(a, "tr", "batch", min_count=3, complete_results=True)
assert set(res.index) == set(ref.index)
res = res.loc[ref.index]
calls = res.adj_pval < 0.05
target = ref.adj_pval < 0.05
out = {
    "input_genes": a.n_vars,
    "samples": len(a),
    "tested": len(res),
    "R_positive": int(target.sum()),
    "python_positive": int(calls.sum()),
    "fdr05_disagreements": int((target != calls).sum()),
    "effect_spearman": float(spearmanr(ref.beta_Traj, res.beta_Traj).statistic),
    "p_spearman": float(spearmanr(ref.p_Traj, res.p_Traj).statistic),
}
for key in ["beta_Traj", "adj_pval", "p_Traj", "avg_log2FC"]:
    out[key + "_max_abs"] = float(np.max(abs(res[key] - ref[key])))
print(out)
assert out["p_spearman"] > 0.98 and out["effect_spearman"] > 0.99
assert out["fdr05_disagreements"] <= 0.03 * len(res)
opt.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
