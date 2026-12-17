# scslide-py

**单细胞数据的样本级密度分析，使用 Python 和 AnnData。** 将每个样本表示成它在一组代表性细胞（landmarks）附近的细胞计数，再对样本做降维、批次校正和轨迹关联分析。

本项目独立移植自 [satijalab/scSLIDE 0.1.1](https://github.com/satijalab/scSLIDE/tree/9bb7ce48aca5c6a448f294aa31fdee707ba5d9ee)，保留全部 19 个导出函数名。上游已归档，后续 Seurat 版本的改动不在本次对照范围内。包名为 `scslide-py`，导入名为 `scslide`。默认计算路径不依赖 R。

[对照报告](validation/README.md) · [完整指标](validation/results.json) · [模拟示例](examples/simulated.py) · [MIT 许可](LICENSE)

## 安装

使用有私有仓库读取权限的 GitHub 账号，Python 3.10 或以上。服务器验证使用 Python 3.10。

```bash
git clone https://github.com/Phoenix12580/scslide-py.git
cd scslide-py
python -m pip install .
python examples/simulated.py --out demo
```

需要按 Seurat 默认方式搜索近邻时，安装 `python -m pip install '.[annoy]'`。Annoy 可能需要 C++ 编译器。开发测试使用 `python -m pip install '.[test,annoy]'` 和 `python -m pytest -q`。

## 从单细胞到样本

输入 `adata` 为细胞 × 基因。原始计数放在 `layers["counts"]`，文库大小归一化并 log1p 后的表达量放在 `X`。若另有 `layers["data"]`，读 data 时优先使用此层。建议提供 `var["highly_variable"]` 和 `obsm["X_pca"]`。各细胞及基因名必须唯一。

以下例子假设样本列为 `donor`，表型为 `outcome`，细胞类型列为 `cell_type`。先按样本抽取训练细胞，选择 400 个 landmark，再给每个细胞寻找 5 个邻近 landmark。将 landmark 数设得小于训练细胞总数，避免把所有细胞排除在计数之外。

```python
import numpy as np
import scslide as sl

sl.PrepareSampleObject(
    adata,
    Y="outcome",
    group_by_sketch="donor",
    group_by_cor_test="cell_type",
    ncells_per_group=1000,
    ncells_landmark=400,
    ncomp=6,
    k_nn=5,
    modality="multi",
    fix_wnn_weights=(0.5, 0.5),
    nn_method="annoy",  # 需安装 [annoy]。使用 "exact" 可直接运行基础版
)
samples = sl.GenerateSampleObject(
    adata,
    group_by="donor",
    rename_group_by="cell_type",
    k_nn=5,
)
x = samples.X
sd = x.std(axis=0, ddof=1)
samples.layers["scale.data"] = (x - x.mean(0)) / np.where(sd > 0, sd, 1)
sl.RunDiffusionMap(samples, ncomp=5)
samples.obs["DC1"] = samples.obsm["X_DiffMap"][:, 0]
samples.write_h5ad("samples.h5ad")
out = sl.SampleLevelDimPlot(adata, samples, features_to_test=["DC1"])
out["p1"].savefig("DC1.png", dpi=200, bbox_inches="tight")
```

- 输出 `samples` 的形状为 **样本 × landmark**。`layers["counts"]` 保存邻居计数，`X` 默认保存卡方残差。每个有样本标签的非 landmark 细胞贡献 `k_nn` 票。样本名、下划线和细胞标签原样保留。
- 只需单模态时使用 `modality="single"`，无需 PCA。此时绘图的 `k_nn` 不能超过实际保存的邻居数。自定义嵌入可放在 `obsm["X_custom"]` 并设置 `name_reduction_1="custom"`。
- 按 Python 习惯，`dims` 等列索引从 0 开始，`ncomp` 为从 1 开始的成分数量。传入 AnnData 的训练、校正和投影函数会原地写入结果并返回对象。若需保留输入，请先用 `adata.copy()`。
- 新建对象的函数有 `GenerateSampleObject` 和 `BuildLandmarkObject`。图形返回 Matplotlib Figure。训练细胞和 landmark 列表保存在 `uns["scslide_sketches"]`，每个图的参考顺序保存在 `uns["scslide_graphs"]`，邻居索引和距离放在 `obsm`。
- `Y` 用于监督学习。若用同一个表型评价所得嵌入，结果属于训练内关联。独立验证应按供者划分训练和验证集。

## PLS 训练、预测和轨迹检验

```python
sl.RunPLS(train, Y="outcome", ncomp=5, save_model=True)
pred = sl.PredictPLS(train, query, ncomp=[1, 3, 5])
# bulk 已按样本聚合，行是独立样本，列是基因，含 counts 层和 log 归一化 X
de = sl.TrajDETest(bulk, traj_var="DC1", latent_vars=["batch", "age"])
```

预测按名称对齐特征。保存模型时同时保留训练集中心和标准差。轨迹检验的设计包含截距、一个连续变量和可选协变量，沿用上游不引入文库大小因子的设置。使用前需确认样本顺序、协变量、测序深度和轨迹方向。样本 × landmark 的密度矩阵不能代替样本 × 基因的 pseudobulk 输入。

## 导出函数

| 函数 | 用途与关键选项 |
| --- | --- |
| `SketchDataByGroup` | 分组均匀抽样或杠杆分数抽样，支持指定细胞和每组配额 |
| `QuickCorTest` | 连续或分类表型的相关基因筛选，可按细胞类型分组 |
| `RunPLS`、`PredictPLS` | plsr、cppls、spls，支持命名特征和多个成分的预测。沿用上游限制，spls 不保存预测模型 |
| `kernelpls`、`cppls_ondisk` | 支持 NumPy、SciPy 稀疏矩阵、内存映射与 HDF5 数据集的分块乘法。CPPLS 支持 `Y_add` |
| `FindsmNN`、`FindmmNN` | 单模态或多模态邻居。指定固定权重或用 `fix_wnn_weights=None` 自动估计 |
| `PrepareSampleObject` | 抽样、基因筛选、训练、投影和建图。可指定 `training_cells` 与 `landmark_cells` |
| `GenerateSampleObject`、`NormalizeChiSquared` | 样本聚合、卡方残差或 LogNormalize。仅取计数用 `return_anndata=False` |
| `RunDiffusionMap` | 局部带宽扩散图，支持 cosine、rankcor、euclidean 和自定义距离 |
| `CorrectSampleComBat` | 用对照样本估计批次效应，支持回归、减法、衰减校正和 beta 下限。建议指定 `output_layer` 保留输入 |
| `cellanova_calc_BE` | 基于对照批次的残差子空间校正，写入 `layers["CORRECTED"]`。可保存诊断量和写入新建的 .npy |
| `TrajDETest` | 负二项回归，Cox–Reid 离散度估计、准似然 F 检验、BH 校正及轨迹两端的表达差异 |
| `BuildLandmarkObject`、`PlotLandmarkObject`、`SampleLevelDimPlot` | 构建 landmark × 样本对象，计算样本特征相关系数并绘图 |
| `RunAndProjectUMAP` | 使用邻居图拟合 landmark UMAP 并投影全部细胞 |

## 兼容范围

- R 参数名中的点通常改为下划线。使用 AnnData、Python 数组和 Python 图形对象。单个 AnnData 对应一个完整的表达矩阵，Seurat 拆分的 layers 应先合并。未实现 Seurat S3 对象、BPCells 原生目录、future 进程配置及所有上游依赖的透传参数。底层 CPPLS 按上游磁盘算法固定 power 0.5。
- 基础安装使用精确近邻和 umap-learn。若需要尽量复现原 R 版，请设置 `nn_method="annoy"`，对绘图与投影使用 `backend="uwot"`，对轨迹检验使用 `backend="glmGamPoi"`。后两者需要 PATH 中的 Rscript 和对应的 R 包，使用临时目录传递数值，不需要安装 scSLIDE。不会自动切换后端。
- 默认 UMAP 的坐标和距离排序与 R 版存在差异。原生轨迹检验采用独立数值优化器，临界 P 值建议用参考后端复核。具体结果见[验证记录](validation/README.md)。
- 高层抽样、标准化、SVD、差异检验和扩散图可能在内存中展开矩阵。低层 PLS 通过 `chunk_size` 控制分块。对大规模队列预先选择高变基因，按供者抽样，并根据资源调整 landmark 数。

## 来源与引用

上游代码版权归 scSLIDE authors 所有，详见 [LICENSE](LICENSE)。此 Python 移植由第三方独立维护。使用方法时请按[原仓库引用说明](https://github.com/satijalab/scSLIDE/tree/9bb7ce48aca5c6a448f294aa31fdee707ba5d9ee#citation)引用 Jiang et al., *Reconstructing developmental and disease progression with sample-level embeddings*，并记录实际使用的 Python 版本、搜索方法与后端。
