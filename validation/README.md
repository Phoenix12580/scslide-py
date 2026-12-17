# R 与 Python 对照记录

移植目标为 [scSLIDE 0.1.1 的 19 个导出函数](https://github.com/satijalab/scSLIDE/blob/9bb7ce48aca5c6a448f294aa31fdee707ba5d9ee/NAMESPACE)。[数值结果](results.json)来自 Linux 服务器，Python 3.10.12、NumPy 2.2.6、SciPy 1.15.1、AnnData 0.11.4、umap-learn 0.5.11、Annoy 1.17.3。另有 [500 基因对照](extended_results.json) 和 [1 万细胞运行记录](demo_10k.json)。

## 结果

| 检查 | 数据及比较方式 | 结果 |
| --- | --- | --- |
| PLS、CPPLS、sPLS | 384 个细胞、96 个基因、双响应，CPPLS 带 2 个附加变量。按成分整体对齐正负号 | 三种得分最大绝对误差均 < 4 × 10⁻¹⁴，PLS 与 CPPLS 各阶预测误差 < 7 × 10⁻¹⁵ |
| 实际表达数据 | SeuratObject 自带 pbmc_small，80 个细胞、230 个基因，PLS 5 成分 | 得分最大误差 6.04 × 10⁻¹⁴，预测最大误差 5.78 × 10⁻¹⁵ |
| 磁盘计算 | 内存映射分块和内存结果。另用 HDF5、稀疏和多线程做测试 | 两种低层 PLS 的系数最大误差 < 9 × 10⁻¹⁶ |
| 分组抽样与筛选 | 24 个供者，均匀抽样及杠杆分数抽样各抽 288 个细胞 | 两组各 288 / 288 一致，杠杆分数最大差 4.47 × 10⁻⁵。连续表型 11 个和分类表型 22 个入选基因均一致 |
| 样本流程 | 288 个训练细胞、64 个 landmark，PCA 加投影 PLS。单模态、固定权重 WNN、学习权重 WNN | 相同搜索引擎下，近邻索引与计数均一致。24 × 64 计数矩阵共 1600 票。卡方残差误差 < 5 × 10⁻¹⁵ |
| 扩散图 | 48 个观测，cosine、euclidean、rankcor、自定义距离，5 成分 | 特征值误差 < 2 × 10⁻¹⁵，符号对齐后的嵌入误差 < 5 × 10⁻¹³ |
| 批次校正 | 4 批次，ComBat 两种先验与两种校正方式、CellANOVA 指定 5 个方向 | 最大绝对误差分别 < 2 × 10⁻¹⁴、8 × 10⁻¹⁴ |
| 轨迹差异分析 | 64 个样本、96 个基因、连续协变量 | Python 与 R 的 P 值排序完全一致，BH < 0.05 的 80 个基因相同。纯 Python 校正 P 值最大差 0.000158，glmGamPoi 后端 < 3 × 10⁻⁹ |
| 第二组轨迹检验 | 48 个样本、500 个基因、3 水平批次，其中 446 个通过过滤 | 纯 Python 与 R 检出相同的 71 个基因，P 值 Spearman 0.9999993，校正 P 值最大差 0.000768 以内 |
| 地标表型相关与 UMAP | 64 个 landmark、384 个全量投影。比较全部成对欧氏距离的 Spearman 系数 | 表型相关系数最大误差 < 8 × 10⁻¹⁶。Python 布局的地标及全量距离相关为 0.626 和 0.527。Annoy 配合 uwot 时均为 1.000，在相同图上 uwot 坐标最大差为 0 |
| 较大规模流程 | 10,000 个模拟细胞、300 个基因，训练 8,000，Annoy 建图、聚合、扩散图和 H5AD 回读 | 得到 40 × 400 样本矩阵，总计数 48,000，符合 (10,000 − 400) × 5。这项只检查 Python 流程 |

## 如何解读

- 默认 Python 近邻为 cKDTree 精确搜索。原版 Seurat 默认使用 Annoy。跨引擎比较单模态前 5 个近邻，平均集合重叠 99.11%，样本计数 Pearson 相关 0.99394。切换到相同引擎后逐项一致。在 WNN 中，精确搜索与近似搜索的带宽也会略有不同。
- 这里的 UMAP 指标来自 Python 端按 Annoy 重建 WNN 后的实际布局。纯 Python 的二维结果用于探索，不能把绝对坐标或点间距离当作 R 图的复现。需要原图可用 `backend="uwot"`。跨平台随机数、浮点数、依赖版本和特征顺序都可能改变结果。
- 这些结果来自固定输入。真实 PBMC 只用于 PLS，对照中的供者和疾病相关变量均为模拟变量。未覆盖上游完整 COVID-19 或 SEA-AD 队列，也没有检验临床预测能力。
- 服务器默认 R 为 4.3.1，低于包声明的 4.3.2，缺少 BPCells。参考脚本直接加载锁定的 R 源文件，用实际函数和依赖做数值对照。没有安装、运行整个 scSLIDE 包或其 BPCells C++ 二进制。磁盘 PLS 采用原项目测试使用的 `pls` 参考算法，Python 分块结果先对齐内存实现，再对齐 R。服务器在独立 R 库重新编译 irlba 2.3.5.1，避免与 Matrix 的二进制接口冲突。
- R 参考使用 Seurat 5.4.0、SeuratObject 5.3.0、Matrix 1.6-5、pls 2.8-2、spls 2.2-3、glmGamPoi 1.12.2、destiny 3.14.0、uwot 0.2.4、RcppAnnoy 0.0.21。使用上游推荐的 Seurat 兼容分支中固定权重函数，放在独立环境里，不改已安装包。精确搜索对照在同一环境中只将 NNHelper 的引擎换成 RANN。
- 测试时保留已通过的对照，修正 Annoy 距离累加精度后重新计算受影响的 WNN 和可视化指标。31 个 pytest 用例覆盖公共入口、数值不变量、无效参数、存储往返与绘图。原 R 单元测试未直接作为 Python 测试运行。

## 复验

在仓库根目录运行。R 环境需有上述包及其依赖、future、future.apply、RSpectra、matrixStats、RANN、knn.covertree、irlba。安装兼容的 R 依赖后，可用同一套脚本在其他机器重新生成数据。建议在空目录存放参考输出。仅提交汇总指标，原始参考文件、RDS 和 H5AD 不进 Git。

```bash
python -m pip install '.[test,annoy]'
python -m pytest -q
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=2
mkdir -p reference
git clone https://github.com/satijalab/scSLIDE.git reference/upstream
git -C reference/upstream checkout --detach 9bb7ce48aca5c6a448f294aa31fdee707ba5d9ee
curl -fL https://raw.githubusercontent.com/satijalab/seurat/06eaab6bf403b04468bf42398c87032aac854703/R/clustering.R -o reference/clustering.R
Rscript validation/reference.R reference/upstream reference/clustering.R reference/oracle
python validation/compare.py reference/oracle --with-annoy --with-r --plot reference/check.png --out reference/comparison.json
python validation/extended.py reference/oracle --out reference/extended.json
python examples/simulated.py --cells 10000 --nn-method annoy --out reference/demo_10k
```

`compare.py` 需要完整参考输出。省略 `--with-r` 和 `--with-annoy` 可跳过两个 R 后端及 Annoy 选项。默认以符号对齐后的绝对误差检查成分，以无符号变换的原始数值检查系数和预测。近邻、计数及显著基因集合执行严格匹配，版本差异可能导致这些断言失败。
