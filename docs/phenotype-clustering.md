# SAC 特征预处理与表型聚类

`phenotype` 从已完成的 SAC 提取目录读取数据。特征数量以 `feature_catalog.json` 和实际矩阵为准，已有提取目录可直接使用。CLI 和桌面界面共用同一分析逻辑。

```powershell
uv sync --locked
uv run biopheno phenotype-ui output/features-01
uv run biopheno phenotype output/features-01 --output output/phenotype-01
uv run biopheno phenotype output/features-01 --config phenotype-config.json --output output/phenotype-02
```

在桌面界面选择特征提取目录并点击 **Load**。使用下拉菜单选择预设，或勾选单列进入 **Custom Features**。**Preview QC** 显示通过覆盖率、方差和冗余筛选后的有效列数，**Run** 显示执行阶段和按簇着色的 UMAP。桌面版依赖 Python 的 Tk 和桌面显示环境。

## 配置

可选 `selection` 值为 `all`、`shape`、`appearance`、`configuration`、`exclude_absolute_size`、`size_only` 和 `custom`。自定义时提供 `custom_features`，使用特征目录内的完整名称。

```json
{
  "selection": "exclude_absolute_size",
  "preprocessing": {
    "scaling": "robust",
    "log1p": true,
    "min_coverage": 0.5,
    "variance_threshold": 1e-12,
    "outlier_threshold": 5.0,
    "spearman_threshold": 0.95,
    "balance_sac": true
  },
  "graph": {
    "pca_components": 20,
    "knn_neighbors": 30,
    "leiden_resolution": 0.6,
    "umap_min_dist": 0.3,
    "distance_metric": "euclidean",
    "seed": 42
  }
}
```

默认标准化为 `zscore`，SAC 权重默认关闭。面积等 `S.size.*` 默认使用 Log1p，可用 `log1p_features` 指定其他非负特征，也可设 `log1p: false`。把 `spearman_threshold` 设为 `null` 可保留计算出的相关矩阵并关闭去冗余。距离支持 `euclidean`、`manhattan` 和 `cosine`。

## 计算口径

- QC 分开记录 NaN、Inf、低覆盖率、低方差和异常值。原始特征、提取有效性标记和零值计数保留。可依据候选计数或已有质控标记区分结构不存在、不适用和计算不可用。证据不足的空值记为 `unclassified_missing`。异常值用 MAD 或 IQR 标记，离散程度无法估计时跳过异常值判定。异常值仍进入分析。
- 分析矩阵中的剩余缺测用变换后的列中位数填补。Spearman 使用成对有效观测，至少三个成对观测才能计算。达到绝对值阈值的相关特征采用稳定的目录顺序保留代表列。启用模块平衡后，每个模块除以其保留列数的平方根。
- 同一分析的所有实验组、时间点和药物浓度共享一次拟合。如果提取结果混有像素和物理量纲，须明确设 `unit_system` 为 `px` 或 `um`，避免把不同量纲当成同一特征。所有有效特征都缺测的行仅从聚类中排除。图分析至少需要三个有效实例。
- PCA 维数按样本数和有效列数限制。邻居数按样本数限制，最多 256。KNN 大批量使用 NN-descent，小批量在 PCA 空间精确搜索。Leiden 使用稀疏邻接图，UMAP 复用同一近邻索引用于展示。
- 同一输出目录中的完整结果会按输入哈希、参数和依赖版本复用。修改参数后使用新输出目录。原始数据和已有结果目录可继续用于后续分析。

## 产物

| 文件 | 内容 |
|---|---|
| `phenotype.json` | 输入哈希、请求与实际生效参数、有效列、冗余判定、填补计数、簇数和产物清单 |
| `feature_qc.csv` / `measurement_qc.csv` | 逐列 QC 决策，及按实例和特征记录的非正常状态与异常值 |
| `instance_qc.csv` | 实例是否进入聚类 |
| `spearman.csv` / `effective_features.json` | 相关矩阵、有效特征及元数据 |
| `clusters.csv` / `pca.csv` / `umap.csv` | 通过 `instance_uid` 关联的簇标签和坐标 |
| `umap_clusters.png` | 按簇着色的基础 UMAP 图 |

算法接口采用 [leidenalg 的图分区](https://leidenalg.readthedocs.io/en/stable/reference.html) 和 [UMAP 的预计算近邻接口](https://umap-learn.readthedocs.io/en/latest/precomputed_k-nn.html)。
