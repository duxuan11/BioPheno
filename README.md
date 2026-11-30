# BioPheno

BioPheno 是基于实例 Mask 的静态类器官图像组学引擎。它从原始分辨率的二维明场图像提取 63 维 SAC 特征，并可运行 PCA、UMAP、聚类和按孔位、处理及重复分组的描述性比较。

Agent 解析文件命名和铺板表，提交一份显式的实验清单。BioPheno 校验清单，执行确定性算法并落盘可追溯结果。药物映射、重复、时间和物理标定允许缺失。

## 从药敏原始数据生成清单

让 Agent 读取 [药敏实验清单技能](skills/biopheno-prepare-manifest/SKILL.md)，根据原图、实例 Mask 和 Excel 排版生成可校验的 `experiment.json`。技能包含文件盘点脚本，并指导 Agent 记录孔位、剂量及来源单元格。调用示例见 [技能目录](skills/README.md)。

## 安装与运行

```powershell
uv sync --locked
uv run biopheno validate data/experiment.json
uv run biopheno extract data/experiment.json --output output/features-01 --workers 2 --preview-per-image 1
uv run biopheno analyze output/features-01 data/experiment.json --output output/analysis-01
```

如果原图和 Mask 沿用 `A1_day0.png` / `A1_day0.tif` 的命名，可先生成可编辑的清单。

```powershell
uv run biopheno discover data/images data/masks --experiment-id demo --output data/experiment.json
```

- [Agent 接口、清单样例和缺失值规则](docs/agent-interface.md)
- [SAC 特征、单位与算子](docs/sac.md)
- [特征预处理、选择与 Leiden 聚类](docs/phenotype-clustering.md)，含 CLI 和桌面界面用法
- [历史 SPOT 复现文档](docs/legacy-spot.md) 对应旧入口，源码在 `main` 分支。

```powershell
uv run pytest -q
```
