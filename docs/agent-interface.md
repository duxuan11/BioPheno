# Agent 与 BioPheno 的交接契约

Agent 读取图像、掩码、铺板表和采集记录，解析逐图配对、孔位及药物处理。BioPheno 只消费已经展开的清单与显式参数。清单中的路径以清单所在目录为根。

## 实验清单 1.0

[JSON Schema](experiment.schema.json) 可用于 Agent 生成结构化清单。实际路径、唯一键和关联由 BioPheno 校验。

```json
{
  "schema_version": "1.0",
  "experiment_id": "drug-screen-001",
  "images": [
    {
      "image_id": "img-017",
      "image_path": "images/scan_017.png",
      "mask_path": "masks/seg_017.tif",
      "mask_kind": "instance_labels",
      "plate_id": "P01",
      "well_id": "B03",
      "field_id": "F02",
      "acquisition_group": "10x",
      "time_hours": 72,
      "pixel_size_um": null,
      "source_refs": ["acquisition.csv#row18"]
    }
  ],
  "wells": [
    {
      "plate_id": "P01",
      "well_id": "B03",
      "treatment_status": "confirmed",
      "role": "treated",
      "treatments": [{"compound": "Drug-A", "dose": 0.5, "unit": "µM"}],
      "replicate_id": "P01-tech-02",
      "replicate_kind": "technical",
      "expected_replicates": 3,
      "source_refs": ["plate_map.xlsx#Plate1!B3"]
    }
  ]
}
```

- `images` 每张图一行。必填 `image_id`、`image_path`、`mask_path`、`mask_kind`。标签图使用 `instance_labels`，像素 0 表示背景，正整数表示实例。二值图使用 `binary`，按 8 连通域编号。默认按像素直接对齐。不同倍率或采集条件可用 `acquisition_group` 显式分组。若已确认整数平移，可给 `mask_offset: [dy, dx]`，平移后裁到图像边界。BioPheno 不从文件名猜测平移。
- `wells` 可省略，若填写则按 `plate_id + well_id` 唯一。没有孔位、处理、时间或像素尺寸时可省略或写 `null`。处理状态用 `confirmed`、`unknown` 或 `conflict`。已确认时 `role` 用 `treated`、`vehicle` 或 `untreated`。用 `treatments` 数组表示单药或组合。Agent 需先统一剂量单位和药物名称，分析按已提供的精确值分组。
- `replicate_kind` 可为 `biological` 或 `technical`。同一实验里重复 ID 必须明确标识同一个实验单位。不同板共享生物重复时使用相同 ID，独立的技术重复应使用不同 ID。预期 N 填 `expected_replicates`，实际数由合格的重复 ID 计算。未确认 N 的含义时，保留原文依据并将重复信息留空。
- 铺板顺序必须先核对板型、遍历方向、起始位置、空孔以及采集次序，再展开映射。文件名与工作表冲突时，记 `conflict`、`source_refs` 和可选 `candidates`，这些溯源字段可随清单保存。BioPheno 不会用目录顺序消解冲突。
- `discover` 仅适用同名 stem 加显式 day 标记的目录，输出图像、掩码、视野和时间。它不分配孔位、药物或重复。一个 stem 对应多张图或多个 Mask 时应显式选定输入。

## Python 和 CLI

```python
from biopheno.manifest import validate_manifest
from biopheno.extract import extract_features
from biopheno.analysis import analyze_features

validation = validate_manifest("data/experiment.json")
run = extract_features(
    "data/experiment.json",
    {"modules": ["S", "A", "C"], "apparent_lumen": True},
    "output/features-01",
    workers=2,
    preview_limit=1,
)
analysis = analyze_features(
    run["run_path"],
    "data/experiment.json",
    {"methods": ["pca", "umap", "cluster", "drug"], "control_role": "vehicle"},
    "output/analysis-01",
)
```

CLI 对应 `biopheno validate`、`extract` 和 `analyze`，配置通过 `--config path.json` 传入。成功向 stdout 返回 JSON。输入错误退出码为 2，`validate` 将具有关联位置和错误码的报告送到 stdout，也支持 `--output` 落盘。图或 Mask 缺失时默认失败。明确启用 `--allow-partial` 后，只跳过有局部输入错误的图，全局重复键等歧义仍阻止提取。

## 结果和分析口径

- 提取目录中的 `run.json` 记录输入文件哈希、配置、实例数、逐图状态和产物路径。用 `instance_uid` 关联 `all_features.csv`、`instances.csv` 和 `validity.csv`；再用 `image_id` 关联清单。特征空值是 NaN。像素和物理单位由 `unit_system` 区分。`feature_catalog.json` 为两种量纲分别提供特征定义。
- 分析目录中的 `analysis.json` 记录各任务状态和结果。探索分量按量纲和可选采集组独立拟合，对达标列作中位数填补、标准化及 SAC 分组等权。缺测全部选中特征的实例从探索分析中排除，原始表保留该行。聚类在加权 SAC 空间拟合，PCA 和 UMAP 用于展示。配置还支持 `min_coverage`、`seed`、`umap_neighbors`、`clusters` 和 `modules`。
- 药物分析用原始测量。先按孔、时间、量纲和特征计算实例中位数；对照在同板、同时间、同量纲、同采集组和同重复类型内汇总。对照先按重复汇总，处理孔算出与对照的差值后再按重复汇总。默认对照角色为 vehicle，可指定 untreated。多个不同对照配方落在同一比较块时报告歧义。缺少时间的行默认只进入孔汇总。确认是未记录时间的单一终点时，才显式启用 `allow_unknown_time`。
- `well_features.csv`、`well_contrasts.csv`、`replicate_contrasts.csv` 和 `treatment_contrasts.csv` 分别保留各层级结果。药物映射或重复缺失时，保留可计算的孔汇总并报告比较限制。效应为描述性特征差值，不包含显著性检验或药物疗效判定。
- 运行目录要求使用新路径。修订同目录清单里的处理、孔位或重复后，可用相同提取结果重新分析。改动图像、掩码内容、像素尺寸或平移时须重新提取。分析使用先前的特征快照，可以离线重做元数据关联。

清单驱动的提取和分析无需加载 SPOT。旧 SAM、时序和复现脚本可在 `main` 查阅。保留了独立的旧 Stage 1 实例导出脚本作为已有数据的兼容工具。
