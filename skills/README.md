# BioPheno Agent 技能

## 生成药敏实验清单

[biopheno-prepare-manifest](biopheno-prepare-manifest/SKILL.md) 指导 Agent 从明场图、实例 Mask、采集文件名和 Excel 药敏排版中整理 `experiment.json`。它保留孔位、药物配方和来源单元格，也记录缺失字段和映射冲突。

可让 Agent 读取该技能，或直接向它提出类似请求：

> 使用 `skills/biopheno-prepare-manifest/SKILL.md` 整理 `E:/药敏数据`。关联每张图的掩码、板孔和处理组，注明铺板表来源，保留无法确认的字段并运行 BioPheno 校验。先用小样本测试。

对于 `<sample>_DAY<day>_<well>` 文件名，可用配套脚本先生成候选配对清单。

```powershell
uv run python skills/biopheno-prepare-manifest/scripts/inventory.py "E:/药敏数据"
```

脚本输出文件配对、时间点、孔位、工作簿索引和配对异常。Agent 再从原始工作表解析板号、药物、剂量和重复。BioPheno 的交接字段及运行步骤见 [Agent 接口](../docs/agent-interface.md)。
