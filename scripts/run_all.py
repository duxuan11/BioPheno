"""BioPheno 一键运行薄 CLI：Stage1→2→3→4→5→6→6b→静态图→时间图→报告。

    # 旧约定（config.DATA_ROOT 下的 <day>/<FOV>_多聚焦融合.png 布局）
    uv run python scripts/run_all.py

    # 命令行指定输入：原图目录 + 掩码目录（文件名承载天数与视野，如 A1_day0.png / A1_day0.tif）
    uv run python scripts/run_all.py --images D:/Datasets/test/images --masks D:/Datasets/test/masks

`--output` 可以把产物写到别的目录（默认 `output`），换数据测试时不会覆盖上一次的结果。
任一阶段失败都会带着非零退出码停下（异常原样抛出），逐阶段日志留在 `<输出根>/logs/`。
真实数据实测 **25.2 分钟**（2026-10-22，9 个视野；Stage 1 ≈11.6 min、Stage 2 ≈12.3 min，共 1.2 GB 图）。
换更慢的机器（或冷缓存/机械硬盘）请预留到 ~1 小时；具体耗时看 `output/logs/run_all_timings.json`。
"""

import argparse
import sys
from pathlib import Path

# scripts/ 没有 __init__.py，直接跑脚本时把项目根目录加进 sys.path 才能 import biopheno
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from biopheno import cli
from biopheno.pipeline import run_all


def build_parser() -> argparse.ArgumentParser:
    """命令行接口：`--images` / `--masks` / `--output`（见 `biopheno.cli`）+ 显示层与口径开关。"""
    parser = argparse.ArgumentParser(
        prog="run_all.py",
        description="BioPheno 一键运行（Stage1→7 + 报告）；不传 --images/--masks 时走 config.DATA_ROOT 的旧约定",
    )
    cli.add_input_args(parser)
    # 只挂在 run_all 上（01_extract_instances.py 不出图，挂了也没用）：Stage 7 的 UMAP 图过滤小实例
    parser.add_argument(
        "--exclude-small",
        action="store_true",
        help="UMAP 图（F1/F2/F3）不画 is_small 实例（面积 < config.SMALL_AREA_FLAG_PX；仅显示层，"
        "嵌入/聚类/统计不变，F4–F6b 与时间图仍用全实例）",
    )
    # 也只挂 run_all（Stage 2 只从这里跑）：追加两个对数尺寸特征列（本项目扩展，非论文特征集）
    parser.add_argument(
        "--log-area",
        action="store_true",
        help="在 shape 特征中追加 log(area) 与 log(convex_area) 两列（动机：原始面积类特征常因高方差"
        "被 Stage3 过滤剔除，取对数后可进入景观；启用即为新口径，与历史运行不可比；"
        "stage2_qc.json 的 added_log_columns 记账）",
    )
    # 也只挂 run_all（Stage 5 只从这里跑）：簇编号的排序键与方向
    parser.add_argument(
        "--cluster-order",
        default=None,
        metavar="特征名",
        help="Stage5 给表型簇编号 1..K 的排序键（按簇内平均该特征排序；默认 moment_eccentricity = 论文口径）。"
        "可用 all_features.csv 里的任意单列；motion 类会被拒绝（本项目有意跳过 motion）；"
        "log_area / log_convex_area 需配合 --log-area。换键只重编号（UMAP/聚类/统计不变），"
        "但簇号含义与论文及历史运行不可比。常用候选（solidity/extent/log_area/mean_intensity 等）"
        "与选键建议见 README 的「--cluster-order 排序键怎么选」；F1 会补齐 eccentricity/"
        "log_area/intensity 的其他编号视图，不重复当前键",
    )
    parser.add_argument(
        "--cluster-order-desc",
        action="store_true",
        help="簇编号按排序键降序（1 = 簇内均值最大；默认升序 1 = 最小）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析参数 → 写 config → 跑完整条流水线；返回进程退出码。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    cli.configure_from_args(parser, args)
    report_path = run_all(
        exclude_small=args.exclude_small,
        log_area=args.log_area,
        cluster_order=args.cluster_order,
        cluster_order_desc=args.cluster_order_desc,
    )
    print(f"报告已写出：{report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
