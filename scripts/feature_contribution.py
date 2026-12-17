"""逐特征贡献表 CLI：对 Stage3 保留的每个特征算三种"贡献率"，落 `analysis/feature_contribution.csv`。

    uv run python scripts/feature_contribution.py --output output/<名字>

三种口径（详见 `biopheno.contributions` 的模块 docstring）：

- `module_pc1_loading/share`：特征对它所在模块主轴（= F5 热图的模块表达）的贡献；
- `family_pc1_loading/share`：特征对 shape / appearance 家族主方向的贡献；
- `cluster_eta2`：特征对最终表型分簇的判别力（簇间方差占比，0–1）。

只读已有产物（Stage3 的 X.npy / keep_features.json、Stage4 的 modules_labels.csv、Stage5 的
cluster_labels.csv），不重算上游、不改动任何阶段产物；表按 `cluster_eta2` 降序全量输出
（**每个保留特征一行，一个不漏**），并附 log_area / log_convex_area / moment_eccentricity 的专项行。
"""

import argparse
import sys
from pathlib import Path

# scripts/ 没有 __init__.py，直接跑脚本时把项目根目录加进 sys.path 才能 import biopheno
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from biopheno import config as cfg
from biopheno import contributions


def main(argv: list[str] | None = None) -> int:
    """解析参数 → 读产物根 → 算贡献表并落盘；返回进程退出码。"""
    parser = argparse.ArgumentParser(
        prog="feature_contribution.py",
        description="逐特征贡献表（模块/家族 PC1 载荷 + 对分簇的 η²）；只读产物，不重算上游",
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="目录",
        help="产物根目录（默认 output；与 run_all 的 --output 同一含义）",
    )
    args = parser.parse_args(argv)
    if args.output is not None:
        cfg.OUTPUT_ROOT = Path(args.output)

    path = contributions.write_feature_contributions(Path(cfg.OUTPUT_ROOT))
    print(f"贡献表已写出：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
