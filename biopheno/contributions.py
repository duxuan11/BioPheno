"""逐特征贡献表：对 Stage 3 保留的**每一个**特征算三种"贡献率"，落 `analysis/feature_contribution.csv`。

为什么要有这个模块：流水线现成的贡献口径只到**家族级**（F4 / stage4_qc 的 type/scope_contribution）
与**模块级**（F5 的簇 × 模块表达）；SPOT 的逐特征载荷（`compute_individual_feature_contributions_
in_SAM_modules`）在 Stage 4 里算完只进内存、没落盘。等权机制又把"单列方差"抹成了组内常数
（StandardScaler 逐列方差=1 + 组内共用缩放系数），所以 `X.var(axis=0)` 也不构成逐特征贡献。
本模块从**已落盘的产物**补上这一层，回答"每个保留特征各自贡献了多少"。

三种口径（各有含义，一起输出）：

1. `module_pc1_loading` / `module_pc1_share`：特征对**它所在模块主轴**的贡献——SPOT 原生口径
   （模块表达就是这条 PC1，F5 热图画的量），share = loading² / Σloading²（模块内占比，和为 1）；
2. `family_pc1_loading` / `family_pc1_share`：特征对 **shape / appearance 家族主方向**的贡献
   （家族子集 PCA 的 |PC1 载荷| 与平方份额）；
3. `cluster_eta2`：特征对**最终表型分簇**的判别力（簇间方差占该列总方差的比例，0–1）——
   最贴近"哪些特征定义了这些簇"。

读入（全部是持久化产物，本模块不重算任何上游）：

- `preprocessed/X.npy` + `keep_features.json`（Stage 3；行 = Stage 2 实例序）
- `modules/modules_labels.csv`（Stage 4；feature / module / feature_type / feature_scope）
- `analysis/cluster_labels.csv`（Stage 5；行序与 X.npy 同为 Stage 2 实例序，行数不等即报错）

用法（独立脚本，不接 pipeline 的阶段表）：

    uv run python scripts/feature_contribution.py --output output/<名字>

口径提醒（写给读表的人）：三个量都是**描述性关联**，不是因果重要性；η² 受簇数 K 影响
（K 越大系统性偏高，跨运行比较要连同 K 一起读）；载荷类是线性口径。
"""

import json
from pathlib import Path
from typing import NoReturn

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from biopheno import config as cfg
from SPOT.Analysis import sam_analysis as sam

# —— 输入产物（与 preprocess / modules / landscape 的落盘位置一致；根目录由调用方给）——
_PREPROCESSED_SUBDIR: str = "preprocessed"
_MODULES_SUBDIR: str = "modules"
_ANALYSIS_SUBDIR: str = "analysis"
_X_FILE: str = "X.npy"
_KEEP_FILE: str = "keep_features.json"
_MODULE_LABELS_FILE: str = "modules_labels.csv"
_CLUSTER_FILE: str = "cluster_labels.csv"

# —— 本模块产物 ——
_OUTPUT_FILE: str = "feature_contribution.csv"

# 逐特征表的列序（写盘与打印都用它，别处按列名取）。
_COLUMNS: tuple[str, ...] = (
    "feature",
    "set",
    "scope",
    "module",
    "module_pc1_loading",
    "module_pc1_share",
    "family_pc1_loading",
    "family_pc1_share",
    "cluster_eta2",
)

# SAM 的整数编码 → 可读名（与 SPOT 的 get_SAM_feature_type / SAM_FEATURE_GROUPS 同一套）。
_TYPE_NAMES: tuple[str, ...] = ("shape", "appearance", "motion")
_SCOPE_NAMES: tuple[str, ...] = ("global", "regional", "distribution")

_HINT_STAGE3: str = "请先跑 Stage3（biopheno.preprocess.run_stage3）"
_HINT_STAGE4: str = "请先跑 Stage4（biopheno.modules.run_stage4）"
_HINT_STAGE5: str = "请先跑 Stage5（biopheno.landscape.run_stage5）"


def _fail(message: str) -> NoReturn:
    """抛一句带上下文的中文 ValueError（与各阶段模块同一文案格式）。"""
    raise ValueError(message)


def _eta2(values: np.ndarray, clusters: np.ndarray) -> float:
    """簇间方差占该列总方差的比例（η²）。

    列退化（总方差 0）或只有一个簇时记 NaN——η² 没有定义，不编造 0。
    """
    values = np.asarray(values, dtype=np.float64)
    unique = np.unique(clusters)
    if unique.size < 2:
        return float("nan")
    mean = values.mean()
    total = float(((values - mean) ** 2).sum())
    if total <= 0.0 or not np.isfinite(total):
        return float("nan")
    between = 0.0
    for cluster in unique:
        member = values[clusters == cluster]
        between += member.size * float(member.mean() - mean) ** 2
    return float(between / total)


def _read_inputs(root: Path) -> tuple[np.ndarray, list[str], pd.DataFrame, np.ndarray]:
    """读齐四类输入并做交叉核对，返回 `(X, keep, 模块表, 簇标签)`。"""
    prep_root = root / _PREPROCESSED_SUBDIR
    x_path = prep_root / _X_FILE
    if not x_path.exists():
        _fail(f"找不到 {x_path}：{_HINT_STAGE3}")
    X = np.load(x_path)
    if X.ndim != 2:
        _fail(f"{x_path} 不是二维矩阵（形状 {X.shape}）：逐特征贡献无从算起，{_HINT_STAGE3}")

    keep_path = prep_root / _KEEP_FILE
    if not keep_path.exists():
        _fail(f"找不到 {keep_path}：{_HINT_STAGE3}")
    keep = [str(name) for name in json.loads(keep_path.read_text(encoding="utf-8"))]
    if len(keep) != X.shape[1]:
        _fail(f"{keep_path} 有 {len(keep)} 个名字而 {x_path} 有 {X.shape[1]} 列：两者不是同一次运行的产物")

    labels_path = root / _MODULES_SUBDIR / _MODULE_LABELS_FILE
    if not labels_path.exists():
        _fail(f"找不到 {labels_path}：{_HINT_STAGE4}")
    modules = pd.read_csv(labels_path)
    missing_columns = [name for name in ("feature", "module", "feature_type", "feature_scope") if name not in modules.columns]
    if missing_columns:
        _fail(f"{labels_path} 缺少列 {missing_columns}（现有列 {list(modules.columns)}）：{_HINT_STAGE4}")
    absent = [name for name in keep if name not in set(modules["feature"].astype(str))]
    if absent:
        _fail(
            f"{len(absent)} 个保留特征不在 {labels_path} 里（如 {absent[:5]}）："
            f"Stage4 的模块表没有覆盖 Stage3 的矩阵，{_HINT_STAGE4}"
        )

    cluster_path = root / _ANALYSIS_SUBDIR / _CLUSTER_FILE
    if not cluster_path.exists():
        _fail(f"找不到 {cluster_path}：{_HINT_STAGE5}")
    clusters_frame = pd.read_csv(cluster_path)
    if "cluster" not in clusters_frame.columns:
        _fail(f"{cluster_path} 缺少 cluster 列（现有列 {list(clusters_frame.columns)}）：{_HINT_STAGE5}")
    clusters = clusters_frame["cluster"].to_numpy()
    if len(clusters) != X.shape[0]:
        _fail(
            f"{cluster_path} 有 {len(clusters)} 行而 {x_path} 有 {X.shape[0]} 行："
            f"两者不是同一次运行的产物（行序都应为 Stage2 实例序）"
        )
    return X, keep, modules, clusters


def _module_loadings(
    X: np.ndarray, keep: list[str], modules: pd.DataFrame
) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
    """① 模块内 PC1 载荷：SPOT 原生函数逐模块取 PC1，返回 `{特征: |载荷|}`、`{特征: 份额}`、`{特征: 模块号}`。"""
    position = {name: index for index, name in enumerate(keep)}
    feature_column = modules["feature"].astype(str)
    module_ids = sorted(int(m) for m in modules["module"].unique())
    module_indexes: list[np.ndarray] = []
    module_members: list[list[str]] = []
    for module in module_ids:
        members = [str(f) for f in feature_column[modules["module"] == module] if str(f) in position]
        if not members:
            continue  # 模块的全部特征都没活过 Stage3（如整模块高方差被剔）：没有可算的载荷
        module_indexes.append(np.asarray([position[name] for name in members], dtype=int))
        module_members.append(members)
    _expr, contribs = sam.compute_individual_feature_contributions_in_SAM_modules(
        np.asarray(X, dtype=np.float64), module_indexes, random_state=cfg.RANDOM_STATE
    )
    loading: dict[str, float] = {}
    share: dict[str, float] = {}
    module_of: dict[str, int] = {}
    for module, members, pc1 in zip(module_ids, module_members, contribs):
        weights = np.abs(np.asarray(pc1, dtype=np.float64).ravel())
        if len(weights) != len(members):
            _fail(
                f"SPOT 返回模块 {module} 的 PC1 载荷长度 {len(weights)} 与模块成员数 {len(members)} 不一致："
                "逐特征贡献无法对齐，请检查上游契约"
            )
        mass = float((weights**2).sum())
        for name, weight in zip(members, weights):
            loading[name] = float(weight)
            share[name] = float(weight**2 / mass) if mass > 0.0 else float("nan")
            module_of[name] = int(module)
    return loading, share, module_of


def _family_loadings(X: np.ndarray, keep: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """② 家族内 PC1 载荷：shape / appearance 各做一次 PCA，返回 `{特征: |载荷|}` 与 `{特征: 份额}`。"""
    names = np.asarray(keep, dtype=object)
    feature_type, _feature_scope = sam.get_SAM_feature_type(names)
    loading: dict[str, float] = {}
    share: dict[str, float] = {}
    for code in (0, 1):  # 0=shape、1=appearance；motion 已在 Stage3 整体剔除，不会出现
        columns = np.flatnonzero(feature_type == code)
        if columns.size == 0:
            continue
        pca = PCA(n_components=1, random_state=cfg.RANDOM_STATE).fit(np.asarray(X[:, columns], dtype=np.float64))
        weights = np.abs(np.asarray(pca.components_[0], dtype=np.float64))
        mass = float((weights**2).sum())
        for column, weight in zip(columns, weights):
            loading[keep[column]] = float(weight)
            share[keep[column]] = float(weight**2 / mass) if mass > 0.0 else float("nan")
    return loading, share


def compute_feature_contributions(root: Path) -> pd.DataFrame:
    """读 `output` 树算齐三种口径，返回逐特征贡献表（按 `cluster_eta2` 降序，NaN 排最后）。

    行数 = `keep_features.json` 的特征数（**每个保留特征一行，一个不漏**）。
    """
    X, keep, modules, clusters = _read_inputs(Path(root))
    module_loading, module_share, module_of = _module_loadings(X, keep, modules)
    family_loading, family_share = _family_loadings(X, keep)

    type_of = dict(zip(modules["feature"].astype(str), modules["feature_type"].astype(int)))
    scope_of = dict(zip(modules["feature"].astype(str), modules["feature_scope"].astype(int)))
    rows = []
    for index, name in enumerate(keep):
        rows.append(
            {
                "feature": name,
                "set": _TYPE_NAMES[int(type_of[name])] if name in type_of else "n/a",
                "scope": _SCOPE_NAMES[int(scope_of[name])] if name in scope_of else "n/a",
                "module": module_of.get(name),
                "module_pc1_loading": module_loading.get(name, float("nan")),
                "module_pc1_share": module_share.get(name, float("nan")),
                "family_pc1_loading": family_loading.get(name, float("nan")),
                "family_pc1_share": family_share.get(name, float("nan")),
                "cluster_eta2": _eta2(X[:, index], clusters),
            }
        )
    frame = pd.DataFrame(rows, columns=list(_COLUMNS))
    return frame.sort_values("cluster_eta2", ascending=False, na_position="last").reset_index(drop=True)


def write_feature_contributions(root: Path, outdir: Path | None = None) -> Path:
    """算齐并写 `<root>/analysis/feature_contribution.csv`（utf-8-sig：Excel 直接打开列名不乱码）。"""
    root = Path(root)
    frame = compute_feature_contributions(root)
    target_dir = Path(outdir) if outdir is not None else root / _ANALYSIS_SUBDIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / _OUTPUT_FILE
    frame.to_csv(target, index=False, encoding="utf-8-sig")

    highlighted = [name for name in ("log_area", "log_convex_area", "moment_eccentricity") if name in set(frame["feature"])]
    print(f"逐特征贡献表完成：{len(frame)} 个保留特征 × {_COLUMNS[4:]} → {target}")
    print("按 cluster_eta2 排序的前 10 名：")
    print(frame.head(10).to_string(index=False))
    if highlighted:
        print("专项（--log-area / 簇编号相关）：")
        print(frame.set_index("feature").loc[highlighted].to_string())
    return target
