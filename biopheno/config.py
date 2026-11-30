"""复现用的全部固定参数。

这里只放"论文写死"或"数据事实"决定的常量，不放运行时状态；每个常量上方注释写明它是什么、
以及出自论文/参考脚本的哪一处。所有随机性统一用 RANDOM_STATE。
"""

from pathlib import Path

# 已分割类器官数据的根目录（不是本仓库的 data/）：其下 day0/、day3/、day5/ 各有 A1/A2/A3 三个视野，
# 原图为 <day>/<FOV>_多聚焦融合.png，标签图为 <day>/Output/<FOV>_多聚焦融合.tif（Spec §2）。
# 这是**旧约定**：只在没有从命令行给 --images/--masks（见 inputs.py）时使用。
DATA_ROOT: Path = Path("D:/Datasets/test")

# 命令行显式给的输入目录（inputs.configure() 写入；None 表示走上面的旧约定）。
# 一旦设置，原图/掩码一律按 INPUT_FILES 里的配对路径读，不再拼 DATA_ROOT 的模板。
IMAGE_DIR: Path | None = None
MASK_DIR: Path | None = None

# 输入清单：(day, fov) → (原图路径, 掩码路径)。空 dict = 没有命令行输入，走旧约定。
# 用 dict 而不是列表：下游只需要按 (day, fov) 取路径，重复键本身就该在发现阶段报错。
INPUT_FILES: dict[tuple[str, str], tuple[Path, Path]] = {}

# 一天算多少小时：从文件名里的天数推出 TIME_HOURS（day3 → 72h）。真实时间间隔不均也照此换算。
HOURS_PER_DAY: float = 24.0

# 所有产物（实例目录、特征表、嵌入坐标、图表、报告）都落在这里；.gitignore 已忽略 output/。
OUTPUT_ROOT: Path = Path(__file__).resolve().parents[1] / "output"

# 真实天数 → 连续帧号。SPOT 的 construct_obj_traj_from_uniq_obj_ids 用标量 d_Frame 判连续性，
# 真实天数 0/3/5 的差是 3 和 2，无法用单一 d_Frame 表达，必须换成 0/1/2（Spec §6-Stage1-6）。
# 这是旧约定的默认值；用 --images/--masks 时由 inputs.configure() 按文件名里的天数重写。
DAYS: dict[str, int] = {"day0": 0, "day3": 1, "day5": 2}

# 三个视野名，与文件名前缀 A1/A2/A3 一致（同样会被 inputs.configure() 重写）。
FOVS: tuple[str, ...] = ("A1", "A2", "A3")

# 时间轴（小时）：0 天 = 0h、3 天 = 72h、5 天 = 120h。出时间图时用它而不是帧号。
TIME_HOURS: dict[str, float] = {"day0": 0.0, "day3": 72.0, "day5": 120.0}

# 每个像素的物理边长（µm/px）。这份数据没有标尺信息，取 1.0 表示所有面积/长度按像素计。
PIXEL_RES: float = 1.0

# 轮廓等弧长重采样后的点数，对应论文 Stage1 的边界采样口径。
N_CONTOUR_POINTS: int = 100

# 裁剪代表图时 bbox 向外扩的像素数，保证实例周围留一点背景。
PATCH_PAD_PX: int = 5

# SIFT 输入小图尺寸 (h, w)：与论文 Stage3 代表图/描述子所用 64×64 一致。
PATCH_SIZE: tuple[int, int] = (64, 64)

# 面积小于该值的实例只打 is_small 标记、不删除（day0 有 39–42% 实例 < 500 px²，删了会改写
# "实例数随时间增长"的叙述，Spec §6-Stage1-4）。
SMALL_AREA_FLAG_PX: int = 200

# 掩码与原图尺寸不一致时，±该像素范围内搜索平移做兜底对齐（Spec §6-Stage1-1）。
ALIGN_MAX_SHIFT_PX: int = 8

# Legacy adapter worker settings. The manifest API takes explicit arguments.
N_JOBS: int = -1
PARALLEL_JOBS: int = 1
