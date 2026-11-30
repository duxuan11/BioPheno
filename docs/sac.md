# SAC 静态类器官表型

SAC 从显式配对的实例分割标签提取 63 个二维明场特征，包括 Shape 17 维、Appearance 24 维、Configuration 22 维。系统按标签包围盒读取原始分辨率 ROI，并通过实例 ID 关联实验清单。

## 代码组织

- `biopheno/sac/` 负责单实例测量。`extractor.py` 调度三个特征族，`config.py` 管理参数，`feature_registry.py` 定义稳定的列顺序和单位。预处理和质控各有独立模块。
- `sac/operators/` 提供共享的距离变换、LoG、GLCM 和统计运算。`shape/`、`appearance/`、`configuration/` 将算子结果转换为表型特征。
- `biopheno/analysis/` 单独管理矩阵归一化、探索性分析、聚类和按孔、按重复的药物响应分析。两层通过特征矩阵交接。

## 运行

批量运行及按模块分析见 [Agent 接口](agent-interface.md)。单 ROI 调用可以直接传入原始分辨率、同尺寸的二维明场图像和二值实例 Mask。

```python
from biopheno.sac import SACConfig, extract_sac, feature_catalog

settings = SACConfig(pixel_size=0.65, modules=("S", "A", "C"))
values, validity, debug = extract_sac(image_roi, instance_mask, settings, debug=True)
catalog = feature_catalog(settings)
```

## 特征清单

下表中的列名加上对应子模块前缀，例如 `S.size.area`。完整逐列说明和单位由 `feature_catalog()` 提供，随矩阵写入 JSON。

| 子模块 | 维数 | 列名后缀 | 计算 |
|---|---:|---|---|
| S.size | 6 | area, perimeter, equivalent_diameter, major_axis, minor_axis, max_feret_diameter | 前景像素数、Crofton 周长、等面积圆直径、矩椭圆两轴和凸包最大 Feret 直径 |
| S.geometry | 6 | circularity, aspect_ratio, eccentricity, solidity, convexity, rectangular_fill | 4πA/P²、长短轴比、矩椭圆偏心率、面积与凸包面积比、凸包周长与 Mask 周长比、轴对齐矩形填充率 |
| S.contour | 5 | roughness, curvature_mean, curvature_std, defect_count, defect_mean_depth | 等弧长采样后，对比原轮廓和平滑轮廓的相对周长差。用中心差分计算绝对曲率。OpenCV 凸缺陷按深度阈值过滤 |
| A.intensity | 8 | mean, median, std, skewness, kurtosis, entropy, p10, p90 | 前景灰度统计、超额峰度和分箱 Shannon 熵 |
| A.contrast | 3 | p90_p10, local_contrast, gradient_mean | 分位差、局部灰度标准差的均值、Sobel 梯度均值 |
| A.texture | 5 | glcm_contrast, glcm_correlation, glcm_energy, glcm_homogeneity, glcm_dissimilarity | 两个像素都在前景的对称灰度共生矩阵，聚合有效距离与方向 |
| A.granularity | 5 | particle_count, particle_density, mean_scale, scale_std, mean_response | 多尺度 LoG 取绝对响应，联合检测亮暗峰值并抑制邻近峰值。密度的分母为实例面积，尺度为 LoG σ |
| A.heterogeneity | 3 | local_variance, local_entropy_mean, local_entropy_std | 前景圆形窗口的灰度方差均值、局部 Shannon 熵均值和标准差 |
| C.radial | 12 | layer1_mean ～ layer5_mean，各层对应 layer1_std ～ layer5_std，core_rim_difference, slope | 欧氏距离变换除以实例最大距离，从外向内按相对深度等距划五层。计算逐层灰度统计、最内减最外灰度及对层中心的线性斜率 |
| C.luminal | 3 | apparent_count, apparent_area_ratio, apparent_largest_ratio | 相对实例中位灰度的亮暗对比和低局部熵筛选，经形态学开运算和连通域提取，再验证边界梯度与邻域灰度差 |
| C.layered | 3 | rim_inner_difference, rim_gradient, rim_inner_texture_difference | 默认相对深度 ≤0.2 为外层。计算外层减内部的灰度差、外层平均梯度、外层减内部的局部熵差 |
| C.granular | 4 | mean_relative_depth, core_fraction, rim_fraction, mean_nearest_neighbor | 复用 LoG 峰坐标采样相对深度。默认 ≥0.6 为中心、≤0.2 为外层。用 KDTree 查询最近邻 |

## 缺失值与标定

有效搜索没有候选时，数量和面积占比为零。缺少候选、有效窗口或邻居时，相应统计为 NaN。LoG 在某深度带完全没有有效搜索支持时，该带颗粒占比为 NaN。通过 `apparent_lumen=False` 可关闭囊样检测并保留相关列和有效性标记。

整数图默认按数据类型的正值范围归一，浮点图默认范围为 [0,1]。12 位数据保存在 uint16 中时，可配置 `intensity_range=[0,4095]`。超出范围或前景含非有限值时，保留 Shape，光学特征置为 NaN。梯度以归一化灰度每像素表示。GLCM 距离、局部窗口半径和 LoG σ 根据有无像素标定使用 µm 或 px，并离散到原始网格。缺少足够采样的尺度会跳过。

## 限制与扩展

LoG 检测的是颗粒样图像结构。卷积、局部窗口和 Sobel 需有完整前景支撑，较大尺度的颗粒靠近 Mask 边缘时可能无法检测，颗粒密度会受可搜索面积影响。囊样检测是实验性二维图像判据，阈值需在目标采集条件下验证。Z-stack 融合中的 apparent lumen 也可能由反光、遮挡或焦面叠加产生。外层指标描述二维灰度、梯度和纹理差异。低梯度是复核提示，失焦、重叠与融合伪影仍需抽样核查。物理标定使用各向同性像素尺寸，跨设备的灰度和纹理比较仍依赖一致采集条件。

后续可用人工标注评估颗粒与囊样检测的误差，并用同一批样本的不同倍率、焦面和重复采集量化特征稳定性。可在当前特征目录上扩展批次标定和质量阈值。
