# 鱼眼适配的编译与调用

从仓库根目录运行。需要 C++17、CMake≥3.16、Eigen≥3.4、OpenCV（core/imgproc/imgcodecs/calib3d）、OpenCL 开发库、yaml-cpp。CPU 路线也需要链接 OpenCL，但无需可用 GPU；本入口不需要 ROS 或 uNav SDK。

```bash
cmake -S fisheye/custom_sgbm_kb -B /tmp/sgbm-fisheye-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/sgbm-fisheye-build -j2
ctest --test-dir /tmp/sgbm-fisheye-build --output-on-failure
```

`custom_sgbm_kb` 是可调用的库，API 见 [custom_sgbm_kb.hpp](custom_sgbm_kb/custom_sgbm_kb.hpp)。调用 `CustomSgbmKb::compute(left, right, left_mask, right_mask)`；输入为同步的 Gray8 双目原图，输出包含米制射线距离与有效标记。同一对象不可并发调用。距离不是针孔光轴 Z，也不能当成针孔视差交给旧接口。

## 单对图像

准备自己的同步图像与真实镜头标定，将下列内容保存为 `job.yaml` 并替换路径。输入必须与标定尺寸一致，标定需明确 `camera0/camera1` 的 `model: KannalaBrandt`、内参、四个畸变系数及真实外参；也兼容原离线工具的 `sensors` 快照格式。不要拿其他镜头的标定直接使用。16 位图像必须由调用方明确转换，本实验 TUM-VI 数据采用右移 8 位。

```yaml
calibration: /absolute/path/calibration_snapshot_kb4_960x540.yaml
left: /absolute/path/cam0-gray8.png
right: /absolute/path/cam1-gray8.png
# mask_left: /absolute/path/cam0-valid.png
# mask_right: /absolute/path/cam1-valid.png
adapter:
  kernel: auto
  focal_px: 64
  max_slope: 14
  disparities: 256
  min_range_m: 0.4
  max_range_m: 4.5
  min_angle_deg: 1
  lr_original_px: 1.5
  interpolation_spread_px: 2
  min_texture_std: 4
  block_size: 5
  p1: 200
  p2: 800
  uniqueness: 10
  speckle_size: 100
  speckle_range: 2
```

```bash
/tmp/sgbm-fisheye-build/custom_sgbm_kb_run job.yaml /new/output/directory
```

输出目录必须不存在。输出包括左右距离 TIFF、有效图、左右检查误差、柱面中间图、原左相机坐标系的灰度点云 `c0-gray.pcd` 和参数/计时摘要。不可靠距离为 NaN，不提供虚构的连续置信度。单对输出没有世界位姿，不能直接叠加成地图。

`auto` 自动选择 CPU 指令实现；显式 GPU 使用 `kernel: gpu_stream`，并可通过 `SGBM_CL_DEVICE` 选择实际设备，无可用设备时明确失败。OpenCV 对照后端可在 C++ API 中用 `KbCylinderOptions::backend = KbSgbmBackend::OpenCv` 选择；单对 CLI 只选择自研后端。

C++ API 处理缩放后的图像时，需显式设置 `original_scale_x/y` 为“当前输入尺寸/原始录制尺寸”；1920×1080 缩到 960×540 时为 0.5，1.5 原始像素的左右门相当于当前 0.75 像素。单对 CLI 没有此缩放参数，默认把输入图当作原始尺寸；不能直接用它宣称复现了上述半分辨率录像对照。

## 已有位姿的 A/B 批处理

```bash
/tmp/sgbm-fisheye-build/custom_sgbm_ab_stitch manifest.yaml /new/results /new/scratch
```

这不是自动定位命令。manifest 包含 `calibration`、`kernel`、`world_frame` 和 `frames`；每帧须提供连续 `index`、递增 `timestamp_ns`、`left/right` 路径、16 元素行优先 `camera_to_world` 和 `pose_source`。位姿必须由调用方另行提供并记录来源。A 为 110° 虚拟针孔自研匹配，B 为柱面自研匹配；全量完成后才生成完成摘要。

依赖 ACE27-UAV 地图模块的 `route_b_dataset` 未移入本仓；362 帧统计是历史实验摘要，本入口不声称可独立复现该地图实验。

## 几何与限制

柱面坐标采用 `u=cx+f*X/hypot(Y,Z)`、`v=cy+f*atan2(Y,Z)`，视差 `d=f*B/hypot(Y,Z)`。先恢复距基线轴的垂距，再恢复沿原鱼眼射线的距离；支持非平行外参及负 Z 方向。

默认 `max_slope=14` 会排除基线正反方向约 4.09° 的锥体，此外还受镜头重叠、完整采样窗口、纹理、有限视差、量程、夹角和左右检查限制。原 V2.4 核心没有新增逐候选掩码或跨无效区路径隔断，后置过滤不能证明黑边和遮挡影响已全部消除。原图多个输出像素可能共享一次柱面匹配，不能称为独立观测。

## 历史结果的范围

`results/` 是 2026-12-07～08 实验的摘要副本，来源与 SHA256 见 [IMPORT.json](IMPORT.json)。统计来自现有文件；本次导入没有重新计算整段深度或重新认证精度。原始实验目录位于工作区 `ACE27-UAV/evidence/`，分别为：

- `custom-sgbm-kb-adapter-20261207`：16 对固定样本及纯灰反例。
- `full-bag-custom-sgbm-ab-20261207`：436 对完整处理，动捕/PnP 辅助拼接。
- `route-b-opencv-v24-20261208`：362 帧同一柱面流程的双核心对照。

测试通过表示这些代码检查通过，不能替代真实距离、外围标定、遮挡和板端实时性的验收。

## 本次分支导入验证（2026-12-11）

在本机 GCC 11.4 / OpenCV 4.5.4 的 Release 构建中，独立配置与全部目标编译成功，CTest 2/2 通过（适配器几何/匹配测试、原 V2.4 回归测试）。复制的源码与历史摘要 SHA256 核对一致；仅 CMake 为仓库内独立构建调整。原 `v1.5/source/` 未改动。本次未重跑 16/436/362 帧历史实验，也未运行板端或完整 Sanitizer 验证。
