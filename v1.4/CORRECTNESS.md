# V1.4 实验报告

独立实验副本：`sgbm-benchmark/v1.4`，由 V1.3 复制建立；本轮没有修改产品工作树或 V1.3。CPU golden、原后端和默认配置保留。主机为 i7-13650HX / RTX 4060 Laptop 8GB，OpenCL C 1.2，Release，CPU 0–11，hover35，816×608，D128、K5、P1=200、P2=800、三路径、左右串行匹配。长测为50帧预热、525帧统计。RTX数据只描述本机，不外推RK3576。

## 验证范围和结果

- GPU六平面与CPU整数golden：多尺寸、cap、随机种子、自然/反向索引逐元素比较通过；`SGBM_FEATURE_DEBUG=1`真实帧比较通过。
- `sgm_correctness` 在共享+C build：101案例、hover35左右共70张图、37,603,084,776整数比较，0 mismatch；包含不同D/minD及不同图像尺寸。原V1.3完整验证也在副本复现。
- `feature_correctness` 与 `custom_sgbm_test`、OpenCL正确性程序保留在Release构建；详细控制台原始输出位于 `results/*correctness*.log`。
- 三路径累计S/BT/Block的验证沿用全元素golden检查，左右交替运行和多帧特征驻留检查已覆盖。
- 35帧hover35双侧最终Q4逐像素、Speckle/LR决策和深度点float位模式与golden一致：A、B、C均通过。不能只看有效点数量。

每个测试结论都限定于此GPU驱动和配置；RK3576仍需完整复跑。Debug回读仅用于校验，不参与正式性能结果。相关日志：`sgm-correctness-reuse.log`、`feature-correctness-reuse.log`、`q4-gpu-features.log`、`q4-workspace-shared-b.log`、`q4-workspace-shared-c.log`。
