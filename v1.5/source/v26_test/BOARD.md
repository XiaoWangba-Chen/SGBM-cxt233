# 待单独启动的 RK3576 离线短测

本轮未启动。仅在以后明确授权后，于隔离板端工作目录运行。脚本不传输、不连接设备。使用 Python 3、numpy 和同一份 Release 构建，沿用 J8 P3 和 C0.env，不调整频率或部署。准备好 vendor、calibration.hpp、v1.5/source、SDK 与 OpenCL 开发库。工作根目录执行以下命令，SDK 指向 uav_navConfig.cmake 所在目录。若系统未自动找到 OpenCL，在 build.sh 的 CMake 配置命令加本机 OpenCL_INCLUDE_DIR 和 OpenCL_LIBRARY。

```bash
cp v1.5/source/v26_test/{build.sh,audit_build.py,board.py,board.example.json} .
bash build.sh "$SDK"
python3 audit_build.py
python3 board.py screen --execute-on-board --config board.example.json
# 仅在 freeze.json 中有唯一候选且新数据就绪后另行执行
python3 board.py holdout --execute-on-board --config board.example.json
```

- 先按实际目录修改示例配置，用全新 out。historical-pairs.csv 为 R/pairs.csv，含旧 review。screen 和 fresh 各有 left、right、pairs.txt、按同序筛出的 pairs.csv（name、left_sha256、right_sha256）与独立 gold.json。旧 screen 可用 R/board-vyvCg7bw/screen.json 的副本。新黄金需独立标量实现，按原 gold.py 格式生成每帧 L/R 小端 i16、lr u8、counts 小端七项 u64、xyz 有序小端 f32 哈希，禁止用候选生成。优先独立新序列。仅同段未用于选型的帧时，把 provenance 预先改为 correlated-unused，报告相关性，哈希排重不能证明序列独立。无新数据或无独立黄金只报告筛选。
- 先冻结脚本、配置、二进制、内核与筛选规则。2 帧预热，其余全测，建议筛选 5 帧、复核 10 帧。C0、OpenCV 2T、A、A2 顺序，GPU 4T，核对真实 Mali、分派和工作组上限，包括 gather 256、补算 16。A 平均最终等待低于可配置的 2 ms 时跳过所有 A3 组。其余按 optional 顺序，预算不足或失败保留记录。OpenCV 只作速度对照。
- 独立 seconds.jsonl 计入预热、失败、审计和解析。总计 300 秒，筛选最多 180 秒。启动前按 estimates 的组名-speed 或组名-audit 估时，未知项用阶段估计，剩余不足就跳过，子进程限时取估计 1.5 倍与剩余减 2 秒的较小者。启动结果缺失时停止。编译另计。筛选仅接纳与独立黄金和同板 C0 审计一致、相对 C0 至少快 5% 的自研组，按平均等待、CPU、名称取唯一最小者。freeze.json 生成后才载入新数据。复核仅跑 C0、候选、OpenCV，沿用 5% 和逐位一致要求，失败不围绕该批调参。
- 均值分别判 750 ms 且 150 CPU ms、500 ms 且 250 CPU ms。黄金一致性、实测深度精度各自报告，后者需独立距离真值。未完成的组和无数据项记未验证。
