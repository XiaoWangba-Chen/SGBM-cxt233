import json, re
from pathlib import Path
root = Path("/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance")
R = json.loads((root / "AI2_V24/AI2_V24_RECOMPUTE_V2.json").read_text())

def f(x, n=3): return "null" if x is None else f"{x:.{n}f}"

def table():
    rows = ["| Campaign | 条件(两腿合并) | 供给/覆盖/产出 | 名义窗口 FPS | 完成窗口 FPS | proc P50/P95/P99 ms | Age P50/P95/P99 ms | 累计CPU等效核数 | 累计CPU ms/产出 |",
            "|---|---|---|---:|---:|---|---|---:|---:|"]
    for camp, legs in R["fixed_rate_abba"].items():
        for leg, s in legs.items():
            a, p = s["age_ms"], s["processing_ms"]
            rows.append(f"| {camp.replace('c08-fixed-abba-','')} | {s['label']} | {s['supplied']}/{s['overwritten']}/{s['produced']} | {f(s['fps_nominal_supply_window'])} | {f(s['fps_completion_window'])} | {f(p['p50'])}/{f(p['p95'])}/{f(p['p99'])} | {f(a['p50'])}/{f(a['p95'])}/{f(a['p99'])} | {f(s['cpu_cores_equiv_cumulative'])} | {f(s['cpu_ms_per_produced_cumulative'],2)} |")
    return "\n".join(rows)

def intel_table():
    rows = ["| Campaign | 条件 | Age P99 全部 | Age P99 仅供给期间起算的输出 | 供给期间最大 | 结束 drain 期间起算输出数 / 其 Age 均值 / 最大 |", "|---|---|---:|---:|---:|---|"]
    for camp, legs in R["fixed_rate_abba"].items():
        if "Intel" not in camp: continue
        for leg, s in legs.items():
            d = s["age_ms_started_in_end_drain"]; b = s["age_ms_started_during_supply"]
            rows.append(f"| {camp.replace('c08-fixed-abba-','')} | {s['label']} | {f(s['age_ms']['p99'],1)} | {f(b['p99'],1)} | {f(b['max'],1)} | {s['outputs_started_in_end_drain']} / {f(d['mean'],1)} / {f(d['max'],1)} |")
    return "\n".join(rows)

BANNER = ("> **V2 修订声明（见 [AI2_V24_CORRECTIONS.md](AI2_V24_CORRECTIONS.md)）**：本文件已按总负责人复审意见修订：workspace 容量去重（P0→P1/P3 净降 20.64%，非 48.8%）、固定频率分位数改为合并原始 outputs.csv、同时给出名义/完成窗口 FPS、固定频率运行**未启用黄金校验**（原 `golden_check_rc=0` 不代表通过）、源码描述订正。旧原始数据与汇总保持不变；旧文件内容见 `experiment-build/v2.4-ai2-results/pre-revision-snapshot-G/files/`。\n\n")

def sub(text, old, new, count_required=False):
    if old not in text:
        print("  MISSING:", old[:60]); return text
    return text.replace(old, new)

def line_sub(text, key, newline):
    out, hit = [], 0
    for l in text.split("\n"):
        if key in l: out.append(newline); hit += 1
        else: out.append(l)
    if not hit: print("  NOLINE:", key[:60])
    return "\n".join(out)

def section_replace(text, start, end, new):
    i = text.find(start); j = text.find(end, i + 1)
    if i < 0 or j < 0: print("  NOSECTION:", start[:40]); return text
    return text[:i] + new + text[j:]

edits = {}
# ---------- ABLATION ----------
t = (root / "AI2_V24_ABLATION.md").read_text()
t = sub(t, "主线程跑左路旧版 Speckle 同时 `FixedWorker` 跑右路 GPU，汇合后跑右路旧版 Speckle", "主线程继续执行右路 GPU，`FixedWorker` 执行左路旧版 Speckle，汇合后主线程跑右路 Speckle")
t = re.sub(r"证明 AI1 `ErrorDrain` 异常守卫与 V2.4 框架在默认关闭开关下\*\*零性能退化\*\*", "本区组未观察到明确回归（差值与腿间漂移同量级；不据此声称严格零性能差异或归因于特定模块）", t)
t = re.sub(r"驱动忙等占比高，`T16` 帧时间变长", "（机制未经证明）`T16` 帧时间变长", t)
t = re.sub(r"而在 Intel NEO OpenCL 上，更多更细的条带同步让线程更多进入内核休眠而非用户态自旋", "而在 Intel NEO OpenCL 上 CPU 核时反而大幅下降；本轮未做驱动内部/带宽剖析，不能据 CPU 核时变化断言具体驱动等待机制或硬件原因", t)
edits["AI2_V24_ABLATION.md"] = t
# ---------- ACCEPTANCE ----------
t = (root / "AI2_V24_ACCEPTANCE.md").read_text()
t = line_sub(t, "单帧 Overlap Worker 异常收敛", "3. **单帧 Overlap 异常收敛（[single_frame_pipeline.hpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance/v1.5/source/single_frame_pipeline.hpp) 的 `run_single_frame_pipeline`）**：左右 GPU 调用均在调用线程（主线程）；左 GPU 返回后将左路 Speckle 提交 `FixedWorker`，主线程执行右 GPU；右 GPU 抛错时先 `worker.wait()` 再重抛，主线程错误优先；成功后才执行右路 Speckle。OpenCL 故障注入仅存在于测试专用可执行文件（`--wrap` 与 `SGBM_AI1_SAFETY_TEST` seam），不在生产 target。")
t = sub(t, "（21/21 匹配）", "（369 条记录全部匹配，AI1 收尾审查复核）")
t = sub(t, "`AI1_V24/results/gpu-final/manifest.json`（51/51 用例通过）", "`AI1_V24/results/gpu-final/results.json`（51 条记录与 metadata 一致且退出码符合预期；含设备枚举与 2 个预期 exit 86，并非 51 个“成功恢复”用例）")
t = sub(t, "`ctest` 4/4 通过（`custom_sgbm_unit`、`speckle_equivalence`、`pipeline_correctness_opt0`、`pipeline_correctness_opt1`）", "`ctest` 每个开关配置 4 个测试通过（`custom_reference_equivalence`、`speckle_equivalence`、`single_frame_pipeline`、`ai1_worker_lifetime`），分别在 `V24_SPECKLE_OPT=0/1` 下运行")
t = line_sub(t, "adapter-lifecycle", "| `adapter-lifecycle` (`ai1_adapter_safety`) | 3 个周期：每周期重建 `UavApplication`/adapter（含配置变化 `minimum_disparity`、半分辨率校准重建），形状不符输入被拒绝；`stop/join` 后再 `start` 被框架明确拒绝。**不是热分辨率切换，也不是 stop 后重新 start 成功** | `0` | `0` (PASS) | `0` (PASS) |")
t = sub(t, "`feature_correctness`（Sobel-X + Census-5×5 特征与梯度核逐像素等价）", "`feature_correctness`（灰度强度 + 3×3 Sobel-X 梯度 BT 区间平面，6 平面与 CPU 逐字节等价）")
t = sub(t, "（共 **24/24 通过**）", "（共 **20/20 通过**）")
t = sub(t, "42+24", "42+20")
edits["AI2_V24_ACCEPTANCE.md"] = t
# ---------- RESOURCE ----------
t = (root / "AI2_V24_RESOURCE_PROFILE.md").read_text()
t = line_sub(t, "- `P0`：`CustomSgbm` 内部工作区", "- `P0`：`workspace_bytes_` = `7,210,496 B`（`6.876 MiB`），**已包含**内部 int32 标签 Speckle（`speckle_workspace_bytes = 3,969,024 B` 是其子项，不再相加）；覆盖容量 **`6.876 MiB`**。")
t = line_sub(t, "- `P1`：`uint8` visited", "- `P1`：`workspace_bytes_ = 5,722,112 B`（`5.457 MiB`），其中 Speckle 子项 `2,480,640 B` 已包含；覆盖容量 **`5.457 MiB`**。")
t = line_sub(t, "- `P3`：因启用 `defer_speckle=true`", "- `P3`：`defer_speckle` 使 matcher 内部不分配 Speckle（`3,241,472 B` = `3.091 MiB`），Adapter 另持外部 `post_workspace`（`2,480,640 B` = `2.366 MiB`）；覆盖容量 **`5,722,112 B` = `5.457 MiB`**。**P0→P1/P3 净降 `1,488,384 B`（`1.419 MiB`，`20.64%`）**；P1 与 P3 覆盖容量相同。此前 `10.66→7.82→5.46 MiB`、`-48.8%` 重复计入了内部 Speckle，**已作废**。这些是 vector capacity 计数，不是驻留 RSS，也不含图像、remap、Q4/LR/Depth 输出、debug、线程栈、分配器与 OpenCL 运行时。")
t = line_sub(t, "未细分匿名页残差", "| **匿名 RSS 减已知容量参考值（估计，非精确归属）** | 见下 | 见下 | 见下 | 见下 | 已知容量已按 P0 去重（P0=7,210,496 B；P1/P3=5,722,112 B 覆盖），差额含未计入对象与运行时，估计边界明确 |")
t = sub(t, "SGBM CPU 工作区 (MiB) | Speckle CPU 工作区 (MiB)", "matcher 容量 B 换算 MiB（含串行内部 Speckle） | Speckle 子项（串行已含 / overlap 外部另加）")
t = line_sub(t, "已知业务缓冲区小计", "| **已知容量参考小计（预加载 + remap + 去重后覆盖 workspace）** | P0: 33,915+7,752+7,041.5 = 48,708.5；P1/P3: 33,915+7,752+5,588 = 47,255 | 同 P3 | 同 P3 | OpenCV: 41,667（无 workspace 计数） | 容量参考，非驻留 |")
t = re.sub(r"\*\*零驻留内存增长\*\*", "数秒快照内未见明显变化（不足以证明长期无增长或不存在泄漏；本轮无长时间采样）", t)
t = re.sub(r"证明长稳态运行", "表明在该短窗口内", t)
t = line_sub(t, "`J8 / T32 / R1 / WG16`（主验收档）", "| **`J8 / T32 / R1 / WG16`（主验收档）** | 32 | 1 | 1 | 11 | -1 | `0`（省去全图 BT scratch） | **156**（原始 CSV：左 80 + 右 76） | `20,816,844 B` (**19.852 MiB**) |")
t = line_sub(t, "`J8 / T16 / R1 / WG16`", "| `J8 / T16 / R1 / WG16` | 16 | 1 | 1 | 11 | -1 | `0` | **308**（原始 CSV：左 156 + 右 152） | `15,172,556 B` (**14.470 MiB**) |")
t = line_sub(t, "`J5 / T32 / R1 / WG16`（Intel", "| `J5 / T32 / R1 / WG16`（Intel 低核时档） | 32 | 1 | 2 | 12 | -2 | **`1`**（守护强制保留） | **194**（左 99 + 右 95） | `23,991,756 B` (**22.880 MiB**) |")
t = line_sub(t, "`J8 / T64 / R1 / WG16`（RTX", "| `J8 / T64 / R1 / WG16`（RTX 低延迟档） | 64 | 1 | 1 | 11 | -1 | `0` | **84**（左 44 + 右 40） | `32,105,420 B` (**30.618 MiB**) |")
t = re.sub(r"`FixedWorker` 仅新增 1 个 `8 MiB` 虚存栈，\*\*实测驻留仅 `\+12 KiB`\*\*！", "增加的线程栈驻留在采样中仅约十几 KiB（采样值，非因果结论）", t)
edits["AI2_V24_RESOURCE_PROFILE.md"] = t
# ---------- FIXED_RATE ----------
t = (root / "AI2_V24_FIXED_RATE.md").read_text()
t = sub(t, "`golden_check_rc = 0`、", "（固定频率运行未传 `--verify-golden-dir`：黄金校验 **not_run**，原 `golden_check_rc=0` 仅为默认值，不代表已通过；正确性见 `AI2_V24_ASYNC_CORRECTNESS.json`）")
new4 = ("## 4. 有区分度档位配对 ABBA 复测（`c08`，V2 重算）\n\n"
        "**方法**：合并两腿的原始 `outputs.csv`（仅 measured 阶段输入产生的输出）后直接计算分位数，**不平均单腿分位数**。FPS：*名义窗口* = 产出 / (measured_inputs/供给 FPS)；*完成窗口* = 产出 / (p3→p5 墙钟，含 end-drain)。满额供给时完成窗口 FPS 略高于供给 FPS 仅因分母含 drain 之前/之后窗口定义，**不表示超额产能**。CPU 等效核数 = Σ(CPU ms)/1000 ÷ Σ(完成窗口 s)；每产出 CPU = ΣCPU ÷ Σ产出（累计分子/分母）。\n"
        "**限制**：供给阶段暖机输入可能在测量窗口起点后才完成（跨界），CPU 增量含此尾部与 end-drain；输出按其输入所属阶段归属。\n\n" + table() + "\n\n"
        "**Intel Age 长尾离线分析（原始事件，非相位推测）**：以 `est_proc_start_ns > 供给结束快照` 判定“在 end-drain 期间才开始处理”的输出。\n\n" + intel_table() + "\n\n"
        "结论：Intel 10 FPS 下供给期间起算输出的 Age 最大约 557–563 ms，而 P99 达 700+ ms 的区块主要由最后 1 个在供给结束后才开始处理的输出（每腿 1–2 个，queue_wait 约 300–400 ms，因最后入槽帧无后续帧替换、需等在途帧完成）造成。即长尾与结束 drain 的边界效应相关；样本量小（每腿约 20 个输出），不作更强归因。\n\n")
t = section_replace(t, "## 4. 有区分度档位配对 ABBA 复测", "## 5. ", new4)
t = line_sub(t, "> 注：在 `Intel 10 FPS` 下", "")
edits["AI2_V24_FIXED_RATE.md"] = t
# ---------- OPENCV ----------
t = (root / "AI2_V24_OPENCV_COMPARISON.md").read_text()
new32 = "### 3.2 固定 `20 FPS` 异步节拍供给配对（`c08-fixed-abba-RTX-20fps-OpenCV-vs-P3`，V2 重算：合并 outputs.csv）\n\n" + "\n".join(l for l in table().split("\n")[:2]) + "\n" + "\n".join(l for l in table().split("\n") if "RTX-20fps-OpenCV-vs-P3" in l) + "\n\nOpenCV 4T 合并 Age P99 = **73.757 ms**，RTX P3 = **34.580 ms**；OpenCV 有 1 次 pending 覆盖（319/320 产出）。CPU 等效核数/每产出 CPU 为累计分子/分母。\n\n"
t = section_replace(t, "### 3.2 固定", "---\n\n## 4.", new32)
t = sub(t, "而桌面 CPU 极强而亮机核显极弱", "而桌面 CPU 较强而该核显吞吐有限")
edits["AI2_V24_OPENCV_COMPARISON.md"] = t
# ---------- READINESS ----------
t = (root / "AI2_V24_RK3576_READINESS.md").read_text()
t = sub(t, "`1104.24 ms`", "`1106.190 ms`（V24_RK3576_BASELINE.md，无绑核 50+525）")
t = line_sub(t, "在 x86 P-core 上，单侧 Speckle 耗时约", "   - 桌面 x86 单侧 Speckle 约 6.3 ms（P0）/ 5.0 ms（P1）；RK3576 上的耗时**未测量，不做任何毫秒预测**。")
t = line_sub(t, "这意味着 **`P1`", "   - Overlap 的板端收益取决于板上左路 Speckle 与右路 GPU 的实际重叠及内存竞争，必须板测。")
t = line_sub(t, "完全契合 RK3576 嵌入式内存预算", "   - 容量参考：P3 的 matcher+外部 Speckle 覆盖容量 5.457 MiB（vector capacity，非 RSS），remap 表约 7.57 MiB，Device Buffer J8/T32 为 19.852 MiB（T16 为 14.470 MiB）。是否满足 RK3576 内存预算**没有预算依据，未判断**，需用户给定预算与板端实测。")
t = line_sub(t, "RK3576 Arm Mali Bifrost/Valhall OpenCL", "   - 板端 OpenCL 驱动的等待/CPU 行为**未知**；桌面 CPU 核时变化不能证明具体驱动忙等或带宽原因。历史 V2.0 预览 GPU 路径 CPU 核时 71.147 ms/帧（70 帧预览，源码/二进制映射待重建证明）。`J8`/`J5`/`T16` 的取舍需板测。")
t = line_sub(t, "RTX（NVIDIA 驱动忙等为主）", "   - 桌面 RTX 单帧 CPU 核时约 42.0 ms，`T16` 帧时间变长且 CPU 核时 +13.0 ms；")
t = line_sub(t, "桌面 Intel UHD（NEO 驱动混合轮询/休眠）", "   - 桌面 Intel UHD 单帧 CPU 核时约 200.4 ms；`J5` 降 28.6 ms（-14.5%），`T16` 降 76.6 ms（-38.4%）。原因未剖析，不据此断言驱动机制。")
t = line_sub(t, "| 基线 1 |", "| 基线 1 | `V2.4 P0`（对照 `V2.3 3035646`） | `J8 / T32 / R1 / WG16`, `Speckle0, Overlap0` | matcher 容量 `6.876 MiB`（含内部 Speckle） | `19.85 MiB` | 板端首次测量 V2.3/V2.4 流式架构 |")
t = line_sub(t, "| **主候选 1** |", "| **主候选 1** | **`V2.4 P1`** | `J8 / T32 / R1 / WG16`, `Speckle1, Overlap0` | `5.457 MiB`（含内部 Speckle，较 P0 -1.419 MiB / -20.64%） | `19.85 MiB` | 不新增线程；板端收益未知，需实测 |")
t = line_sub(t, "| **主候选 2** |", "| **主候选 2** | **`V2.4 P3`** | `J8 / T32 / R1 / WG16`, `Speckle1, Overlap1` | `5.457 MiB`（3.091 内部 + 2.366 外部；与 P1 相同） | `19.85 MiB` | 桌面上延迟与 CPU 核时均改善；板端未知 |")
t = line_sub(t, "| 按需补充 A |", "| 按需补充 A | `V2.4 P3 + J5` | `J5 (fmode=2, mode_v=12, wta=-2) / T32 / R1` | `5.457 MiB` | `22.88 MiB` | 仅当板端 `J8` 表现异常时对比（`bt_scratch_` 守护已验证） |")
t = line_sub(t, "| 按需补充 B |", "| 按需补充 B | `V2.4 P3 + T16` | `J8 / T16 / R1 / WG16`, `Speckle1, Overlap1` | `5.457 MiB` | **`14.47 MiB`** | 内存紧张时对比（桌面上 RTX 延迟 +13 ms） |")
t = sub(t, "不能线性外推至", "不能外推至")
edits["AI2_V24_RK3576_READINESS.md"] = t
# ---------- HANDOFF ----------
t = (root / "AI2_V24_HANDOFF.md").read_text()
t = sub(t, "42+24 项", "42+20 项")
t = sub(t, "（24/24）", "（20/20）")
t = re.sub(r"进程内 SGBM\+Speckle CPU 工作区从 `10.66 MiB` 减半至 \*\*`5.46 MiB`（`-48.8%`）\*\*", "进程内 matcher 覆盖容量（含 Speckle，去重）从 `6.876 MiB` 降至 **`5.457 MiB`（`-20.64%`）**", t)
t = re.sub(r"-2.84 MiB` CPU 工作区", "-1.419 MiB` 覆盖容量（20.64%）", t)
t = sub(t, "`-3.02 ms` CPU 核时与 `-1.419 MiB`", "`-3.02 ms` CPU 核时与 `-1.419 MiB`")
edits["AI2_V24_HANDOFF.md"] = t

for name, t in edits.items():
    if not t.startswith("> **V2 修订声明"):
        t = BANNER + t
    (root / name).write_text(t)
    print("patched", name)
