# Channel 设计说明（编译期数据通道契约）

本文记录 `framework/channel` 的设计意图、当前状态与最终期望形态。核心定位一句话：

> Channel 是启动组装阶段使用的**编译期契约**，不是运行期 Topic Registry。

它把每条数据链的“数据类型、容器类型、存储语义、访问语义”固定成 C++ 类型，让连接关系在编译期确定；运行期模块之间直接持有强类型容器引用，不存在字符串查找、类型擦除或中间转发层。

---

## 1. 当前状态（截至 2026-09-12）

按 `v011-Plan.md` 的阶段划分，以下内容**已经实现**：

- `channel.hpp`：`ChannelId`、`ChannelStorage`、`ChannelAccess` 枚举，以及 5 个标准数据 Channel
  和 1 个 Provider 所有的地图只读 Channel；
- `stores.hpp`：领域 Store 别名（`ImuBuffer`、`StateStore`、`TrajectoryRequestMailbox`、`CurrentTrajectory`、`FlightSetpointStore`），同时保留 `uav_nav` 兼容入口；
- `uav/events.hpp`：领域事件类型 `NewImu`、`TrajectoryRequestAvailable` 与核心 `EventKey` 的转换；
- `component/`：`Component`、`ComponentDescriptor`、`ComponentContext` 和 `TaskRegistrar`；
- `port/`：`ReadPort<Channel>`、`WritePort<Channel>` 和启动期 `PortBindingTable`；
- `tests/framework_contract_test.cpp` 与 `tests/component_contract_test.cpp`：分别验证 Channel 契约和组件连接契约。

**仍未实现**（后续阶段）：

- 动态插件、运行期组件发现、跨进程通信和中间件适配。

因此当前 Channel 的实际角色是“编译期元数据表 + 类型契约”，而 Component/Port 只在启动期提供连接和任务注册契约。`SystemData` 由 `UavApplication` 在启动期注册五个标准 Container；
地图 Provider 则由 Assembly 直接向 `PortBindingTable` 注册只读 `MapReadView`，不把地图内部实现
交给 `SystemData`。Fake 用户层已经在独立 Consumer 中通过 Assembly 使用这些 Port；安装导出
和外部 Consumer 已验收，动态扩展仍属于后续阶段。

---

## 2. 标准数据 Channel 与地图只读 Channel

| Channel | value_type | container_type | storage | access | Owner / Reader |
| --- | --- | --- | --- | --- | --- |
| `Imu` | `ImuSample` | `ImuBuffer`（RingBuffer） | `History` | 单写多读 | FakeImuSource → Estimator |
| `State` | `State` | `StateStore`（LatestValue） | `LatestValue` | 单写多读 | Estimator → Planner 等 |
| `TrajectoryRequest` | `TrajectoryRequest` | `TrajectoryRequestMailbox` | `LatestRequest` | 最新请求赢 | 外部入口 → Planner |
| `Trajectory` | `Trajectory` | `CurrentTrajectory`（CurrentObject） | `CurrentObject` | 单写多读 | Planner → FlightOutput |
| `FlightSetpoint` | `FlightSetpoint` | `FlightSetpointStore` | `LatestValue` | 单写单读 | FlightOutput → Sink |
| `NavigationMap` | `MapQueryResult` | `MapReadView` | `ReadView` | 只读多读者 | Map Provider → Planner、Rerun |

每条通道的 `storage` 和 `access` 不是装饰，而是**连接验证的输入**：例如 `TrajectoryRequest` 只能被当作“最新请求”消费，不能按历史区间读取；`State` 只允许一个 Writer。

前五条是 `SystemData` 自动声明的标准数据 Channel。`NavigationMap` 不是 Store：Provider 拥有
其内部地图和 `MapReadView` 生命周期，Assembly 在 `UavApplication::configure()` 前注册该视图，
多个 `MapReadPort` 只读绑定。查询统一使用 ENU 米制位置，并保持
`Available + Unknown` 与 `Unavailable` 可区分。

---

## 3. 设计意图

### 3.1 为什么是编译期契约，而不是运行期 Topic Registry

对比 ROS 2 / DDS 的运行期 topic：

| 方面 | 运行期 topic registry | Channel（本设计） |
| --- | --- | --- |
| 通道身份 | 运行期字符串 | 编译期类型（`Channel<ChannelId::State>`） |
| 匹配时机 | 运行期发现/匹配 | 编译期类型检查 |
| 类型 | 序列化/反序列化，动态 | 静态强类型 |
| 每帧查找 | 查表或缓存 | 零查找，直接引用 |
| 错误发现 | 运行期（可能静默） | 编译期或启动期确定性失败 |

采用编译期契约的原因：

1. **保留容器生命周期语义**：History、Latest、Mailbox、CurrentObject 各有不同语义，统一压成“消息”会丢信息；
2. **运行路径零开销**：连接成功后组件持有直接容器引用，没有转发层；
3. **错误前移**：类型不匹配在编译期暴露，连接缺失/重复 Writer 在启动期暴露；
4. **符合项目约束**：不引入 ROS 2、DDS、uORB、通用 Topic Bus、动态插件或 IPC。

### 3.2 组装路径与运行路径分离

```text
启动阶段（低频，只执行一次）：
UavApplication
  ├── 建立 Clock、SystemData、Scheduler
  ├── 执行 Subsystem Assembly
  ├── 注册 Component 与 Task
  ├── 解析强类型 Port
  └── 验证连接后启动固定 Worker

运行阶段（高频，每帧）：
EventKey → Scheduler → Component Task
                           ↓
                  direct ReadPort / WritePort
                           ↓
                       Container
```

`UavApplication`、`SystemData`、Assembly 只解决“入口膨胀和依赖校验”，**不进入高频数据路径**。

### 3.3 不变式

- 事件只携带唤醒元信息，业务数据由组件运行后主动读取；
- 一份数据有明确 Owner；Port 不拥有数据，只表达读写能力；
- 数据生命周期仍由核心 Container 承担；
- 线程属于 Runtime，组件不得自行创建常驻线程；
- 运行期不得按字符串查找 Channel，不得增加业务数据转发层。

---

## 4. 前后期望代码对比

### 4.1 历史阶段 3（主链尚未迁移前）

```cpp
int main() {
    SteadyClock clock;

    // ① 手工创建 5 个容器
    ImuBuffer imu_buffer;
    StateStore state_store;
    TrajectoryRequestMailbox request_mailbox;
    CurrentTrajectory current_trajectory;

    // ② 手工接线：构造函数直接接收容器引用
    FakeImuSource fake_imu{1, clock, imu_buffer, imu_config};
    FakeEstimator estimator{2, clock, imu_buffer, state_store};
    FakeTrajectoryGenerator generator{3, clock, state_store,
                                      request_mailbox, current_trajectory, cfg};
    FlightOutput flight_output{4, clock, current_trajectory, sink};

    // ③ 手工注册 4 个任务（lambda 包住模块调用）
    Scheduler scheduler{clock};
    scheduler.register_task(imu_task, [&](const TaskContext&) {
        auto result = fake_imu.produce();
        if (result.event) scheduler.notify(*result.event);
    });
    scheduler.register_task(estimator_task, [&](const TaskContext&) {
        estimator.run();
    });
    // ...

    scheduler.start();
}
```

问题：`main` 承担了全部组装职责——容器类型、模块依赖、任务触发方式都硬编码在入口里；模块与容器通过构造函数参数“碰头”，接错容器只能运行期暴露。

### 4.2 当前（阶段 4/6，外部 Consumer 的 Application/Assembly 形态）

当前 Consumer 的启动入口已经缩减为 Application、用户层 Assembly 和生命周期调用：

```cpp
int main() {
    framework::UavApplication application;
    auto fake = user::assemble_fake_navigation(application);

    application.configure();
    application.start();
    // main 只提交外部请求、观察 Trace 并处理退出。
    application.stop();
}
```

`assemble_fake_navigation()` 内部调用 `app.add<Component>()`，`UavApplication::configure()` 再统一完成 SystemData 注册、Port 绑定和 TaskRegistrar 注册。上述结构已在独立 Consumer 的 Demo 和 Application 测试中运行；Consumer 只链接安装后的 `uav_nav::framework`，Fake 模块不再属于主仓库目标。

### 4.3 更简化的 Application API（未来候选，接口以实施时设计为准）

组件内部改用 Port 声明读写能力：

```cpp
// 契约层重写后的 FakeEstimator（示意）
class FakeEstimator final : public Component {
public:
    // 编译期声明：我读 IMU 通道、写 State 通道
    ReadPort<ImuChannel> imu_in;
    WritePort<StateChannel> state_out;

    bool register_tasks(TaskRegistrar &tasks) override {
        const auto result = tasks.event(
            1, "on_imu", PriorityClass::Realtime, to_event_key(EventType::NewImu),
            [this](const TaskContext &) {
            const auto samples = imu_in.read_after(last_sequence_);
            if (samples.empty()) return;

            State state = integrate(samples);          // 业务逻辑不变
            state_out.publish(state, clock().now());   // 通过 Port 写
            last_sequence_ = samples.back().sequence;
        });
        return result && tasks.finalize();
    }
};
```

`main` / Assembly 只负责声明、连接、启动：

```cpp
int main() {
    UavApplication app;   // 内部建立 Clock、SystemData、Scheduler

    // ① 按 Channel 类型声明容器（SystemData 拥有）
    app.declare<ImuChannel>();
    app.declare<StateChannel>();
    app.declare<TrajectoryRequestChannel>();
    app.declare<TrajectoryChannel>();
    app.declare<FlightSetpointChannel>();

    // ② 静态注册组件
    app.add<FakeImuSource>(FakeImuConfig{...});
    app.add<FakeEstimator>();
    app.add<FakeTrajectoryGenerator>(...);
    app.add<FlightOutput>(...);
    app.add<FlightSetpointSink>(...);

    // ③ 连接：Channel 是连接键，编译期/启动期验证
    app.connect<ImuChannel>(FakeImuSource{}, FakeEstimator{});
    app.connect<StateChannel>(FakeEstimator{}, FakeTrajectoryGenerator{});
    app.connect<TrajectoryRequestChannel>(app.external(), FakeTrajectoryGenerator{});
    app.connect<TrajectoryChannel>(FakeTrajectoryGenerator{}, FlightOutput{});
    app.connect<FlightSetpointChannel>(FlightOutput{}, FlightSetpointSink{});

    // ④ 启动：验证连接 → 启动固定 Worker；运行路径与 V0.1 一致
    app.start();
    app.wait_for_stop();
}
```

### 4.4 逐项对照

| 环节 | 现在（阶段 4/6，Consumer 静态 Assembly） | 更简化的未来 API |
| --- | --- | --- |
| 容器创建 | `SystemData` 固定拥有五个标准 Container；地图视图由 Provider 拥有 | `app.declare<Channel>()`，SystemData 按声明拥有 |
| 模块依赖声明 | `ReadPort<Channel>` / `WritePort<Channel>` 字段 | 同左 |
| 任务注册 | Component 内部 `TaskRegistrar` | 同左 |
| 连接 | `ComponentContext` 按端口名查找声明并委托；`PortBindingTable` 执行接线（`port.bind`） | `app.connect<Channel>(Writer, Reader)` |
| 验证 | `ComponentContext` 校验本组件必需端口；`PortBindingTable` 连接前校验类型/存储/唯一 Writer 等 | 同左 |
| main 职责 | 选择 Assembly、提交请求、处理退出 | 只选 Assembly、配置、启动 |

---

## 5. 当前组件 API 与未来候选的应用层接口

阶段 3 的 Component、Port 和 TaskRegistrar，以及阶段 4 的 Application/Assembly 已经是当前代码，实际入口分别位于 `framework/component/`、`framework/port/` 和 `framework/application/`。下面概括已实现的运行约束，并保留更简化的 `app.connect` 形态作为未来候选接口。

### 5.1 `ReadPort<Channel>` / `WritePort<Channel>`（已实现）

```cpp
// 连接成功后缓存类型化 Container 引用；运行期零查找。
template <typename Channel>
class ReadPort {
public:
    auto read() const;                 // LatestValue / CurrentObject
    auto read_after(Sequence seq) const; // History
    auto snapshot() const;             // History

private:
    const Channel::container_type *container_{nullptr};
};

template <typename Channel>
class WritePort {
public:
    auto push(Channel::value_type value); // History
    auto publish(Channel::value_type value, TimePoint at); // Latest / Object

private:
    Channel::container_type *container_{nullptr};
};

// NavigationMap 的只读特化，不提供 read()/publish()。
using MapReadPort = ReadPort<MapReadChannel>;

MapRevision revision = map_in.revision();
FrameId frame = map_in.frame();
MapQueryResult result = map_in.state_at(position_enu_m);
```

设计要点：Port 不拥有数据、不转发数据，只是“编译期声明的读写能力 + 连接后的容器引用”。
`MapReadPort` 保存 Provider 视图的只读引用，因此 Assembly 必须保证 Provider 生命周期覆盖
Application 和全部 Reader；`MapReadChannel` 不接受 `WritePort`。

### 5.2 `TaskRegistrar`（已实现）

```cpp
// 把组件声明的触发方式映射到核心 TaskSpec（现已有）。
class TaskRegistrar {
public:
    template <typename Callback>
    auto event(TaskId id, std::string_view name, PriorityClass priority,
               EventKey key, Callback cb);

    template <typename Callback>
    auto request(TaskId id, std::string_view name, PriorityClass priority,
                 EventKey key, Callback cb);

    template <typename Callback>
    auto periodic(TaskId id, std::string_view name, PriorityClass priority,
                  Duration period, Callback cb);

    template <typename Callback>
    auto manual(TaskId id, std::string_view name, PriorityClass priority,
                Callback cb);
};
```

`ComponentContext` 在启动期按描述符查找端口声明、做声明浅校验并委托绑定；`PortBindingTable` 是**实际连接执行者**：注册容器、把容器引用写入 Port（`port.bind` 是唯一能接线的入口，且只对框架内部可见），并在接线前完成 Channel ID、值类型、Container 类型、存储语义、访问语义和唯一 Writer 的校验。用户运行代码只能使用与 Channel 存储语义匹配的读取或写入操作。

### 5.3 更简化的 `UavApplication::connect` 候选

```cpp
template <typename Channel, typename Writer, typename... Readers>
bool connect() {
    // ① 编译期：Writer 必须声明 WritePort<Channel>，Reader 必须声明 ReadPort<Channel>
    static_assert(has_write_port<Writer, Channel>::value,
                  "writer lacks WritePort<Channel>");
    static_assert((has_read_port<Readers, Channel>::value && ...),
                  "reader lacks ReadPort<Channel>");

    // ② 启动期：从 SystemData 取出该 Channel 的容器（唯一一次“解析”）
    Channel::container_type &container = system_data_.template get<Channel>();

    // ③ 唯一 Writer 验证：同一 Channel 只能被一个组件写
    if (writer_registered_.count(Channel::id) != 0) {
        return false;   // 启动期确定性失败
    }
    writer_registered_.insert(Channel::id);

    // ④ 存储语义验证：与 Channel::storage / Channel::access 一致

    // ⑤ 注入：Port 缓存直接引用，此后运行期零查找
    writer_.template write_port<Channel>().bind(container);
    (readers_.template read_port<Channel>().bind(container), ...);
    return true;
}
```

`connect` 只出现在启动组装阶段；运行阶段不存在该调用。

---

## 6. 与现有测试的对应关系

| 测试 | 验证内容 |
| --- | --- |
| `tests/framework_contract_test.cpp`（已实现） | Channel 的 value_type/container_type 类型正确、storage/access/name 正确、领域事件键互异且兼容旧名 |
| `tests/current_object_test.cpp`（已实现） | CurrentObject 并发读一致性（Trajectory 通道的容器语义） |
| `tests/component_contract_test.cpp`（已实现） | 正确连接、直接读写、缺失 Channel、未知 Port、值类型/存储语义不匹配、重复 Channel、重复 Writer 和四类任务注册 |
| `tests/navigation_map_contract_test.cpp`（已实现） | Provider 私有固定数组、同 revision 多读者、ENU 三态、`Unavailable`、无 Rerun Planner 读取和只读拒写 |
| 阶段 4/6 验收（已实现） | 外部 Consumer 中的 Fake 主链由静态组件组装后运行，Trace/隔离/停止与 V0.1 基线一致 |
| `uav_nav.external_consumer`（已实现） | 从安装前缀独立配置 Consumer，运行 6 个用户层测试和完整 Fake Demo |

---

## 7. 边界：刻意不做的事

以下能力**不属于** Channel 的目标，任何阶段都不得以“以后可能需要”为由提前实现：

- 通用 Topic/Message Bus、反射、动态加载；
- 运行期重新连接、运行期增删组件；
- 动态 `.so` 插件、YAML 插件列表、自动发现；
- 跨进程 IPC、ROS 2、DDS、uORB 中间件适配；
- 运行期按字符串查找 Channel；
- 每帧额外的业务数据复制或转发层。

---

## 8. 参考文档

- `v011-Plan.md`：阶段 0（依赖规则）、阶段 3（Component/Port/TaskRegistrar）、阶段 4（UavApplication/SystemData/Assembly）、阶段 6（仓库外 Consumer）
- `docs/decisions/001-three-layer-toolkit-architecture.md`：三层工具包架构决策（Accepted），含“组装路径与运行路径”章节
- `docs/runtime-flow.md`：V0.1 运行流与阶段迁移结果
- `tests/framework_contract_test.cpp`：当前契约验证
- `include/uav_nav/framework/channel/channel.hpp`：Channel 描述现状
