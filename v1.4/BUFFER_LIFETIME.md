# V1.4 实验报告

独立实验副本：`sgbm-benchmark/v1.4`，由 V1.3 复制建立；本轮没有修改产品工作树或 V1.3。CPU golden、原后端和默认配置保留。主机为 i7-13650HX / RTX 4060 Laptop 8GB，OpenCL C 1.2，Release，CPU 0–11，hover35，816×608，D128、K5、P1=200、P2=800、三路径、左右串行匹配。长测为50帧预热、525帧统计。RTX数据只描述本机，不外推RK3576。

## 生命周期图（单侧串行有序queue）

```mermaid
flowchart LR
 I[原始图像<br/>上传→feature kernel] --> F[6特征平面<br/>BT结束后可释放/留给反向匹配]
 F --> B[BT代价体<br/>box_h最后读取]
 B --> H[horizontal代价体<br/>box_v最后读取]
 H --> C[Block代价体<br/>三条SGM路径读取]
 C --> S[累计S<br/>WTA最后读取]
 R[rolling状态<br/>每路径line依赖，跨kernel保留] --> S
 S --> Q[Q4输出<br/>D2H后CPU Speckle/LR]
```

原始输入图在GPU特征核完成后不再被设备端读取；CPU仍持有原图用于左右适配器调用。特征平面需保留到本方向BT完成，并在串行反向匹配中由共享引用继续使用。BT在horizontal核完成前必须存活；horizontal在vertical核完成前存活；Block需存活至最后一条路径读完；S到WTA完成前存活；rolling包含扫描前驱状态，不能跨方向提前复用；Q4在D2H命令完成前不可释放/覆盖，之后交给CPU后处理。

一条in-order queue按 `BT → box_h → box_v → SGM path0..2 → WTA → read` 入队，事件profiling事件依附各命令；queue顺序建立生产消费先后关系。BT scratch改作rolling仅在box_h之后写入，故box_h已消费最后一份BT数据。没有并发queue或双目并行。共享匹配在左侧完整输出同步完成后才切换右侧参数和buffer。

真实复用实现仅覆盖BT scratch到rolling。horizontal在box_v完成后理论上可作为后续rolling候选，但当前尺寸、字节容量和rolling布局并未作为实现路径，不计作已经节省。Block/累计S体在全部读者完成前不可覆盖；未实施原地SGM或流式架构。
