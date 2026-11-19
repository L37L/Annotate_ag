# 3D 检测标注：方案调研与设计

> 目标：在 Annotate_ag 现有「图片 + SAM3」标注能力之上，扩展出 3D 检测标注
> （3D 有向框 / 3D 实例 mask / 时序跟踪），并为后续 3D 语义分割留出接口。
>
> 本文把**前端**与**后端**分开设计；后端重点回答「如何做得精确」，
> 并调研现有 3D 标注工具，给出可复用/可借鉴的部分。
>
> 调研时间：2026-11。工具和模型迭代很快，落地前建议再核对一次版本与许可证。

---

## 0. 结论摘要

1. **3D 标注的精度不取决于「画框」本身，而取决于三个基础设施**：
   坐标系/标定、点云与图像的时空对齐、以及「框—点」几何拟合。
   这三件事做不好，再好的 UI 也只能画出不准的框。
2. **现有开源工具没有一个是「全都要」**：
   - `SUSTechPOINTS`：3D 原生体验最好（一键拟合、跟踪、批处理），但 GPL-3.0、研究级代码；
   - `LATTE`：传感器融合 + 一键标注 + 卡尔曼跟踪的经典实现，但 2019 年、依赖旧栈；
   - `Xtreme1`：唯一较完整的 LiDAR-Camera 融合 + 预标注开源平台，Apache-2.0，
     但有镜像标注为已停止维护；
   - `CVAT`：工程最成熟，但 3D 只支持 cuboid，且**不做 2D↔3D 标签投影**；
   - 商业平台（Kognic、Segments.ai、Supervisely）在「一键框 + 时序传播 + QA」上最完整。
3. **推荐路线（方案 B）**：
   - 前端：React + Three.js/Potree 做点云与多视图，复用现有 React 技术栈；
   - 后端：在现有 FastAPI + GPU worker 上增加「几何拟合服务 + 自动标注服务」；
   - 精度核心：`点击/框选 → ROI 裁剪 → 地面去除 → 聚类 → BEV 最小外接矩形 →
     3D 框拟合 → 多帧聚合 → 2D mask 约束 → 人工确认`。
4. **自动标注不是替代人，而是把人从「画框」变成「改框」**：
   检测器 + 跟踪 + 多帧 object-centric refinement（3DAL / Auto4D / LabelFormer 思路）
   先给出 80~90 分的轨迹，人只处理低置信、遮挡、ID 切换和边界样本。
5. **如果只有相机、没有 LiDAR**：用 VGGT/DUSt3R/MASt3R 做多视图重建得到点云，
   再用 SAM 3 做 2D 概念分割并反投影到 3D。精度低于 LiDAR，但对「像素级 3D 框」
   和机械臂/室内场景是可行的低成本路线。

---

## 1. 范围与「精确」的定义

### 1.1 要标什么

| 类型 | 输出 | 典型场景 |
|---|---|---|
| 3D 有向框 | 中心 `(x,y,z)`、尺寸 `(l,w,h)`、航向 `yaw`，可选速度/跟踪 ID | 自动驾驶、机器人、工业检测 |
| 3D 实例 mask | 点级/体素级实例标签，或 2D mask + 多视图反投影 | 3D 语义/实例分割、抓取 |
| 3D 语义分割 | 每个点的类别（道路、建筑、植被…） | 高精地图、场景理解 |
| 时序轨迹 | 同一目标跨帧的框序列 + 跟踪 ID | 4D 标注、行为预测 |

第一阶段的优先级建议是 **3D 有向框 + 跟踪 ID**，因为：
- 与现有「检测/分割标注」的数据模型最接近；
- 可以直接复用 COCO/YOLO 之外的 KITTI/nuScenes/OpenLABEL 导出；
- 自动标注、跟踪、主动学习都能围绕框展开；
- 点级 mask 可以后置，作为「框内精修」。

### 1.2 「精确」的量化标准

| 指标 | 说明 | 建议验收线 |
|---|---|---|
| 3D IoU | 有向框体积交并比 | ≥ 0.7 为可用，≥ 0.8 为高精度 |
| BEV IoU | 俯视投影 IoU | ≥ 0.8 |
| 中心误差 | 框中心到 GT 的欧氏距离 | ≤ 0.2 m（近场） |
| 尺寸误差 | `l/w/h` 相对误差 | ≤ 5% |
| 航向误差 | yaw 差（需处理 180° 对称） | ≤ 5° |
| 点覆盖率 | 框内目标点 / 目标总点数 | ≥ 0.95 |
| 跟踪质量 | AMOTA / ID switches | 按数据集基线 |
| 人工效率 | 每个目标耗时、修改次数 | 相比纯手画 ≥ 3× |

**注意**：3D 框的「真值」本身有歧义。遮挡目标的背面不可见，尺寸只能靠类别先验
或时序聚合推断。所以工程上要区分「可见部分拟合」与「完整目标推断」，
并在数据模型里记录 `occlusion` / `truncation` / `num_points` 等字段。

---

## 2. 关键前提：坐标系、标定、时序

这是 3D 标注最容易踩坑、也最影响精度的地方。

### 2.1 坐标系约定

| 坐标系 | 轴向 | 说明 |
|---|---|---|
| LiDAR | x 前、y 左、z 上（右手） | 常见于 KITTI/nuScenes 的 LiDAR 框 |
| Camera | x 右、y 下、z 前（右手） | KITTI 标注文件用相机系 |
| Ego | 车体中心，x 前、y 左、z 上 | 多传感器统一到 ego 系 |
| World | 全局坐标 | 多帧/多车拼接用 |

- **yaw 方向**：MMDetection3D 1.0 起把 LiDAR/Camera/Depth 都统一为右手系，
  yaw 逆时针增大；KITTI 相机系的 yaw 从上往下看是顺时针。转换公式与
  `2π`/`π` 相位差会直接影响 IoU 和 NDS，必须在数据层显式处理。
- **框参数顺序**：KITTI 是 `(h,w,l)` + `rotation_y`；nuScenes 是
  `(w,l,h)` + 四元数 `(w,x,y,z)`（全局坐标）；OpenLABEL 支持四元数
  `(x,y,z,w)`（SciPy 约定）或 ZYX 欧拉角。**不要靠猜，按格式显式转换。**
- **航向 180° 歧义**：框在 `yaw` 和 `yaw+π` 下几何相同。解歧义要靠：
  点分布在车头/车尾的不对称性、跟踪速度方向、相机外观、或检测器输出的 heading。

### 2.2 标定与同步

- 相机内参 `K`、畸变；LiDAR→Camera 外参 `R|t`；多 LiDAR 之间的外参；
- 时间戳对齐：LiDAR 10Hz、相机 25/30Hz，需要按时间戳插值或选最近帧；
- 运动补偿：多帧聚合时用 ego pose 把点云变换到世界系/目标系；
- 标定漂移：用重投影误差监控，超过阈值（如 2px）时告警，不要静默标注。

### 2.3 数据模型建议

```text
frame
  id, project_id, sensor_id, timestamp, ego_pose(4x4), pointcloud_uri,
  image_uris[], calibration_id

box3d_annotation
  id, frame_id, track_id, class_id,
  center_x, center_y, center_z,
  length, width, height, yaw, velocity(vx,vy),
  occlusion, truncation, num_points, confidence,
  source(auto|manual|edited), version, deleted_at

track
  id, project_id, class_id, start_frame, end_frame, state

point_mask
  id, frame_id, annotation_id, rle/voxel_uri, format
```

---

## 3. 现有 3D 标注工具调研

### 3.1 开源 / 免费工具

| 工具 | 许可证 | 形态 | 3D 框 | 点级分割 | 跟踪 | 2D/3D 融合 | 自动/半自动 | 备注 |
|---|---|---|---|---|---|---|---|---|
| **SUSTechPOINTS** | GPL-3.0 | Web（CherryPy + JS） | ✅ 9-DoF | 部分 | ✅ 插值/批处理 | ✅ 多相机 | ✅ 一键拟合 + TF 模型 | 3D 原生体验最好；GPL 传染性 |
| **LATTE** | 开源（仓库为准） | Web（Flask） | ✅ | ✅ 点标签 | ✅ Kalman | ✅ Mask R-CNN 投影 | ✅ DBSCAN + 一键框 | 2019；依赖旧版 TF/Mask R-CNN |
| **Xtreme1** | Apache-2.0 | Web + Docker | ✅ | ✅ | ✅ AB3DMOT | ✅ LiDAR-Camera | ✅ OpenPCDet 预标注 | LF AI & Data；有镜像称已停维护 |
| **CVAT** | MIT | Web | ✅ cuboid | ❌ | ✅ Track 插值 | ⚠️ 只显示图像，不投影标签 | ❌ | 工程成熟，3D 能力有限 |
| **ReBound** | 开源 | Web | ✅ | ❌ | 部分 | ✅ 同步 LiDAR/RGB | 主动学习重标注 | 面向已有数据集纠错/主动学习 |
| **3D BAT** | 开源 | Web | ✅ | ❌ | ✅ 半自动插值 | ✅ 3D→2D 投影 | ✅ 半自动 | 全向多模态；proAnno 基于它 |
| **SAnE** | 开源 | 桌面/脚本 | ✅ | 点级 | ✅ 运动模型 + 回溯 | ✅ | ✅ 去噪 + L-shape 拟合 | 一键标注经典实现 |
| **labelCloud** | 开源 | 桌面（Python） | ✅ | ❌ | 有限 | 部分 | ❌ | 单机研究友好 |
| **point_labeler** | 开源 | 桌面 | ❌ | ✅ 点级 | ❌ | ❌ | ❌ | 纯点级语义标签 |
| **Potree** | 开源 | Web 查看器 | 标注插件 | ❌ | ❌ | ❌ | ❌ | 大点云渲染与测量强，可作前端底座 |
| **OpenPCDet / MMDetection3D** | Apache-2.0 | 训练框架 | — | — | — | — | 检测器 | 不是标注工具，是自动标注的模型来源 |

关键结论：

- **SUSTechPOINTS** 的「一键框拟合」值得直接借鉴：右键/拖拽生成初始框后，
  自动调整位置、尺寸、朝向，贴合点云；支持跟踪 ID、批处理、插值、多相机。
  但 GPL-3.0 对闭源产品不友好，且代码偏研究级。
- **LATTE** 把「点云投影到图像 → Mask R-CNN 分割 → 高亮目标点 → 一键聚类拟合」
  这条链路走通了；它的 DBSCAN + 俯视有向矩形 + heading search 是后端几何模块的
  经典参考。
- **Xtreme1** 是唯一把 LiDAR-Camera 融合、OpenPCDet 预标注、AB3DMOT 跟踪、
  OpenLABEL 导出都放进一个 Apache-2.0 平台的项目，适合做**功能对标**；
  但维护状态需要核实，不建议直接作为长期底座。
- **CVAT** 的 3D 只是「在点云上放 cuboid」，没有标签投影，也做不了点级分割；
  它的价值是成熟的标注任务/权限/审核体系，而不是 3D 精度。

### 3.2 商业平台（能力参考）

| 平台 | 3D 能力 | 值得借鉴的点 |
|---|---|---|
| **Kognic** | 多 LiDAR cuboid、3D 语义分割、时序传播、90+ QA 检查、OpenLABEL | 一键 cuboid（两点 + ML 估尺寸/朝向）、世界系插值、model-in-the-loop |
| **Segments.ai** | 3D cuboid、点云语义/实例/全景分割、2D/3D 同步、Fusion 档 | 2D↔3D 投影、开发者 API/SDK；2025 年被 Uber 收购（据报道） |
| **Supervisely** | 3D cuboid/多边形/点级分割、3D 跟踪、LAZ 原生 | 团队/审核/一致性统计；社区版 Apache-2.0 |
| **Scale / Basic AI / Deepen / Labelbox / Encord** | 3D 框、分割、融合、预标注 | 大规模人机协同流程与 QA 体系 |

商业平台的核心不是 UI，而是：
**预标注 → 人工改 → 时序传播 → 质量检查 → 返工统计** 的闭环。
这部分应该在后端和流程层自建，而不是指望某个开源工具全包。

---

## 4. 前端方案（独立设计）

### 4.1 需求

1. **大点云**：单帧 10 万~100 万点常见，序列拼接可达千万级；要能流畅旋转/缩放。
2. **多视图**：3D 透视 + BEV 俯视 + 前/侧/后正交视图 + 相机图像。
3. **精确编辑**：7-DoF 框（中心、尺寸、yaw）的拖拽/数值输入/吸附/微调。
4. **2D/3D 联动**：相机图上画框/mask，3D 中显示对应视锥与投影；点选 3D 框，
   相机图高亮。
5. **时序**：时间轴、关键帧、插值、跟踪 ID 管理。
6. **复核**：低置信、遮挡、贴边、ID 切换、与自动标注差异高亮。
7. **性能与可用性**：撤销/重做、键盘快捷键、批量操作、自动保存、协作冲突提示。

### 4.2 技术选型对比

| 方案 | 优点 | 缺点 | 适用 |
|---|---|---|---|
| **Three.js + 自研点云层** | 完全可控，和 React 集成好 | 大点云要自己做 LOD/八叉树/流式加载 | 中等规模、需要深度定制 |
| **Potree / potree-core** | 开源八叉树 LOD，实测可到数十亿点；自带测量/裁剪 | 与 React 状态管理需要桥接；样式定制成本 | **推荐作为点云渲染底座** |
| **deck.gl** | 地理空间生态、图层丰富 | 原始点云渲染性能不如 Potree（有测试显示约为其一半） | 偏 GIS/大范围场景 |
| **集成 SUSTechPOINTS / Xtreme1 前端** | 上手快，3D 交互完整 | GPL/维护状态/技术栈老旧，难以与现有 React 工作台融合 | 快速 PoC |
| **CVAT 3D** | 成熟任务体系 | 3D 能力弱、无标签投影 | 不推荐作为 3D 主方案 |

> 渲染性能参考：一项 2020 年的 Web 点云测试中，Potree 约 30/39 FPS、
> Three.js 约 21/26 FPS、deck.gl 约 12/15 FPS（不同数据集）。
> 数量级可参考，实际以目标点云为准。

### 4.3 推荐前端架构

```text
React 工作台
├── Viewer3D（Three.js / Potree）
│   ├── PointCloudLayer：八叉树 LOD、视锥剔除、点预算
│   ├── BoxLayer：3D 有向框、选中态、拖拽手柄
│   ├── CameraFrustumLayer：相机位姿 + 视锥 + 图像平面
│   └── MaskLayer：点级 mask / 2D mask 反投影
├── BEVCanvas（正交俯视）
│   └── 框的平移/旋转/缩放主操作区（精确对齐用）
├── ImagePanel（现有 Konva）
│   ├── 2D 框 / 多边形 / SAM 点框提示
│   └── 3D 框投影轮廓（只读叠加）
├── Timeline
│   ├── 关键帧、插值、跟踪 ID
│   └── 自动标注/人工修改差异
└── Inspector
    ├── 数值输入（中心/尺寸/yaw）
    ├── 类别/遮挡/截断/属性
    └── 自动拟合按钮、置信度与来源
```

交互设计要点：

- **主操作在 BEV**：俯视图里拖拽中心/旋转/缩放最直观，3D 透视用于确认高度和遮挡；
- **一键拟合**：画完粗框后点「贴合点云」，后端返回优化后的 7-DoF；
- **数值面板**：专业标注员更愿意输入精确尺寸/角度，而不是纯拖拽；
- **跨视图联动**：点 3D 框 → 相机图高亮投影；在相机图画 2D 框 → 生成 3D 视锥候选；
- **时序传播**：改一个关键帧，前后帧自动插值/跟踪，允许逐帧修正；
- **撤销栈**：一次拖拽合并为一个撤销点（参考现有 Konva 的 transient 机制）。

### 4.4 前端性能与坑

- 点云按八叉树分块，按视锥和点预算流式加载；不要把整帧 PCD 一次性塞进 GPU；
- 点大小/透明度随距离调整，避免近处遮挡；
- 大框/大量框用 instanced mesh，不要每个框一个 draw call；
- 相机图像用瓦片/缩略图，原图只在放大时加载；
- 标注状态与渲染状态分离，拖拽期间只更新本地变换，松手再提交后端；
- 坐标系转换集中在一个 `frameTransform` 模块，禁止各组件各转一套。

---

## 5. 后端方案（重点：如何精确）

后端不是「存框」，而是提供**几何拟合、跨视图约束、自动标注、质量检查**四类能力。

### 5.1 与现有 Annotate_ag 架构的映射

现有边界非常适合扩展：

```text
FastAPI API (:8010, 无 torch)
  ├── 项目/帧/标定/标注 CRUD
  ├── 点云分块与图像服务（Range/流式）
  ├── 标注任务队列（SQLite/Postgres）
  └── Agent（规划、复查）
GPU Worker (:9101, conda drop)
  ├── SAM3（2D）
  ├── 3D 检测器（OpenPCDet/MMDet3D）
  ├── 3D 跟踪（AB3DMOT/SimpleTrack）
  ├── 几何拟合（CPU 也可）
  └── Point-SAM / SAM3D（可选）
```

新增的表：`sensor`、`calibration`、`frame`、`pointcloud_asset`、
`box3d_annotation`、`track`、`point_mask`、`autolabel_job`、`qa_result`。
新增的 API：

```text
GET  /api/projects/{id}/frames?cursor=&limit=
GET  /api/frames/{id}/points?tile=0/1/2       # 八叉树分块
GET  /api/frames/{id}/context                 # 相机图、标定、ego pose
POST /api/frames/{id}/boxes                   # 新建/批量
PATCH /api/boxes/{id}                         # 乐观锁 version
POST /api/frames/{id}/autofit                 # 框贴合点云
POST /api/frames/{id}/prelabel                # 检测器预标注
POST /api/tracks/{id}/interpolate             # 关键帧插值
POST /api/frames/{id}/segment3d               # Point-SAM / SAM3D
POST /api/frames/{id}/project                 # 2D mask ↔ 3D
GET  /api/projects/{id}/qa                    # 质量检查
POST /api/exports                             # KITTI/nuScenes/OpenLABEL
```

### 5.2 数据接入与索引

1. **解码**：PCD（ASCII/Binary）、LAS/LAZ、PLY、KITTI `.bin`、nuScenes `.pcd.bin`；
   统一转成 `float32 (N,4)`（xyz + intensity），保留 ring/time 等字段。
2. **坐标归一**：LiDAR→ego→world；每帧存 ego pose 4×4；框统一存 ego 或 world 系，
   导出时再转目标格式。
3. **八叉树/分块**：按 1~2 m 体素或固定点数切块，生成 LOD；前端按需拉取。
   也可预生成 BEV 高度图/密度图，供快速预览。
4. **图像服务**：原图、缩略图、标定后的去畸变图；需要时生成 3D 框投影叠加图。
5. **缓存**：帧级点云、ROI 裁剪、拟合结果、预标注结果都可缓存，键为
   `frame_id + params_hash`。

### 5.3 精确标注方法一：人在环的几何拟合（最可靠）

这是「手动标注但比手画准」的核心。流程：

```text
用户点击目标 / 画一个粗框
  → 取 ROI（粗框 + 0.5~1.5m 余量）
  → 地面估计（RANSAC 平面，法向约束 z）
  → 地面点去除
  → 聚类（DBSCAN，eps 随距离自适应，min_samples 5~20）
  → 取与点击点最近的簇
  → 簇的 BEV 凸包
  → 最小外接矩形（旋转卡壳，yaw 0~90° 搜索；或 L-shape 拟合）
  → 高度：z 的 2%~98% 分位；地面接触校正
  → 航向消歧（点分布不对称 / 速度 / 相机 / 检测器 heading）
  → 尺寸先验约束（按类别 l/w/h 范围）
  → 可选：ICP / 点到框表面距离鲁棒优化，微调 center/size/yaw
  → 返回候选框 + 质量分（点覆盖率、框内自由空间、尺寸先验偏差）
```

关键细节：

- **DBSCAN eps 不能固定**：远处点稀疏，eps 应随距离线性增大；
- **L-shape 拟合**适合车辆等矩形目标；**最小外接矩形**更通用；
- **高度不能只看 z min/max**：地面点和噪点会拉低/拉高，用分位数 + 类别先验；
- **航向消歧**：
  - 车辆：点云在车头/车尾的分布不对称，可用「前后半框点数比」；
  - 有跟踪时：用速度方向；
  - 有相机时：用 2D 框/检测器的朝向；
  - 否则保留两个候选，让人工点选。
- **拟合评分**：`coverage = 框内目标点 / 簇点数`、`free_space = 框内非目标点比例`、
  `size_prior`、`ground_contact`；低于阈值时提示「建议人工确认」，不要静默接受。

伪代码：

```python
def autofit_box(points_xyz, seed_xy, class_prior):
    roi = crop_roi(points_xyz, seed_xy, margin=1.0)
    ground, ground_plane = ransac_plane(roi, normal=(0, 0, 1), thresh=0.15)
    obj = roi[~ground]

    # eps 随目标距离自适应；远处点稀疏，eps 要更大
    dist = distance_to_sensor(obj.mean(axis=0))
    clusters = dbscan(obj, eps=0.35 + 0.02 * dist, min_samples=8)
    cluster = nearest_cluster(clusters, seed_xy)

    rect = min_area_rect(cluster[:, :2])       # 旋转卡壳
    z_lo, z_hi = percentile(cluster[:, 2], [2, 98])
    yaw = disambiguate_heading(rect.yaw, cluster, class_prior)
    box = Box3D(center=..., size=(rect.length, rect.width, z_hi - z_lo), yaw=yaw)

    # 可选：点到框表面距离的鲁棒 ICP，微调 center/size/yaw
    box = refine_icp(box, cluster, loss="huber", size_prior=class_prior)

    score = {
        "coverage": inside(box, cluster).mean(),
        "free_space": 1 - inside(box, obj).mean(),
        "size_prior": gaussian_likelihood(box.size, class_prior),
        "ground_contact": abs(box.center_z - box.height / 2 - ground_plane.z),
    }
    return box, score
```

不同方法的成本/收益：

| 方法 | 实现成本 | 精度收益 | 适用阶段 |
|---|---|---|---|
| 手动粗框 + 一键拟合 | 低 | **高** | Phase 1，必做 |
| 数值面板 + 吸附/微调 | 低 | 中 | Phase 1 |
| 多帧 object-centric 聚合 | 中 | **高**（尺寸/中心更稳） | Phase 2 |
| 检测器 + 跟踪预标注 | 中高 | **高**（人效） | Phase 2 |
| 2D mask 投影约束 | 中 | 中高（遮挡/边界） | Phase 3 |
| Point-SAM 点级交互 | 高 | 中（mask 场景） | Phase 3 |

### 5.4 精确标注方法二：2D↔3D 融合（相机 + LiDAR）

核心公式：`p_cam = K · [R|t] · p_lidar`，把 3D 点投到图像，或用 2D mask 约束 3D 框。

可用手段：

1. **点-图像一致性**：把 ROI 内的点投影到相机图，若点落在 SAM 3/SAM 2 的 mask 内，
   则保留；否则剔除。用于去掉背景点和相邻目标点。
2. **轮廓雕刻（silhouette carving）**：用多视角 2D mask 反投影，剔除落在 mask 外的点，
   得到更干净的目标点云，再做几何拟合。
3. **2D 框/ mask 约束 3D 框**：3D 框投影到图像后，应覆盖 2D mask 且不超出太多；
   把「投影 IoU」作为拟合评分的一项。
4. **单目/多视图重建**：没有 LiDAR 时，用 VGGT（CVPR 2025）或 DUSt3R/MASt3R
   从多视图恢复点云/深度，再用 SAM 3 的文本/示例提示得到 2D mask，反投影到 3D。
   精度低于 LiDAR，但适合室内、机械臂、无人机等低成本场景。
5. **SAM 3D（2025-11）**：从单张图 + mask 重建物体 mesh/高斯，可用于生成 3D 候选，
   再由人工对齐；注意它输出的是物体级重建，不是场景级标注。

工程建议：**先做「点投影过滤 + 投影 IoU 评分」**，这两件事成本低、收益大；
轮廓雕刻和多视图重建放在第二阶段。

### 5.5 精确标注方法三：自动标注流水线（offboard）

参考 Waymo 3DAL、Uber Auto4D、LabelFormer、DetZero 的思路：

```text
单帧检测（CenterPoint / PV-RCNN / TransFusion / BEVFusion）
  → 多帧跟踪（AB3DMOT / SimpleTrack）
  → 轨迹片段（tracklet）
  → object-centric 多帧聚合：
       把 tracklet 内所有帧的点变换到目标坐标系，累积点云
       → 拟合一次尺寸/中心（Auto4D 的 size 分支）
       → 逐帧用 ICP/Kalman 估计位姿（motion 分支）
  → 轨迹平滑/补帧/去抖动
  → 置信度与质量评分
  → 低置信/遮挡/ID 切换进入复核队列
  → 人工只改关键帧，前端插值传播
```

模型选型：

- **OpenPCDet**：CenterPoint、PV-RCNN/++、TransFusion-L、BEVFusion、VoxelNeXt 等，
  适合 LiDAR / 多模态；配置化好，worker 易集成。
- **MMDetection3D**：模型更多，覆盖单目/多模态/分割，适合做多方案对比。
- **跟踪**：AB3DMOT（Kalman + Hungarian，简单稳）或 SimpleTrack（GIoU + 两阶段关联，
  ID switch 更少）。
- **多帧 refinement**：3DAL/Auto4D 的论文思路可以直接复现；LabelFormer/DetZero
  提供更强的轨迹 refinement，但工程复杂度更高。

落地顺序建议：

1. 先用 **CenterPoint + AB3DMOT** 跑通「预标注 + 轨迹」；
2. 加 **object-centric 多帧聚合**，把尺寸和中心拟合得更稳；
3. 再加 **2D mask 约束**，处理遮挡和边界；
4. 最后做主动学习/难例挖掘。

### 5.6 精确标注方法四：Promptable 3D 分割（点级 mask）

如果目标不是框，而是点级实例/语义：

- **Point-SAM**（ICLR 2025）：点/框提示，直接输出 3D mask；适合交互式点级标注。
- **SAM 3 + 2D→3D**：文本/示例提示得到 2D mask，投影到点云；适合「标出所有水/车」。
- **SAM 3D**：单图物体重建，适合生成 3D 候选，不适合直接当场景标注。
- **3D 语义分割工具**（Kognic 的球刷、表面多边形）：适合道路/植被等 stuff 类；
  自研时可以先做「点级画笔 + 框内传播 + 时序复制」。

### 5.7 时序传播与跟踪

- 关键帧标注 + 前后帧插值（线性/样条），插值后仍允许逐帧修正；
- ego motion 补偿：把框从当前帧变换到世界系，再变换到目标帧；
- 跟踪 ID 管理：新建/合并/拆分/终止；ID 切换要能在时间轴上发现并修正；
- 遮挡处理：目标消失若干帧后重新出现，优先复用原 ID（ReID 或轨迹预测）；
- 批处理：选中一段帧，批量平移/旋转/改类别。

### 5.8 质量检查（QA）

自动生成「需要人看」的清单：

| 检查 | 方法 | 处理 |
|---|---|---|
| 框-点覆盖率低 | 框内目标点/簇点数 < 0.9 | 提示重新拟合 |
| 框内有大量自由空间 | 框体积内点数密度异常低 | 提示框过大/错位 |
| 尺寸超先验 | 与类别尺寸分布偏差 > 3σ | 提示确认 |
| 贴地异常 | 框底与地面距离 > 阈值 | 提示高度/地面问题 |
| 航向歧义 | 前后半框点分布接近 | 提示人工选朝向 |
| 跟踪跳变 | 相邻帧中心/尺寸突变 | 提示 ID 切换或漏标 |
| 投影不一致 | 3D 框投影与 2D mask/检测框 IoU 低 | 提示标定或框错误 |
| 漏标 | 检测器高分目标无标注 | 加入复核队列 |
| 重复框 | 3D IoU/包含度超阈值 | 合并/删除建议 |

这些检查可以复用现有 `quality.py` 的思路，只是把「框/mask 重叠」换成「3D IoU +
点覆盖 + 投影一致性」。

### 5.9 导出与格式

| 格式 | 坐标系 | 关键字段 | 注意 |
|---|---|---|---|
| KITTI | Camera | `h,w,l,x,y,z,rotation_y` | 与 LiDAR 框需要外参转换 |
| nuScenes | Global | `translation, size(w,l,h), rotation(quat w,x,y,z)` | 全局坐标、四元数 |
| Waymo | Vehicle | 类似 KITTI，需注意 yaw 约定 | 与 KITTI 类似但有差异 |
| OpenLABEL | 自定义 | cuboid: position + quaternion/Euler + size | 适合作为内部交换格式 |
| OpenPCDet/MMDet3D | LiDAR | `(x,y,z,dx,dy,dz,heading)` | 训练前需转成对应数据集格式 |

建议：**内部统一用 ego 系 + 四元数/欧拉角 + 米制尺寸**，导出时再做适配；
所有转换写单元测试，尤其覆盖 `yaw ± π`、KITTI↔LiDAR、nuScenes 四元数。

### 5.10 计算与存储估算

| 项 | 量级 | 建议 |
|---|---|---|
| 单帧 LiDAR | 5~20 MB（PCD 二进制） | 分块 + 压缩；冷数据对象存储 |
| 1000 帧项目 | 5~20 GB | 本地 SSD 缓存热帧 |
| 检测推理 | 20~100 ms/帧（A6000） | 批量 worker、异步任务 |
| 几何拟合 | 10~50 ms/目标（CPU） | 可同步返回，无需 GPU |
| 跟踪 | 1~5 ms/帧 | CPU |
| 2D SAM/Point-SAM | 50~300 ms/目标 | GPU worker，按需调用 |

---

## 6. 三套可行方案对比

| | 方案 A：集成开源前端 | 方案 B：自研 Web 前端 + 自研后端（推荐） | 方案 C：2D 重建路线 |
|---|---|---|---|
| 前端 | SUSTechPOINTS/Xtreme1 | React + Three.js/Potree | 现有 2D 工作台 + 3D 预览 |
| 后端 | 适配其数据/导出 | FastAPI + GPU worker，几何+自动标注 | VGGT/DUSt3R + SAM 3 |
| 精度 | 中（依赖工具的一键拟合） | **高**（可控的拟合/多帧/2D 约束） | 中低（重建误差） |
| 开发量 | 低 | 中高 | 中 |
| 风险 | GPL/维护/技术栈 | 自研成本 | 无 LiDAR 时精度不足 |
| 适合 | 快速 PoC、内部试用 | 长期产品、需要与现有系统融合 | 相机-only、室内/机器人 |

**推荐方案 B**，理由：

1. 现有 Annotate_ag 已经有 FastAPI + GPU worker + 任务队列 + 复核队列，
   3D 只是新增数据类型和几何服务，不需要推翻架构；
2. 3D 精度的关键（拟合、多帧、2D 约束、QA）都在后端，开源前端帮不上；
3. 前端已有 React/Konva/Zustand，Three.js/Potree 可以渐进集成；
4. 许可证可控，不被 GPL 传染。

如果只想两周内出 Demo，可以先用**方案 A**（SUSTechPOINTS 或 Xtreme1）验证交互，
同时把后端 API 设计成与前端解耦，后续替换前端不影响数据。

---

## 7. 推荐落地路线（面向 Annotate_ag）

### Phase 0：数据与查看器（1~2 周）

- 数据模型：sensor/calibration/frame/box3d/track；
- 点云解码 + 分块 + 前端 Three.js/Potree 查看；
- 相机图像与 3D 视锥联动；
- 验收：10 万点帧 30 FPS 旋转；坐标转换单元测试通过。

### Phase 1：手动 3D 框 + 一键拟合（2~3 周）

- BEV 主操作 + 3D 透视 + 数值面板；
- 点击/粗框 → DBSCAN → 最小外接矩形 → 高度/朝向 → 拟合评分；
- 撤销/重做、批量操作、自动保存；
- 验收：与人工精标对比，3D IoU ≥ 0.75，单目标耗时 ≤ 30 秒。

### Phase 2：预标注 + 跟踪 + 复核（2~3 周）

- CenterPoint（OpenPCDet）+ AB3DMOT/SimpleTrack；
- 多帧 object-centric 聚合与轨迹平滑；
- 低置信/遮挡/ID 切换进入复核队列；
- 验收：预标注召回 ≥ 80%，人工修改量下降 ≥ 50%。

### Phase 3：2D-3D 融合 + 点级 mask（2~3 周）

- 点投影过滤、投影 IoU 评分；
- SAM 3 / SAM 2 mask 约束；Point-SAM 点级交互；
- 遮挡/边界样本的轮廓雕刻；
- 验收：遮挡目标 3D IoU 提升 ≥ 5 个点；点级 mask 可用。

### Phase 4：主动学习与规模化（持续）

- 不确定性/多样性采样、难例挖掘；
- 3D 语义分割（球刷/表面多边形/时序传播）；
- 多项目、权限、审核、OpenLABEL 导出；
- 与 Agent 结合：Agent 负责「找可疑样本、生成复查清单、解释原因」，
  人负责最终确认（和现在 2D 的协作模式一致）。

---

## 8. 评测与验收

离线评测（有 GT）：

- 3D IoU / BEV IoU @ 0.5、0.7；precision/recall/F1；
- 中心误差、尺寸误差、yaw 误差（处理 180° 对称）；
- 跟踪：AMOTA、AMOTP、ID switches、FP/FN；
- 点级：mIoU / instance AP（若做 mask）。

在线/人效评测（无 GT）：

- 单目标标注时间、每帧修改次数、复核命中率；
- 预标注接受率（人工直接接受的比例）；
- 返工率（复核后被判错误的的预标注比例）。

**建议先在一个小数据集（100~300 帧）上把指标跑通，再扩规模**；
不要一开始就追求全自动，先把「人改框」的效率做上去。

---

## 9. 风险与坑

1. **坐标系/标定**是 3D 标注最大的隐性成本；所有转换必须有单元测试和可视化检查。
2. **航向 180° 歧义**会让 IoU 看起来很低；评测时要按对称性取最优角度。
3. **遮挡目标**没有完整点云，尺寸只能推断；数据模型要允许「部分可见」标注。
4. **自动标注有偏**：检测器漏掉的长尾目标不会出现在预标注里，需要主动学习/随机抽样兜底。
5. **GPL 传染**：SUSTechPOINTS 是 GPL-3.0，直接改造成产品前端有风险；可作为参考实现。
6. **Xtreme1 维护状态**：有镜像标注为停止维护，选型前要核实社区活跃度。
7. **CVAT 3D 的局限**：cuboid-only、无标签投影、质量估计只支持 2D。
8. **大点云渲染**：不要一次性加载整帧；用八叉树 LOD、点预算、instanced mesh。
9. **格式转换**：KITTI/nuScenes/Waymo/OpenLABEL 的 yaw、尺寸顺序、四元数约定都不同；
   导出前用官方 devkit 或 pyquaternion 做一次回归。
10. **人机协作边界**：自动标注只能给候选，删除/合并/最终确认必须有人确认
    （和现在 2D Agent 的「视觉结论只是证据」原则一致）。

---

## 10. 参考资料

工具与平台：

- [SUSTechPOINTS](https://github.com/naurril/SUSTechPOINTS) —
  [DeepWiki 架构说明](https://deepwiki.com/naurril/SUSTechPOINTS)
- [LATTE (GitHub)](https://github.com/bernwang/latte) —
  [arXiv:1904.09085](https://arxiv.org/abs/1904.09085)
- [Xtreme1](https://github.com/xtreme1-io/xtreme1) —
  [官方文档](https://docs.xtreme1.io/xtreme1-docs)
- [CVAT 3D object annotation](https://docs.cvat.ai/docs/annotation/manual-annotation/modes/3d-object-annotation/) —
  [CVAT Academy: 3D cuboid](https://www.cvat.ai/academy/3d-cuboid-annotation)
- [ReBound (arXiv:2303.06250)](https://ar5iv.labs.arxiv.org/html/2303.06250)
- [3D BAT](https://www.semanticscholar.org/paper/3D-BAT%3A-A-Semi-Automatic%2C-Web-based-3D-Annotation-Zimmer-Rangesh/d31ba3794efae810fb31ffb53359a8ca5159693e)
- [Kognic 平台](https://www.kognic.com/platform) —
  [Interactive automation](https://www.kognic.com/articles/interactive-automation)
- [Segments.ai vs Supervisely 对比](https://www.saashub.com/compare-segments-ai-vs-supervisely)
- [Potree](https://github.com/potree/potree)

自动标注 / 3D 模型：

- [Waymo Offboard 3D Object Detection (arXiv:2103.05073)](https://ar5iv.labs.arxiv.org/html/2103.05073)
- [Auto4D (arXiv:2101.06586)](https://ar5iv.labs.arxiv.org/html/2101.06586)
- [LabelFormer (arXiv:2311.01444)](https://ar5iv.labs.arxiv.org/html/2311.01444)
- [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) —
  [MMDetection3D](https://github.com/open-mmlab/mmdetection3d)
- [AB3DMOT (arXiv:2008.08063)](https://ar5iv.labs.arxiv.org/html/2008.08063) —
  [SimpleTrack (arXiv:2111.09621)](https://ar5iv.labs.arxiv.org/html/2111.09621)
- [Point-SAM (ICLR 2025)](https://github.com/zyc00/Point-SAM) —
  [arXiv:2406.17741](https://arxiv.org/abs/2406.17741)
- [SAM 3](https://github.com/facebookresearch/sam3) —
  [SAM 3D (arXiv:2511.16624)](https://arxiv.org/html/2511.16624v1)
- [VGGT (CVPR 2025)](https://github.com/facebookresearch/vggt) —
  [DUSt3R](https://github.com/naver/dust3r) / [MASt3R](https://github.com/naver/mast3r)

格式与坐标：

- [MMDetection3D 坐标系兼容说明](https://mmdetection3d.readthedocs.io/en/v1.0.0rc0/compatibility.html)
- [ASAM OpenLABEL](https://www.asam.net/standards/detail/openlabel/)
- [nuScenes 标注格式](https://www.nuscenes.org/nuscenes#data-format)
- [KITTI 3D 标注格式](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)
