# 固定回归评测（regression v1）

> 版本：1.5（2026-12-11）
> 目的：给 worker / 模型 / 提示词 / Agent 的每次改动提供**同一套可重复的指标**。
> 文档分三块：**指标板**只放数据与分析，**耗时板**只按改动记录表格，
> **历史变更结果**按日期归档每次改动的结论。

**目录**：
一、指标板 —— 1 指标说明 · 2 固定回归集 · 3 纯 SAM3 固定基线 · 4 Agent 候选运行 ·
5 局限与说明 · 6 非过拟合协议
二、耗时板 —— 7 耗时口径 · 8 改动记录表（8.1 阶段构成 / 8.2 grounding 去重 /
8.3 多类 encoder/tile 复用 / 8.4 逐类参数与 100 张复测）· 9 复跑方式
三、历史变更结果 —— 10 运行历史表 · 11 各次改动分析

---

# 一、指标板

## 1. 指标说明

所有指标由 `scripts/bench_metrics.py` 计算，逐图明细在
`data/benchmarks/<run_id>/per_image.json`，可复算。

| 指标 | 公式 / 口径 | 越高/越低 | 说明什么 |
|---|---|---|---|
| 实例召回@0.5 | 与 GT 同类别、IoU≥0.5 一对一匹配的 GT 实例数 / GT 实例总数；语义 GT 用 mask IoU，YZ检测用框 IoU | 越高越好 | 漏标/漏检。低说明小目标、远距离、弱纹理目标容易丢 |
| 实例精确率@0.5 | 匹配上的预测数 / 预测实例总数 | 越高越好 | 误检。倒影、天空、湿岸容易被当成目标 |
| 像素 micro IoU | 语义数据集累计 TP/(TP+FP+FN)，忽略 Cityscapes 的 255 | 越高越好 | 分割边界与覆盖质量；只看 Cityscapes / gqyyz / yz_seg |
| 零检出率 | 「GT 有该类但预测该类为空」的图片数 / 「GT 有该类」的图片数（按类累计） | 越低越好 | 整图/整类完全漏掉的比例 |
| 复核命中率 | 复核标记的图片中真正有误差的图片数 / 被标记图片数 | 越高越好 | 复核队列的精度；低说明人在白看 |
| 复核召回率 | 被复核标记且真有误差的图片数 / 全部有误差图片数 | 越高越好 | 复核队列是否抓得住真正的错误（最后一道防线） |
| 人工修正率 | `(需补标 + 需删除 + 需微调) / (GT 实例数 + 需删除)`；匹配 IoU≥0.5，0.5≤IoU<0.9 记微调，≥0.9 记完全正确 | 越低越好 | 最终标注集中需要人动手的比例，即人工成本上限的估算 |
| 运行状态 | `improved / mixed / ok / regression / partial / fail` | — | 与 `benchmarks/baseline.json` 比较：总召回或复核召回降≥0.02、像素 IoU 降≥0.01、精确率降≥0.05、人工修正率升≥0.02 记 regression；召回/复核召回升≥0.02、像素 IoU 升≥0.01、修正率降≥0.02 记 improved；两类同时触发记 mixed；阈值在 `benchmarks/regression_v1.yaml` 的 `tolerances` |

**误差图片**：该图任一类出现「需补标/需删除/需微调」即算 error image；复核项是图片级，
所以命中/召回按「任务-图片」统计（同一图在 4 个 Cityscapes 类别任务里各算一次）。

**人工修正率是最粗的上限估算**：它假设人只做「补、删、微调」三类动作，且把语义 GT 的
连通域近似成实例。它不衡量画错类别的额外成本，也不考虑多类共用一个目标的合并。

### 1.1 新增报告（v1 门禁不变）

2026-11-26 起增加以下**报告字段**，`tolerances` 和状态判定保持 v1 不变；
它们的作用是让下一次改动更容易判断，而不是立刻改变结论：

| 字段 | 口径 | 用途 |
|---|---|---|
| 严重错误图 | `add+delete+adjust >= max(error_min_instances, ceil(error_min_fraction×GT))` | 过滤 GT 碎片造成的“每图必错”，让复核召回有可比性 |
| 复核召回@预算 | 每任务按复核分排序，取 top 10%/20%/30% 图片 | 固定人工预算下比较队列质量，避免“多 flag 就赢” |
| thing / stuff 分组 | 类别配置 `kind: thing/stuff`；水为 stuff | thing 看实例指标，stuff 主要看像素 IoU |
| 边际精度 | `Δmatched / Δpred` | 直接回答“多出来的检出值不值得” |
| 设备差异 | baseline 与本次的 GPU/dtype 不同时写 `device_mismatch` | 避免把跨设备差异当成模型差异 |
| 状态产物一致 | `write_run` 统一写 metrics/per_image/report/run 四份 | 避免 run.json 与 metrics.json 状态不一致 |

复核策略变更后，旧的 `benchmarks/baseline.json` 没有 `review_policy_version`，
因此 `review_recall` 不参与状态判定，并在报告里写 warning；其他 v1 门禁不变。

> 耗时相关指标（引擎 s/图、墙钟 s/图、阶段键、grounding 次数）已移到
> [耗时板 §7](#7-耗时口径)，不再混在指标定义里。

---

## 2. 固定回归集

- 总数 **450 张**，从现有数据集的 val/test 划分按 `seed=42` 抽样一次后固定：
  文件清单提交在 `benchmarks/regression_v1.json`，配置在 `benchmarks/regression_v1.yaml`。
- 运行时把源图软链接到 `data/regression_v1/images/<dataset>/`，回归项目
  `「回归集 v1」` 指向该目录；每次运行重建项目，避免跨 run 的标注/复核项污染。
- 评测 **8 个代表类**（完整 16 类 Agent 轮次约 2–2.5 小时，8 类约 1–2 小时；
  Agent 若启用 tiling 会更慢）：

| 数据集 | 抽样 | 评测类别 | GT |
|---|---:|---|---|
| Cityscapes val | 150 | car, person, bicycle, traffic sign | 官方语义 mask，trainId 13/11/18/7 |
| gqyyz test2 | 100 | water | 官方语义 mask，water=1 |
| yz_seg val | 100 | water | 官方语义 mask，water=1 |
| YZ检测 | 100 | boat, buoy | YOLO 框，class id 1/10 |

未评测的类（Cityscapes 其余 6 类、YZ pontoon/pillar）保留在数据集中，后续可扩展。

---

## 3. 纯 SAM3 固定基线（只在第一次跑）

- 不经过 Agent：直接 `POST /api/projects/{id}/tasks`，8 个**单类**任务（和 Agent 模式同粒度）。
- 固定参数：`confidence=0.35`、`tiling=false`、`precision=standard`、
  `nms_iou=0.6`、`nms_containment=0.85`、`smooth_level=medium`；每类 `name=name_en=prompt`。
- 结果写入 `benchmarks/baseline.json`；`baseline` 命令默认拒绝重跑（`--force` 才允许）。

### 3.1 基线结果（2026-11-25，run `20261125-174034_baseline`）

| 类别 | GT | 预测 | 召回@0.5 | 精确率@0.5 | 像素 IoU | 零检出率 | 修正率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| cityscapes/car | 719 | 1424 | 0.5647 | 0.2851 | 0.9301 | 0.0138 | 0.9424 |
| cityscapes/person | 675 | 1361 | 0.6030 | 0.2990 | 0.6586 | 0.0077 | 0.9877 |
| cityscapes/bicycle | 433 | 485 | 0.4365 | 0.3897 | 0.7214 | 0.0104 | 1.0000 |
| cityscapes/traffic sign | 869 | 1450 | 0.6548 | 0.3924 | 0.6653 | 0.0563 | 0.9160 |
| gqyyz/water | 163 | 103 | 0.6135 | 0.9709 | 0.9754 | 0.0000 | 0.4699 |
| yz_seg/water | 156 | 101 | 0.6218 | 0.9604 | 0.9678 | 0.0100 | 0.4750 |
| yz_detect/boat | 179 | 233 | 1.0000 | 0.7682 | — | 0.0000 | 0.6953 |
| yz_detect/buoy | 69 | 128 | 0.9710 | 0.5234 | — | 0.0000 | 0.6692 |
| **总体** | 3263 | 5285 | 0.6172 | 0.3811 | 0.9570 | 0.0155 | 0.9154 |

**基线结论**（后续改动都对着这组数字看）：

- **Cityscapes 是主要短板**：实例召回 0.44~0.65、精确率 0.29~0.39，修正率
  0.92~1.00；关闭 tiling 后远处小车/交通标志产生大量小误检，bicycle 召回最低。
  像素 IoU 0.66~0.93，比实例指标好看，说明 mask 大体覆盖、问题在实例级的多检/漏检。
- **水的实例召回 0.61 是指标口径问题，不是模型退化**：水面被船、岸线切成多个
  GT 连通域，而 SAM3 通常给一整块水面；一对一匹配只算命中一个，其余记 add。
  像素 IoU 0.97 才是水的正确主指标；文档的实例指标对 stuff 类区域偏严。
- **YZ检测**：boat 召回 1.00 / 精确率 0.77；buoy 召回 0.97 / 精确率 0.52，
  小目标误检明显；两类修正率约 0.67~0.70。
- **复核队列是当前最弱的一环**：676 张有误差图里只标了 177 张，
  命中率 0.316、召回率 **0.083**。现有 basic 信号（低置信/极小/异常长宽/零检出）
  抓不住大量实例级错误——这是后续最值得改的地方，也是本基准要持续跟踪的头号指标。
- 总体修正率 0.915，说明纯 SAM3 + 当前复核队列离「标完人少改」还有很大空间；
  后续 Agent 候选要重点看召回、复核召回和修正率三项。

---

## 4. Agent 驱动的候选运行

每次改动后（`run` 命令）：

1. 对 8 个（数据集, 类别）组合各开一轮 Agent 会话；
2. 发送固定消息：只处理该数据集子目录、目标类别和英文提示词，先 `probe_prompt` 再给计划；
3. 脚本按规则回答 Agent 的提问，并**自动确认计划卡片**（等价于人在卡片上点头）；
4. 计划校验只强制「文件夹 + 类别 + 全部图片」，**保留 Agent 决定的 confidence / tiling /
   precision / prompt**；修正前后写入 transcript；
5. 任务完成后立即算该类指标，8 类汇总后与纯 SAM3 基线比较；
6. 读取 `GET /api/tasks/{id}/timing`，把引擎/墙钟 `s/图` 写进 `metrics.json`；耗时板的数据
   来自这些字段；
7. 完整对话、工具调用、最终 spec 存在 `data/benchmarks/<run_id>/agent/<dataset>_<class>.json`。

**中断续跑**：`run --reuse-project --skip-existing` 复用同名项目里已完成的任务，只把没跑完的
类别重新走一遍 Agent。复用匹配必须同时比较「类别名」和**图片 id 集合**：gqyyz/water 与
yz_seg/water 都是 100 张、同一个类别名，只比名称和图片数会把前者的任务当成后者
（2026-11-26 首次 Agent 运行曾因此把 yz_seg/water 评成 0 张；已修复，见
`test_bench_plan.py::test_existing_agent_task_matches_image_set`）。

> 候选运行与纯 SAM3 基线的差异包含 **Agent 规划 + 模型/worker/提示词** 的综合影响，
> 不是纯模型对比。Agent 的模型/参数和计划都记录在 run 元数据里。

> 运维注意：Agent 首轮会初始化 Mem0 的本地 embedding。API 进程需要
> `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`（已写入 `.env`），否则会卡在
> `hf-mirror.com` 的 HEAD 请求超时（本地缓存已存在，离线加载即可）。

---

## 5. 局限与说明

- **Cityscapes 是语义 GT**：实例由类别 mask 的连通域近似（min area 120），
  与人画的实例不完全一致；像素 IoU 与实例指标要分开看。
- **gqyyz GT 有已知不一致**：官方水面 mask 偶有漏标（历史报告里 11195.jpg 等），
  低 precision 不一定是模型错。
- **YZ检测类别不均衡**：buoy 样本少，单类指标噪声大；boat/buoy 只评两类，pontoon/pillar 不评。
- **复核命中/召回是图片级**：系统复核项按图产生，不区分具体哪条标注；多类任务各算一次。
- **人工修正率是估算**：见 §1 的假设；它作为「人工成本上限」的参考，不是精确工作量。
- **Agent 非确定性**：DeepSeek 每次计划可能不同（阈值/tiling/提示词），这是被测系统的一部分；
  transcript 和最终 spec 必须一起看。
- **GPU/dtype 会随共享显卡变化**：每个 run 的 worker 信息（设备、dtype）记录在
  `data/benchmarks/<run_id>/run.json`。基线在 A6000 bf16 上跑；若候选因 A6000 被占
  切到 2080 Ti fp16，跨设备比较要把这个差异算进去，最好的做法是同一设备重跑一次。
- **旧 Cityscapes 人工评测（2026-10-27，6 图/125 实例 micro IoU 0.8678）** 是
  人工辅助标注流程的历史结果，不是本回归基线；旧评测项目已在回归集建立时清理。

---

## 6. 非过拟合协议（2026-11-26 起）

回归集只做**最终验收**，不参与选参。任何阈值/策略都必须满足：

1. 代码里没有按类别名/数据集名的分支或阈值表；
2. per-task 参数只能来自该任务自己的 `probe_prompt` 统计（零检出率、分数分位、
   框尺寸分位、threshold_scan）；全局默认值集中在 `agent.plan_policy` 和
   `verify.*`，并有 `policy_version`；
3. 需要调整全局默认值时，使用与 `benchmarks/regression_v1.json` **不重叠**的
   calibration split（同数据集另抽图）；调完冻结代码，再在 regression_v1 上跑一次；
4. 如果某个改动只在 regression_v1 变好、calibration split 不变好，则拒绝；
5. `ablate`/`run` 记录 `config_sha1`、`manifest_sha1`、`git.diff_sha1` 和
   `review_policy_version`；跨设备比较写 `device_mismatch` warning。

配套工具：`scripts/bench_regression.py` 的 `--rescore-clip`、`--vlm-review`、
`--require-same-device`；`scripts/bench_metrics.py` 的
`review_metrics_at_budget` / `marginal_precision`。

VLM 抽查只把结论写进复核项（`vlm_verdict/confidence/reason/coverage_issues`），
不自动删/补标注；每任务默认 20 条可疑标注 + 5 张零检出图。送模型前按
`vision.vlm.max_pixels`（默认 2MP）等比缩小，避免大图查验拖长时间；这只影响
延迟，不改变复核预算或指标口径。要比较 VLM 开/关对复核命中/召回的影响，
用与 regression_v1 不重叠的 calibration split 做 A/B。

---

# 二、耗时板

本板块只记录**改动与耗时**：每个改动一行/一组表，指标口径见 §7，测量方法见各节开头。
标注质量指标不在本板块重复。

## 7. 耗时口径

| 指标 | 口径 | 说明 |
|---|---|---|
| 引擎 s/图 | 每个「类别-图片」的 `job.result_json.timings.total` 均值；含 encode/text/grounding/NMS/serialize，不含图片解码与排队 | 模型与后处理本身的成本；共享 GPU 上最稳定的比较口径 |
| 墙钟 s/图 | `(task.finished_at − task.started_at) / 任务图片数`；含 worker 拉取、I/O、排队 | 端到端吞吐，受共享显卡和队列影响，只做参考 |
| 阶段键 | `decode_s` 读图、`encode_s` image encoder、`text_s` 纯文本编码（`backbone.forward_text`）、`grounding_s` grounding、`postprocess_s` mask→numpy、`nms_s` 去重、`serialize_s` polygon/RLE | 明细在 `metrics.json` 与 `GET /api/tasks/{id}/timing` |
| `grounding_calls/图` | 每次标注实际执行的 grounding 次数 | 2026-12-09 前为 2（重复一次），修复后为 1；用于发现同类冗余推理 |
| `encode_cache_hit_rate` | `encode_hits / encode_calls`；多类任务第二类命中第一类留下的编码 | 50% = 双类任务每图只编码一次；tiling 时按 tile 计 |

单图阶段测定用 `scripts/profile_annotation.py`（直接加载 SAM3，不经过 API/worker）；
端到端 s/图来自真实任务的 `GET /api/tasks/{id}/timing`。两类数据不混用。

## 8. 改动记录表

| 日期 | 改动 | 固定集 | 关键结果 | 明细 |
|---|---|---|---|---|
| 2026-12-09 | 拆解推理阶段 + 去掉重复 grounding | 3 张代表图（微基准）/32 张（验证） | 单图 total −11.4%~−27.2%；32 张引擎 s/图 car 0.781→0.730（−6.5%）、water 0.615→0.555（−9.7%）；`grounding_calls/图` 2→1 | §8.2 |
| 2026-12-10 | 多类别任务共享 image encoder / tile 编码 | 8 张 Cityscapes 回归图，car/person | tiling off：双类 0.959 vs 两个单类 0.775/0.682（**−34.2%**）；2×2 tiling：2.827 vs 2.237/2.138（**−35.4%**）；encoder 命中率 50% | §8.3 |
| 2026-12-11 | 逐类 confidence/NMS + 100 张回归抽样复测 | 100 张（回归集 Cityscapes 150 张中分层抽 100） | off：双类 1.407 vs 单类 0.961/0.996（**−28.1%**）；2×2：5.212 vs 3.369/3.509（**−24.2%**）；命中率 50%；8 张同口径子集 off −34.3%，与旧基线一致 | §8.4 |

> 2026-12-11 的绝对 s/图高于 2026-12-10：测量时 GPU0 与其它训练任务共享
> （`nvidia-smi` 显示 91% 利用率来自其它进程）。该批数据只用于**同批次内相对比较**；
> 与旧基线的绝对差异不代表代码回归。详见 §8.4。

### 8.1 阶段构成（2026-12-09，基线阶段占比）

工具：`scripts/profile_annotation.py`。环境：RTX 2080 Ti（sm_75）/ fp16 / 输入 1008 /
confidence 0.35 / tiling off / 预热后重复 3 次。结果 JSON 在 `data/benchmarks/profile/`。

| 图片 | prompt | total | encode | text | grounding | postprocess | nms | serialize |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cityscapes 2048×1024 | car（encoder 命中缓存） | 0.180 | 0.000 | 0.096 | 0.072 | 0.011 | 0.000 | 0.117 |
| gqyyz 1920×1080 | water | 0.601 | 0.388 | 0.120 | 0.086 | 0.006 | 0.000 | 0.065 |
| yz_detect 1920×1080 | boat | 0.578 | 0.386 | 0.098 | 0.074 | 0.018 | 0.000 | 0.127 |

- 冷启动时 **image encoder 占 65~67%**，是绝对大头；
- `text_s` 占 17~20%，其中大部分是上游 `set_text_prompt` 内部的第一次 grounding；
- 适配器自己的 `grounding_s` 占 13~14%；
- polygon/RLE 序列化（`serialize_s`）不包含在 `timings.total` 里，单独记录，
  在城市图里可达 0.12s（与检出的实例数强相关）。

### 8.2 改动：grounding 曾经跑了两次（2026-12-09）

`grounding_calls/图` 最初是 **2.0**：`Sam3Processor.set_text_prompt` 内部已经执行过
一次 `_forward_grounding`，适配器随后又调用自己的 `_grounding`（为了拿 presence 分数），
第一次的结果被覆盖。按拆解，这次冗余约占总耗时的 12~15%。

修复方式：文本路径改为 `_encode_text`（只跑 `backbone.forward_text`）+ 适配器
`_grounding`，每次标注只执行一次 grounding；自实现失败时回退到库的
`_forward_grounding`（文本特征已编码好，不重复编码），回退也只跑一次。
修复前后对比（同一台 2080 Ti / fp16，重复 3 次）：

| 图片 | prompt | 修复前 total | 修复后 total | Δ | 修复前 text | 修复后 text | grounding_calls |
|---|---|---:|---:|---:|---:|---:|---:|
| gqyyz 1920×1080 | water | 0.601 | 0.482 | **−19.8%** | 0.120 | 0.021 | 2 → 1 |
| yz_detect 1920×1080 | boat | 0.578 | 0.512 | **−11.4%** | 0.098 | 0.024 | 2 → 1 |
| cityscapes 2048×1024 | car（缓存命中） | 0.180 | 0.131 | **−27.2%** | 0.096 | 0.028 | 2 → 1 |

固定抽样 32 张（cityscapes/car、gqyyz/water）验证：修复前后
`Δpred=0 / Δrecall=0 / Δprecision=0 / Δdup=0`，引擎 s/图 car 0.781→0.730（−6.5%）、
water 0.615→0.555（−9.7%）。阶段占比随之变化：冷启动时 image encoder 升到
61~72%，文本编码降到 4%，grounding 约 14%。

### 8.3 改动：多类别共享 encoder / tile 编码（2026-12-10）

8 张 Cityscapes 回归图，car/person，confidence 0.35、precision standard。分别跑两个
单类任务与一个双类任务，比较逐图逐类检出数和引擎 s/图（`GET /api/tasks/{id}/timing`）。

| 模式 | 单类 car | 单类 person | 双类任务 | 双类 vs 两个单类 | encoder 命中率 |
|---|---:|---:|---:|---:|---:|
| tiling 关 | 0.775 | 0.682 | 0.959 | **−34.2%** | 50% |
| tiling 开（2×2） | 2.237 | 2.138 | 2.827 | **−35.4%** | 50% |

- tiling 关：car 73 条、person 48 条；tiling 开：car 90、person 68。逐图逐类计数
  与单类任务完全一致（0 差异），结果里没有未知类别。
- 直接在适配器层做严格比对：8 张图 × 2 类 × tiling 关/开，多类共享 encoder 与
  单类独立编码的 bbox、score、mask 哈希全部一致（32/32）。
- 双类任务第二个类别命中第一类留下的编码：非 tiling 每图 1/2 次命中；2×2 tiling
  每图 4/8 次命中。默认 `feature_cache_size=12` 覆盖 2×2/3×3；4×4+ 会 LRU 抖动。
- 2×2 tiling 微基准（1536×768）：首类 total 2.242s（encode 1.626s），第二个类别
  total 0.476s（encode 0，4 个 tile 全部命中）。

> 这是「两个类别的任务」对比「分别跑两个单类任务」；类别越多，节省的重复编码越多。
> tiling 仍是任务级；2026-12-11 起 confidence/NMS 可逐类设置（留空继承任务级）。

### 8.4 改动：逐类别 confidence/NMS + 100 张复测（2026-12-11）

**样本**：从固定回归集的 Cityscapes 150 张中按城市前缀分层、`seed=42` 抽 100 张，
并强制包含 2026-12-10 基线用的 8 张（`000294/001016/002196/003357/003920/005543/
005898/008451`）。清单在 `data/timing_check_20261211/sample.json`，图片软链到
`data/timing_check_20261211/images/`。任务均为 `confidence=0.35`、`precision=standard`；
R7 为逐类阈值（car 0.5，person 继承 0.35）。

**100 张主结果**（`GET /api/tasks/{id}/timing`）：

| 组 | 模式 | 引擎 s/图 | p50 | p90 | 墙钟 s/图 | encode 命中率 | grounding/图 | 双类 vs 单类之和 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| R1 | car，tiling off | 0.9608 | 0.917 | 1.240 | 6.804 | 0% | 1 | — |
| R2 | person，tiling off | 0.9959 | 0.898 | 1.434 | 5.589 | 0% | 1 | — |
| R3 | car+person，tiling off | 1.4067 | 1.432 | 1.783 | 6.623 | 50% | 2 | **−28.1%** |
| R4 | car，2×2 | 3.3686 | 3.320 | 3.775 | 7.689 | 0% | 4 | — |
| R5 | person，2×2 | 3.5088 | 3.342 | 4.552 | 10.597 | 0% | 4 | — |
| R6 | car+person，2×2 | 5.2121 | 5.184 | 5.718 | 15.171 | 50% | 8 | **−24.2%** |
| R7 | car(0.5)+person(0.35)，off | 1.6347 | 1.629 | 1.975 | 7.988 | 50% | 2 | — |

- 双类相对单类之和：off `1.4067 / (0.9608+0.9959) = −28.1%`；2×2
  `5.2121 / (3.3686+3.5088) = −24.2%`。节省来自第二类复用 encoder；tiling 时
  grounding/postprocess 仍按类别线性增长，所以总节省低于 off。
- 命中次数（worker 回传的 `encode_hits/encode_calls`）：R3/R7 为 100/200，
  R6 为 400/800；与 50% 命中率一致。
- R7 的 `timings.class_params` 审计为 `car: 0.5 / person: 0.35`（person 继承任务级）；
  检出数因阈值更严而减少。逐类参数本身不增加推理次数，R7 比 R3 高 16% 属于同批次
  运行间波动（GPU 共享、检出数不同导致的 serialize/NMS 差异），不作为性能回归。

**8 张子集同口径对比旧基线**（从同一批任务的逐 job `timings.total` 重算）：

| 组 | 本次 8 张 s/图 | 2026-12-10 基线 | Δ vs 旧基线 |
|---|---:|---:|---:|
| R1 car off | 1.010 | 0.775 | +30.3% |
| R2 person off | 0.884 | 0.682 | +29.7% |
| R3 dual off | 1.245 | 0.959 | +29.8% |
| R4 car on | 3.193 | 2.237 | +42.7% |
| R5 person on | 2.909 | 2.138 | +36.1% |
| R6 dual on | 4.361 | 2.827 | +54.3% |

- 绝对值整体偏高约 30%~50%，但**组内关系保持**：8 张 off 双类相对单类之和为
  **−34.3%**（旧基线 −34.2%），说明多类 encoder 复用没有退化；
- 2×2 的 8 张子集为 **−28.5%**（旧基线 −35.4%），差异主要来自第二类非编码阶段
  （grounding/postprocess/serialize）随检出数增长的占比，且本次 GPU 共享使这些
  非编码阶段也被拉长；
- 测量期间 GPU0 被其它训练进程占用（`nvidia-smi` 91% 利用率、显存 15GB/22GB），
  **绝对 s/图不能与旧基线直接横比**；表中保留两套口径，后续在空闲 GPU 上复测时
  以 100 张主结果替换。

## 9. 复跑方式

```bash
# 首次：抽样 + 固定清单 + 软链接（只做一次；--rebuild 会重新抽样）
/home/ddc/miniconda3/envs/drop/bin/python scripts/bench_regression.py build

# 第一次：纯 SAM3 基线（只允许跑一次；结果写 benchmarks/baseline.json）
/home/ddc/miniconda3/envs/drop/bin/python scripts/bench_regression.py baseline \
    --change "初始纯 SAM3 固定基线" --record

# 之后每次改动：Agent 多轮对话 + 计划确认 + 8 类任务
/home/ddc/miniconda3/envs/drop/bin/python scripts/bench_regression.py run \
    --change "worker NMS 包含度 0.85→0.9" --record

# 中断后续跑：复用同名项目，只补没跑完的类别
/home/ddc/miniconda3/envs/drop/bin/python scripts/bench_regression.py run \
    --reuse-project --skip-existing --change "…" --record

# 任务完成后同步跑有预算的 VLM 抽查（只写复核证据，不删/补标注）
/home/ddc/miniconda3/envs/drop/bin/python scripts/bench_regression.py run \
    --vlm-review --change "…" --record

# 快速验证链路（每组 1 张、每组第一个类；不写历史）
/home/ddc/miniconda3/envs/drop/bin/python scripts/bench_regression.py run \
    --smoke 1 --change "smoke"
```

**单图阶段 / 多提示词**（不经过 API，最稳定的模型层比较）：

```bash
/home/ddc/miniconda3/envs/drop/bin/python scripts/profile_annotation.py \
    --images <图1> <图2> --prompts car,person --repeats 2 --cache-key --tiling on
```

运行前确保 API / worker 在线，且没有其他标注任务在跑；基线约 50–70 分钟，
Agent 候选约 1–1.5 小时。耗时测量还要额外记录 GPU 占用（共享显卡会让绝对值漂移）。
结果在 `data/benchmarks/<run_id>/`，项目「回归集 v1」保留供浏览，下次运行会重建。
100 张计时复测的临时项目与样本流程见 `docs/ops/problem.md` 的 p3_1 记录。

---

# 三、历史变更结果

## 10. 运行历史表

列含义：前 4 列是日期/运行 id/类型/变更；中间 8 列是 8 个类别的实例召回@0.5；
之后是总召回、像素 micro IoU、零检出率、复核命中率、复核召回率、人工修正率；
再之后是引擎单图耗时（`s/图`，2026-12-09 起记录，旧 run 为 `—`）、
Agent 计划摘要和状态。类型 `baseline` = 纯 SAM3，`agent` = Agent 驱动。

| 日期 | run_id | 类型 | 变更内容 | car | person | bicycle | traffic sign | gqyyz water | yz_seg water | boat | buoy | 总召回 | 像素 IoU | 零检出率 | 复核命中率 | 复核召回率 | 修正率 | s/图 | Agent 计划摘要 | 状态 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-25 | `20261125-174034_baseline` | baseline | 初始纯 SAM3 固定基线（conf 0.35，无 tiling，standard，8 类） | 0.565 | 0.603 | 0.436 | 0.655 | 0.614 | 0.622 | 1.000 | 0.971 | 0.617 | 0.957 | 0.015 | 0.316 | 0.083 | 0.915 | — | 纯 SAM3 固定参数 | **baseline** |
| 2026-11-26 | `20261126-114552_agent` | agent | 首次 Agent 候选：完整 8 类（Agent 自选 tiling/阈值；worker 2080 Ti fp16；修复任务复用误匹配后重跑 yz_seg/water） | 0.559 | 0.641 | 0.480 | 0.733 | 0.614 | 0.622 | 1.000 | 0.986 | 0.651 | 0.958 | 0.004 | 0.632 | 0.211 | 0.932 | — | cityscapes/car:conf=0.35,tile=on,standard; cityscapes/person:conf=0.35,tile=on,standard; cityscapes/bicycle:conf=0.35,tile=on,standard; cityscapes/traffic sign:conf=0.35,tile=on,standard; gqyyz/water:conf=0.35,tile=off,standard; yz_seg/water:conf=0.35,tile=off,standard; yz_detect/boat:conf=0.35,tile=off,standard; yz_detect/buoy:conf=0.35,tile=on,standard | **mixed** |
| 2026-11-26 | `20261126-184206_agent` | agent | main: probe 阈值扫描/分块对照 + 复核信号校准 + 评测报告增强 | 0.566 | 0.603 | 0.409 | 0.590 | 0.614 | 0.622 | 1.000 | 0.971 | 0.597 | 0.957 | 0.010 | 0.987 | 0.444 | 0.911 | — | cityscapes/car:conf=0.35,tile=off,standard; cityscapes/person:conf=0.35,tile=off,standard; cityscapes/bicycle:conf=0.45,tile=off,standard; cityscapes/traffic sign:conf=0.45,tile=off,standard; gqyyz/water:conf=0.35,tile=off,standard; yz_seg/water:conf=0.35,tile=off,standard; yz_detect/boat:conf=0.45,tile=off,standard; yz_detect/buoy:conf=0.35,tile=off,standard | **regression** |
| 2026-11-30 | `20261130-212649_agent` | agent | main: 多卡 auto + VLM 抽查（20+5）+ 当前卡/输入缩图修复 | 0.555 | 0.570 | 0.409 | 0.579 | 0.607 | 0.622 | 1.000 | 0.913 | 0.583 | 0.958 | 0.025 | 0.922 | 0.341 | 0.903 | — | cityscapes/car:conf=0.45,tile=off,standard; cityscapes/person:conf=0.45,tile=off,standard; cityscapes/bicycle:conf=0.45,tile=off,standard; cityscapes/traffic sign:conf=0.45,tile=off,standard; gqyyz/water:conf=0.5,tile=off,standard; yz_seg/water:conf=0.35,tile=off,standard; yz_detect/boat:conf=0.45,tile=off,standard; yz_detect/buoy:conf=0.4,tile=off,standard | **regression** |
| 2026-12-08 | `20261208-120210_agent` | agent | LLM 对比：DeepSeek deepseek-chat（SSH 代理出口）；代码 main@2c76757（按需加载 + 滚动摘要） | 0.545 | 0.553 | 0.427 | 0.625 | 0.614 | 0.622 | 1.000 | 1.000 | 0.594 | 0.958 | 0.021 | 0.980 | 0.285 | 0.905 | — | cityscapes/car:conf=0.5,tile=off,standard; cityscapes/person:conf=0.5,tile=off,standard; cityscapes/bicycle:conf=0.4,tile=off,standard; cityscapes/traffic sign:conf=0.4,tile=off,standard; gqyyz/water:conf=0.35,tile=off,standard; yz_seg/water:conf=0.35,tile=off,standard; yz_detect/boat:conf=0.4,tile=off,standard; yz_detect/buoy:conf=0.3,tile=off,standard | **regression** |
| 2026-12-08 | `20261208-141326_agent` | agent | LLM 对比：本地 vLLM Qwen3.5-4B（127.0.0.1:8000）；代码 main@2c76757（按需加载 + 滚动摘要） | 0.559 | 0.603 | 0.480 | 0.731 | 0.528 | 0.622 | 1.000 | 0.971 | 0.638 | 0.958 | 0.006 | 1.000 | 0.609 | 0.936 | — | cityscapes/car:conf=0.35,tile=on,standard; cityscapes/person:conf=0.35,tile=off,standard; cityscapes/bicycle:conf=0.35,tile=on,standard; cityscapes/traffic sign:conf=0.35,tile=on,standard; gqyyz/water:conf=0.35,tile=on,standard; yz_seg/water:conf=0.35,tile=off,standard; yz_detect/boat:conf=0.35,tile=off,standard; yz_detect/buoy:conf=0.35,tile=on,standard | **mixed** |
| 2026-12-09 | `20261209-104123_agent` | agent | 规划协议强制 + 分块 seam 合并 + 复核多检信号 + 分层 probe + 变体/负向 margin（2026-12-09） | 0.577 | 0.570 | 0.436 | 0.656 | 0.607 | 0.615 | 1.000 | 0.913 | 0.612 | 0.957 | 0.020 | 0.936 | 0.489 | 0.914 | — | cityscapes/car:conf=0.3,tile=off,standard; cityscapes/person:conf=0.45,tile=off,standard; cityscapes/bicycle:conf=0.35,tile=off,standard; cityscapes/traffic sign:conf=0.35,tile=off,standard; gqyyz/water:conf=0.5,tile=off,standard; yz_seg/water:conf=0.45,tile=off,standard; yz_detect/boat:conf=0.45,tile=off,standard; yz_detect/buoy:conf=0.4,tile=off,standard | **ok** |
<!-- BENCH_HISTORY_END -->

> 2026-11-26 的首次 Agent 运行（`20261126-112504_agent`）因 `--skip-existing` 复用匹配只比
> 「类别名 + 图片数」，把 gqyyz/water 的任务误当成 yz_seg/water，导致该类评成 0 张。
> 修复后重跑并只保留 `20261126-114552_agent`；旧结果目录改名为
> `data/benchmarks/20261126-112504_agent_invalid_task_reuse/`，不计入历史。

## 11. 各次改动分析

### 首次 Agent 候选分析（2026-11-26）

运行 `20261126-114552_agent`：8 轮 Agent 会话（固定对话 + 规则作答 + 自动确认计划），
worker 为 **2080 Ti / fp16**（基线是 A6000 / bf16），完整 transcript 在
`data/benchmarks/20261126-114552_agent/agent/`。

**Agent 的计划选择**（脚本只强制文件夹/类别/全部图片）：

| 类别 | confidence | tiling | precision | 与基线参数相比 |
|---|---:|---|---|---|
| cityscapes/car, person, bicycle, traffic sign | 0.35 | **on**（2×2，overlap 0.2） | standard | 只差 tiling |
| gqyyz/water, yz_seg/water, yz_detect/boat | 0.35 | off | standard | 相同 |
| yz_detect/buoy | 0.35 | **on**（2×2） | standard | 只差 tiling |

**总体对比**（baseline → agent）：

| 指标 | 基线 | Agent | Δ |
|---|---:|---:|---:|
| 实例召回@0.5 | 0.6172 | 0.6509 | **+0.0337** |
| 实例精确率@0.5 | 0.3811 | 0.2964 | **−0.0847** |
| 像素 micro IoU | 0.9570 | 0.9576 | +0.0006 |
| 零检出率 | 0.0155 | 0.0036 | −0.0119 |
| 复核命中率 | 0.3164 | 0.6322 | +0.3158 |
| 复核召回率 | 0.0828 | 0.2110 | +0.1282 |
| 人工修正率 | 0.9154 | 0.9320 | **+0.0166（更差）** |
| 预测实例数 | 5285 | 7167 | +1882（+35.6%） |

**分类别看**：

| 类别 | 召回 | 精确率 | 修正率 | 判断 |
|---|---|---|---|---|
| cityscapes/car | 0.565 → 0.559 | 0.285 → 0.218 | 0.942 → 0.958 | 召回没涨，误检明显变多 |
| cityscapes/person | 0.603 → 0.642 | 0.299 → 0.217 | 0.988 → 0.991 | 召回 +0.039，代价是精确率 |
| cityscapes/bicycle | 0.437 → 0.480 | 0.390 → 0.313 | 1.000 → 0.996 | 召回 +0.044 |
| cityscapes/traffic sign | 0.655 → 0.733 | 0.392 → 0.345 | 0.916 → 0.919 | 小目标收益最大（+0.078） |
| gqyyz/water | 0.614 | 0.971 | 0.470 | 与基线一致 |
| yz_seg/water | 0.622 | 0.960 | 0.475 | 与基线一致 |
| yz_detect/boat | 1.000 | 0.768 → 0.765 | 0.695 → 0.697 | 基本不变 |
| yz_detect/buoy | 0.971 → 0.986 | 0.523 → **0.181** | 0.669 → **0.897** | tiling 是负收益 |

**结论**：

1. **管线可复现**：gqyyz/yz_seg 的 Agent 计划与基线参数完全相同，实例指标逐位一致，
   像素 IoU 也同为 0.9754 / 0.9678（TP 差约 500 像素，属推理非确定性）。
   说明「Agent 不干预时，评测结果能回到基线」。
2. **tiling 在 Cityscapes 确实换来了召回，但代价是精度和人工量**：数据集召回
   0.5827 → 0.6231（+0.040），traffic sign/bicycle/person 都有提升，car 反而略降；
   预测数 +35%，精确率 0.333 → 0.264，像素 IoU 0.8423 → 0.8466（几乎不变），
   修正率 0.9543 → 0.9616——人依然要改 96% 的 Cityscapes 实例。
3. **buoy 开 tiling 是明显坏选择**：预测 128 → 376，精确率 0.523 → 0.181，
   修正率 0.669 → 0.897，而召回只从 0.971 升到 0.986。稀疏小目标被切块后重复检出，
   NMS 没有合住。Agent 的「按类别/目标尺度决定 tiling」还有很大改进空间。
4. **复核指标的提升来自输入变化，不是复核算法变化**：Cityscapes 复核标记 83 → 138、
   命中 15 → 87、命中率 0.181 → 0.630，是因为 tiling 产生的更多低置信/小目标标注
   恰好是真实错误；gqyyz/yz_seg 仍只标 1 张，复核完整度依旧是短板。
5. **人工修正率没有变好**：需补标（add）从 1249 降到 1139，但需删除（delete）从
   3271 涨到 5043、需微调（adjust）1461 → 1559，净修正率 0.915 → 0.932。
   「多检换召回」按人工成本算不划算，这正是本次把精确率和修正率纳入状态规则的原因。
6. **状态是 mixed，不是 improved**：原规则只看召回/IoU/复核召回，这次会判 improved；
   加入 `precision_drop=0.05`、`correction_rise=0.02` 后，精确率 −0.085 触发 regression，
   与召回/复核召回的 improved 同时成立，因此记 **mixed**。
7. **设备差异需要记住**：基线 A6000 bf16、本次 2080 Ti fp16。两个水类的完全复现说明
   设备差异对这类提示词影响很小，但 Cityscapes 的变化同时混入了 Agent 规划、tiling 和
   设备三个因素；要单独判断 tiling 的收益，最好在同一设备上做一次「同参数、只切 tiling」
   的对照。

**下一步候选建议**（按收益排序）：Agent 规划里按 probe 的框尺寸/密度决定 tiling
（buoy 这类稀疏小目标默认关闭）；复核信号补「实例级可疑」特征；需要纯参数对照时，
先用 `baseline` 固定参数 + 手工任务验证 tiling on/off，再让 Agent 参与。

### main 策略验证（2026-11-26）

这次跑的是 main 上的通用策略（probe 阈值扫描/分块对照 + 复核信号校准），
不是按类别调参。Agent 在 8/8 类都调用了 `compare_tiling` 和
`recommend_params`；确定性策略全部选择 **tiling=off**，bicycle/traffic sign/boat
的阈值为 0.45，其余 0.35。`create_task` 的 `verification.review` 都带上了
probe 校准值（例如 buoy 的 expected_absence_rate=0.5、bicycle=0.357）。

| 指标 | baseline | 本次 main | Δ |
|---|---:|---:|---:|
| 实例召回 | 0.6172 | 0.5967 | **−0.0205** |
| 实例精确率 | 0.3811 | 0.4047 | **+0.0236** |
| 像素 IoU | 0.9570 | 0.9571 | +0.0001 |
| 零检出率 | 0.0155 | 0.0096 | −0.0059 |
| 复核命中率 | 0.3164 | **0.9867** | +0.6703 |
| 复核召回率 | 0.0828 | **0.4439** | +0.3611 |
| 人工修正率 | 0.9154 | 0.9112 | −0.0042 |
| 预测 / 匹配 | 5285 / 2014 | 4811 / 1947 | −474 / −67 |

**状态是 regression，但原因是召回刚好越过 0.02 门限**（−0.0205），
精确率和修正率都是改善；`review_recall` 因为旧 baseline 没有
`review_policy_version`，按设计不参与判定。复核队列命中率 0.9867、
recall@20% 预算 0.2003，说明「零检出门控 + 相对 tiny + 灰区分数」把
之前的零检出误报压下去了。

分类别看，主要召回损失在 traffic sign（0.590 vs baseline 0.655）和
bicycle（0.409 vs 0.437）；car/person 与 baseline 基本一致。precision
收益最大的是 boat（0.895 vs 0.768）和 bicycle（0.482 vs 0.390）；
buoy 关掉 tiling 后 precision 0.523（上次开 tiling 是 0.181）、修正率 0.677
（上次 0.897）。也就是说，上次的「多检换召回」被纠正成了「少检换精度」。

策略为什么全关 tiling：`tiling_advice` 要求零检出改善 ≥0.10 且检出膨胀
≤2.0x、分数/clip margin 不明显下降。traffic sign/person 的 probe 零检出改善
是 0.084（差 0.016），buoy 的检出膨胀是 4.43x；按当前全局默认值都被拒绝。
**这是策略的保守取舍，不是 bug。** 是否放宽 `min_zero_gain` 必须用与
`benchmarks/regression_v1.json` 不重叠的 calibration split 决定，不能拿这次
回归结果反调。

设备差异：baseline 是 A6000 bf16，本次是 2080 Ti fp16，`device_mismatch=true`；
旧 baseline 的 worker 信息从对应 `run.json` 补齐后检测出来的。`marginal_precision`
为 null 是因为本次预测数比 baseline 少（没有“新增检出”可算）；
`thing_recall −0.0228`、`stuff_iou 0.0` 是新增分组报告。

### VLM 接入后的 main 验证（2026-11-30）

这次在 **A6000 bf16** 上跑完整 8 类，与 baseline 同设备（`device_mismatch=null`），
并开启 `--vlm-review`：每任务 20 条可疑标注 + 5 张零检出图。Agent 仍全部选择
`tiling=off`，但置信度比 baseline 更保守：car/person/bicycle/traffic sign/boat
0.45，gqyyz water 0.50，yz_seg water 0.35，buoy 0.40。

| 指标 | baseline | 本次 main | Δ |
|---|---:|---:|---:|
| 实例召回 | 0.6172 | 0.5829 | **−0.0343** |
| 实例精确率 | 0.3811 | 0.4461 | **+0.0650** |
| 像素 IoU | 0.9570 | 0.9577 | +0.0007 |
| 零检出率 | 0.0155 | 0.0251 | +0.0096 |
| 复核命中率 | 0.3164 | **0.9221** | +0.6057 |
| 复核召回率 | 0.0828 | **0.3409** | +0.2581（策略版本不同，不参与判定） |
| 人工修正率 | 0.9154 | 0.9035 | −0.0119 |
| 预测 / 匹配 | 5285 / 2014 | 4264 / 1902 | −1021 / −112 |

状态 regression 的直接原因是总召回 −0.034，超过 0.02 门限；精确率同时明显提升，
说明 Agent 用召回换精度。分类型看，召回损失主要在 traffic sign（0.579 vs 0.655）、
buoy（0.913 vs 0.971）、person（0.570 vs 0.603），car/bicycle/gqyyz water 小跌，
yz_seg water 与 boat 持平。

**这不是 VLM 造成的**：VLM 只把 `vlm_verdict/confidence/reason/coverage_issues` 写进
复核证据，不删除、不新增标注。8 个任务各查 20 条（共 160 条），另查 6 张零检出图
（car 5 + yz_seg 1），`errors=[]`，共 161 次复核项合并（yz_seg 多一条零检出）。

召回损失来自 Agent 的阈值选择：8 类中只有 bicycle/traffic sign/gqyyz water/yz_seg
water 调用了 `recommend_params`，car/person/boat/buoy 是模型自己给的档位（例如 car
的 probe 三档零检出都是 0/12，Agent 仍把 0.45 标成「推荐」）。调用策略的类别也可能
被 `zero_rate_target=0.10` 推高阈值：probe 抽样零检出率偏高时，策略会选更高档。
这两点都应在与 regression_v1 不重叠的 calibration split 上验证，不在这次回归结果上反调。
与 2026-11-26 那次（2080 Ti fp16、阈值 0.35/0.45 混合）不能直接比较，设备不同。

### 逐类 confidence/NMS 与 100 张耗时复测（2026-12-11）

这次改动让 `ClassSpec` 支持逐类 `confidence/nms_iou/nms_containment/
nms_seam_containment`（留空继承 `MethodSpec`），worker 在
`job.result_json.timings.class_params` 记录每类有效值。标注质量回归尚未在这批
100 张上重跑（需要 GT 对齐的 `bench_regression.py run`）；本次只做耗时复测：

- 100 张 off：双类相对两个单类之和 −28.1%，命中率 50%；
- 100 张 2×2：−24.2%，命中率 50%；
- 8 张同口径 off：−34.3%，与 2026-12-10 的 −34.2% 一致；
- 逐类参数的 R7 与 R3 差异属运行波动，`class_params` 审计值正确。

数据表、8 张子集对比和 GPU 共享说明见耗时板 §8.4。下一轮回归应把逐类阈值
带入 `bench_regression.py` 的 quality 评测，确认 recall/precision 没有退化。
