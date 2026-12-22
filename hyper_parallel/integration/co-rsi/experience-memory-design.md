# Co-RSI 经验记忆设计方案

## 范围

本文定义 Co-RSI 短期经验记忆的结构、抽取、保存和使用方式。长期记忆的存储位置、环境变量配置、跨任务检索以及通用经验提炼流程留待后续讨论和设计，本阶段不实现。

## 记忆分层

- **短期记忆**归属于单次实验，保存在该实验输出目录的 `experience.json`。
- **长期记忆**计划保存在固定位置，并通过环境变量指定路径。长期记忆将容纳不同任务的短期记忆及从这些记录中提炼的通用经验。其格式、抽取和检索规则另行设计。
- 每次进入 Agent stage 前，全量加载当前实验中同名 stage 的已校验历史，并按显式阶段依赖加载必要的上游记忆，加入该 stage 的 prompt。不把全部阶段记忆无差别注入所有阶段。长期记忆检索在其设计确定后加入。

## 实验上下文

`experience.json` 文件级上下文记录本实验共同的运行条件：

- `environment` 描述运行环境，在可获得时记录硬件和软件版本。
- `model` 标识实验使用的模型。
- `dataset` 标识实验使用的数据集。

这些信息在文件头记录一次，不在每条 stage 记忆中重复。信息来源限于任务配置或可检查的环境元数据。无法获得的值明确记录为未知，不根据模型猜测。

## Stage 记忆

每个 stage 都沉淀一条短期记忆。Agent 驱动的阶段从对应 chat 和阶段产物中抽取，纯评测阶段由程序根据评测结果及评测 ID 生成，因为这些阶段没有 Agent chat。覆盖准备、诊断、优化、评测和经验总结阶段。`stage` 使用实际阶段名，例如 `prepare_model_analysis`、`prepare_model_integration`、`prepare_single_device_check`、`prepare_distributed_check`、`diagnose`、`optimize`、`train`、`val` 和 `experience`。

每条记忆包含由程序生成的身份和生命周期字段：

- `stage`：阶段名称。
- `run_id`：实验运行 ID。
- `session_id`：阶段 chat UUID；没有 Agent chat 的评测阶段为 null，并用 `evaluation_id` 标识。
- `status`：阶段最终状态。
- `started_at`、`duration_s`：阶段开始时间和耗时，可用时记录。
- `attempt_id`：关联搜索轮次，不适用时为 null。
- `parent_id`、`candidate_id`：适用时关联父版本和候选版本。
- `evaluation_id`、`result_summary`：适用时关联评测 ID 和结果摘要。

每条记忆还包含从 chat 和证据中抽取的知识字段：

- `reference`：证据内容、来源和不确定性。
- `change`：实际改动及相关的前后行为。
- `expectation`：事前陈述的预期，不得从结果倒推。
- `actual`：观察到的结果及其与预期的关系。
- `experience`：可复用的经验及其有效条件。
- `decision`：本阶段作出的方案选择及理由。
- `limitations`：证据缺口、不确定性和适用边界。
- `evidence`：chat 和相关阶段产物的路径引用，不复制完整日志。

身份和生命周期字段由程序负责且具有权威性，经验抽取 Agent 不得改写。Agent 根据阶段 chat、最终回复、提示词、声明产物和关联证据填充知识字段。纯评测阶段的知识字段由程序根据结果填充，不能从无 chat 阶段推测 Agent 决策。没有证据支持的内容标为未知或不适用，不得编造。

## 抽取与校验

Stage 到达终态后抽取记忆，以便获得最终状态和耗时。Agent 阶段的抽取输入包括该 stage 的 `chat.jsonl`、最终回复、提示词、声明产物以及必要的关联证据。纯评测阶段直接记录正式评测报告。写入前校验必需字段、run/stage/session 身份、证据引用和 JSON 结构。

抽取失败应将该 stage 标记为记忆不可用，不改变原 stage 的执行结果。写入过程不得以部分内容覆盖已有有效的 `experience.json`。

## 使用方式

每次调用 Agent stage 前，加载当前实验中该 stage 的全部已校验历史，不按状态、轮次或数量截断；同时加载下表显式列出的上游阶段记忆。上游阶段同样保留已有的全部记录，包括失败记录，避免只取最近成功而丢失决策背景。记忆按文件中的原始顺序注入，每条只出现一次，保留原始 stage、状态、attempt、快照和证据引用。

下表中“全部准备阶段”指 `prepare_model_analysis`、`prepare_model_integration`、`prepare_single_device_check` 和 `prepare_distributed_check`。

| 消费阶段 | 额外加载的上游阶段 | 用途 |
| --- | --- | --- |
| `prepare_model_analysis` | 无 | 使用自身调研历史 |
| `prepare_model_integration` | `prepare_model_analysis` | 继承模型特征、适配约束和方案理由 |
| `prepare_single_device_check` | `prepare_model_analysis`、`prepare_model_integration` | 核对适配意图、改动和待验证问题 |
| `prepare_distributed_check` | 前三个准备阶段 | 继承适配约束、单卡结论和未覆盖边界 |
| `baseline_repair` | 全部准备阶段、`baseline` | 依据准备约束和基线失败事实修复 |
| `diagnose` | 全部准备阶段、`baseline`、`baseline_repair`、`train`、`val` | 结合已验证条件、修复背景和历史评测分析瓶颈 |
| `optimize` | 全部准备阶段、`baseline`、`baseline_repair`、`train`、`val`、`diagnose` | 依据约束、诊断方案和评测经验实施优化 |
| `experience` | 全部准备阶段、`baseline`、`baseline_repair`、`train`、`val`、`diagnose`、`optimize` | 总结阶段决策链及其有效条件 |

依赖集中定义在 `prompts/checks.py` 的 `STAGE_MEMORY_DEPENDENCIES`，按表直接筛选，不递归扩展。未配置依赖的阶段仅加载同名历史；旧格式映射的 `attempt` 记忆不自动注入其他阶段。纯评测阶段没有 Agent prompt，不因记忆加载而改变评测输入或评分规则。阶段记忆抽取也使用同一筛选规则，但抽取对象始终是本次 `record.stage`，不得把上游阶段事实归为本阶段行为。

Agent 按记录的 stage 区分本阶段历史与上游结论。上游记忆解释约束、决策理由和待验证问题，正式阶段产物仍是事实依据。使用前核对 status、attempt、快照及证据引用：历史失败用于了解风险，历史成功不代表当前版本通过验证；跨快照复用结论必须确认适用条件。重要结论需核对引用来源，区分实测结果与估算，并在重访以往决策时说明原因。记忆不能替代当前 Profile、源码或正式 Val 证据。

## 兼容和迁移

当前 `experience.json` 顶层是 attempt 级记录数组。新格式顶层对象包含实验上下文和 stage 记忆记录。旧数组读取时映射为 `stage=attempt` 的兼容记忆；首次追加新记忆时迁移为新格式，文件级上下文标记为未知，并保留旧记录中的经验、状态、评测和证据引用。
