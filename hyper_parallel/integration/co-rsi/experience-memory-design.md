# Co-RSI 经验记忆设计方案

## 范围

本文定义 Co-RSI 短期与长期经验记忆的结构、抽取、保存和使用方式。短期记忆覆盖单次实验；长期记忆覆盖跨实验归档、通用经验提炼、检索与使用反馈。长期记忆实现由 `long_term_memory.py` 提供；未设置 `CO_RSI_MEMORY_DIR` 时长期记忆功能关闭，短期记忆和实验流程照常运行。

## 记忆分层

- **短期记忆**归属于单次实验，保存在该实验输出目录的 `experience.json`。
- **长期记忆**保存在环境变量 `CO_RSI_MEMORY_DIR` 指定的固定目录，包含跨实验经验档案及从中提炼的可复用经验。具体规则见下文长期记忆设计。
- 每次进入 Agent stage 前，全量加载当前实验中同名 stage 的已校验历史，并按显式阶段依赖加载必要的上游记忆，加入该 stage 的 prompt。不把全部阶段记忆无差别注入所有阶段。长期记忆另按阶段、适用条件和当前问题检索，并受注入预算限制。

## 短期批次记忆改造方案（待实现）

本节定义下一版短期记忆方案。实施后取代下文现有按 stage 抽取与加载的规则；现行说明保留供迁移对照。本次仅归档方案，不修改实现。

### 粒度与触发

| 类型 | 抽取时机 | 一条记忆覆盖的内容 |
| --- | --- | --- |
| `prepare` | 四个 prepare 阶段全部完成后、基线评测前 | 模型分析、适配、单卡与分布式验证的决策、改动、失败尝试和约束 |
| `attempt` | 每个 attempt 终态后、下一轮开始前 | Profile、诊断、优化、过滤、正式 Val、晋级结果及整体经验 |
| `repair` | 每个 repair 修复轮次终态后 | 基线失败原因、修复、验证结果和待解决问题 |

每个批次由独立抽取 Agent 生成一条整体记忆，不再按 stage 分别生成记录。原 experience 总结并入 attempt 抽取，不再重复调用。一次批次触发一个抽取流程，抽取失败后的重试另计。

准备中途失败或中断时，汇总已执行部分，明确未完成、未执行阶段。attempt 无改动、过滤拒绝、评测失败或中断也要生成本轮记忆。强制终止无法现场抽取时，恢复后从执行清单补做。基线评测不单独抽取，报告关联后续 repair 或 attempt；基线后直接结束时供最终长期提炼使用。

### 抽取输入与存储

程序冻结批次证据清单：各阶段状态、时间、session、chat、提示词、最终回复、声明产物、源码差异、撤回尝试、正式评测 ID、报告、复用关系和晋级决定；另保存各阶段实际收到的长期经验 ID、版本和使用反馈来源。

继续保存到实验根目录的 experience.json。顶层保留 context、memories，增加 schema_version。每条记录包含程序维护的稳定 memory_id、type、experiment_id、run_id、attempt 或 repair ID、批次终态、起止时间、耗时、父/候选快照，以及结构化阶段来源和评测清单。一条记录可关联多个 stage/session/evaluation，不再使用单个 stage/session 代表整条经验。准备阶段 run_id 可暂为空，后续由程序绑定，memory_id 不依赖尚未创建的 run。

知识字段沿用 reference、change、expectation、actual、experience、decision、limitations，描述整个准备过程或整轮迭代，不要求按 stage 分别填写。重要结论需引用具体阶段证据。纯评测事实来自程序提供的正式报告；不从结果倒推预期，不将组合收益归因于单项改动。

抽取会话归档到 chat/memory_prepare/<session_id>/、chat/memory_attempt/<session_id>/、chat/memory_repair/<session_id>/，抽取会话与业务会话身份分开记录。

### 使用规则

- 准备阶段内部读取正式上游产物，不依赖尚未生成的 prepare 记忆。
- 基线修复加载 prepare 和所有此前已完成的 repair 有效记忆。
- 搜索阶段加载 prepare、repair 和所有此前已完成 attempt 的有效记忆，保留失败历史和原始顺序，不截断数量。
- 当前 attempt 内通过当前 Profile、诊断报告、源码和正式评测传递信息；本轮记忆在终态后生成，供后续轮次使用。
- 长期经验继续按当前执行 stage、环境条件和问题单独检索。

该规则替代短期同名 stage 历史及 STAGE_MEMORY_DEPENDENCIES 筛选。跨快照复用结论仍需确认适用条件；记忆不能替代源码、Profile、精度验证和正式 Val。

### 写入与失败恢复

抽取 Agent 只交付会话内候选文件。程序校验 JSON、知识字段、程序身份、阶段及评测来源后，合并已有历史并原子替换 experience.json，禁止 Agent 直接改写正式历史。

程序按稳定 memory_id 维护 pending/available/unavailable 抽取状态，与批次业务终态分开。重复回调、恢复和重试不得重复追加；抽取失败保留输入并记录 memory_unavailable，不改变业务结果、晋级决定或已有有效记忆。后续轮次可使用此前有效记忆和正式证据继续执行。

### 兼容与实施

旧 stage 记录及旧 attempt 数组保留原经验、身份和证据，兼容读取时明确其来源；不通过简单拼接伪造新的整体总结。恢复旧实验不再触发逐 stage 抽取。长期归档同步更新 schema 校验、来源 ID、证据收集和提炼输入，支持一条批次记忆关联多个阶段；成功写入后继续增量归档，实验结束后继续提炼长期经验。

实施顺序为：新 schema 与批次执行清单 → 准备/attempt/repair 终态触发 → 合并 experience 总结 → 候选校验和原子提交 → 统一历史加载 → 长期兼容、README 和测试。

验收覆盖正常流程、中途失败与中断、无改动与拒绝、重复回调及恢复、抽取失败隔离、身份不可篡改、写入失败保留历史、多阶段评测追溯、全量历史、旧格式和长期归档兼容。比较改造前后的抽取调用次数、耗时及总耗时，不预设节省比例。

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

## 长期记忆设计与实现

### 目标与分层

长期记忆服务于跨实验复用，既保留可追溯的实验事实，也提供经过归纳的候选经验。短期 `experience.json` 是单次实验内的事实来源；长期经验不能抹掉、覆盖或重写这些原始记录。

长期记忆目录由 `CO_RSI_MEMORY_DIR` 指定，建议使用以下布局：

```text
<CO_RSI_MEMORY_DIR>/
├── experiments/  # 每个实验的上下文、短期记忆快照和必要证据
├── knowledge.json # 所有长期经验、版本、分类、来源和反馈
└── lessons/      # 旧版 per-lesson 库的只读迁移来源，可选保留
```

采用普通 JSON 文件，不引入向量数据库。`experiments/<experiment_id>/snapshots/<sha256>.json` 保存内容寻址的短期记忆快照，`manifest.json` 记录快照、证据和提炼状态；有界的 JSON/Markdown 阶段证据复制到按内容摘要命名的 `evidence/`。所有长期经验和完整版本历史保存在 `knowledge.json`，不再写独立索引。首次读取或写入时，如发现旧 `lessons/<lesson_id>/current.json` 布局，则在进程锁内导入并原子创建知识文件；旧目录保留为只读迁移来源。长期目录不可用时，实验继续运行并写入进度状态；不得因此改变正式评测或阶段结果。

### 抽取与提炼

采用“增量归档事实、实验结束后提炼经验”的两步流程：

1. 每条短期记忆成功写入后，系统按实验 ID 和快照摘要幂等同步完整 `experience.json`，并尝试归档其证据引用的 JSON/Markdown 文件。Evidence 单文件最多 10 MiB、每个快照合计最多 40 MiB；跳过的文件不阻塞阶段。完整 chat、Profile 目录不复制。归档失败写入 `progress.jsonl`，不影响阶段结果。
2. 实验结束或被明确终止后，编排器再次归档最终快照，并在该快照尚未提炼时启动 `long_term_experience` Agent，最多等待 300 秒。提炼输入包括短期记忆、允许引用的程序生成 source ID 和按当前上下文检索的相关既有经验；Agent 可按这些引用检查实验目录中的阶段证据。即使实验失败、未达标或仅部分完成，也会尝试归档和提炼；提炼失败记录在 `progress.jsonl`，相同快照可在之后重试。
3. 提炼 Agent 只生成待发布的经验候选，程序校验 schema、stage 和 source ID 是否来自当前实验，再负责稳定 ID、来源聚合、独立实验计数、版本和冲突元数据。候选列表在写入前整体校验。无法由证据支持的结论保留为假设或未知，不升级成事实。

可复用经验是一个有来源的独立条目，至少包含：

- `problem`：适用的问题、现象或目标。
- `applicable_stages`：可供哪些 Co-RSI 阶段参考。
- `conditions`：模型特征、硬件、软件版本、精度要求、并行布局和 workload 等适用条件；未知项明确标记未知。
- `action`：可执行的建议、诊断步骤或验证方法。
- `mechanism`：预期生效原因，并区分已验证解释与假设。
- `observations`：实验中的实际结果、失败和反例；明确区分单项改动测量与多改动组合结果。
- `limitations`：不适用条件、证据缺口、未验证假设和已知冲突。
- `sources`：源实验、stage、run/session、attempt、快照和 evaluation ID，以及必要的档案引用。

一次实验可以形成带严格条件的候选经验，但不能据此宣称普遍有效。只有在互相独立的实验中复现后，才可扩大适用范围；重复导入同一来源或重复总结不能算独立验证。无法分离多项同时改动的影响时，只能把结果归于该组合，不能把组合收益直接归因于某一改动。

### 保存、版本和冲突

程序对长期档案写入负责，Agent 不直接编辑最终经验库。发布流程为：生成候选 → 校验来源和字段 → 检查重复与冲突 → 在长期目录内加锁合并 → 写临时文件并原子替换。每个实验档案和经验条目有稳定 ID、版本及来源内容摘要，确保重复归档幂等，并能识别源实验后来发生变化的情况。经验检索限制为最多 8 条且序列化结果不超过 12 KiB。

经验被补充证据、缩小或扩大适用范围、纠正或撤销时，保留旧版本并新增修订版本。重复经验通过稳定来源和内容摘要识别，不以相同文本简单覆盖。遇到相互矛盾的结果，先检查模型、环境、代码版本、布局、负载和测量条件差异；差异能解释时分别保留条件化结论，无法解释时并列保留两方证据并标记冲突，不由提炼 Agent 强行择一。

实验档案应让来源可追溯：短期记忆快照和符合大小限制的正式报告、阶段产物优先随档案保存，较大证据可以引用实验目录或内容寻址存储。随档案保存的引用记录路径和 SHA-256；`read_evidence()` 读取时限制在实验档案内并校验摘要。引用失效时报告证据不可访问，不把摘要文本当成原始证据。完整 chat 和 Profile 默认保留稳定引用，不整体复制进长期记忆。

### 检索与注入

进入 Agent stage 时，在短期记忆之后单独检索长期经验，明确区分“当前实验事实”和“跨实验参考”。候选经验按以下条件筛选和排序：

1. `applicable_stages` 与当前 stage 匹配。
2. 已知的硬件、软件、模型、精度、布局和 workload 条件与经验适用条件相符；未知条件不视为匹配。
3. 问题描述、错误特征或 Profile 瓶颈与当前任务相关。
4. 来源可追溯、条件明确、证据充分且存在独立复现的条目优先。

准备早期阶段可能还不知道硬件或最终 workload。此时允许检索一般性检查方法，或注入明确标注为“待核实”的条件化经验；不能把未确认的条件说成已匹配。条件补齐后可以重新检索。

首版使用可复现的 JSON 条件匹配和关键词重合评分，不使用向量检索。条件匹配分为硬匹配与可迁移匹配：模型架构、硬件和软件等默认作为硬条件，已知冲突时过滤；模型家族、具体模型名、明确的参数规模及部分 workload 数值作为可迁移条件，冲突时保留条目并降低排序，注入结果需列出预期值与当前值。因此跨模型家族经验也能进入候选，例如 SmolLM 经验可作为低优先级参考提供给 Qwen；Agent 必须结合差异和 limitations 在当前实验验证，不能直接视作适用。缺失或未知值标为待核实。实验上下文从模型 `config.json` 读取 model type 和 architecture；只解析名称中显式声明的 M/B 规模后缀，不推断未提供的参数量。旧条目若只写具体 `model.name`，按可迁移差异处理，避免模型变化导致经验直接丢失。

硬件条件由程序在发布和检索时归一化：`environment.hardware.device` 的原始字符串先经过代码内的标准硬件注册表和别名表，再写入 `environment.hardware.fingerprint` 下的 canonical `hardware_id`、vendor、model、family 及 dies_per_chip/hbm_per_die/dies_per_node 等能力字段。首批注册包含 `huawei_ascend_910b4`、`huawei_ascend_910b`、`huawei_ascend_910b3`、`huawei_ascend_910b5`、`nvidia_h100`、`nvidia_a100` 和 `nvidia_a800`。例如 `huawei + ascend 910b4`、`ascend + 910b4` 和 `Ascend 910B4` 都归一化为 `huawei_ascend_910b4`。Agent 只提供原始设备字符串，不手工拆分或改写设备参数；未注册设备保留 fallback fingerprint，不自动写入正式注册表。等价写法按同一 canonical identity 匹配；任一已知能力字段冲突仍作为硬条件过滤，未知字段标为待核实。

检索结果上限为 8 条、12 KiB，保留适用条件、匹配状态、可迁移差异、证据摘要、限制、版本和来源定位。排序先看硬条件匹配，再优先软差异少、已知匹配多、待核实项少的条目，之后结合关键词和独立实验来源排序。预算只限制长期经验注入；不截断短期同名历史及其显式上游阶段历史。Agent 可以用长期经验调整方案优先级、选择探针和识别风险，但必须在本实验中验证适用性；长期经验不能替代源码、当前 Profile、精度验证或正式 Val。

### 使用反馈与验证边界

阶段使用长期经验后，应在短期阶段记忆中引用其稳定 ID 和版本，并说明是否采用、采用或放弃的原因、当前条件是否匹配，以及结果支持、限制还是反驳了该经验。`experience` 总结阶段可检索本轮所有阶段适用的长期经验，对照上游记忆中引用的 ID/version 汇总反馈。后续提炼将这些反馈与原始来源一起纳入证据。

实验进程支持基于输出目录的断点续跑。启动时写入 `task.json` 记录不可变任务输入；使用 `--resume` 时校验模型、源码、约束和训练负载一致，读取 `progress.jsonl`，跳过已完成且必需产物仍存在的准备阶段，并保留 `source/`、会话归档、记忆批次和 Corsi `run/` 目录。阶段状态以最新终态为准，失败或中断阶段重新执行；不带 `--resume` 不得打开已有目录。Corsi Run 在框架提供 resume 参数时显式请求恢复，否则仍把原 `run/` 目录交给框架的持久化恢复逻辑。

任务可以省略 `gbs`、`mbs` 或 `seq`，此时 prepare Agent 根据模型、显存和并行布局选择合适的值，并将正整数写入 `prepare_model_analysis/parallel.json`；程序校验后把最终负载固定传给后续精度验证、Profile、Val 和性能搜索。`gbs`、`mbs` 必须同时提供或同时省略，避免半配置负载。

跨模型迁移依据 `conditions.model.transfer_scope` 和 `conditions.model.structure.*` 表达。程序从模型 `config.json` 提取 model type、层宽/层数、Attention 头数与 MHA/GQA/MQA 类型、激活函数、专家数等显式字段；检索对结构要求计算可解释的相似度，数值维度按比例接近度打分，分类特征按相等匹配。结构差异只降低排序并出现在检索结果中，不硬过滤跨家族经验。迁移范围分为模型无关、组件模式、架构家族和特定模型；排序结合结构相似度和迁移范围与目标的匹配度。迁移范围用于提示 Agent 经验的依赖边界，不能替代当前源码和局部验证。旧知识条目没有迁移范围或结构要求时按 `unspecified` 兼容处理。

实现中，这些审计信息直接追加到每个会话的 `chat/<stage>/<session_id>/memory-context.json`：`long_term` 保留程序实际注入的条目，`long_term_usage` 逐条记录 `lesson_id`、`lesson_version`、`used`、`usage` 和 `impact`，`long_term_summary` 说明总体采用情况，`long_term_result_impact` 说明对阶段结果的影响，`stage_result` 记录程序观察到的阶段状态和评测引用。程序保存 `memory-context-input.json` 作为不可变的检索输入，只接受与该输入中 ID/version 对应的使用说明；未注入长期经验的 train、val、baseline 等阶段，在 `memory-context/<stage>/<evaluation_id>/memory-context.json` 生成同样结构的审计文件并明确记录未产生长期经验影响。

被检索、注入或引用的次数不等于验证次数；同一实验的多条派生记录也不构成多个独立复现。首版条目均标为 `candidate`；独立来源数量按 experiment ID 去重展示，不自动等同于成功复现，是否支持结论仍需核对观察结果和正式证据。经验库展示证据数量时，应按独立实验来源计数，并可追溯每次复现条件。长期记忆同步或提炼失败只标记相应记录待重试，不改变实验成功、失败、晋级或正式评测结论。

### 单文件长期知识库与经验整理实现

当前实现将长期知识条目集中保存在权威文件 `knowledge.json`，减少文件数量并简化浏览、备份和整体迁移。旧 per-lesson 文件只在导入时读取，不双写；迁移成功后不再作为权威存储。

```text
<CO_RSI_MEMORY_DIR>/
├── experiments/       # 不可变实验快照、manifest 和有界证据
└── knowledge.json     # 全部长期知识、条目版本、来源和维护元数据
```

实验快照及其证据继续保存在 `experiments/`，不复制进知识库文件。`knowledge.json` 保存知识条目及指向实验档案的稳定来源引用。检索索引由该文件内的条目构建，或在内存中重建；不再需要独立 `lessons/` 目录和 `index.json` 文件。

顶层至少包含 `schema_version`、`category_schema_version`、单调递增的 `revision`、更新时间和 `lessons` 数组。每个条目包含：

- `id`：跨版本稳定的条目 ID。
- `category` 和 `subcategory`：两级有限枚举，由 Curator Agent 从程序提供的允许值中选择，程序校验后保存。`category` 是稳定的一级 Playbook section，`subcategory` 细化知识主题；两者都不取代 `applicable_stages`。具体分类见下表。
- `lifecycle_status`：知识维护状态，例如 `active`、`needs_review`、`superseded`。它与证据成熟度分开，现有 `evidence_status` 继续表示候选等证据状态。
- `current_version` 和当前知识字段：包括 `problem`、`applicable_stages`、`conditions`、`action`、`mechanism`、`observations`、`limitations`。
- `sources`：程序校验过的 source record ID、experiment ID、snapshot SHA-256 及必要的阶段定位信息。
- `versions`：不可变的历史修订记录，含版本号、知识字段、来源、变更理由和时间。修订不能覆盖此前版本。
- `usage_feedback`：可选的 helpful/harmful 计数及其反馈来源。反馈计数只代表 Agent 报告的使用效果，不替代独立实验来源数或正式证据。

分类采用“一个主类别 + 一个主子类”，避免一个条目被重复归档。分类描述知识主题，不描述本轮运行结果；例如通信优化方法归性能优化，通信执行故障归评测与基础设施。建议的初始枚举如下，后续只能通过提升分类 schema 版本的方式扩展：

| `category` | 有限的 `subcategory` 示例 | 边界说明 |
| --- | --- | --- |
| `model_integration` | `architecture_support`、`model_wiring`、`checkpoint_loading`、`adapter_implementation`、`framework_compatibility` | 模型结构接入、权重和输入输出适配 |
| `precision_validation` | `numerical_mismatch`、`distributed_consistency`、`loss_gradient`、`dtype_precision`、`replay_reproducibility` | 精度差异、单卡/分布式一致性及复现验证 |
| `performance_optimization` | `operator_fusion`、`kernel_optimization`、`compute_efficiency`、`memory_capacity_oom`、`memory_bandwidth`、`communication_efficiency`、`communication_overlap`、`runtime_configuration`、`profiling_measurement`、`performance_regression` | MFU、算子、显存、带宽、通信和性能相关配置；OOM 归入此类时表示容量/内存优化经验 |
| `parallel_strategy` | `data_parallel`、`fsdp_hsdp`、`tensor_parallel`、`pipeline_parallel`、`expert_parallel`、`context_parallel`、`hybrid_layout`、`mesh_topology`、`load_balance` | 并行切分、布局、拓扑和负载均衡策略；若经验重点是通信算子性能而非布局选择，归 `performance_optimization` |
| `evaluation_infrastructure` | `worker_failure`、`device_failure`、`communication_failure`、`timeout_resource`、`dependency_environment`、`evaluation_configuration`、`benchmark_protocol`、`report_integrity` | 评测未能可靠产出结果的环境或协议故障；通信中断归此类，不与通信性能优化混淆 |
| `orchestration_memory` | `baseline_repair`、`candidate_promotion`、`retry_recovery`、`time_budget`、`memory_retrieval`、`memory_curation`、`memory_feedback` | Co-RSI 流程控制、恢复和经验记忆系统本身 |
| `general` | `unclassified` | 只用于现有分类确实无法表达的可靠经验；Curator 不得用它回避可用的具体分类 |

Curator 负责提出分类，程序负责检查 `(category, subcategory)` 是否属于版本化枚举，并验证其与内容及 stage 基本相符。无效组合不静默改写成其他类别，应拒绝本次整理并保留原知识库，避免分类漂移。检索仍以 stage、适用条件和问题相关性为准，分类用于组织、过滤提示和统计，不单独决定经验是否适用。

知识整理增加 Curator 决策层，位于候选提炼之后、正式写入之前。Curator 输入本实验的候选及其来源，以及按阶段、条件和问题检索的相关旧条目；只输出结构化操作，不直接修改 `knowledge.json`。首版操作限定为：

| 操作 | 适用情形 | 程序处理 |
| --- | --- | --- |
| `ADD` | 出现有证据支持且知识库中没有的新经验 | 分配稳定 ID，创建首个版本 |
| `ATTACH_EVIDENCE` | 经验内容和适用条件实质相同，新的独立实验补充了来源 | 保持知识内容及版本不变，幂等追加来源 |
| `REFINE` | 新证据补充或修正表达、适用边界 | 创建新版本，保留旧版本和变更理由 |
| `KEEP_SEPARATE` | 表面相似，但适用条件或观察不同 | 保留独立条目，可记录关联或冲突 |
| `NOOP` | 没有可靠的新知识或新增证据 | 不改知识库 |

首版不允许 Curator 删除历史条目。语义相似度只用于召回可能重复的条目，不能单独触发合并；已知条件冲突时保留不同条目，无法确认条件是否兼容时标记待核实。程序验证操作目标、stage、条件和来源属于当前允许范围后，才应用整理结果。若 Curator 输出无效、超时或来源校验失败，保留原知识库；该失败不得影响实验或正式评测。

所有写操作在长期目录的进程锁内完成：读取最新 `revision` → 校验候选和来源 → 形成完整的新文档 → 写入同目录临时文件并同步 → 原子替换 `knowledge.json`。revision 用于发现过期写入，避免并发实验基于旧快照覆盖较新知识。替换前保留旧内容；只有新文档完全通过校验才发布。大规模并发时仍以锁串行化发布。

单文件会使每次更新都重写整个知识库，版本历史增长也会增加序列化和写入成本。首版接受这一取舍；当文件大小或写入耗时达到后续定义的上限时，再评估拆分或数据库，不提前增加额外存储组件。实验原始快照仍按内容寻址保存在 `experiments/`，避免知识库膨胀成证据副本集合。

迁移现有长期库时，先在锁内读取并校验所有 `lessons/<id>/current.json` 与 `versions/`，连同来源批次、冲突标记和历史版本转换为 `knowledge.json`。校验条目数、稳定 ID、版本摘要、来源集合和冲突关系后，再将读取入口切换到新文件；迁移保持可重复执行，并在切换失败时继续使用旧布局。切换完成后，现有 lesson 文件不再作为权威存储，实验档案不迁移、不删除。

### 开发实施与验收

首版已按“数据契约 → 存储与兼容 → 整理发布 → 检索反馈 → 验收切换”完成。当前单测覆盖 schema、迁移、五种 Curator 决策、条件冲突、版本、反馈幂等、revision 冲突和旧短期记忆兼容；`experiments/` 的快照与证据布局保持不变。

| 阶段 | 工作内容 | 验收条件 | 状态 |
| --- | --- | --- |
| 1. 固定 schema 和分类注册表 | 定义 `knowledge.json` 顶层、lesson 当前内容与版本结构；实现带 `category_schema_version` 的两级枚举校验；定义 source、lifecycle 和 usage feedback 字段。 | 合法类别组合可读写；非法 category/subcategory、版本、来源和状态被拒绝；现有检索所需字段均能从新 schema 读取。 | 已完成 |
| 2. 实现单文件 Store 和兼容迁移 | 增加统一读写入口；迁移旧 `lessons/<id>/current.json`、`versions/`、来源批次及冲突信息；采用锁、revision 检查、临时文件和原子替换。新文件存在时以其为唯一权威；首次读取或写入时在锁内导入旧库。旧文件保留为只读迁移材料，不双写。 | 重复迁移幂等；迁移前后 lesson ID、当前版本、历史摘要、来源集合、证据状态和冲突关系一致；中断或校验失败不覆盖旧库；并发更新不丢记录。 | 已完成 |
| 3. 接入 Curator 整理 | 保持现有 `long_term_experience` Agent 负责从实验证据提炼候选；新增 Curator 调用，输入候选及其允许来源、相关旧条目和有限分类表，输出 `ADD`、`ATTACH_EVIDENCE`、`REFINE`、`KEEP_SEPARATE` 或 `NOOP`。程序校验并执行操作。 | 同内容新来源幂等追加；修订生成新版本；条件冲突不合并；未知/无效操作、Agent 超时或来源越权不改变知识库，且不改变实验结果。 | 已完成 |
| 4. 迁移检索和注入 | `retrieve()` 从 Store 读取条目；沿用 stage、已知条件冲突、关键词重合和预算规则；输出 category/subcategory、lifecycle status、evidence status、当前版本和来源。必要时增加分类过滤，但分类不能替代条件匹配。 | 新旧库在未执行整理变更时产生等价检索结果；未知条件仍标记待核实；超出注入预算时保持既有上限；旧版会话仍可读取。 | 已完成 |
| 5. 记录使用反馈 | Agent 在阶段批次总结中引用实际收到的 lesson ID/version，给出采用或放弃理由与支持、限制或反驳反馈；程序从来源受限的总结中归并 usage feedback，并保留反馈来源。 | 重复回调不重复计数；未注入条目不能被计为使用；反馈计数不增加独立实验数、不自动提升 evidence status；版本变化后反馈仍指向原版本。 | 已完成 |
| 6. 测试、观测和切换 | 已补 Store、迁移、Curator 操作、检索和反馈单测；启用 `knowledge.json` 写入，旧目录只读保留。 | Co-RSI 记忆单测通过；迁移和整理失败不覆盖旧知识，长期记忆失败不改变正式评测或晋级。完整实验运行仍需配置 Co-RSI 外部运行环境。 | 本地单测通过；完整实验待环境验证 |

实现边界：阶段 3 失败时跳过本次长期知识发布，不回退到未经 Curator 检查的自动合并；实验档案仍照常归档。阶段 5 可以晚于单文件迁移上线，不阻塞基础 Store 与 Curator 首版。阶段 6 的旧文件清理不包含在首次切换中，待迁移稳定后单独决定。

## 兼容和迁移

当前 `experience.json` 顶层是 attempt 级记录数组。新格式顶层对象包含实验上下文和 stage 记忆记录。旧数组读取时映射为 `stage=attempt` 的兼容记忆；首次追加新记忆时迁移为新格式，文件级上下文标记为未知，并保留旧记录中的经验、状态、评测和证据引用。
