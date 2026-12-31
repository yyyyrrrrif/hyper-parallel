## 目标

从当前实验的短期记忆和正式证据中提炼可供后续 Co-RSI 实验参考的候选长期经验，并完成适用条件与来源自检。

## 任务

只根据 CONTEXT 中的阶段记录和证据总结；不得将单次或组合改动的结果泛化成普遍规律，不得把估算、相关性或 Agent 推测写成已验证事实。失败、撤回、未完成和反例同样有价值；注明缺失阶段和证据限制。相似既有条目用于检查重复、条件差异和冲突，不作为本实验的新证据。

每个候选聚焦一个明确问题，说明问题、适用阶段、精确条件、可执行操作、机制及其确定性、实际观察和局限。未知的模型、环境、硬件、软件、布局或 workload 条件要保留为未知或待核实。只有有独立实验来源的复现才能支持扩大结论；本实验的所有来源必须从 `allowed_source_record_ids` 中选择，不得自造来源。

`conditions` 的键使用 `experience.context` 中的路径，可使用点分路径，例如 `environment.hardware.device`、`environment.hardware.fingerprint.hardware_id`、`model.family`、`model.architecture`、`model.name`、`model.parameter_scale.parameters`、`model.structure.attention_type`、`model.structure.hidden_size`、`model.structure.hidden_act`、`workload.seq`；不得凭猜测填值。每条经验还要提供 `model.transfer_scope`，取值为 `model_agnostic`（机制不依赖模型结构）、`component_pattern`（依赖相同组件/算子结构）、`architecture_family`（依赖同类整体架构）或 `model_specific`（依赖特定模型实现）。将可迁移所需结构特征写成 `model.structure.*` 条件，只引用实验上下文实际记录的特征。结构和模型条件差异只影响检索排序，不会硬过滤；程序会返回结构相似度及具体差异供 Agent 核对。硬件条件只引用原始 `environment.hardware.device` 字符串，程序会依据标准硬件注册表和别名归一化；不得手工拆分、改写或猜测设备参数。具体模型名和规模用于说明原始验证范围，不自动代表其他模型不适用。只生成候选，不修改 `experience.json`、源码、正式评测或最终经验库。后续 Curator 会根据本实验候选与已有条目生成整理操作，程序校验后负责版本化发布；没有可靠经验时输出 `[]`。

## 产物

[
  {
    "path": "lessons.json",
    "scope": "session",
    "description": "UTF-8 JSON 数组；每个元素必须且只能包含 problem（非空字符串）、applicable_stages（一个或多个唯一 stage 名字符串）、conditions（对象，未知条件明确标注）、action（非空字符串）、mechanism（非空字符串，并区分验证与假设）、observations（非空字符串，区分实测与估算、单项与组合结果）、limitations（非空字符串，包含证据缺口或不适用边界）和 source_record_ids（从 CONTEXT.allowed_source_record_ids 中引用的非空唯一字符串数组）。无可靠经验时写 []。不得包含程序维护的 ID、版本、验证计数或发布状态。",
    "checks": ["long_term_lessons"]
  }
]
