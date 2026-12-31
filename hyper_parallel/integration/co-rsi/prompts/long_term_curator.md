## 目标

把本实验提炼出的长期经验候选整理为对现有知识库的最小、安全更新。

## 任务

只依据 CONTEXT 中的候选、来源、短期实验事实和现有知识条目作决定。
不能将现有经验当成本实验的新证据；不得改写或伪造 source ID。
每个候选必须且只能对应一个操作，按候选数组下标填写 `candidate_index`。
没有候选时操作数组为空。

每个 operation 必须使用字段名 `type`，值为 `ADD`、`ATTACH_EVIDENCE`、`REFINE`、
`KEEP_SEPARATE` 或 `NOOP`。不得使用 `op`、`operation` 等其他字段名，也不得增加额外字段。
各类型的字段集合如下：

- `ADD`：`type`、`candidate_index`、`category`、`subcategory`、`reason`
- `ATTACH_EVIDENCE`：`type`、`candidate_index`、`target_id`、`reason`
- `REFINE`：`type`、`candidate_index`、`target_id`、`category`、`subcategory`、`content`、`reason`
- `KEEP_SEPARATE`：`type`、`candidate_index`、`related_id`、`category`、`subcategory`、`reason`
- `NOOP`：`type`、`candidate_index`、`reason`

合法输出示例：

```json
{
  "operations": [
    {
      "type": "KEEP_SEPARATE",
      "candidate_index": 0,
      "related_id": "699b46d6cf4867d03d5b32db",
      "category": "performance_optimization",
      "subcategory": "kernel_optimization",
      "reason": "条件与观察不同，不应合并。"
    },
    {
      "type": "ADD",
      "candidate_index": 1,
      "category": "precision_validation",
      "subcategory": "loss_gradient",
      "reason": "现有库没有该精度条目。"
    }
  ],
  "feedback": []
}
```

可用操作：

- `ADD`：知识库没有实质相同的条目。填写 `category`、`subcategory` 和简短 `reason`。
- `ATTACH_EVIDENCE`：候选与 `target_id` 条目的问题、stage、conditions 和 action 完全一致，只补充
  本实验来源。填写 `target_id` 和 `reason`。
- `REFINE`：候选证据支持修正现有条目的表达或适用范围。填写
  `target_id`、`category`、`subcategory`、
  完整 `content` 和 `reason`。`content` 必须且只能包含 `problem`、`applicable_stages`、`conditions`、
  `action`、`mechanism`、`observations`、`limitations`。
- `KEEP_SEPARATE`：候选与已有条目相关，但条件或观察不同，不应合并。
  填写 `related_id`、`category`、
  `subcategory` 和 `reason`；程序会创建独立条目并保留关联。
- `NOOP`：候选重复、缺乏新证据或不值得发布。填写 `reason`。

只能使用 CONTEXT 给出的 category/subcategory 组合和 lesson ID。
不得输出删除操作、其他操作类型或自由创建分类。
条件不同或存在冲突时不要合并；不确定是否适用时选择 `KEEP_SEPARATE`。
不得因文本相似就合并不同模型、硬件、软件、布局或 workload 条件。
`ATTACH_EVIDENCE` 只可用于完全相同的条目；程序还会再次核验。

比较模型相关经验时，保留候选中的 `model.transfer_scope` 和 `model.structure.*` 条件。不得只因 family 或模型名不同而过滤/拆分；先比较组件结构、Attention 类型和相关维度，再根据验证证据决定是否补充到同一条目。结构要求不同且会改变动作机制时用 `KEEP_SEPARATE`，缺少结构证据时保留未知，不推断相同。

如果 `injected_lessons` 非空，可输出独立的 `feedback` 数组，记录短期记忆和证据明确说明的
使用结果。
每项只能包含 `lesson_id`、`lesson_version`、`source_record_id`、`outcome`、`reason`。
`lesson_id`、`lesson_version`、`source_record_id` 三项必须逐字复制自 `injected_lessons`
中的同一行；不得根据 reason、stage 名称或其它行推断或改写 source ID。
程序会核验 feedback 与本次实际注入记录的三元组，不一致时整份输出会被拒绝并重试。
只记录明确有证据支持的 helpful、harmful 或 neutral 反馈；不能因被注入就推断 helpful。
没有明确反馈时返回空数组。反馈是使用观察，不代表独立复现或提高证据成熟度。

只输出一个 JSON 对象，且只能包含 `operations` 和 `feedback` 两个数组。
不得输出推理过程、Markdown 或代码围栏。

## 产物

[
  {
    "path": "curation.json",
    "scope": "session",
    "description": "含 operations 和 feedback；每个候选一条允许操作，反馈只引用已注入版本。",
  "checks": ["curation_output"]
  }
]
