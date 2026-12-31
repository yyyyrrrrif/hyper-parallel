## 目标

完成任务及适用的产物自检后，将 Goal 标记为 complete。

## 任务

{{占位符:FAILURE_CONTEXT}}

经验上下文分为 `short_term` 和 `long_term`：前者是当前实验已完成的 prepare、repair 和 attempt 批次历史，后者是跨实验参考。按记录的 type、attempt 和 sources 区分历史批次与当前事实，核对状态、轮次、快照和来源；失败历史用于了解风险，历史成功不代表当前版本已通过验证。长期条目附适用条件、匹配状态、结构相似度、迁移范围、限制、版本和来源。标为待核实的条件不得当作匹配；结构相似度只是迁移排序依据，不代表该经验已在当前模型验证。不同实验的观察不得混成当前事实。可用长期经验调整方案优先级、探针和风险判断，但须在本实验验证。正式阶段产物仍是事实依据，不替代当前源码、Profile、精度验证或正式 Val。遵守角色职责和编辑范围，禁止修改验收标准或伪造结果。重试相似方案须说明新证据或实现差异，仅反思角色可追加经验。

阶段结束前，如果 `memory-context.json` 中有 `long_term`，请在同一文件增加 `long_term_usage`、`long_term_summary` 和 `long_term_result_impact`。`long_term_usage` 逐条说明实际注入的经验，字段为 `lesson_id`、`lesson_version`、`used`、`usage` 和 `impact`；只允许引用当前文件已有的 ID/version。`usage` 说明如何采用或为何未采用，`impact` 说明对本阶段方案、代码、验证或结果的实际影响。没有采用的条目也要写 `used=false`。没有长期经验时写空数组，并说明没有可用的跨实验经验。不要修改 `short_term`、`long_term` 或检索状态字段。

{{占位符:ARTIFACT_CHECKS}}

调试文件放在会话归档目录。报告实际改动与验证结果，保留失败证据。

## 产物

[]
