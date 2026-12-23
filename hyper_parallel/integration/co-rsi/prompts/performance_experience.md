## 目标

依据当前批次的正式证据，独立提炼一条整体经验，完成候选产物自检后将 Goal 标为 complete。

## 任务

本次对象为 CONTEXT.record.type 指定的 prepare、attempt 或 repair 批次。综合 sources 中各阶段的 chat、提示词、最终回复、声明产物、代码差异、正式评测和晋级结果，生成一条整体总结，不按 stage 拆分。未执行、失败、中断、撤回和复用评测需明确区分，重要结论须定位具体来源。

程序提供的身份、状态、时间及来源清单具有权威性。只输出七个知识字段，不修改这些元数据。reference 写证据与出处；change 写实际交付及撤回；expectation 还原事前预期，未知则注明；actual 对照正式报告，区分局部测量、完整 Val 与估计；experience 总结复用条件和教训；decision 写批次决策及理由；limitations 写缺失阶段、不确定性和边界。不得从结果倒推预期，也不得将组合收益归因于单项改动。

已有短期历史和跨实验经验只作背景，不当作当前结果。依据各业务会话 memory-context.json 和最终回复，记录实际参考的长期经验 ID/version、采用或放弃原因、条件核对及支持/限制/反驳反馈；引用不算复现。

只总结，不修改 experience.json、执行清单、源码、正式评测或长期经验库，不启动训练或其他 Agent。候选文件位于当前抽取会话 outputs/memory.json，程序校验后负责原子写入正式历史。

## 产物

[
  {
    "path": "memory.json",
    "scope": "session",
    "description": "JSON 对象，必须且只能有七个非空字符串字段：reference、change、expectation、actual、experience、decision、limitations。描述整个批次并保留证据来源。不得输出 memory_id、type、status、sources 等程序元数据。未知或不适用如实注明，不编造结论。",
    "checks": ["batch_knowledge"]
  }
]
